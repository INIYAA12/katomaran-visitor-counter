"""Focused unit and integration tests for vcount and the local dashboard."""
import json
from http import HTTPStatus

import cv2
import numpy as np
import pytest

from dashboard import DashboardApp
from vcount.dashboard_data import load_run_state
from vcount.detector import Detection
from vcount.pipeline import Pipeline
from vcount.recognition import Gallery
from vcount.store import Store, atomic_write
from vcount.tracker import Tracker
from vcount.visits import Event, Visits


def _unit_vec(idx, dim=512):
    v = np.zeros(dim, dtype=np.float32)
    v[idx] = 1.0
    return v


def _dummy_crop(color=(40, 180, 220)):
    img = np.zeros((48, 48, 3), dtype=np.uint8)
    img[:, :] = color
    return img


# ---------------------------------------------------------------------------
# Gallery matching consistency
# ---------------------------------------------------------------------------


def test_gallery_eviction_preserves_registration_and_bounds_memory():
    g = Gallery(threshold=0.4, max_per_id=4)
    reg = _unit_vec(0)
    g.add(1, reg)
    for k in range(1, 8):
        v = _unit_vec(k)
        g.add(1, v)

    assert len(g.embs[1]) == 4
    # Index 0 must remain the registration embedding; oldest extras (1..4) evicted.
    assert np.allclose(g.embs[1][0], reg)
    assert np.allclose(g.embs[1][1], _unit_vec(5))
    assert np.allclose(g.embs[1][-1], _unit_vec(7))


def test_gallery_similarity_and_match_consistency():
    g = Gallery(threshold=0.5, max_per_id=8)
    e1 = _unit_vec(0)
    e2 = _unit_vec(1)
    g.add(10, e1)
    g.add(20, e2)

    q1 = 0.9 * e1 + 0.1 * _unit_vec(2)
    q1 /= np.linalg.norm(q1)
    fid, sim = g.match(q1)
    assert fid == 10
    assert sim >= 0.89
    assert pytest.approx(g.similarity(10, q1), rel=1e-5) == sim

    # Unrelated embedding stays below threshold
    unknown = _unit_vec(3)
    fid_u, sim_u = g.match(unknown)
    assert fid_u is None
    assert sim_u < 0.5
    assert g.similarity(999, unknown) == -1.0


# ---------------------------------------------------------------------------
# Entry/exit event integrity & pipeline integration
# ---------------------------------------------------------------------------


def test_visits_entry_exit_and_reentry():
    visits = Visits(exit_grace_s=2.0)
    bbox = np.array([10, 10, 60, 60], dtype=np.float32)
    crop = _dummy_crop()

    ev1 = visits.seen(1, 1.0, bbox, crop, 1.0, bbox, crop)
    assert ev1 is not None and ev1.event == "entry" and ev1.video_time_s == 1.0

    # Repeated sighting does not emit another entry
    assert visits.seen(1, 2.0, bbox, crop, 1.0, bbox, crop) is None
    assert visits.expire(3.5) == []

    # Expires after > exit_grace_s, stamped at last sighting (2.0)
    exits = visits.expire(4.1)
    assert len(exits) == 1
    assert exits[0].event == "exit" and exits[0].video_time_s == 2.0

    # Subsequent sighting opens a fresh visit
    ev2 = visits.seen(1, 5.0, bbox, crop, 5.0, bbox, crop)
    assert ev2 is not None and ev2.event == "entry" and ev2.video_time_s == 5.0
    closed = visits.close_all()
    assert len(closed) == 1 and closed[0].event == "exit"


def test_tracker_iou_matching_and_expiry():
    tracker = Tracker(max_age_s=1.0, iou_threshold=0.3)
    kps = np.zeros((5, 2), dtype=np.float32)
    d1 = Detection(np.array([100, 100, 200, 200], dtype=np.float32), 0.95, kps)

    matched, new, removed = tracker.update([d1], 1.0)
    assert len(new) == 1 and not matched and not removed

    d1_moved = Detection(np.array([105, 102, 205, 202], dtype=np.float32), 0.96, kps)
    matched, new, removed = tracker.update([d1_moved], 1.5)
    assert len(matched) == 1 and not new and not removed
    assert matched[0].association_iou > 0.8

    matched, new, removed = tracker.update([], 2.6)
    assert len(removed) == 1 and not tracker.tracks


def test_pipeline_preserves_visitor_ids_across_restart(tmp_path):
    class FakeDetector:
        def __init__(self, schedule):
            self.schedule = schedule
            self.idx = 0

        def detect(self, frame):
            res = self.schedule.get(self.idx, [])
            self.idx += 1
            return res

    class FakeEmbedder:
        def embed(self, aligned_bgr):
            return _unit_vec(0)

    kps = np.array(
        [[38.0, 52.0], [74.0, 52.0], [56.0, 72.0], [42.0, 92.0], [70.0, 92.0]],
        dtype=np.float32,
    )
    frame = np.full((240, 320, 3), 128, dtype=np.uint8)
    # Draw textured patch inside bbox so Laplacian sharpness passes >= 0.5
    rng = np.random.default_rng(42)
    frame[40:160, 80:200] = rng.integers(0, 255, size=(120, 120, 3), dtype=np.uint8)
    det = Detection(np.array([80, 40, 200, 160], dtype=np.float32), 0.95, kps + np.array([80, 40], np.float32))

    cfg = {
        "detection_frame_skip": 1,
        "min_face_px": 32,
        "registration_min_quality": 0.5,
        "match_threshold": 0.4,
        "track_max_age_s": 1.0,
        "exit_grace_s": 1.0,
    }

    store1 = Store(tmp_path)
    pipe1 = Pipeline(cfg, FakeDetector({0: [det]}), FakeEmbedder(), store1)
    pipe1.process(frame, 1.0)
    pipe1.finish()
    store1.close()

    # Reopen store into same directory: visitor keeps face_id=1
    store2 = Store(tmp_path)
    pipe2 = Pipeline(cfg, FakeDetector({0: [det]}), FakeEmbedder(), store2)
    assert 1 in pipe2.gallery.embs
    pipe2.process(frame, 5.0)
    pipe2.finish()
    store2.close()

    lines = [json.loads(l) for l in (tmp_path / "events.jsonl").read_text(encoding="utf-8").splitlines()]
    assert [l["face_id"] for l in lines] == [1, 1, 1, 1]
    assert [l["event"] for l in lines] == ["entry", "exit", "entry", "exit"]


# ---------------------------------------------------------------------------
# Atomic crop writing & crash recovery
# ---------------------------------------------------------------------------


def test_atomic_write_and_unique_crop_on_replay(tmp_path):
    target = tmp_path / "sub" / "file.bin"
    atomic_write(target, b"hello-world")
    assert target.read_bytes() == b"hello-world"
    assert not target.with_name("file.bin.tmp").exists()

    store = Store(tmp_path)
    fid = store.add_face(_unit_vec(0), 1.0)
    ev1 = Event(fid, "entry", 1.25, np.array([10, 20, 60, 70]), _dummy_crop((10, 20, 30)))
    ev2 = Event(fid, "entry", 1.25, np.array([10, 20, 60, 70]), _dummy_crop((40, 50, 60)))
    store.add_event(ev1)
    store.add_event(ev2)
    store.close()

    lines = [json.loads(l) for l in (tmp_path / "events.jsonl").read_text(encoding="utf-8").splitlines()]
    assert len(lines) == 2
    assert lines[0]["crop"] != lines[1]["crop"]
    for row in lines:
        img = cv2.imread(str(tmp_path / row["crop"]))
        assert img is not None


def test_crash_recovery_reconciles_jsonl_and_log(tmp_path):
    store = Store(tmp_path)
    fid = store.add_face(_unit_vec(0), 2.0)
    store.add_event(Event(fid, "entry", 2.0, np.array([10, 10, 50, 50]), _dummy_crop()))
    store.add_event(Event(fid, "exit", 4.5, np.array([12, 12, 52, 52]), _dummy_crop()))
    store.log.info("t=2.00 tracking start track=1 bbox=[10, 10, 50, 50]")
    store.close()

    # Simulate crash corruption: truncate events.jsonl and add a broken partial line to events.log
    (tmp_path / "events.jsonl").write_text('{"face_id": 1, "event": "ent', encoding="utf-8")
    log_text = (tmp_path / "events.log").read_text(encoding="utf-8")
    # Drop the second event line and append a truncated line
    kept = [l for l in log_text.splitlines() if "exit" not in l]
    (tmp_path / "events.log").write_text("\n".join(kept) + "\ntruncated-without-newline", encoding="utf-8")

    # Reopening Store must reconcile events.jsonl and events.log from SQLite
    recovered = Store(tmp_path)
    recovered.close()

    records = [json.loads(l) for l in (tmp_path / "events.jsonl").read_text(encoding="utf-8").splitlines()]
    assert len(records) == 2
    assert [r["event"] for r in records] == ["entry", "exit"]

    repaired_log = (tmp_path / "events.log").read_text(encoding="utf-8")
    assert "truncated-without-newline" not in repaired_log
    assert "tracking start track=1" in repaired_log
    assert f"crop={records[1]['crop']}" in repaired_log


# ---------------------------------------------------------------------------
# Missing/corrupted outputs & dashboard API safety
# ---------------------------------------------------------------------------


def test_dashboard_handles_missing_and_corrupted_outputs(tmp_path):
    # 1. Missing directory
    missing = load_run_state(tmp_path / "does_not_exist")
    assert missing["status_code"] == "missing_dir"
    assert missing["summary"]["unique_visitors"] == 0

    # 2. Empty directory
    empty_dir = tmp_path / "out_empty"
    empty_dir.mkdir()
    empty = load_run_state(empty_dir)
    assert empty["status_code"] == "empty"
    assert empty["summary"]["current_occupancy"] == 0

    # 3. Corrupted metrics.json + partial events.jsonl + missing crop + open visit
    corrupt_dir = tmp_path / "out_corrupt"
    corrupt_dir.mkdir()
    (corrupt_dir / "metrics.json").write_text("{bad-json", encoding="utf-8")
    (corrupt_dir / "events.jsonl").write_text(
        '{"face_id": 1, "event": "entry", "video_time_s": 3.5, "bbox": [1,2,3,4], "crop": "logs/missing.jpg"}\n'
        '{"face_id": 2, "event": "entry", "video_time_s": 4.0}\n'
        '{"face_id": 1, "event": "exit", "video_time_s": 8.0, "bbox": [1,2,3,4], "crop": "logs/missing2.jpg"}\n'
        '{"truncated": ',
        encoding="utf-8",
    )
    state = load_run_state(corrupt_dir, source_hint="rtsp://cam/1")
    assert state["video_source"] == "rtsp://cam/1"
    assert state["summary"]["unique_visitors"] == 2
    assert state["summary"]["total_entries"] == 2
    assert state["summary"]["total_exits"] == 1
    assert state["summary"]["current_occupancy"] == 1
    assert state["summary"]["open_face_ids"] == [2]
    assert len(state["warnings"]) >= 2
    assert state["runtime_metrics"] is None


def test_dashboard_app_serves_state_and_blocks_traversal(tmp_path):
    out = tmp_path / "out_demo"
    store = Store(out)
    fid = store.add_face(_unit_vec(0), 1.0)
    store.add_event(Event(fid, "entry", 1.0, np.array([0, 0, 40, 40]), _dummy_crop()))
    store.close()

    app = DashboardApp(out, source_hint="sample.mp4", project_root=tmp_path)

    status, ctype, html_bytes = app.dispatch("/")
    assert status == HTTPStatus.OK
    assert "text/html" in ctype
    assert b"Visitor Counter Analytics" in html_bytes
    assert b"Source metadata unavailable" in html_bytes
    assert b"Requires evaluator run" in html_bytes

    # Direct run.py output (metrics.json without scorecard.json)
    (out / "metrics.json").write_text(
        json.dumps({"frames_read": 100, "frames_processed": 100, "wall_s": 5.5, "fps": 18.18}),
        encoding="utf-8",
    )

    status, ctype, json_bytes = app.dispatch("/api/state")
    assert status == HTTPStatus.OK
    payload = json.loads(json_bytes.decode("utf-8"))
    assert payload["run"]["summary"]["unique_visitors"] == 1
    assert payload["run"]["summary"]["current_occupancy"] == 1
    assert payload["run"]["video_source"] == "sample.mp4"
    assert payload["run"]["runtime_metrics"]["has_metrics"] is True
    assert payload["run"]["runtime_metrics"]["has_scorecard"] is False
    assert payload["run"]["runtime_metrics"]["fps"] == 18.18

    crop_rel = payload["run"]["recent_events"][0]["crop"]
    status, ctype, img_bytes = app.dispatch(f"/crop?path={crop_rel}")
    assert status == HTTPStatus.OK
    assert ctype == "image/jpeg"
    assert len(img_bytes) > 0

    # Path traversal attempt must be rejected with 404
    status, _, _ = app.dispatch("/crop?path=../../etc/passwd")
    assert status == HTTPStatus.NOT_FOUND

