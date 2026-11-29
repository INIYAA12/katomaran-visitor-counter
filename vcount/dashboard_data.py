"""Read-only data loader for the local analytics dashboard.

Reads existing SQLite (`visitors.db`), `events.jsonl`, `events.log`, `metrics.json`,
`scorecard.json`, and historical baseline/scorecard artifacts without modifying or
interfering with active pipeline runs.
"""
import json
import sqlite3
import time
from pathlib import Path

STALE_ACTIVE_THRESHOLD_S = 10.0


def _read_json_safe(path):
    """Return (parsed_dict_or_None, error_str_or_None)."""
    if not path.exists():
        return None, None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return (data if isinstance(data, dict) else None), None
    except (OSError, json.JSONDecodeError) as exc:
        return None, f"{path.name}: {exc}"


def _read_jsonl_events(path):
    """Parse events.jsonl line-by-line, skipping truncated or malformed lines."""
    events = []
    malformed = 0
    if not path.exists():
        return events, malformed
    try:
        lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return events, 1
    for raw in lines:
        if not raw.strip():
            continue
        try:
            ev = json.loads(raw)
        except json.JSONDecodeError:
            malformed += 1
            continue
        if (
            isinstance(ev, dict)
            and isinstance(ev.get("face_id"), int)
            and ev.get("event") in ("entry", "exit")
            and isinstance(ev.get("video_time_s"), (int, float))
        ):
            events.append(
                {
                    "face_id": ev["face_id"],
                    "event": ev["event"],
                    "video_time_s": float(ev["video_time_s"]),
                    "bbox": ev.get("bbox") if isinstance(ev.get("bbox"), list) else [],
                    "crop": ev.get("crop") or "",
                    "created_at": ev.get("created_at"),
                }
            )
        else:
            malformed += 1
    return events, malformed


def _read_sqlite_data(db_path):
    """Read faces count and committed events from SQLite in read-only mode."""
    if not db_path.exists():
        return None, None, None
    uri = f"file:{db_path.resolve().as_posix()}?mode=ro"
    try:
        conn = sqlite3.connect(uri, uri=True, timeout=1.0)
    except sqlite3.Error as exc:
        return None, None, f"visitors.db unavailable: {exc}"
    try:
        faces_count = conn.execute("SELECT COUNT(*) FROM faces").fetchone()[0]
        rows = conn.execute(
            "SELECT face_id, event, video_time_s, x1, y1, x2, y2, crop, created_at "
            "FROM events ORDER BY id"
        ).fetchall()
        events = [
            {
                "face_id": int(r[0]),
                "event": str(r[1]),
                "video_time_s": float(r[2]),
                "bbox": [int(r[3]), int(r[4]), int(r[5]), int(r[6])],
                "crop": str(r[7] or ""),
                "created_at": str(r[8]) if r[8] is not None else None,
            }
            for r in rows
        ]
        return int(faces_count), events, None
    except sqlite3.Error as exc:
        return None, None, f"visitors.db query error: {exc}"
    finally:
        conn.close()


def _infer_status(out_dir, metrics, scorecard, has_db, has_jsonl, has_log):
    """Determine processing status from existing output artifacts without inventing state."""
    if not out_dir.exists():
        return "missing_dir", "Output directory not found"
    if metrics is not None or scorecard is not None:
        return "completed", "Completed (metrics.json written)"

    latest_mtime = None
    for name in ("visitors.db", "visitors.db-wal", "events.jsonl", "events.log"):
        p = out_dir / name
        if p.exists():
            try:
                mt = p.stat().st_mtime
                latest_mtime = mt if latest_mtime is None else max(latest_mtime, mt)
            except OSError:
                pass
    if latest_mtime is not None:
        age = time.time() - latest_mtime
        if age <= STALE_ACTIVE_THRESHOLD_S:
            return "active", "Active run (output files updating)"
        return "incomplete", "Incomplete / interrupted (metrics.json not yet written)"
    if has_db or has_jsonl or has_log:
        return "incomplete", "Initialized (no metrics.json yet)"
    return "empty", "Waiting for pipeline outputs"


def _compute_occupancy_and_visitors(events, out_dir):
    """Derive entries, exits, current occupancy, timelines, and per-visitor summaries."""
    total_entries = 0
    total_exits = 0
    open_visits = {}  # face_id -> entry_time_s
    visit_spans = []
    visitors = {}  # face_id -> summary

    for ev in events:
        fid = ev["face_id"]
        etype = ev["event"]
        t = ev["video_time_s"]
        crop = ev.get("crop") or ""
        crop_ok = bool(crop) and (out_dir / crop).is_file()
        ev["crop_exists"] = crop_ok

        info = visitors.setdefault(
            fid,
            {
                "face_id": fid,
                "visits": 0,
                "first_seen_s": t,
                "last_seen_s": t,
                "status": "exited",
                "entry_crop": None,
                "exit_crop": None,
                "latest_crop": None,
            },
        )
        info["first_seen_s"] = min(info["first_seen_s"], t)
        info["last_seen_s"] = max(info["last_seen_s"], t)
        if crop_ok:
            info["latest_crop"] = crop

        if etype == "entry":
            total_entries += 1
            open_visits[fid] = t
            info["visits"] += 1
            info["status"] = "inside"
            if crop_ok and info["entry_crop"] is None:
                info["entry_crop"] = crop
        elif etype == "exit":
            total_exits += 1
            start_t = open_visits.pop(fid, t)
            info["status"] = "exited"
            if crop_ok:
                info["exit_crop"] = crop
            visit_spans.append(
                {"face_id": fid, "start_s": start_t, "end_s": max(start_t, t), "open": False}
            )

    max_t = max((ev["video_time_s"] for ev in events), default=0.0)
    for fid, start_t in sorted(open_visits.items()):
        visit_spans.append(
            {"face_id": fid, "start_s": start_t, "end_s": max(start_t, max_t), "open": True}
        )

    visit_spans.sort(key=lambda s: (s["start_s"], s["face_id"]))
    visitor_list = sorted(visitors.values(), key=lambda v: v["face_id"])
    return {
        "total_entries": total_entries,
        "total_exits": total_exits,
        "current_occupancy": len(open_visits),
        "open_face_ids": sorted(open_visits),
        "visit_spans": visit_spans,
        "visitors": visitor_list,
    }


def load_run_state(out_dir, source_hint=None):
    """Load complete, read-only dashboard state for an output directory."""
    out_path = Path(out_dir)
    warnings = []

    metrics, err_m = _read_json_safe(out_path / "metrics.json")
    if err_m:
        warnings.append(err_m)
    scorecard, err_s = _read_json_safe(out_path / "scorecard.json")
    if err_s:
        warnings.append(err_s)

    db_faces, db_events, db_err = _read_sqlite_data(out_path / "visitors.db")
    if db_err:
        warnings.append(db_err)

    jsonl_events, malformed_jsonl = _read_jsonl_events(out_path / "events.jsonl")
    if malformed_jsonl:
        warnings.append(
            f"events.jsonl contains {malformed_jsonl} incomplete/malformed line(s); skipped gracefully"
        )

    events = db_events if db_events is not None else jsonl_events
    if db_events is not None and jsonl_events and len(db_events) != len(jsonl_events):
        warnings.append(
            f"SQLite has {len(db_events)} event(s) while events.jsonl has {len(jsonl_events)} "
            "(run may be active or awaiting reconciliation)"
        )

    derived = _compute_occupancy_and_visitors(events, out_path)
    unique_visitors = db_faces if db_faces is not None else len(derived["visitors"])

    status_code, status_label = _infer_status(
        out_path,
        metrics,
        scorecard,
        has_db=(out_path / "visitors.db").exists(),
        has_jsonl=(out_path / "events.jsonl").exists(),
        has_log=(out_path / "events.log").exists(),
    )

    source_name = None
    if scorecard and scorecard.get("source"):
        source_name = scorecard["source"]
    elif metrics and metrics.get("source"):
        source_name = metrics["source"]
    elif source_hint:
        source_name = source_hint

    recent_events = list(reversed(events[-50:]))

    runtime_perf = None
    if metrics or scorecard:
        sp = (scorecard or {}).get("speed") or {}
        lat = (scorecard or {}).get("latency_ms") or {}
        cpu = (scorecard or {}).get("cpu") or {}
        mem = (scorecard or {}).get("memory_mb") or {}
        oc = (scorecard or {}).get("output_check") or {}
        m = metrics or {}
        runtime_perf = {
            "has_metrics": metrics is not None,
            "has_scorecard": scorecard is not None,
            "fps": m.get("fps", sp.get("fps")),
            "x_real_time": sp.get("x_real_time"),
            "frames_read": m.get("frames_read", sp.get("frames_read")),
            "frames_processed": m.get("frames_processed", sp.get("frames_processed")),
            "wall_s": m.get("wall_s", sp.get("wall_s_end_to_end")),
            "latency_ms_p50": m.get("latency_ms_p50", lat.get("p50")),
            "latency_ms_p95": m.get("latency_ms_p95", lat.get("p95")),
            "latency_ms_max": m.get("latency_ms_max", lat.get("max")),
            "fps_by_tenth": m.get("fps_by_tenth") or [],
            "cpu_s": cpu.get("cpu_s"),
            "avg_cores": cpu.get("avg_cores"),
            "avg_load_pct": cpu.get("avg_load_pct_of_machine"),
            "peak_rss_mb": mem.get("peak"),
            "mem_growth_mb": mem.get("growth"),
            "mem_growth_per_min": mem.get("growth_per_min"),
            "output_check_passed": oc.get("passed"),
            "kill_test": oc.get("kill_test"),
        }

    return {
        "out_dir": str(out_path),
        "out_name": out_path.name or str(out_path),
        "video_source": source_name,
        "status_code": status_code,
        "status_label": status_label,
        "warnings": warnings,
        "summary": {
            "unique_visitors": unique_visitors,
            "total_entries": derived["total_entries"],
            "total_exits": derived["total_exits"],
            "current_occupancy": derived["current_occupancy"],
            "open_face_ids": derived["open_face_ids"],
            "total_events": len(events),
        },
        "runtime_metrics": runtime_perf,
        "visit_spans": derived["visit_spans"],
        "visitors": derived["visitors"],
        "recent_events": recent_events,
    }


def load_historical_benchmarks(project_root):
    """Load recorded baseline vs. optimized scorecards from disk without inventing metrics."""
    root = Path(project_root)
    baselines = {}
    for bfile in sorted(root.glob("baseline*.json")):
        data, _ = _read_json_safe(bfile)
        if data and isinstance(data.get("scorecard"), dict):
            sc = data["scorecard"]
            src = sc.get("source")
            if src:
                baselines[src] = sc

    # Prefer verified latest out_bench_* directories if present, else fall back to existing scorecards.
    preferred_dirs = [
        "out_bench_190324",
        "out_bench_184302",
        "out_bench_184907",
        "out_bench_190928",
        "out_threads6",
        "out_final_v1",
        "out_final_v2",
        "out_final_v3",
    ]
    optimized = {}
    for dname in preferred_dirs:
        sc, _ = _read_json_safe(root / dname / "scorecard.json")
        if sc and sc.get("source") and sc["source"] not in optimized:
            optimized[sc["source"]] = (dname, sc)

    rows = []
    for src in sorted(set(baselines) | set(optimized)):
        b = baselines.get(src)
        opt_entry = optimized.get(src)
        o = opt_entry[1] if opt_entry else None
        o_dir = opt_entry[0] if opt_entry else None
        base_fps = (b or {}).get("speed", {}).get("fps")
        opt_fps = (o or {}).get("speed", {}).get("fps")
        base_lat = (b or {}).get("latency_ms", {}).get("p50")
        opt_lat = (o or {}).get("latency_ms", {}).get("p50")
        base_ram = (b or {}).get("memory_mb", {}).get("peak")
        opt_ram = (o or {}).get("memory_mb", {}).get("peak")
        base_info = (o or {}).get("baseline") or {}
        rows.append(
            {
                "source": src,
                "optimized_dir": o_dir,
                "original": {
                    "fps": base_fps,
                    "latency_p50_ms": base_lat,
                    "peak_ram_mb": base_ram,
                    "cpu_s": (b or {}).get("cpu", {}).get("cpu_s"),
                    "events": (b or {}).get("output_check", {}).get("events"),
                }
                if b
                else None,
                "optimized": {
                    "fps": opt_fps,
                    "latency_p50_ms": opt_lat,
                    "peak_ram_mb": opt_ram,
                    "cpu_s": (o or {}).get("cpu", {}).get("cpu_s"),
                    "events": (o or {}).get("output_check", {}).get("events"),
                    "speedup": base_info.get("speedup")
                    or (round(opt_fps / base_fps, 2) if opt_fps and base_fps else None),
                    "events_matching": base_info.get("events_matching"),
                    "events_in_baseline": base_info.get("events_in_baseline"),
                    "passed": (o or {}).get("output_check", {}).get("passed"),
                }
                if o
                else None,
            }
        )
    return rows


def discover_output_dirs(project_root):
    """Discover safe local output directories under project_root for switching in UI."""
    root = Path(project_root)
    dirs = []
    for p in sorted(root.iterdir()):
        if not p.is_dir():
            continue
        if p.name.startswith("out") and any(
            (p / f).exists() for f in ("visitors.db", "events.jsonl", "metrics.json", "scorecard.json")
        ):
            dirs.append(p.name)
    return dirs

