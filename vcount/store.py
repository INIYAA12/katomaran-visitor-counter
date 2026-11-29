
"""Crash-resilient visitor event storage."""

import json
import logging
import os
import sqlite3
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np


SCHEMA = """
CREATE TABLE IF NOT EXISTS faces(
    face_id INTEGER PRIMARY KEY,
    created_video_s REAL,
    created_at TEXT,
    embedding BLOB
);

CREATE TABLE IF NOT EXISTS events(
    id INTEGER PRIMARY KEY,
    face_id INTEGER,
    event TEXT,
    video_time_s REAL,
    x1 INTEGER,
    y1 INTEGER,
    x2 INTEGER,
    y2 INTEGER,
    crop TEXT,
    created_at TEXT
);
"""


def now_iso():
    return datetime.now().isoformat(timespec="seconds")


def atomic_write(path, data):
    """Write a complete file before publishing it."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")

    with open(tmp, "wb") as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())

    os.replace(tmp, path)


class Store:
    def __init__(self, out_dir):
        self.out = Path(out_dir)
        self.out.mkdir(parents=True, exist_ok=True)

        self.db = sqlite3.connect(self.out / "visitors.db")
        self.db.execute("PRAGMA journal_mode=WAL")
        self.db.execute("PRAGMA synchronous=FULL")
        self.db.executescript(SCHEMA)

        self._reconcile_jsonl()

        self.jsonl = open(
            self.out / "events.jsonl", "a", encoding="utf-8"
        )

        self.log = logging.getLogger(
            f"vcount.{self.out.resolve()}"
        )
        self.log.setLevel(logging.INFO)
        self.log.propagate = False
        for old_handler in list(self.log.handlers):
            self.log.removeHandler(old_handler)
            old_handler.close()

        self._handler = logging.FileHandler(
            self.out / "events.log", encoding="utf-8"
        )
        self._handler.setFormatter(
            logging.Formatter("%(asctime)s %(message)s")
        )
        self.log.addHandler(self._handler)

    def _reconcile_jsonl(self):
        """Recover event records from committed SQLite rows."""
        rows = self.db.execute(
            "SELECT face_id, event, video_time_s, "
            "x1, y1, x2, y2, crop, created_at "
            "FROM events ORDER BY id"
        )

        json_lines = []
        log_lines = []

        for fid, event, t, x1, y1, x2, y2, crop, created in rows:
            bbox = [x1, y1, x2, y2]

            record = {
                "face_id": fid,
                "event": event,
                "video_time_s": t,
                "bbox": bbox,
                "crop": crop
            }

            json_lines.append(json.dumps(record) + "\n")

            log_lines.append(
                f"{created} t={t:.2f} {event} "
                f"face_id={fid} bbox={bbox} crop={crop}\n"
            )

        atomic_write(
            self.out / "events.jsonl",
            "".join(json_lines).encode("utf-8")
        )

        # Preserve existing diagnostic messages and restore
        # any committed event missing from the text log.
        log_path = self.out / "events.log"

        existing = (
            log_path.read_text(
                encoding="utf-8", errors="replace"
            )
            if log_path.exists() else ""
        )

        if existing and not existing.endswith("\n"):
            existing = existing.rpartition("\n")[0]
            if existing:
                existing += "\n"

        for line in log_lines:
            message = line.split(" ", 1)[1].strip()
            if message not in existing:
                existing += line

        atomic_write(log_path, existing.encode("utf-8"))

    def load_faces(self):
        rows = self.db.execute(
            "SELECT face_id, embedding FROM faces ORDER BY face_id"
        ).fetchall()

        return [
            (fid, np.frombuffer(blob, dtype=np.float32).copy())
            for fid, blob in rows
        ]

    def add_face(self, emb, video_s):
        cur = self.db.execute(
            "INSERT INTO faces(created_video_s, created_at, embedding) "
            "VALUES (?, ?, ?)",
            (
                round(video_s, 2),
                now_iso(),
                emb.astype(np.float32).tobytes()
            )
        )
        self.db.commit()
        return cur.lastrowid

    def add_event(self, ev):
        t = round(float(ev.video_time_s), 2)
        bbox = [int(round(v)) for v in ev.bbox]

        folder = "entries" if ev.event == "entry" else "exits"
        date = datetime.now().strftime("%Y-%m-%d")

        rel = (
            f"logs/{folder}/{date}/"
            f"{ev.face_id}_{ev.event}_{t:.2f}.jpg"
        )

        # Avoid overwriting an existing committed crop on replay.
        suffix = 1
        while (self.out / rel).exists():
            rel = (
                f"logs/{folder}/{date}/"
                f"{ev.face_id}_{ev.event}_{t:.2f}_{suffix}.jpg"
            )
            suffix += 1

        # Stage 1: Save a complete, durable crop.
        ok, encoded = cv2.imencode(
            ".jpg", ev.crop,
            [cv2.IMWRITE_JPEG_QUALITY, 90]
        )

        if not ok:
            raise IOError("Failed to encode face crop")

        atomic_write(self.out / rel, encoded.tobytes())

        # Stage 2: Commit the database record.
        self.db.execute(
            "INSERT INTO events(face_id, event, video_time_s, "
            "x1, y1, x2, y2, crop, created_at) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (
                ev.face_id, ev.event, t,
                *bbox, rel, now_iso()
            )
        )
        self.db.commit()

        # Stage 3: Publish the committed event.
        record = {
            "face_id": ev.face_id,
            "event": ev.event,
            "video_time_s": t,
            "bbox": bbox,
            "crop": rel
        }

        self.jsonl.write(json.dumps(record) + "\n")
        self.jsonl.flush()
        os.fsync(self.jsonl.fileno())

        self.log.info(
            "t=%.2f %s face_id=%d bbox=%s crop=%s",
            t, ev.event, ev.face_id, bbox, rel
        )

        self._handler.flush()
        os.fsync(self._handler.stream.fileno())

    def flush(self):
        if self.db.in_transaction:
            self.db.commit()

        self.jsonl.flush()
        self._handler.flush()

    def close(self):
        self.flush()
        self.db.close()
        self.jsonl.close()
        self.log.removeHandler(self._handler)
        self._handler.close()

    def save_frame(self, frame, ev):
        path = self.out / (
            f"logs/frames/{datetime.now():%Y-%m-%d}/"
            f"{ev.face_id}_{ev.event}_{ev.video_time_s:.2f}.png"
        )

        path.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(path), frame)
