# Visitor Counter — CPU-Optimized Video & RTSP Analytics

A CPU-only unique visitor counting and entry/exit logging pipeline built with YOLOv8n-face detection, InsightFace ArcFace (`w600k_mbf`) face recognition, IoU tracking, SQLite (WAL mode), and OpenCV, paired with an optional localhost-only analytics dashboard.

---

## Problem Statement

Count unique visitors across pre-recorded video files and live RTSP camera streams on commodity CPU-only hardware, recording accurate entry/exit timestamps, bounding boxes, and face crops without sacrificing crash durability or duplicating visitor IDs across sessions.

The unoptimized baseline pipeline ran at **6.14–7.07 FPS** with **7.17–8.78 s** per-frame median latency and **917–954 MB** peak RAM due to repeated session creation, excessive frame buffering (48-frame prefetch queue), redundant recognition calls, full-tensor post-processing, and unnecessary image allocations.

---

## Architecture & Processing Flow

```text
VideoSource / LiveSource (RTSP reconnect + latest-frame drop)
   │
   ▼
Bounded Prefetcher (depth=4 for files, depth=1 for live streams)
   │
   ▼
Detector (YOLOv8n-face ONNX, every N=2 frames, 640x640 letterbox + mirror fallback)
   │
   ▼
IoU Tracker (track_max_age_s=1.0, greedy IoU >= 0.30)
   │
   ▼
Alignment & Quality Gate (5-pt Umeyama -> 112x112, sharpness + size + frontalness)
   │
   ▼
ArcFace Embedder + Gallery (w600k_mbf ONNX, max 8 embeddings/id, cosine >= 0.40)
   │
   ▼
Visit State Machine (entry on first ID sighting, exit after exit_grace_s=2.0 unseen)
   │
   ▼
3-Stage Crash-Resilient Store
  1) Atomic JPEG crop write (.tmp -> fsync -> os.replace)
  2) SQLite WAL commit (PRAGMA synchronous=FULL)
  3) fsync'd events.jsonl + events.log append (reconciled on restart)
```

---

## Implemented Optimizations

1. **Persistent ONNX Runtime Sessions**: Reuse a single `Detector` and `Embedder` `InferenceSession` across the entire run (`vcount/models.py`, `vcount/detector.py`).
2. **CPU Thread Tuning**: `num_threads=6` intra-op ONNX threads, `inter_op_num_threads=1`, `ORT_SEQUENTIAL`, `ORT_ENABLE_ALL`, and `cv2.setNumThreads(1)` to reduce OpenCV/ORT thread oversubscription (`vcount/models.py`).
3. **Bounded Frame Prefetching**: Reduced `Prefetcher` depth from 48 frames to `4` for video files and `1` for live RTSP streams, cutting per-frame p50 latency by ~95% and peak RSS by >53% (`vcount/pipeline.py`).
4. **Selective Recognition Caching**: Skip redundant alignment/embedding on stable tracked faces (`association_iou >= 0.75` and recognized within `0.5 s`), while still running periodic recognition every `0.5 s` to reduce identity drift risk (rather than guaranteeing drift prevention) (`vcount/pipeline.py`).
5. **Logit-First Detector Post-Processing & Buffer Reuse**: Pre-allocate the `640×640×3` letterbox canvas and DFL bins, resize directly into the canvas slice on landscape frames, and filter raw confidence logits before running `exp()`/sigmoid and DFL decoding (`vcount/detector.py`).
6. **Bounded Gallery & Cached Per-ID Matrices**: Fixed `Gallery.add()` list eviction (`del lst[1]`) so `max_per_id=8` stays bounded, and cached per-`face_id` stacked arrays to avoid repeated `np.stack()` allocations (`vcount/recognition.py`).
7. **Allocation & RTSP Hardening**: Replaced `np.ascontiguousarray(frame[:, ::-1])` with `cv2.flip(frame, 1)`, eliminated duplicate `crop_face()` calls on newly created tracks, used O(1) index sets in `Tracker.update()`, added `CAP_PROP_BUFFERSIZE=1` and monotonic PTS fallback in `LiveSource`, and avoided pushing `None` timeouts into `Prefetcher` (`vcount/pipeline.py`, `vcount/tracker.py`, `vcount/align.py`, `vcount/source.py`).
8. **3-Stage Atomic Persistence & Crash Reconciliation**: Crops are written atomically before SQLite WAL commits, and `Store._reconcile_jsonl()` repairs `events.jsonl` and `events.log` from committed SQLite rows on startup (`vcount/store.py`).

---

## Installation

Python **3.11 or 3.12** (CPU-only):

```bash
python -m venv .venv
# Linux / macOS:
source .venv/bin/activate
# Windows PowerShell:
.venv\Scripts\Activate.ps1

pip install -r requirements.txt
python scripts/download_models.py    # downloads weights into models/ and verifies sha256
```

Download dataset videos into `data/` (git-ignored):
- Dataset link: https://drive.google.com/drive/folders/1ItGjsE9Txn2nJzQ8VAMUNOMkwaDMzCw8

---

## Execution Commands

### Video File
```bash
python run.py --source data/record_20250620_190324.mp4 --config config.json --out out/
```

### Live RTSP Stream
```bash
python run.py --source rtsp://<user>:<pass>@<host>:<port>/stream --config config.json --out out_live/
```
- **Live / Interrupt Shutdown Behavior** (`run.py`, `vcount/pipeline.py`):
  - On a video file reaching EOF (`END`), `run()` sets `ended = True` and calls `pipeline.finish()`, which closes all remaining open visits with `exit` events before flushing.
  - On `Ctrl+C` (`SIGINT`) or `SIGTERM` (including stopping a live RTSP stream), `stop.set()` breaks out of the frame loop **without** setting `ended = True`, so `pipeline.finish()` is **not** called and visits still open at interruption time have no synthetic `exit` event. `source.close()` and `store.close()` still flush and close SQLite, `events.jsonl`, and `events.log`, and `metrics.json` is written atomically.
- If a live stream drops, `LiveSource` reconnects automatically; rerunning into the same `--out` directory preserves `face_id`s loaded from `visitors.db`.

### Scorecard Evaluation (`eval.py`)
```bash
python eval.py --source data/record_20250620_190324.mp4 --config config.json --out out_eval/ --baseline baseline.json
```

### Crash Recovery Evaluation
```bash
python eval.py --source data/record_20250620_190324.mp4 --config config.json --out out_crash/ --kill-after 15 --baseline baseline.json
```

---

## Local Analytics Dashboard

An optional, dependency-free, **localhost-only** (`127.0.0.1`) dashboard (`dashboard.py`) reads `visitors.db` (read-only URI mode), `events.jsonl`, `metrics.json`, `scorecard.json`, and saved benchmark artifacts without interfering with `run.py` or `eval.py`:

```bash
python dashboard.py --out out_eval --port 8501
```
Open `http://127.0.0.1:8501` in your browser. Features:
- Unique visitors, total entries/exits, and event-derived current occupancy.
- Entry/exit timeline SVG chart and `fps_by_tenth` stability bars.
- Visitor face crop previews and recent activity table.
- Auto-refresh polling (2s / 5s / Off) for active runs and graceful degradation for missing/corrupted outputs.
- Clearly separated **Current Run Telemetry** vs. **Historical Benchmark Results**.

---

## Final Configuration (`config.json`)

| Parameter | Value | Purpose |
| --- | --- | --- |
| `num_threads` | `6` | ONNX Runtime intra-op CPU threads (`cv2.setNumThreads(1)`) |
| `detection_frame_skip` | `2` | Run detector on every 2nd frame |
| `det_input_size` | `640` | Detector letterbox size (px) |
| `det_conf` | `0.5` | Minimum detector confidence |
| `min_face_px` | `32` | Minimum face short-side size (px) |
| `track_max_age_s` | `1.0` | Track expiry window without detections |
| `exit_grace_s` | `2.0` | Unseen duration before emitting `exit` |
| `registration_min_quality` | `0.5` | Minimum crop quality for embedding/registration |
| `match_threshold` | `0.4` | Minimum cosine similarity to match known visitor |

---

## Machine Specifications

- **OS**: Windows 11 (`Windows-11-10.0.26200-SP0`)
- **CPU**: AMD Ryzen 7 7735HS with Radeon Graphics (8 physical cores / 16 logical cores)
- **GPU**: AMD Radeon(TM) 680M (integrated GPU present in hardware; **GPU acceleration was not used** — all inference runs strictly on CPU via ONNX Runtime `CPUExecutionProvider`)
- **RAM**: 13.35 GB usable system memory
- **Runtime**: Python 3.12.10, `onnxruntime==1.31.1`, `opencv-python-headless==4.14.0.94`, `numpy==2.3.5`, `psutil==7.2.2`, `pytest==9.1.1`

---

## Benchmark Summary

All four evaluation videos passed normal `eval.py` evaluation with **12/12 total event matches** (`6/6`, `2/2`, `2/2`, `2/2` within `0.25 s` of the original unmodified baseline). Note that these `12/12` matches measure **baseline consistency** (output parity with the original pipeline), **not** ground-truth recognition accuracy against human labels. Crash recovery (`--kill-after 15`) was tested separately on one video (`record_20250620_190324.mp4`) and passed. Full scorecards, JSON artifacts, and experiment history are in [RESULTS.md](RESULTS.md) and `benchmarks/`.

| Video | Original FPS | Final Optimized FPS | Speedup | Original p50 Latency | Final p50 Latency | Original RAM | Final RAM | Baseline Consistency |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `record_20250620_190324.mp4` | 6.77 | **18.54** | **2.74×** | 7817.2 ms | **327.1 ms** | 917 MB | **429 MB** | 6/6 |
| `record_20250620_184302.mp4` | 7.07 | **14.65** | **2.07×** | 7174.7 ms | **379.4 ms** | 953 MB | **431 MB** | 2/2 |
| `record_20250620_184907.mp4` | 6.14 | **17.10** | **2.79×** | 8780.4 ms | **365.7 ms** | 954 MB | **429 MB** | 2/2 |
| `record_20250620_190928.mp4` | 6.75 | **15.86** | **2.35×** | 7382.2 ms | **365.1 ms** | 952 MB | **429 MB** | 2/2 |

---

## Testing

```bash
pytest -v
```
Tests in `tests/test_vcount.py` verify gallery eviction & matching consistency, entry/exit visit integrity, tracker IoU association, atomic crop writes, SQLite/JSONL/log crash reconciliation, and dashboard handling of missing/corrupted outputs.

---

## Repository Structure

```text
run.py                    CLI entrypoint for video files & RTSP streams
eval.py                   Unmodified scorecard & crash-test evaluator
dashboard.py              Optional localhost-only analytics web dashboard
config.json               Tuned runtime configuration
requirements.txt          Pinned Python dependencies
scripts/download_models.py ONNX weight downloader & SHA-256 verifier
vcount/                   Core pipeline, detector, recognizer, tracker, store, dashboard loader
tests/test_vcount.py      Focused pytest unit & integration suite
benchmarks/               Saved baseline, final, crash, and experiment scorecard JSON files (no biometric data)
sample_output/    Validated sample metrics and scorecard
RESULTS.md                Complete benchmark scorecards & experiment log
DEMO_SCRIPT.md            Short demo walkthrough script (3–4 minutes)
```

---

## Assumptions, Limitations & Privacy

- **CPU Throughput**: At `det_input_size=640` and `detection_frame_skip=2`, CPU throughput reaches `0.59×–0.74×` real time (`14.65–18.54 FPS` vs. `25.03 FPS` source); live RTSP streams therefore drop intermediate frames cleanly via `LiveSource` rather than accumulating lag.
- **Physical RTSP Testing Pending**: `LiveSource` reconnection, `CAP_PROP_BUFFERSIZE=1`, and monotonic PTS fallback were verified via code audit, while end-to-end execution was tested on local `.mp4` files; physical RTSP camera stream testing remains pending.
- **No Ground-Truth Accuracy Labels**: `eval.py` verifies output integrity and baseline event parity (`12/12` matched), not ground-truth face recognition precision/recall.
- **Mirror Fallback Cost**: Frames with zero frontal detections invoke a second detector pass on the horizontally flipped frame.
- **Privacy Notice**: `sample_output/` contains face crops (`logs/entries/`, `logs/exits/`) and 512-D facial embeddings (`visitors.db`) from sample footage. Do **not** publish identifiable biometric data or footage to public repositories or public web services without permission; keep `dashboard.py` bound to `127.0.0.1` and exclude `sample_output/` before pushing publicly if dataset privacy requires it.

---
## Model Weights and Sample Output Availability

The original YOLOv8n-face and ArcFace ONNX model weights
remain unchanged. Download the original weights using:

`python scripts/download_models.py`

### Validated Sample Output

| Validation | Result |
|---|---|
| Total events | 6 |
| Unique visitors | 3 |
| Entry crops | 3 |
| Exit crops | 3 |
| Output integrity errors | 0 |

Sample performance metrics and scorecards are included
in `sample_output/`.

Complete logs, facial crops and database records are
available for authorized review and are excluded from
the public repository to protect biometric privacy.

## Model Licenses

- `w600k_mbf.onnx` (InsightFace `buffalo_s`): InsightFace pretrained models are available for **non-commercial research purposes only**. See https://github.com/deepinsight/insightface#license.
- `yolov8n-face.onnx`: YOLOv8-face by derronqi (https://github.com/derronqi/yolov8-face), **GPL-3.0**, built on Ultralytics YOLOv8 (**AGPL-3.0**). ONNX export from https://github.com/hpc203/yolov8-face-landmarks-opencv-dnn.

## Project Demo

Watch the complete demonstration of the optimized visitor
counting pipeline, performance evaluation, crash recovery
mechanism, and analytics dashboard.

[Watch the Demo Video on YouTube](https://youtu.be/b888b_xVPBc)

This project is a part of a hackathon run by https://katomaran.com
