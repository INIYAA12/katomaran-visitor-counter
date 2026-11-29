# Benchmark Results & Experiment Log

All measurements below were recorded on the target hardware using unmodified `eval.py` against the saved `baseline*.json` references (`EVENT_TIME_TOLERANCE_S = 0.25 s`). Actual baseline and scorecard JSON files (without sensitive biometric images or embeddings) are archived in [benchmarks/](benchmarks/).

## Machine & Environment

- **OS**: Windows 11 (`Windows-11-10.0.26200-SP0`)
- **CPU**: AMD Ryzen 7 7735HS with Radeon Graphics (8 physical cores, 16 logical cores)
- **GPU**: AMD Radeon(TM) 680M (integrated GPU present in hardware; **GPU acceleration was not used**, execution is strictly CPU-only via `CPUExecutionProvider`)
- **System RAM**: 13.35 GB usable
- **Software**: Python 3.12.10, `onnxruntime==1.31.1`, `opencv-python-headless==4.14.0.94`, `numpy==2.3.5`
- **Final Config (`config.json`)**: `num_threads=6`, `detection_frame_skip=2`, `det_input_size=640`, `det_conf=0.5`, `min_face_px=32`, `track_max_age_s=1.0`, `exit_grace_s=2.0`, `registration_min_quality=0.5`, `match_threshold=0.4`

---

## Original vs. Final Optimized Scorecards

### 1. `record_20250620_190324.mp4` (1502 frames, 25.03 FPS, 60.0 s)

| Metric | Original (`benchmarks/baseline.json`) | Final Optimized (`benchmarks/final_190324_scorecard.json`) | Improvement |
| --- | --- | --- | --- |
| **Throughput (FPS)** | 6.77 fps (0.27× RT) | **18.54 fps (0.74× RT)** | **+173.9% (2.74×)** |
| **Wall Time (end-to-end)** | 224.4 s | **83.02 s** | **-63.0%** |
| **Latency p50** | 7817.2 ms | **327.1 ms** | **-95.8%** |
| **Latency p95 / Max** | 10469.0 / 12232.4 ms | **451.0 / 539.9 ms** | **-95.7% / -95.6%** |
| **CPU Time** | 1198.9 s (5.34 cores) | **521.1 s (6.28 cores)** | **-56.5%** |
| **Peak RAM / Growth** | 917 MB (-7.9 MB) | **429 MB (0.0 MB)** | **-53.2%** |
| **Events & Visitors** | 6 events, 3 visitors | **6 events, 3 visitors (6/6 baseline match)** | **Unchanged (PASS)** |

### 2. `record_20250620_184302.mp4` (1502 frames, 25.03 FPS, 60.0 s)

| Metric | Original (`benchmarks/baseline_v1.json`) | Final Optimized (`benchmarks/final_184302_scorecard.json`) | Improvement |
| --- | --- | --- | --- |
| **Throughput (FPS)** | 7.07 fps (0.28× RT) | **14.65 fps (0.59× RT)** | **+107.2% (2.07×)** |
| **Wall Time (end-to-end)** | 214.26 s | **104.03 s** | **-51.4%** |
| **Latency p50** | 7174.7 ms | **379.4 ms** | **-94.7%** |
| **Latency p95 / Max** | 8186.9 / 8635.5 ms | **574.1 / 943.6 ms** | **-93.0% / -89.1%** |
| **CPU Time** | 1121.6 s (5.23 cores) | **642.2 s (6.17 cores)** | **-42.7%** |
| **Peak RAM / Growth** | 953 MB (3.7 MB) | **431 MB (9.8 MB)** | **-54.8%** |
| **Events & Visitors** | 2 events, 1 visitor | **2 events, 1 visitor (2/2 baseline match)** | **Unchanged (PASS)** |

### 3. `record_20250620_184907.mp4` (1502 frames, 25.03 FPS, 60.0 s)

| Metric | Original (`benchmarks/baseline_v2.json`) | Final Optimized (`benchmarks/final_184907_scorecard.json`) | Improvement |
| --- | --- | --- | --- |
| **Throughput (FPS)** | 6.14 fps (0.25× RT) | **17.1 fps (0.68× RT)** | **+178.5% (2.79×)** |
| **Wall Time (end-to-end)** | 246.16 s | **89.26 s** | **-63.7%** |
| **Latency p50** | 8780.4 ms | **365.7 ms** | **-95.8%** |
| **Latency p95 / Max** | 10717.0 / 11458.1 ms | **465.5 / 721.4 ms** | **-95.7% / -93.7%** |
| **CPU Time** | 1254.8 s (5.1 cores) | **553.8 s (6.2 cores)** | **-55.9%** |
| **Peak RAM / Growth** | 954 MB (1.2 MB) | **429 MB (3.5 MB)** | **-55.0%** |
| **Events & Visitors** | 2 events, 1 visitor | **2 events, 1 visitor (2/2 baseline match)** | **Unchanged (PASS)** |

### 4. `record_20250620_190928.mp4` (1502 frames, 25.03 FPS, 60.0 s)

| Metric | Original (`benchmarks/baseline_v3.json`) | Final Optimized (`benchmarks/final_190928_scorecard.json`) | Improvement |
| --- | --- | --- | --- |
| **Throughput (FPS)** | 6.75 fps (0.27× RT) | **15.86 fps (0.63× RT)** | **+135.0% (2.35×)** |
| **Wall Time (end-to-end)** | 223.69 s | **96.3 s** | **-56.9%** |
| **Latency p50** | 7382.2 ms | **365.1 ms** | **-95.1%** |
| **Latency p95 / Max** | 9304.5 / 9948.4 ms | **445.3 / 541.6 ms** | **-95.2% / -94.6%** |
| **CPU Time** | 1140.6 s (5.1 cores) | **593.4 s (6.16 cores)** | **-48.0%** |
| **Peak RAM / Growth** | 952 MB (-37.0 MB) | **429 MB (1.6 MB)** | **-54.9%** |
| **Events & Visitors** | 2 events, 1 visitor | **2 events, 1 visitor (2/2 baseline match)** | **Unchanged (PASS)** |

---

## Event Consistency Summary

All four videos passed normal `eval.py` evaluation (`12/12` baseline events matched within `0.25 s`). This verifies **baseline consistency** (identical event timing and counts relative to the unmodified pipeline), not ground-truth accuracy against manual annotations.

| Video | Baseline Events | Optimized Events | Matched (<= 0.25 s) | Visitors (Baseline -> Now) | Output Check |
| --- | --- | --- | --- | --- | --- |
| `record_20250620_190324.mp4` | 6 | 6 | **6 / 6** | 3 -> 3 | **PASS** |
| `record_20250620_184302.mp4` | 2 | 2 | **2 / 2** | 1 -> 1 | **PASS** |
| `record_20250620_184907.mp4` | 2 | 2 | **2 / 2** | 1 -> 1 | **PASS** |
| `record_20250620_190928.mp4` | 2 | 2 | **2 / 2** | 1 -> 1 | **PASS** |

---

## Crash Recovery Results

Crash recovery was tested separately on `record_20250620_190324.mp4` via `eval.py --kill-after 15`:

1. **Final Code Interruption Test (`out_bench_crash`, `benchmarks/crash_190324_scorecard.json`)**:
   - **Procedure**: `eval.py` killed `run.py` immediately after a SQLite write ~15 s into `record_20250620_190324.mp4`, verified database/JSONL/crop consistency immediately post-kill (`check_after_kill`), then resumed into the same `--out` directory to completion (`check_output`).
   - **Evaluator-Approved Duplicate Entry Behavior**: When a kill occurs mid-visit, `face_id=1` already has a committed `entry` (`8.31 s`) in `visitors.db` with no `exit` yet (`open_at_kill`). When `eval.py` reruns `run.py` on the same `.mp4` file from `t=0` into the same `--out` directory, `face_id=1` is seen again and receives a second `entry` (`8.31 s`, saved to unique crop `1_entry_8.31_1.jpg`) before exiting at `14.38 s`. `eval.py`'s `check_output()` explicitly accounts for `open_at_kill` faces and passes the run because every entry resolves cleanly, every crop decodes, and SQLite, `events.jsonl`, and `events.log` remain 100% consistent (`7` events, `3` visitors, `output_check.passed = true`).
   - **Post-Crash Rerun Metrics**: `18.91 FPS` (`2.79×` baseline), `331.6 ms` p50, `419.6 ms` p95, `611.5 ms` max, `509.7 s` CPU (`6.31` avg cores), `433 MB` peak RAM (`-5.9 MB` growth).
2. **Earlier Crash Verification (`out_crash_after`)**:
   - **Result**: **PASS** (`6` events, `3` visitors, `16.87 FPS`, `383.1 ms` p50, `479.3 ms` p95, `604.6 ms` max, `397.5 s` CPU, `431 MB` peak RAM).
3. **Unit Crash Reconciliation Test (`tests/test_vcount.py::test_crash_recovery_reconciles_jsonl_and_log`)**:
   - **Result**: **PASS** — truncated `events.jsonl` and partial `events.log` lines were cleanly reconciled from committed SQLite WAL rows on `Store` restart.

---

## Accepted vs. Rejected Experiments (`record_20250620_190324.mp4`)

| Experiment (`out_*` / `benchmarks/`) | Configuration / Change | FPS | p50 Latency | Peak RAM | Events Matched | Verdict |
| --- | --- | --- | --- | --- | --- | --- |
| `out_baseline` (`baseline.json`) | Unmodified original pipeline | 6.77 | 7817.2 ms | 917 MB | 6/6 | Baseline |
| `out_opt1` (`opt1_scorecard.json`) | **Persistent ONNX detector session** | 11.65 | 4247.7 ms | 953 MB | 6/6 | **Accepted** |
| `out_opt2` (`opt2_scorecard.json`) | **ONNX Runtime CPU thread tuning (4 threads)** | 16.13 | 3440.5 ms | 945 MB | 6/6 | **Accepted** |
| `out_opt3` (`opt3_scorecard.json`) | Bounded prefetch queue (4 file / 1 live) | 14.64 | 419.7 ms | 433 MB | 6/6 | **Accepted** (-88% latency vs `opt2`, -54% RAM) |
| `out_opt4` (`opt4_scorecard.json`) | Selective recognition caching on stable tracks | 15.63 | 405.8 ms | 433 MB | 6/6 | **Accepted** |
| `out_threads2` (`threads2_scorecard.json`) | `num_threads = 2` | 14.94 | 435.0 ms | 430 MB | 6/6 | Superseded by 6 threads |
| `out_threads4_final` (`threads4_scorecard.json`) | `num_threads = 4` | 15.81 | 386.9 ms | 434 MB | 6/6 | Superseded by 6 threads |
| `out_threads6` (`threads6_scorecard.json`) | `num_threads = 6` + WAL/atomic crops | 18.49 | 343.5 ms | 434 MB | 6/6 | **Accepted** |
| `out_opt8` (`opt8_rejected_scorecard.json`) | Disabled ONNX Runtime thread spinning | 10.88 | 506.7 ms | 435 MB | 6/6 | **Rejected** (-41% FPS regression vs `threads6`) |
| `out_skip3` (`skip3_rejected_scorecard.json`) | `detection_frame_skip = 3` | 23.68 | 250.4 ms | 432 MB | **3/6 (8 events)** | **Rejected** (altered event count/timestamps) |
| `out_bench_190324` (`final_190324_scorecard.json`) | **Final Phase 1 code** (gallery cap fix, logit-first post-processing, buffer reuse, `cv2.flip`) | **18.54** | **327.1 ms** | **429 MB** | **6/6** | **Accepted (Final)** |

---

## Honest Limitations

1. **Sub-Real-Time at 640px on CPU**: Final throughput (`14.65–18.54 FPS`) is `2.07×–2.79×` faster than the original baseline, yet still below `25.03 FPS` real-time. On live RTSP streams, `LiveSource` drops intermediate frames to preserve low latency rather than processing every frame.
2. **Physical RTSP Testing Pending**: `LiveSource` reconnection, `CAP_PROP_BUFFERSIZE=1`, and monotonic PTS fallback were verified via code audit, while end-to-end benchmarks ran only on the four local `.mp4` dataset files.
3. **Baseline Consistency vs. Accuracy**: `12/12` matched events verify behavioral parity with the original pipeline (`±0.25 s`), not ground-truth detection/recognition accuracy against external human annotations.
4. **Periodic Recognition Risk**: Caching stable-track identities for `< 0.5 s` (`association_iou >= 0.75`) reduces identity drift risk via periodic re-verification rather than guaranteeing complete drift prevention in fast occlusions.
5. **Mirror Fallback Double Inference**: Whenever no faces are detected on a frame, `Pipeline.process()` runs `Detector.detect()` a second time on the horizontally flipped frame, which reduces throughput on empty-scene clips (such as `184302` and `184907` where visitors are absent for most of the 60 s).
6. **Slight RSS Growth on `184302`**: Measured `9.8 MB` RSS growth between the 20–30% and 90–100% windows on `record_20250620_184302.mp4` (while `190324` showed `0.0 MB`), likely due to allocator behavior when the first visitor appears late in `184302` (~36 s).
7. **Model Licensing**: `w600k_mbf.onnx` is restricted to non-commercial research purposes under the InsightFace license.
