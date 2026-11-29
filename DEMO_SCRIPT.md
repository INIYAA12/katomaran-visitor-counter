# Hackathon Demo Recording Script (3–4 Minutes)

> **Privacy Note:** Avoid publicly exposing identifiable facial crops, `sample_output/visitors.db` embeddings, or live camera footage without permission. Keep `dashboard.py` bound strictly to `127.0.0.1` during recording and exclude sensitive output artifacts before publishing publicly.

---

## 1. Repository & Optimization Overview (0:00 – 0:45)
- Show the repository layout (`run.py`, `eval.py`, `dashboard.py`, `vcount/`, `tests/`, `benchmarks/`, `RESULTS.md`, `README.md`).
- State the test environment: **AMD Ryzen 7 7735HS** (8C/16T, Windows 11, CPU-only `CPUExecutionProvider`; integrated AMD Radeon 680M GPU not used).
- Briefly summarize the main optimization techniques:
  1. **Persistent ONNX sessions & thread tuning**: Single reused YOLOv8n-face + ArcFace sessions with `num_threads=6` (`cv2.setNumThreads(1)`).
  2. **Bounded frame prefetching**: Replaced the excessive 48-frame buffer with a bounded queue (`4` for files, `1` for live streams), eliminating ~95% of queueing latency and halving peak RAM.
  3. **Selective recognition caching & bounded gallery**: Skip redundant embeddings on stable tracks (`IoU >= 0.75`, `< 0.5 s` interval) and fix `Gallery.add()` eviction (`max_per_id=8`) with cached per-ID matrices.
  4. **Logit-first post-processing & buffer reuse**: Pre-allocate the `640×640×3` canvas, filter raw logits before `exp()`/DFL decoding, and use `cv2.flip()` for mirror fallback.
  5. **3-stage atomic persistence**: Atomic JPEG crop write (`fsync` + `os.replace`) -> SQLite WAL commit -> `events.jsonl` / `events.log` append + startup reconciliation.

---

## 2. Live Fresh Evaluator Run (0:45 – 2:15)
Run a fresh evaluation into a new output directory (`out_demo_eval`) on `record_20250620_190324.mp4` (~83 seconds wall time — narrate the optimization pipeline and architecture while it completes):

```powershell
.venv\Scripts\python.exe eval.py --source data/record_20250620_190324.mp4 --config config.json --out out_demo_eval --baseline baseline.json
```

Point out the scorecard printed at completion:
- Throughput (~18.5 FPS vs. 6.77 FPS original baseline)
- Median p50 latency (~327 ms vs. 7,817 ms baseline)
- Peak RSS memory (~429 MB vs. 917 MB baseline)
- `Output check PASS` and `6 of 6 baseline events matched (within 0.25 s)`

---

## 3. Previously Recorded Crash-Test & Automated Tests (2:15 – 2:45)
Instead of waiting for another `--kill-after` run during the recording, display the recorded crash-recovery scorecard and run the fast `pytest` suite:

```powershell
Get-Content benchmarks\crash_190324_scorecard.json
.venv\Scripts\python.exe -m pytest -v
```

- Highlight `kill_test: "killed right after a database write; output checked, then rerun into the same --out"`, `output_check.passed: true`, and `9 passed` in `pytest` (including atomic crop writes and SQLite/JSONL crash reconciliation).

---

## 4. Local Analytics Dashboard Walkthrough (2:45 – 3:30)
Launch the localhost-only dashboard against the fresh `out_demo_eval` directory (or `sample_output`):

```powershell
.venv\Scripts\python.exe dashboard.py --out out_demo_eval --port 8501
```

Open `http://127.0.0.1:8501` and walk through:
1. KPI cards: unique visitors, total entries/exits, event-derived occupancy, throughput, and p50 latency.
2. Entry/exit SVG timeline and `fps_by_tenth` stability bars.
3. Face crop previews and recent activity table (emphasizing `127.0.0.1`-only binding for privacy).
4. Historical Benchmark Comparison table comparing all four baseline vs. optimized scorecards loaded from `benchmarks/` / `out_*`.

---

## 5. Closing Summary & Honest Limitations (3:30 – 3:50)
- **Performance**: **2.07×–2.79× speedup** (`14.65–18.54 FPS` vs. `6.14–7.07 FPS`), **94.7%–95.8% lower p50 latency**, and **53.2%–55.0% lower peak RAM** (`429–431 MB` vs. `917–954 MB`).
- **Consistency**: **12/12 total events matched** across all four videos (baseline consistency, not ground-truth recognition accuracy), plus verified crash recovery on `190324`.
- **Limitations**: Still sub-real-time (`0.59×–0.74×` of 25 FPS) on CPU at `640px`, mirror fallback doubles inference on empty frames, and physical RTSP camera stream testing remains pending.
