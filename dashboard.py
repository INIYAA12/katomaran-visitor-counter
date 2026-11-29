"""Lightweight local analytics dashboard for Visitor Counter outputs.

Usage:
    python dashboard.py --out out/ [--port 8501] [--source data/record_20250620_190324.mp4]

Binds strictly to 127.0.0.1 so visitor crops and event data are never exposed publicly.
"""
import argparse
import html
import json
import mimetypes
import sys
import urllib.parse
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from vcount.dashboard_data import (
    discover_output_dirs,
    load_historical_benchmarks,
    load_run_state,
)

PROJECT_ROOT = Path(__file__).resolve().parent
LOOPBACK_HOSTS = {"127.0.0.1", "localhost", "::1"}


def build_html():
    return """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>Visitor Counter Analytics</title>
  <style>
    :root {
      --bg: #070d1a;
      --surface: #0f172a;
      --surface-2: #152136;
      --border: #1e2d45;
      --text: #e2e8f0;
      --muted: #8fa3bf;
      --cyan: #22d3ee;
      --cyan-dim: #0891b2;
      --green: #34d399;
      --amber: #fbbf24;
      --red: #f87171;
      --mono: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
      --sans: system-ui, -apple-system, Segoe UI, Roboto, Helvetica, Arial, sans-serif;
    }
    * { box-sizing: border-box; }
    body {
      margin: 0;
      background: var(--bg);
      color: var(--text);
      font-family: var(--sans);
      font-size: 14px;
      line-height: 1.5;
    }
    .container {
      max-width: 1360px;
      margin: 0 auto;
      padding: 20px 24px 40px;
    }
    header {
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      justify-content: space-between;
      gap: 16px;
      padding-bottom: 16px;
      border-bottom: 1px solid var(--border);
      margin-bottom: 18px;
    }
    .title-group h1 {
      margin: 0;
      font-size: 20px;
      font-weight: 600;
      letter-spacing: -0.01em;
      display: flex;
      align-items: center;
      gap: 10px;
    }
    .title-dot {
      width: 9px;
      height: 9px;
      border-radius: 2px;
      background: var(--cyan);
      display: inline-block;
    }
    .subtitle {
      margin: 4px 0 0;
      color: var(--muted);
      font-size: 12px;
      display: flex;
      flex-wrap: wrap;
      gap: 14px;
    }
    .controls {
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      gap: 10px;
    }
    select, button {
      background: var(--surface);
      color: var(--text);
      border: 1px solid var(--border);
      border-radius: 6px;
      padding: 6px 10px;
      font-size: 12px;
      font-family: var(--sans);
      cursor: pointer;
    }
    select:hover, button:hover {
      border-color: var(--cyan-dim);
    }
    button.primary {
      background: #0c2738;
      border-color: var(--cyan-dim);
      color: var(--cyan);
    }
    .badge {
      display: inline-flex;
      align-items: center;
      gap: 6px;
      padding: 3px 9px;
      border-radius: 999px;
      font-size: 11px;
      font-weight: 600;
      letter-spacing: 0.03em;
      text-transform: uppercase;
      border: 1px solid var(--border);
      background: var(--surface-2);
    }
    .badge.active { color: var(--cyan); border-color: rgba(34, 211, 238, 0.4); }
    .badge.completed { color: var(--green); border-color: rgba(52, 211, 153, 0.4); }
    .badge.warn { color: var(--amber); border-color: rgba(251, 191, 36, 0.4); }
    .badge.err { color: var(--red); border-color: rgba(248, 113, 113, 0.4); }
    .warning-box {
      background: rgba(251, 191, 36, 0.08);
      border: 1px solid rgba(251, 191, 36, 0.35);
      color: #fde68a;
      border-radius: 8px;
      padding: 10px 14px;
      margin-bottom: 16px;
      font-size: 12px;
    }
    .warning-box ul { margin: 4px 0 0 18px; padding: 0; }
    .kpi-grid {
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(185px, 1fr));
      gap: 12px;
      margin-bottom: 18px;
    }
    .card {
      background: var(--surface);
      border: 1px solid var(--border);
      border-radius: 8px;
      padding: 14px 16px;
    }
    .kpi-label {
      color: var(--muted);
      font-size: 11px;
      text-transform: uppercase;
      letter-spacing: 0.05em;
    }
    .kpi-value {
      margin-top: 6px;
      font-size: 24px;
      font-weight: 600;
      font-family: var(--mono);
      font-variant-numeric: tabular-nums;
      color: var(--text);
    }
    .kpi-value.cyan { color: var(--cyan); }
    .kpi-sub {
      margin-top: 4px;
      color: var(--muted);
      font-size: 11px;
    }
    .grid-2 {
      display: grid;
      grid-template-columns: 1.35fr 1fr;
      gap: 14px;
      margin-bottom: 18px;
    }
    @media (max-width: 960px) {
      .grid-2 { grid-template-columns: 1fr; }
    }
    .section-head {
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 10px;
      margin-bottom: 12px;
    }
    .section-title {
      font-size: 13px;
      font-weight: 600;
      text-transform: uppercase;
      letter-spacing: 0.05em;
      color: var(--cyan);
      margin: 0;
    }
    .section-tag {
      font-size: 11px;
      color: var(--muted);
      background: var(--surface-2);
      border: 1px solid var(--border);
      border-radius: 4px;
      padding: 2px 7px;
    }
    .metrics-list {
      display: grid;
      grid-template-columns: repeat(2, minmax(0, 1fr));
      gap: 8px 14px;
    }
    .metric-row {
      display: flex;
      justify-content: space-between;
      align-items: baseline;
      padding: 6px 0;
      border-bottom: 1px solid rgba(30, 45, 69, 0.7);
      font-size: 12px;
    }
    .metric-row span:first-child { color: var(--muted); }
    .metric-row span:last-child { font-family: var(--mono); font-variant-numeric: tabular-nums; }
    .crops-grid {
      display: grid;
      grid-template-columns: repeat(auto-fill, minmax(170px, 1fr));
      gap: 12px;
    }
    .crop-card {
      background: var(--surface-2);
      border: 1px solid var(--border);
      border-radius: 8px;
      overflow: hidden;
    }
    .crop-imgs {
      display: grid;
      grid-template-columns: 1fr 1fr;
      gap: 2px;
      background: var(--bg);
      height: 92px;
    }
    .crop-slot {
      position: relative;
      display: flex;
      align-items: center;
      justify-content: center;
      background: #091224;
      overflow: hidden;
    }
    .crop-slot img {
      width: 100%;
      height: 100%;
      object-fit: cover;
      display: block;
    }
    .crop-slot .slot-tag {
      position: absolute;
      bottom: 3px;
      left: 4px;
      font-size: 9px;
      padding: 1px 4px;
      border-radius: 3px;
      background: rgba(7, 13, 26, 0.85);
      color: var(--text);
      text-transform: uppercase;
    }
    .crop-meta {
      padding: 8px 10px;
      font-size: 11px;
    }
    .crop-meta .row {
      display: flex;
      justify-content: space-between;
      align-items: center;
    }
    .mono { font-family: var(--mono); font-variant-numeric: tabular-nums; }
    table {
      width: 100%;
      border-collapse: collapse;
      font-size: 12px;
    }
    th, td {
      text-align: left;
      padding: 8px 10px;
      border-bottom: 1px solid var(--border);
    }
    th {
      color: var(--muted);
      font-weight: 600;
      font-size: 11px;
      text-transform: uppercase;
      letter-spacing: 0.04em;
    }
    tr:hover td { background: rgba(21, 33, 54, 0.55); }
    .thumb-sm {
      width: 34px;
      height: 34px;
      border-radius: 4px;
      object-fit: cover;
      border: 1px solid var(--border);
      background: #091224;
      vertical-align: middle;
    }
    .pill-entry { color: var(--cyan); font-weight: 600; }
    .pill-exit { color: var(--amber); font-weight: 600; }
    .empty-state {
      color: var(--muted);
      font-size: 12px;
      padding: 18px 0;
      text-align: center;
    }
    .chart-wrap { width: 100%; overflow-x: auto; }
    .footer-note {
      margin-top: 22px;
      font-size: 11px;
      color: var(--muted);
      display: flex;
      justify-content: space-between;
      flex-wrap: wrap;
      gap: 8px;
      border-top: 1px solid var(--border);
      padding-top: 12px;
    }
  </style>
</head>
<body>
  <div class="container">
    <header>
      <div class="title-group">
        <h1><span class="title-dot"></span> Visitor Counter Analytics</h1>
        <div class="subtitle">
          <span>Output Dir: <strong id="meta-dir" class="mono">-</strong></span>
          <span>Source: <strong id="meta-source" class="mono">-</strong></span>
          <span>Last Sync: <strong id="meta-sync" class="mono">-</strong></span>
        </div>
      </div>
      <div class="controls">
        <span id="status-badge" class="badge warn">Loading</span>
        <select id="run-select" title="Select output directory"></select>
        <select id="refresh-select" title="Auto-refresh interval">
          <option value="2000">Auto-refresh: 2s</option>
          <option value="5000">Auto-refresh: 5s</option>
          <option value="0">Auto-refresh: Off</option>
        </select>
        <button id="refresh-btn" class="primary">Refresh Now</button>
      </div>
    </header>

    <div id="warnings-box" class="warning-box" style="display:none;"></div>

    <section class="kpi-grid">
      <div class="card">
        <div class="kpi-label">Unique Visitors</div>
        <div id="kpi-visitors" class="kpi-value cyan">-</div>
        <div class="kpi-sub">Registered in SQLite faces</div>
      </div>
      <div class="card">
        <div class="kpi-label">Total Entries</div>
        <div id="kpi-entries" class="kpi-value">-</div>
        <div class="kpi-sub">Entry events logged</div>
      </div>
      <div class="card">
        <div class="kpi-label">Total Exits</div>
        <div id="kpi-exits" class="kpi-value">-</div>
        <div class="kpi-sub">Exit events logged</div>
      </div>
      <div class="card">
        <div class="kpi-label">Current Occupancy</div>
        <div id="kpi-occupancy" class="kpi-value cyan">-</div>
        <div id="kpi-open-ids" class="kpi-sub">Derived from open visits</div>
      </div>
      <div class="card">
        <div class="kpi-label">Throughput (FPS)</div>
        <div id="kpi-fps" class="kpi-value">-</div>
        <div id="kpi-realtime" class="kpi-sub">Current run metrics.json</div>
      </div>
      <div class="card">
        <div class="kpi-label">Typical Latency (p50)</div>
        <div id="kpi-lat" class="kpi-value">-</div>
        <div id="kpi-lat-sub" class="kpi-sub">Read-to-processed per frame</div>
      </div>
    </section>

    <section class="grid-2">
      <div class="card">
        <div class="section-head">
          <h2 class="section-title">Entry &amp; Exit Timeline</h2>
          <span class="section-tag">Video Time (seconds)</span>
        </div>
        <div id="timeline-chart" class="chart-wrap"></div>
        <div style="margin-top:14px;">
          <div class="section-head" style="margin-bottom:6px;">
            <span class="kpi-label">Throughput Stability (FPS by Tenth)</span>
            <span class="section-tag">Current Run</span>
          </div>
          <div id="tenth-chart" class="chart-wrap"></div>
        </div>
      </div>

      <div class="card">
        <div class="section-head">
          <h2 class="section-title">Current Run Telemetry</h2>
          <span id="runtime-tag" class="section-tag">metrics.json / scorecard.json</span>
        </div>
        <div id="runtime-panel"></div>
      </div>
    </section>

    <section class="card" style="margin-bottom:18px;">
      <div class="section-head">
        <h2 class="section-title">Visitor Face Crop Previews</h2>
        <span class="section-tag">Localhost Only</span>
      </div>
      <div id="crops-grid" class="crops-grid"></div>
    </section>

    <section class="card" style="margin-bottom:18px;">
      <div class="section-head">
        <h2 class="section-title">Recent Visitor Activity</h2>
        <span class="section-tag">Latest 50 Events</span>
      </div>
      <div style="overflow-x:auto;">
        <table>
          <thead>
            <tr>
              <th>Crop</th>
              <th>Face ID</th>
              <th>Event</th>
              <th>Video Time</th>
              <th>BBox [x1, y1, x2, y2]</th>
              <th>Recorded At</th>
            </tr>
          </thead>
          <tbody id="activity-body"></tbody>
        </table>
      </div>
    </section>

    <section class="card">
      <div class="section-head">
        <h2 class="section-title">Original vs. Optimized Benchmark Comparison</h2>
        <span class="section-tag">Historical Benchmark Results (Recorded Artifacts)</span>
      </div>
      <div id="bench-chart" class="chart-wrap" style="margin-bottom:12px;"></div>
      <div style="overflow-x:auto;">
        <table>
          <thead>
            <tr>
              <th>Video Source</th>
              <th>Orig FPS</th>
              <th>Opt FPS</th>
              <th>Speedup</th>
              <th>Orig p50 (ms)</th>
              <th>Opt p50 (ms)</th>
              <th>Orig RAM (MB)</th>
              <th>Opt RAM (MB)</th>
              <th>Events Matched</th>
            </tr>
          </thead>
          <tbody id="bench-body"></tbody>
        </table>
      </div>
    </section>

    <div class="footer-note">
      <span>Local read-only telemetry bound strictly to 127.0.0.1. Visitor crops are never exposed externally.</span>
      <span>Historical benchmarks are loaded from saved baseline*.json and scorecard.json files on disk.</span>
    </div>
  </div>

  <script>
    const state = {
      selectedRun: null,
      timer: null,
      intervalMs: 2000,
    };

    const fmt = (v, suffix = "") => (v === null || v === undefined) ? "n/a" : `${v}${suffix}`;
    const esc = (s) => String(s ?? "").replace(/[&<>"']/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));

    function cropUrl(relPath) {
      if (!relPath) return "";
      const params = new URLSearchParams({ run: state.selectedRun || "", path: relPath });
      return `/crop?${params.toString()}`;
    }

    function renderTimeline(spans) {
      const el = document.getElementById("timeline-chart");
      if (!spans || spans.length === 0) {
        el.innerHTML = `<div class="empty-state">No entry/exit spans recorded yet.</div>`;
        return;
      }
      const faces = [...new Set(spans.map(s => s.face_id))].sort((a, b) => a - b);
      const maxT = Math.max(1, ...spans.map(s => s.end_s));
      const padL = 62, padR = 20, padT = 16, rowH = 26, padB = 26;
      const width = 660;
      const height = padT + faces.length * rowH + padB;
      const plotW = width - padL - padR;
      const x = t => padL + (t / maxT) * plotW;

      let svg = `<svg viewBox="0 0 ${width} ${height}" width="100%" style="max-height:240px;">`;
      for (let i = 0; i <= 4; i++) {
        const tx = (maxT * i) / 4;
        const px = x(tx);
        svg += `<line x1="${px}" y1="${padT}" x2="${px}" y2="${height - padB}" stroke="#1e2d45" stroke-dasharray="3,3" />`;
        svg += `<text x="${px}" y="${height - 8}" fill="#8fa3bf" font-size="10" text-anchor="middle" font-family="monospace">${tx.toFixed(1)}s</text>`;
      }
      faces.forEach((fid, idx) => {
        const cy = padT + idx * rowH + rowH / 2;
        svg += `<line x1="${padL}" y1="${cy}" x2="${width - padR}" y2="${cy}" stroke="#152136" />`;
        svg += `<text x="6" y="${cy + 4}" fill="#e2e8f0" font-size="11" font-family="monospace">Face #${fid}</text>`;
      });
      spans.forEach(s => {
        const idx = faces.indexOf(s.face_id);
        const cy = padT + idx * rowH + rowH / 2;
        const x1 = x(s.start_s);
        const x2 = Math.max(x1 + 4, x(s.end_s));
        const col = s.open ? "#22d3ee" : "#0891b2";
        svg += `<rect x="${x1}" y="${cy - 6}" width="${x2 - x1}" height="12" rx="3" fill="${col}" fill-opacity="0.35" stroke="${col}" stroke-width="1.2" />`;
        svg += `<circle cx="${x1}" cy="${cy}" r="4" fill="#22d3ee" />`;
        if (!s.open) {
          svg += `<circle cx="${x2}" cy="${cy}" r="4" fill="#fbbf24" />`;
        }
      });
      svg += `</svg>`;
      el.innerHTML = svg;
    }

    function renderTenthChart(tenths, perf) {
      const el = document.getElementById("tenth-chart");
      if (!tenths || tenths.length === 0) {
        const msg = (perf && perf.has_metrics)
          ? "Too few frames (&lt; 20) for tenth breakdown."
          : "Available once metrics.json is written.";
        el.innerHTML = `<div class="empty-state" style="padding:8px 0;">${msg}</div>`;
        return;
      }
      const maxF = Math.max(1, ...tenths);
      const w = 660, h = 76, padL = 10, padR = 10, padT = 8, padB = 18;
      const bw = (w - padL - padR) / tenths.length;
      let svg = `<svg viewBox="0 0 ${w} ${h}" width="100%">`;
      tenths.forEach((v, i) => {
        const bh = Math.max(2, ((h - padT - padB) * v) / maxF);
        const x = padL + i * bw + 4;
        const y = h - padB - bh;
        svg += `<rect x="${x}" y="${y}" width="${Math.max(8, bw - 8)}" height="${bh}" rx="2" fill="#22d3ee" fill-opacity="0.75" />`;
        svg += `<text x="${x + (bw - 8) / 2}" y="${h - 4}" fill="#8fa3bf" font-size="9" text-anchor="middle" font-family="monospace">${v}</text>`;
      });
      svg += `</svg>`;
      el.innerHTML = svg;
    }

    function renderRuntime(perf) {
      const el = document.getElementById("runtime-panel");
      const tag = document.getElementById("runtime-tag");
      if (!perf) {
        tag.textContent = "metrics.json / scorecard.json";
        el.innerHTML = `<div class="empty-state">metrics.json and scorecard.json are not present yet. Showing live event/DB counts only.</div>`;
        return;
      }
      tag.textContent = (perf.has_metrics && !perf.has_scorecard)
        ? "metrics.json (direct run.py)"
        : "metrics.json / scorecard.json";
      const fmtEval = (v, suffix = "") => (v !== null && v !== undefined)
        ? `${v}${suffix}`
        : (!perf.has_scorecard ? "Requires evaluator run" : "n/a");
      const memGrowth = perf.mem_growth_mb != null
        ? `${perf.mem_growth_mb > 0 ? '+' : ''}${perf.mem_growth_mb} MB`
        : (!perf.has_scorecard ? "Requires evaluator run" : "n/a");
      const outCheck = perf.output_check_passed === true
        ? "PASS"
        : (perf.output_check_passed === false ? "FAIL" : (!perf.has_scorecard ? "Requires evaluator run" : "n/a"));
      const rows = [
        ["Frames Read", fmt(perf.frames_read)],
        ["Frames Processed", fmt(perf.frames_processed)],
        ["Wall Time", fmt(perf.wall_s, " s")],
        ["Real-Time Factor", fmtEval(perf.x_real_time, "x")],
        ["Latency p50", fmt(perf.latency_ms_p50, " ms")],
        ["Latency p95", fmt(perf.latency_ms_p95, " ms")],
        ["Latency Max", fmt(perf.latency_ms_max, " ms")],
        ["CPU Time", fmtEval(perf.cpu_s, " s")],
        ["Avg Busy Cores", fmtEval(perf.avg_cores)],
        ["Peak Memory", fmtEval(perf.peak_rss_mb, " MB")],
        ["Memory Growth", memGrowth],
        ["Output Check", outCheck],
      ];
      el.innerHTML = `<div class="metrics-list">${rows.map(([k, v]) => `<div class="metric-row"><span>${esc(k)}</span><span>${esc(v)}</span></div>`).join("")}</div>`;
    }

    function renderCrops(visitors) {
      const el = document.getElementById("crops-grid");
      if (!visitors || visitors.length === 0) {
        el.innerHTML = `<div class="empty-state">No registered visitors yet.</div>`;
        return;
      }
      el.innerHTML = visitors.map(v => {
        const entryImg = v.entry_crop
          ? `<img src="${cropUrl(v.entry_crop)}" alt="Face ${v.face_id} entry" />`
          : `<span style="color:#64748b;font-size:10px;">No crop</span>`;
        const exitImg = v.exit_crop
          ? `<img src="${cropUrl(v.exit_crop)}" alt="Face ${v.face_id} exit" />`
          : `<span style="color:#64748b;font-size:10px;">${v.status === 'inside' ? 'Inside' : 'No crop'}</span>`;
        const statusColor = v.status === "inside" ? "var(--cyan)" : "var(--green)";
        return `
          <div class="crop-card">
            <div class="crop-imgs">
              <div class="crop-slot">${entryImg}<span class="slot-tag">Entry</span></div>
              <div class="crop-slot">${exitImg}<span class="slot-tag">Exit</span></div>
            </div>
            <div class="crop-meta">
              <div class="row">
                <strong class="mono">Face #${v.face_id}</strong>
                <span style="color:${statusColor};text-transform:uppercase;font-size:10px;font-weight:600;">${esc(v.status)}</span>
              </div>
              <div class="row" style="color:var(--muted);margin-top:3px;">
                <span>Visits: ${v.visits}</span>
                <span class="mono">${v.first_seen_s.toFixed(1)}s–${v.last_seen_s.toFixed(1)}s</span>
              </div>
            </div>
          </div>`;
      }).join("");
    }

    function renderActivity(events) {
      const body = document.getElementById("activity-body");
      if (!events || events.length === 0) {
        body.innerHTML = `<tr><td colspan="6" class="empty-state">No events recorded yet.</td></tr>`;
        return;
      }
      body.innerHTML = events.map(ev => {
        const thumb = ev.crop_exists
          ? `<img class="thumb-sm" src="${cropUrl(ev.crop)}" alt="crop" />`
          : `<span class="mono" style="color:var(--muted);font-size:11px;">missing</span>`;
        const cls = ev.event === "entry" ? "pill-entry" : "pill-exit";
        return `
          <tr>
            <td>${thumb}</td>
            <td class="mono">#${ev.face_id}</td>
            <td class="${cls}">${esc(ev.event)}</td>
            <td class="mono">${ev.video_time_s.toFixed(2)} s</td>
            <td class="mono">${esc(JSON.stringify(ev.bbox || []))}</td>
            <td class="mono" style="color:var(--muted);">${esc(ev.created_at || "-")}</td>
          </tr>`;
      }).join("");
    }

    function renderBenchmarks(rows) {
      const body = document.getElementById("bench-body");
      const chart = document.getElementById("bench-chart");
      if (!rows || rows.length === 0) {
        chart.innerHTML = "";
        body.innerHTML = `<tr><td colspan="9" class="empty-state">No baseline/scorecard benchmark files found in project root.</td></tr>`;
        return;
      }
      const paired = rows.filter(r => r.original && r.optimized);
      if (paired.length > 0) {
        const maxFps = Math.max(1, ...paired.map(r => Math.max(r.original.fps || 0, r.optimized.fps || 0)));
        const w = 720, h = 150, padL = 40, padR = 20, padT = 18, padB = 30;
        const gw = (w - padL - padR) / paired.length;
        let svg = `<svg viewBox="0 0 ${w} ${h}" width="100%" style="max-height:170px;">`;
        svg += `<rect x="${padL}" y="2" width="10" height="10" fill="#475569" /><text x="${padL+14}" y="11" fill="#8fa3bf" font-size="10">Original FPS</text>`;
        svg += `<rect x="${padL+105}" y="2" width="10" height="10" fill="#22d3ee" /><text x="${padL+119}" y="11" fill="#8fa3bf" font-size="10">Optimized FPS</text>`;
        paired.forEach((r, i) => {
          const x0 = padL + i * gw + gw * 0.2;
          const bw = Math.min(34, gw * 0.25);
          const h1 = ((h - padT - padB) * (r.original.fps || 0)) / maxFps;
          const h2 = ((h - padT - padB) * (r.optimized.fps || 0)) / maxFps;
          const y1 = h - padB - h1;
          const y2 = h - padB - h2;
          svg += `<rect x="${x0}" y="${y1}" width="${bw}" height="${h1}" rx="2" fill="#475569" />`;
          svg += `<text x="${x0 + bw/2}" y="${y1 - 4}" fill="#94a3b8" font-size="10" text-anchor="middle" font-family="monospace">${r.original.fps}</text>`;
          svg += `<rect x="${x0 + bw + 6}" y="${y2}" width="${bw}" height="${h2}" rx="2" fill="#22d3ee" />`;
          svg += `<text x="${x0 + bw + 6 + bw/2}" y="${y2 - 4}" fill="#22d3ee" font-size="10" text-anchor="middle" font-family="monospace">${r.optimized.fps}</text>`;
          const shortName = r.source.replace("record_20250620_", "").replace(".mp4", "");
          svg += `<text x="${x0 + bw + 3}" y="${h - 10}" fill="#cbd5e1" font-size="11" text-anchor="middle" font-family="monospace">${esc(shortName)}</text>`;
        });
        svg += `</svg>`;
        chart.innerHTML = svg;
      } else {
        chart.innerHTML = "";
      }

      body.innerHTML = rows.map(r => {
        const o = r.original || {};
        const n = r.optimized || {};
        const matchText = (n.events_matching != null && n.events_in_baseline != null)
          ? `${n.events_matching}/${n.events_in_baseline}`
          : (n.events != null ? `${n.events}` : "n/a");
        return `
          <tr>
            <td class="mono">${esc(r.source)}</td>
            <td class="mono">${fmt(o.fps)}</td>
            <td class="mono" style="color:var(--cyan);font-weight:600;">${fmt(n.fps)}</td>
            <td class="mono">${fmt(n.speedup, "x")}</td>
            <td class="mono">${fmt(o.latency_p50_ms)}</td>
            <td class="mono">${fmt(n.latency_p50_ms)}</td>
            <td class="mono">${fmt(o.peak_ram_mb)}</td>
            <td class="mono">${fmt(n.peak_ram_mb)}</td>
            <td class="mono" style="color:var(--green);">${esc(matchText)}</td>
          </tr>`;
      }).join("");
    }

    async function refreshData() {
      const q = state.selectedRun ? `?run=${encodeURIComponent(state.selectedRun)}` : "";
      const res = await fetch(`/api/state${q}`);
      const data = await res.json();

      const sel = document.getElementById("run-select");
      if (data.available_runs && data.available_runs.length > 0) {
        const currentOpts = [...sel.options].map(o => o.value).join("|");
        const nextOpts = data.available_runs.join("|");
        if (currentOpts !== nextOpts) {
          sel.innerHTML = data.available_runs.map(d => `<option value="${esc(d)}">${esc(d)}</option>`).join("");
        }
        sel.value = data.run.out_name;
        state.selectedRun = data.run.out_name;
      } else if (!sel.options.length) {
        sel.innerHTML = `<option value="${esc(data.run.out_name)}">${esc(data.run.out_name)}</option>`;
      }

      const r = data.run;
      document.getElementById("meta-dir").textContent = r.out_dir;
      document.getElementById("meta-source").textContent = r.video_source || "Source metadata unavailable";
      document.getElementById("meta-sync").textContent = new Date().toLocaleTimeString();

      const badge = document.getElementById("status-badge");
      badge.textContent = r.status_label;
      badge.className = "badge " + (
        r.status_code === "completed" ? "completed" :
        r.status_code === "active" ? "active" :
        r.status_code === "missing_dir" ? "err" : "warn"
      );

      const warnBox = document.getElementById("warnings-box");
      if (r.warnings && r.warnings.length > 0) {
        warnBox.style.display = "block";
        warnBox.innerHTML = `<strong>Telemetry Notices:</strong><ul>${r.warnings.map(w => `<li>${esc(w)}</li>`).join("")}</ul>`;
      } else {
        warnBox.style.display = "none";
      }

      document.getElementById("kpi-visitors").textContent = r.summary.unique_visitors;
      document.getElementById("kpi-entries").textContent = r.summary.total_entries;
      document.getElementById("kpi-exits").textContent = r.summary.total_exits;
      document.getElementById("kpi-occupancy").textContent = r.summary.current_occupancy;
      document.getElementById("kpi-open-ids").textContent = r.summary.open_face_ids.length
        ? `Open IDs: ${r.summary.open_face_ids.join(", ")}`
        : "No active open visits";

      const perf = r.runtime_metrics;
      document.getElementById("kpi-fps").textContent = perf && perf.fps != null ? perf.fps : "Pending";
      document.getElementById("kpi-realtime").textContent = perf && perf.x_real_time != null
        ? `${perf.x_real_time}x real time`
        : (perf && perf.has_metrics
          ? (perf.frames_processed != null && perf.wall_s != null
            ? `${perf.frames_processed} frames · ${perf.wall_s} s`
            : "Current run metrics.json")
          : (r.status_code === "active" ? "Written at run end" : "metrics.json absent"));
      document.getElementById("kpi-lat").textContent = perf && perf.latency_ms_p50 != null ? `${perf.latency_ms_p50} ms` : "Pending";
      document.getElementById("kpi-lat-sub").textContent = perf && perf.latency_ms_p95 != null
        ? `p95: ${perf.latency_ms_p95} ms · max: ${perf.latency_ms_max ?? "n/a"} ms`
        : "Read-to-processed per frame";

      renderTimeline(r.visit_spans);
      renderTenthChart(perf ? perf.fps_by_tenth : [], perf);
      renderRuntime(perf);
      renderCrops(r.visitors);
      renderActivity(r.recent_events);
      renderBenchmarks(data.benchmarks);
    }

    function resetTimer() {
      if (state.timer) clearInterval(state.timer);
      state.timer = null;
      if (state.intervalMs > 0) {
        state.timer = setInterval(refreshData, state.intervalMs);
      }
    }

    document.getElementById("run-select").addEventListener("change", (e) => {
      state.selectedRun = e.target.value;
      refreshData();
    });
    document.getElementById("refresh-select").addEventListener("change", (e) => {
      state.intervalMs = Number(e.target.value);
      resetTimer();
    });
    document.getElementById("refresh-btn").addEventListener("click", refreshData);

    refreshData();
    resetTimer();
  </script>
</body>
</html>
"""


class DashboardApp:
    """Testable request router for the local read-only dashboard."""

    def __init__(self, default_out, source_hint=None, project_root=PROJECT_ROOT):
        self.default_out = Path(default_out).resolve()
        self.source_hint = source_hint
        self.project_root = Path(project_root).resolve()

    def resolve_run_dir(self, run_name):
        if not run_name or run_name == self.default_out.name:
            return self.default_out
        for name in discover_output_dirs(self.project_root):
            if name == run_name:
                return (self.project_root / name).resolve()
        return self.default_out

    def dispatch(self, raw_path):
        parsed = urllib.parse.urlparse(raw_path)
        qs = urllib.parse.parse_qs(parsed.query)

        if parsed.path == "/":
            return HTTPStatus.OK, "text/html; charset=utf-8", build_html().encode("utf-8")

        if parsed.path == "/api/state":
            run_name = (qs.get("run") or [""])[0]
            run_dir = self.resolve_run_dir(run_name)
            available = discover_output_dirs(self.project_root)
            if self.default_out.name not in available:
                available = [self.default_out.name] + available
            hint = self.source_hint if run_dir == self.default_out else None
            payload = {
                "run": load_run_state(run_dir, source_hint=hint),
                "available_runs": available,
                "benchmarks": load_historical_benchmarks(self.project_root),
            }
            return (
                HTTPStatus.OK,
                "application/json; charset=utf-8",
                json.dumps(payload).encode("utf-8"),
            )

        if parsed.path == "/crop":
            run_name = (qs.get("run") or [""])[0]
            rel = (qs.get("path") or [""])[0]
            run_dir = self.resolve_run_dir(run_name)
            target = (run_dir / rel).resolve()
            if not rel or not target.is_relative_to(run_dir) or not target.is_file():
                return HTTPStatus.NOT_FOUND, "text/plain; charset=utf-8", b"Crop not found"
            ctype, _ = mimetypes.guess_type(str(target))
            try:
                data = target.read_bytes()
            except OSError:
                return HTTPStatus.NOT_FOUND, "text/plain; charset=utf-8", b"Crop unreadable"
            return HTTPStatus.OK, ctype or "image/jpeg", data

        return HTTPStatus.NOT_FOUND, "text/plain; charset=utf-8", html.escape("Not found").encode("utf-8")


class DashboardServer(ThreadingHTTPServer):
    def __init__(self, server_address, default_out, source_hint=None):
        self.app = DashboardApp(default_out, source_hint=source_hint)
        super().__init__(server_address, DashboardHandler)


class DashboardHandler(BaseHTTPRequestHandler):
    def log_message(self, fmt, *args):
        return  # Keep console clean during demos and tests.

    def _send_bytes(self, status, content_type, data):
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        status, ctype, data = self.server.app.dispatch(self.path)
        self._send_bytes(status, ctype, data)


def main():
    ap = argparse.ArgumentParser(description="Local read-only analytics dashboard for Visitor Counter")
    ap.add_argument("--out", default="out", help="Output directory produced by run.py or eval.py")
    ap.add_argument("--source", default=None, help="Optional video/RTSP source label for display")
    ap.add_argument("--host", default="127.0.0.1", help="Loopback bind host (default: 127.0.0.1)")
    ap.add_argument("--port", type=int, default=8501, help="HTTP port (default: 8501)")
    args = ap.parse_args()

    if args.host not in LOOPBACK_HOSTS:
        sys.exit(f"Refusing non-loopback host {args.host!r}: dashboard must stay local-only.")

    server = DashboardServer((args.host, args.port), args.out, source_hint=args.source)
    print(f"Visitor Counter dashboard running at http://{args.host}:{args.port} (reading {Path(args.out).resolve()})")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()

