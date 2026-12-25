"""Modern self-contained Studio Observation UI for Stage-6 C11 Memory Fabric (`127.0.0.1:9220`).

Zero external CDN dependencies (runs offline on localhost). Connects exclusively to
real Layer-2 endpoints (`/v1/observer/exchange`, `/v1/visualizer-access/exchange`,
`/v1/observe/session`, `/v1/observer/events`, `/v1/observer/stream`, `/v1/visualizer/{ns}`,
`/v1/native/receipts`, `/health`, and user-triggered `/v1/staged/run-live-demo-suite`).
Preserves one-click access to the unmodified upstream Ember HTML at `/classic/observe`.
"""

from __future__ import annotations

import json


_STUDIO_HTML = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>Ember · Memory Fabric Studio</title>
<style>
  :root {
    --bg: #080b12;
    --bg-elev: #0f1522;
    --card: rgba(18, 25, 40, 0.86);
    --card-solid: #121928;
    --border: rgba(148, 163, 184, 0.14);
    --border-strong: rgba(148, 163, 184, 0.28);
    --fg: #e6edf7;
    --muted: #8b9bb4;
    --amber: #f59e0b;
    --emerald: #10b981;
    --cyan: #06b6d4;
    --violet: #a855f7;
    --rose: #ef4444;
    --blue: #3b82f6;
  }
  * { box-sizing: border-box; }
  html, body {
    margin: 0; padding: 0; height: 100%; width: 100%;
    background: radial-gradient(1200px 600px at 15% -10%, rgba(245, 158, 11, 0.08), transparent 60%),
                radial-gradient(900px 500px at 90% 10%, rgba(6, 182, 212, 0.07), transparent 55%),
                var(--bg);
    color: var(--fg);
    font-family: Inter, -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
    font-size: 13px;
    overflow: hidden;
  }
  .mono { font-family: "JetBrains Mono", "Fira Code", ui-monospace, SFMono-Regular, Menlo, monospace; font-variant-numeric: tabular-nums; }
  .shell { display: flex; flex-direction: column; height: 100vh; width: 100vw; }

  /* Command bar */
  .topbar {
    display: flex; align-items: center; justify-content: space-between; gap: 12px;
    padding: 10px 16px;
    background: rgba(11, 15, 25, 0.92);
    backdrop-filter: blur(12px);
    border-bottom: 1px solid var(--border);
    flex-shrink: 0;
  }
  .brand { display: flex; align-items: center; gap: 10px; }
  .brand-mark {
    width: 28px; height: 28px; border-radius: 8px;
    background: linear-gradient(135deg, #f59e0b, #d97706);
    display: grid; place-items: center; font-weight: 800; color: #0b0f17; font-size: 14px;
    box-shadow: 0 0 16px rgba(245, 158, 11, 0.35);
  }
  .brand-title { font-weight: 700; font-size: 14px; letter-spacing: -0.01em; }
  .brand-sub { font-size: 11px; color: var(--muted); }

  .pill-row { display: flex; align-items: center; gap: 8px; flex-wrap: wrap; }
  .pill {
    display: inline-flex; align-items: center; gap: 6px;
    padding: 4px 10px; border-radius: 999px;
    background: rgba(255, 255, 255, 0.04); border: 1px solid var(--border);
    font-size: 11px; color: var(--muted);
  }
  .pill.clickable { cursor: pointer; }
  .pill.clickable:hover { border-color: var(--border-strong); color: var(--fg); }
  .dot { width: 7px; height: 7px; border-radius: 50%; background: var(--muted); }
  .dot.live { background: var(--emerald); box-shadow: 0 0 0 0 rgba(16, 185, 129, 0.6); animation: pulse 1.8s infinite; }
  .dot.warn { background: var(--amber); }
  @keyframes pulse {
    0% { box-shadow: 0 0 0 0 rgba(16, 185, 129, 0.6); }
    70% { box-shadow: 0 0 0 7px rgba(16, 185, 129, 0); }
    100% { box-shadow: 0 0 0 0 rgba(16, 185, 129, 0); }
  }

  .tabs { display: flex; gap: 4px; background: rgba(255,255,255,0.03); padding: 3px; border-radius: 9px; border: 1px solid var(--border); }
  .tab-btn {
    border: none; background: transparent; color: var(--muted);
    padding: 5px 11px; border-radius: 6px; font-size: 12px; font-weight: 600; cursor: pointer;
    transition: all 120ms ease;
  }
  .tab-btn:hover { color: var(--fg); }
  .tab-btn.active { background: rgba(245, 158, 11, 0.16); color: #fbbf24; border: 1px solid rgba(245, 158, 11, 0.3); }

  .btn-primary {
    border: 1px solid rgba(245, 158, 11, 0.45);
    background: linear-gradient(135deg, rgba(245, 158, 11, 0.22), rgba(217, 119, 6, 0.16));
    color: #fde68a; padding: 6px 12px; border-radius: 8px;
    font-size: 12px; font-weight: 600; cursor: pointer; transition: all 120ms ease;
  }
  .btn-primary:hover { filter: brightness(1.15); transform: translateY(-0.5px); }
  .btn-primary:disabled { opacity: 0.55; cursor: wait; }
  .btn-ghost {
    border: 1px solid var(--border); background: rgba(255,255,255,0.03);
    color: var(--muted); padding: 5px 10px; border-radius: 8px;
    font-size: 11px; text-decoration: none; cursor: pointer;
  }
  .btn-ghost:hover { color: var(--fg); border-color: var(--border-strong); }

  /* KPI & Math Strip */
  .kpi-strip {
    display: grid; grid-template-columns: repeat(8, minmax(0, 1fr)); gap: 8px;
    padding: 10px 16px; border-bottom: 1px solid var(--border); flex-shrink: 0;
  }
  .kpi {
    background: var(--card); border: 1px solid var(--border); border-radius: 10px;
    padding: 8px 10px; display: flex; flex-direction: column; gap: 3px;
  }
  .kpi-label { font-size: 10px; text-transform: uppercase; letter-spacing: 0.05em; color: var(--muted); font-weight: 600; }
  .kpi-val { font-size: 16px; font-weight: 700; color: var(--fg); }
  .kpi-sub { font-size: 10px; color: var(--muted); white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }

  /* Main views */
  .main { flex: 1; min-height: 0; position: relative; }
  .view-studio {
    display: grid; grid-template-columns: 1.35fr 1.05fr 0.95fr; gap: 10px;
    height: 100%; padding: 10px 16px 14px;
  }
  .view-graph-only {
    display: grid; grid-template-columns: 1fr 360px; gap: 10px;
    height: 100%; padding: 10px 16px 14px;
  }
  .view-matrix {
    height: 100%; padding: 14px 16px; overflow-y: auto;
  }
  .hidden { display: none !important; }

  .panel {
    background: var(--card); border: 1px solid var(--border); border-radius: 12px;
    display: flex; flex-direction: column; min-height: 0; overflow: hidden;
  }
  .panel-head {
    display: flex; align-items: center; justify-content: space-between; gap: 8px;
    padding: 9px 12px; border-bottom: 1px solid var(--border); flex-shrink: 0;
    background: rgba(255, 255, 255, 0.02);
  }
  .panel-title { font-weight: 700; font-size: 12px; letter-spacing: 0.02em; display: flex; align-items: center; gap: 6px; }
  .panel-body { flex: 1; min-height: 0; overflow-y: auto; position: relative; }

  /* Filters */
  .chip-bar { display: flex; align-items: center; gap: 5px; padding: 7px 10px; border-bottom: 1px solid var(--border); flex-wrap: wrap; flex-shrink: 0; }
  .chip {
    border: 1px solid var(--border); background: rgba(255,255,255,0.03);
    color: var(--muted); padding: 3px 8px; border-radius: 6px; font-size: 10px; font-weight: 600; cursor: pointer;
  }
  .chip.active { background: rgba(6, 182, 212, 0.16); color: #67e8f9; border-color: rgba(6, 182, 212, 0.4); }
  .search-in {
    background: rgba(0, 0, 0, 0.35); border: 1px solid var(--border); color: var(--fg);
    border-radius: 6px; padding: 3px 8px; font-size: 11px; outline: none; width: 130px;
  }
  .search-in:focus { border-color: var(--amber); }

  /* Graph canvas */
  .graph-wrap { flex: 1; position: relative; min-height: 0; overflow: hidden; }
  canvas#territory-canvas { width: 100%; height: 100%; display: block; cursor: grab; }
  canvas#territory-canvas:active { cursor: grabbing; }
  .graph-legend {
    position: absolute; bottom: 10px; left: 10px; display: flex; gap: 8px; flex-wrap: wrap;
    background: rgba(8, 11, 18, 0.85); border: 1px solid var(--border); border-radius: 8px;
    padding: 5px 9px; font-size: 10px; color: var(--muted); pointer-events: none;
  }
  .leg-item { display: inline-flex; align-items: center; gap: 4px; }
  .leg-dot { width: 8px; height: 8px; border-radius: 50%; }

  /* Event stream */
  .evt-row {
    padding: 9px 12px; border-bottom: 1px solid var(--border); cursor: pointer;
    transition: background 90ms ease; display: flex; flex-direction: column; gap: 4px;
  }
  .evt-row:hover { background: rgba(255, 255, 255, 0.035); }
  .evt-row.selected { background: rgba(245, 158, 11, 0.10); border-left: 3px solid var(--amber); padding-left: 9px; }
  .evt-top { display: flex; align-items: center; justify-content: space-between; gap: 6px; }
  .badge {
    display: inline-flex; align-items: center; padding: 2px 6px; border-radius: 5px;
    font-size: 10px; font-weight: 700; letter-spacing: 0.03em;
  }
  .evt-formula { font-size: 11px; color: #cbd5e1; line-height: 1.35; }
  .evt-meta { font-size: 10px; color: var(--muted); display: flex; justify-content: space-between; }

  /* Inspector */
  .insp-pad { padding: 12px; display: flex; flex-direction: column; gap: 10px; }
  .insp-block { background: rgba(0, 0, 0, 0.28); border: 1px solid var(--border); border-radius: 8px; padding: 9px 10px; }
  .insp-k { font-size: 10px; text-transform: uppercase; color: var(--muted); letter-spacing: 0.04em; margin-bottom: 4px; font-weight: 600; }
  .insp-grid { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 8px; }
  .kv-box { background: rgba(255,255,255,0.025); border: 1px solid var(--border); border-radius: 6px; padding: 6px 8px; }
  .kv-label { font-size: 10px; color: var(--muted); }
  .kv-val { font-size: 12px; font-weight: 600; color: var(--fg); margin-top: 2px; word-break: break-all; }
  pre.raw-json {
    margin: 0; font-size: 10.5px; color: #94a3b8; white-space: pre-wrap; word-break: break-word;
    max-height: 240px; overflow-y: auto;
  }

  /* 15-Domain Matrix */
  .domain-grid { display: grid; grid-template-columns: repeat(auto-fill, minmax(260px, 1fr)); gap: 10px; }
  .dom-card {
    background: var(--card); border: 1px solid var(--border); border-radius: 10px;
    padding: 12px; display: flex; flex-direction: column; gap: 6px;
  }
  .dom-card.active { border-color: rgba(16, 185, 129, 0.35); }

  @media (max-width: 1180px) {
    .kpi-strip { grid-template-columns: repeat(4, minmax(0, 1fr)); }
    .view-studio { grid-template-columns: 1fr 1fr; }
    .view-studio > :nth-child(3) { grid-column: span 2; max-height: 240px; }
  }
</style>
</head>
<body>
<div class="shell">
  <header class="topbar">
    <div class="brand">
      <div class="brand-mark">E</div>
      <div>
        <div class="brand-title">Ember · Memory Fabric Studio</div>
        <div class="brand-sub" id="agent-sub">Initializing verified C11 runtime…</div>
      </div>
    </div>

    <div class="pill-row">
      <span class="pill" title="Live Server-Sent Events Stream">
        <span id="sse-dot" class="dot warn"></span>
        <span id="sse-label" class="mono">CONNECTING</span>
      </span>
      <span class="pill clickable mono" id="sha-pill" title="Click to copy committed bank SHA-256" onclick="copySha()">
        SHA: —
      </span>
      <span class="pill mono" style="color: #6ee7b7; border-color: rgba(16,185,129,0.28);">
        READ-ONLY · 0B MUTATED
      </span>
    </div>

    <div style="display:flex; align-items:center; gap:8px;">
      <div class="tabs">
        <button class="tab-btn active" id="tab-studio" onclick="setMode('studio')">Studio</button>
        <button class="tab-btn" id="tab-graph" onclick="setMode('graph')">Territory Graph</button>
        <button class="tab-btn" id="tab-matrix" onclick="setMode('matrix')">15-Domain Matrix</button>
      </div>
      <button class="btn-primary" id="run-cycle-btn" onclick="triggerLiveCycle()">Run Live 15-Domain Cycle</button>
      <a class="btn-ghost" href="/classic/observe" title="Open unmodified upstream Ember UI">Classic UI ↗</a>
    </div>
  </header>

  <section class="kpi-strip">
    <div class="kpi"><div class="kpi-label">Committed Slots</div><div class="kpi-val mono" id="k-slots">—</div><div class="kpi-sub">Append-only tensor bank</div></div>
    <div class="kpi"><div class="kpi-label">C11 Receipts</div><div class="kpi-val mono" id="k-receipts">—</div><div class="kpi-sub">128B native structs</div></div>
    <div class="kpi"><div class="kpi-label">Audit Integrity</div><div class="kpi-val mono" id="k-audit">—</div><div class="kpi-sub" id="k-audit-sub">SHA-256 physical check</div></div>
    <div class="kpi"><div class="kpi-label">Domains Active</div><div class="kpi-val mono" id="k-domains">—</div><div class="kpi-sub">Out of 15 C11 domains</div></div>
    <div class="kpi"><div class="kpi-label">LADC Heat (H)</div><div class="kpi-val mono" id="k-ladc" style="color:#fbbf24;">—</div><div class="kpi-sub" id="k-ladc-sub">Awaiting LADC receipt</div></div>
    <div class="kpi"><div class="kpi-label">FUR Utility (U)</div><div class="kpi-val mono" id="k-fur" style="color:#34d399;">—</div><div class="kpi-sub" id="k-fur-sub">Awaiting FUR receipt</div></div>
    <div class="kpi"><div class="kpi-label">S-ELLA Spectral</div><div class="kpi-val mono" id="k-ella" style="color:#c084fc;">—</div><div class="kpi-sub" id="k-ella-sub">Awaiting ELLA receipt</div></div>
    <div class="kpi"><div class="kpi-label">TR-CE Conflict (E)</div><div class="kpi-val mono" id="k-trce" style="color:#f87171;">—</div><div class="kpi-sub" id="k-trce-sub">Awaiting TR-CE receipt</div></div>
  </section>

  <main class="main">
    <div id="layout-root" class="view-studio">
      <!-- Graph Panel -->
      <section class="panel" id="panel-graph">
        <div class="panel-head">
          <div class="panel-title">Memory Territory &amp; Sparse CSR Pairing <span class="mono" id="graph-counts" style="color:var(--muted);font-weight:500;">0 nodes</span></div>
          <div style="display:flex; gap:6px; align-items:center;">
            <input class="search-in" id="graph-search" placeholder="Filter text / SHA..." oninput="renderGraph()" />
            <button class="btn-ghost" onclick="resetCamera()">Reset View</button>
          </div>
        </div>
        <div class="chip-bar" id="room-chips">
          <button class="chip active" onclick="setRoomFilter('all', this)">All Rooms</button>
          <button class="chip" onclick="setRoomFilter('project', this)">project</button>
          <button class="chip" onclick="setRoomFilter('personal', this)">personal</button>
          <button class="chip" onclick="setRoomFilter('task', this)">task</button>
          <button class="chip" onclick="setRoomFilter('unscoped', this)">unscoped</button>
        </div>
        <div class="graph-wrap">
          <canvas id="territory-canvas"></canvas>
          <div class="graph-legend">
            <span class="leg-item"><span class="leg-dot" style="background:#3b82f6"></span>raw/semantic</span>
            <span class="leg-item"><span class="leg-dot" style="background:#06b6d4"></span>skill (CSR)</span>
            <span class="leg-item"><span class="leg-dot" style="background:#a855f7"></span>reflective</span>
            <span class="leg-item"><span class="leg-dot" style="background:#f59e0b"></span>episodic</span>
            <span class="leg-item"><span class="leg-dot" style="background:#ef4444"></span>failure (0-decay)</span>
          </div>
        </div>
      </section>

      <!-- Live Execution Stream Panel -->
      <section class="panel" id="panel-stream">
        <div class="panel-head">
          <div class="panel-title">Live C11 Execution Stream <span class="mono" id="evt-count" style="color:var(--muted);font-weight:500;">0 events</span></div>
          <span class="mono" style="font-size:10px; color:var(--muted);" id="session-badge">protocol: ember-agent-observer.v1</span>
        </div>
        <div class="chip-bar" id="domain-chips">
          <button class="chip active" onclick="setDomainFilter('ALL', this)">ALL</button>
          <button class="chip" onclick="setDomainFilter('WEIGHT_COMMIT', this)">COMMIT</button>
          <button class="chip" onclick="setDomainFilter('RECALL_UPDATE', this)">RECALL</button>
          <button class="chip" onclick="setDomainFilter('ELLA', this)">ELLA</button>
          <button class="chip" onclick="setDomainFilter('FUR', this)">FUR</button>
          <button class="chip" onclick="setDomainFilter('LADC', this)">LADC</button>
          <button class="chip" onclick="setDomainFilter('PAIRING', this)">CSR</button>
          <button class="chip" onclick="setDomainFilter('CONFLICT', this)">TR-CE</button>
          <button class="chip" onclick="setDomainFilter('FAILURE', this)">FAILURE</button>
          <button class="chip" onclick="setDomainFilter('CONSOLIDATION_LTM', this)">LTM</button>
        </div>
        <div class="panel-body" id="stream-list"></div>
      </section>

      <!-- Inspector Panel -->
      <section class="panel" id="panel-inspector">
        <div class="panel-head">
          <div class="panel-title" id="insp-title">C11 Math &amp; Provenance Inspector</div>
          <button class="chip" onclick="toggleRawJson()">Raw JSON</button>
        </div>
        <div class="panel-body insp-pad" id="inspector-body">
          <div class="insp-block" style="color:var(--muted);">
            Select any memory node in the Territory Graph or any live C11 receipt in the Stream to inspect its exact C11 formula metrics, SHA-256 seal, room isolation, and CSR links.
          </div>
        </div>
      </section>
    </div>

    <!-- 15-Domain Matrix View -->
    <div id="matrix-root" class="view-matrix hidden">
      <div class="domain-grid" id="domain-grid"></div>
    </div>
  </main>
</div>

<script>
const INITIAL_MODE = __INITIAL_MODE_JSON__;
const ALL_DOMAINS = [
  "WEIGHT_COMMIT", "RECALL_UPDATE", "ELLA", "FUR", "LADC",
  "PAIRING", "CONFLICT", "ROOMS_ACL", "FAILURE", "CONSOLIDATION_LTM",
  "EPISODIC_REFLECT", "ORIENTATION", "LOBBY", "MULTIBRAIN_GATE", "INTEGRITY_AUDIT"
];
const DOM_COLORS = {
  WEIGHT_COMMIT: ["#3b82f6", "rgba(59,130,246,0.16)"],
  RECALL_UPDATE: ["#06b6d4", "rgba(6,182,212,0.16)"],
  ELLA: ["#a855f7", "rgba(168,85,247,0.18)"],
  FUR: ["#10b981", "rgba(16,185,129,0.16)"],
  LADC: ["#f59e0b", "rgba(245,158,11,0.18)"],
  PAIRING: ["#22d3ee", "rgba(34,211,238,0.16)"],
  CONFLICT: ["#ef4444", "rgba(239,68,68,0.18)"],
  ROOMS_ACL: ["#64748b", "rgba(100,116,139,0.20)"],
  FAILURE: ["#f43f5e", "rgba(244,63,94,0.20)"],
  CONSOLIDATION_LTM: ["#8b5cf6", "rgba(139,92,246,0.18)"],
  EPISODIC_REFLECT: ["#eab308", "rgba(234,179,8,0.16)"],
  ORIENTATION: ["#14b8a6", "rgba(20,184,166,0.16)"],
  LOBBY: ["#94a3b8", "rgba(148,163,184,0.16)"],
  MULTIBRAIN_GATE: ["#ec4899", "rgba(236,72,153,0.16)"],
  INTEGRITY_AUDIT: ["#34d399", "rgba(52,211,153,0.16)"],
};
const TYPE_COLORS = {
  failure: "#ef4444",
  skill: "#06b6d4",
  reflective: "#a855f7",
  episodic: "#f59e0b",
  raw: "#3b82f6",
  semantic: "#60a5fa",
  procedural: "#22d3ee",
};
const ROOM_ANCHORS = {
  project: { x: -160, y: -60, label: "ROOM: project", color: "rgba(59,130,246,0.16)" },
  personal: { x: 160, y: -60, label: "ROOM: personal (isolated)", color: "rgba(168,85,247,0.16)" },
  task: { x: -160, y: 95, label: "ROOM: task", color: "rgba(6,182,212,0.15)" },
  unscoped: { x: 160, y: 95, label: "ROOM: unscoped", color: "rgba(148,163,184,0.12)" },
};

const state = {
  mode: INITIAL_MODE === "graph" ? "graph" : "studio",
  fullSha: "",
  observedAgent: "",
  events: [],
  receipts: [],
  domainCounts: {},
  latestByDomain: {},
  nodes: [],
  edges: [],
  nodePositions: new Map(),
  pulseSlots: new Map(),
  roomFilter: "all",
  domainFilter: "ALL",
  selectedEventSeq: null,
  selectedNodeId: null,
  showRawJson: false,
  lastCursor: 0,
  camera: { x: 0, y: 0, zoom: 1.0 },
};

let eventSource = null;

function esc(s) {
  return String(s == null ? "" : s).replace(/[&<>"']/g, c => (
    { "&":"&amp;", "<":"&lt;", ">":"&gt;", '"':"&quot;", "'":"&#39;" }[c]
  ));
}

function setMode(m) {
  state.mode = m;
  document.getElementById("tab-studio").classList.toggle("active", m === "studio");
  document.getElementById("tab-graph").classList.toggle("active", m === "graph");
  document.getElementById("tab-matrix").classList.toggle("active", m === "matrix");

  const lr = document.getElementById("layout-root");
  const mr = document.getElementById("matrix-root");
  const streamPanel = document.getElementById("panel-stream");
  if (m === "matrix") {
    lr.classList.add("hidden");
    mr.classList.remove("hidden");
    renderMatrix();
  } else {
    mr.classList.add("hidden");
    lr.classList.remove("hidden");
    if (m === "graph") {
      lr.className = "view-graph-only";
      streamPanel.classList.add("hidden");
    } else {
      lr.className = "view-studio";
      streamPanel.classList.remove("hidden");
    }
    requestAnimationFrame(renderGraph);
  }
}

function setRoomFilter(room, btn) {
  state.roomFilter = room;
  document.querySelectorAll("#room-chips .chip").forEach(b => b.classList.remove("active"));
  if (btn) btn.classList.add("active");
  renderGraph();
}

function setDomainFilter(dom, btn) {
  state.domainFilter = dom;
  document.querySelectorAll("#domain-chips .chip").forEach(b => b.classList.remove("active"));
  if (btn) btn.classList.add("active");
  renderStream();
}

function resetCamera() {
  state.camera = { x: 0, y: 0, zoom: 1.0 };
  renderGraph();
}

function copySha() {
  if (!state.fullSha) return;
  navigator.clipboard?.writeText(state.fullSha);
  const el = document.getElementById("sha-pill");
  const old = el.textContent;
  el.textContent = "COPIED SHA-256 ✓";
  setTimeout(() => { el.textContent = old; }, 1200);
}

function toggleRawJson() {
  state.showRawJson = !state.showRawJson;
  renderInspector();
}

async function consumeCapabilityHash() {
  const hash = window.location.hash || "";
  if (hash.startsWith("#code=")) {
    const code = decodeURIComponent(hash.slice(6)).trim();
    if (code) {
      await fetch("/v1/observer/exchange", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ code }),
      });
      history.replaceState(null, "", "/observe/agent");
    }
  } else if (hash.startsWith("#view=")) {
    const code = decodeURIComponent(hash.slice(6)).trim();
    if (code) {
      await fetch("/v1/visualizer-access/exchange", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ code }),
      });
      history.replaceState(null, "", "/observe/namespace");
      state.mode = "graph";
    }
  }
}

async function refreshAllData() {
  const [health, sess, vis, nat, evRes] = await Promise.all([
    fetch("/health").then(r => r.json()).catch(() => null),
    fetch("/v1/observe/session").then(r => r.json()).catch(() => null),
    fetch("/v1/visualizer/project_ns?after=0").then(r => r.json()).catch(() => null),
    fetch("/v1/native/receipts?after=0").then(r => r.json()).catch(() => null),
    fetch("/v1/observer/events?cursor=0").then(r => r.json()).catch(() => null),
  ]);

  if (health) {
    state.fullSha = health.bank_sha256 || "";
    document.getElementById("sha-pill").textContent = "SHA: " + state.fullSha.slice(0, 14) + "…";
    document.getElementById("k-receipts").textContent = health.receipt_count ?? "0";
  }
  if (vis) {
    state.nodes = vis.nodes || [];
    state.edges = vis.edges || [];
    layoutNodes();
    renderGraph();
  }
  if (nat) {
    state.receipts = nat.receipts || [];
    state.domainCounts = nat.domain_counts || {};
    state.latestByDomain = nat.latest_by_domain || {};
    document.getElementById("k-slots").textContent = nat.n_slots ?? "0";
    const ok = nat.integrity_ok && (nat.bad_slots === 0);
    const auditEl = document.getElementById("k-audit");
    auditEl.textContent = ok ? "PASS (0 bad)" : ("FAIL (" + nat.bad_slots + ")");
    auditEl.style.color = ok ? "#34d399" : "#f87171";
    document.getElementById("k-domains").textContent = (nat.domains_observed ? nat.domains_observed.length : 0) + " / 15";
    updateMathGauges();
    if (state.mode === "matrix") renderMatrix();
  }
  if (evRes) {
    state.observedAgent = evRes.observed_agent_id || "";
    document.getElementById("agent-sub").textContent =
      "Agent " + (state.observedAgent || "c11") + " · Backend libasi_mf_v2.so · " + (evRes.observation_status || "VERIFIED");
    const evts = evRes.events || [];
    if (evts.length > 0) {
      mergeEvents(evts);
      if (!state.selectedEventSeq && state.events.length > 0) {
        state.selectedEventSeq = state.events[0].seq_no;
        renderInspector();
      }
    }
  }
  if (sess && sess.observer) {
    document.getElementById("session-badge").textContent = "cookie session · scope: " + sess.observer.scope;
  }
}

function updateMathGauges() {
  const l = state.latestByDomain.LADC;
  if (l) {
    document.getElementById("k-ladc").textContent = l.metric_a.toFixed(4);
    document.getElementById("k-ladc-sub").textContent = `peak=${l.metric_b.toFixed(3)} admitted=${Math.round(l.metric_c)}`;
  }
  const f = state.latestByDomain.FUR;
  if (f) {
    document.getElementById("k-fur").textContent = f.metric_a.toFixed(4);
    document.getElementById("k-fur-sub").textContent = `bias=${f.metric_b.toFixed(3)} N_eff=${f.metric_c.toFixed(2)}`;
  }
  const e = state.latestByDomain.ELLA;
  if (e) {
    document.getElementById("k-ella").textContent = e.metric_b.toFixed(4);
    document.getElementById("k-ella-sub").textContent = `mass=${e.metric_a.toFixed(2)} r_eff=${e.metric_c.toFixed(2)}`;
  }
  const c = state.latestByDomain.CONFLICT;
  if (c) {
    document.getElementById("k-trce").textContent = c.metric_a.toFixed(4);
    document.getElementById("k-trce-sub").textContent = `P=${c.metric_b.toFixed(3)} D=${c.metric_c.toFixed(3)}`;
  }
}

function mergeEvents(incoming) {
  const existing = new Set(state.events.map(e => e.seq_no));
  let added = false;
  for (const ev of incoming) {
    if (!existing.has(ev.seq_no)) {
      state.events.push(ev);
      existing.add(ev.seq_no);
      state.lastCursor = Math.max(state.lastCursor, ev.seq_no || 0);
      if (ev.memory_ids && ev.memory_ids[0]) {
        state.pulseSlots.set(ev.memory_ids[0], performance.now() + 1800);
      }
      added = true;
    }
  }
  if (added) {
    state.events.sort((a, b) => (b.seq_no || 0) - (a.seq_no || 0));
    if (state.events.length > 400) state.events.length = 400;
    renderStream();
  }
}

function connectSSE() {
  if (eventSource) eventSource.close();
  const url = `/v1/observer/stream?cursor=${state.lastCursor}&timeout=120`;
  eventSource = new EventSource(url);
  const dot = document.getElementById("sse-dot");
  const lbl = document.getElementById("sse-label");

  eventSource.addEventListener("ready", (e) => {
    dot.className = "dot live";
    lbl.textContent = "LIVE · SSE";
    try {
      const d = JSON.parse(e.data);
      if (d.observed_agent_id) {
        state.observedAgent = d.observed_agent_id;
      }
    } catch {}
  });

  eventSource.addEventListener("observer", async (e) => {
    try {
      const payload = JSON.parse(e.data);
      if (payload.events && payload.events.length) {
        mergeEvents(payload.events);
        state.selectedEventSeq = payload.events[payload.events.length - 1].seq_no;
        await refreshReceiptsAndGraphLight();
        renderInspector();
      }
    } catch {}
  });

  eventSource.onerror = () => {
    dot.className = "dot warn";
    lbl.textContent = "RECONNECTING";
    setTimeout(() => {
      if (eventSource && eventSource.readyState === EventSource.CLOSED) connectSSE();
    }, 1500);
  };
}

async function refreshReceiptsAndGraphLight() {
  const [health, vis, nat] = await Promise.all([
    fetch("/health").then(r => r.json()).catch(() => null),
    fetch("/v1/visualizer/project_ns?after=0").then(r => r.json()).catch(() => null),
    fetch("/v1/native/receipts?after=0").then(r => r.json()).catch(() => null),
  ]);
  if (health) {
    state.fullSha = health.bank_sha256 || state.fullSha;
    document.getElementById("sha-pill").textContent = "SHA: " + state.fullSha.slice(0, 14) + "…";
    document.getElementById("k-receipts").textContent = health.receipt_count ?? state.receipts.length;
  }
  if (vis) {
    state.nodes = vis.nodes || state.nodes;
    state.edges = vis.edges || state.edges;
    layoutNodes();
    renderGraph();
  }
  if (nat) {
    state.receipts = nat.receipts || state.receipts;
    state.domainCounts = nat.domain_counts || state.domainCounts;
    state.latestByDomain = nat.latest_by_domain || state.latestByDomain;
    document.getElementById("k-slots").textContent = nat.n_slots ?? "0";
    document.getElementById("k-domains").textContent = (nat.domains_observed ? nat.domains_observed.length : 0) + " / 15";
    updateMathGauges();
    if (state.mode === "matrix") renderMatrix();
  }
}

async function triggerLiveCycle() {
  const btn = document.getElementById("run-cycle-btn");
  btn.disabled = true;
  btn.textContent = "Running C11 Cycle…";
  try {
    await fetch("/v1/staged/run-live-demo-suite", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ pause_seconds: 0.45 }),
    });
  } finally {
    setTimeout(() => {
      btn.disabled = false;
      btn.textContent = "Run Live 15-Domain Cycle";
    }, 1800);
  }
}

function layoutNodes() {
  const byRoom = { project: [], personal: [], task: [], unscoped: [] };
  for (const n of state.nodes) {
    const r = n.room || (String(n.subject || "").match(/\[(\w+)\//)?.[1]) || "project";
    (byRoom[r] || byRoom.project).push(n);
  }
  for (const [room, list] of Object.entries(byRoom)) {
    const anchor = ROOM_ANCHORS[room] || ROOM_ANCHORS.project;
    list.forEach((n, idx) => {
      if (state.nodePositions.has(n.id)) return;
      const ring = Math.floor(idx / 8) + 1;
      const angle = (idx % 8) * ((Math.PI * 2) / Math.min(8, Math.max(1, list.length))) + ring * 0.4;
      const rad = 32 + ring * 28;
      state.nodePositions.set(n.id, {
        x: anchor.x + Math.cos(angle) * rad,
        y: anchor.y + Math.sin(angle) * (rad * 0.72),
      });
    });
  }
}

function renderStream() {
  const container = document.getElementById("stream-list");
  const filtered = state.events.filter(e => state.domainFilter === "ALL" || e.action === state.domainFilter);
  document.getElementById("evt-count").textContent = `${filtered.length} shown`;

  if (filtered.length === 0) {
    container.innerHTML = `<div style="padding:18px; color:var(--muted);">No receipts recorded yet for this filter. Click <b>Run Live 15-Domain Cycle</b> to observe real C11 execution.</div>`;
    return;
  }

  container.innerHTML = filtered.slice(0, 120).map(ev => {
    const dom = ev.action || "UNKNOWN";
    const [fg, bg] = DOM_COLORS[dom] || ["#94a3b8", "rgba(148,163,184,0.16)"];
    const formula = ev.pipeline?.math_formula || ev.event_type || dom;
    const slotRoom = ev.pipeline?.slot_and_room || "";
    const sel = state.selectedEventSeq === ev.seq_no ? " selected" : "";
    const ts = ev.timestamp ? new Date(ev.timestamp * 1000).toLocaleTimeString() : "";
    return `
      <div class="evt-row${sel}" onclick="selectEvent(${ev.seq_no})">
        <div class="evt-top">
          <div style="display:flex; align-items:center; gap:6px;">
            <span class="mono" style="color:var(--muted); font-size:10.5px;">#${ev.seq_no}</span>
            <span class="badge mono" style="color:${fg}; background:${bg};">${esc(dom)}</span>
            <span class="mono" style="font-size:11px; font-weight:600; color:var(--fg);">${esc(ev.pipeline?.c11_kernel || ev.event_type)}</span>
          </div>
          <span class="mono" style="font-size:10px; color:var(--muted);">${esc(ts)}</span>
        </div>
        <div class="evt-formula mono">${esc(formula)}</div>
        <div class="evt-meta mono">
          <span>${esc(slotRoom)}</span>
          <span>sha:${esc(ev.pipeline?.bank_sha256 || "")}</span>
        </div>
      </div>`;
  }).join("");
}

function selectEvent(seq) {
  state.selectedEventSeq = seq;
  const ev = state.events.find(e => e.seq_no === seq);
  if (ev && ev.memory_ids && ev.memory_ids[0]) {
    state.selectedNodeId = ev.memory_ids[0];
  }
  renderStream();
  renderGraph();
  renderInspector();
}

function renderInspector() {
  const el = document.getElementById("inspector-body");
  const titleEl = document.getElementById("insp-title");
  const ev = state.events.find(e => e.seq_no === state.selectedEventSeq);
  const node = state.nodes.find(n => n.id === state.selectedNodeId);

  if (!ev && !node) {
    titleEl.textContent = "C11 Math & Provenance Inspector";
    return;
  }

  let html = "";
  if (ev) {
    titleEl.textContent = `Receipt #${ev.seq_no} · ${ev.action}`;
    const tr = ev.c11_math_trace || {};
    html += `
      <div class="insp-block">
        <div class="insp-k">C11 Mathematical Operator</div>
        <div class="mono" style="color:#fde68a; font-weight:700; font-size:12px;">${esc(ev.pipeline?.c11_kernel || ev.event_type)}</div>
        <div class="mono" style="margin-top:4px; color:#cbd5e1;">${esc(ev.pipeline?.math_formula || "")}</div>
      </div>
      <div class="insp-grid">
        <div class="kv-box"><div class="kv-label">Domain (ID)</div><div class="kv-val mono">${esc(ev.pipeline?.domain || ev.action)}</div></div>
        <div class="kv-box"><div class="kv-label">Slot / Room</div><div class="kv-val mono">${esc(ev.pipeline?.slot_and_room || "—")}</div></div>
        <div class="kv-box"><div class="kv-label">metric_a</div><div class="kv-val mono">${tr.metric_a !== undefined ? Number(tr.metric_a).toFixed(6) : "—"}</div></div>
        <div class="kv-box"><div class="kv-label">metric_b / metric_c</div><div class="kv-val mono">${tr.metric_b !== undefined ? `${Number(tr.metric_b).toFixed(4)} / ${Number(tr.metric_c).toFixed(4)}` : "—"}</div></div>
      </div>`;
  }

  if (node) {
    const uArr = node.usefulness || [];
    const furTxt = uArr.length ? `U=${Number(uArr[0].value).toFixed(4)} (N_eff=${Number(uArr[0].N_eff).toFixed(1)})` : "No FUR receipt yet";
    const heatTxt = (node.heat !== null && node.heat !== undefined) ? `H=${Number(node.heat).toFixed(4)}` : "No LADC receipt yet";
    html += `
      <div class="insp-block">
        <div class="insp-k">Weight-Resident Memory Slot</div>
        <div style="font-weight:700; margin-bottom:4px;">${esc(node.subject || node.id)}</div>
        <div style="color:#cbd5e1; line-height:1.45;">${esc(node.preview || "")}</div>
      </div>
      <div class="insp-grid">
        <div class="kv-box"><div class="kv-label">Memory Type / Room</div><div class="kv-val mono">${esc(node.memory_type || "—")} · ${esc(node.room || "—")}</div></div>
        <div class="kv-box"><div class="kv-label">Decay / Confidence</div><div class="kv-val mono">${node.decay_rate ?? "—"} / ${node.confidence ?? "—"}</div></div>
        <div class="kv-box"><div class="kv-label">Live FUR / LADC</div><div class="kv-val mono">${esc(furTxt)}<br/>${esc(heatTxt)}</div></div>
        <div class="kv-box"><div class="kv-label">Slot SHA-256</div><div class="kv-val mono">${esc((node.provenance?.slot_sha256 || "").slice(0, 24))}…</div></div>
      </div>`;
  }

  if (state.showRawJson) {
    html += `<div class="insp-block"><div class="insp-k">Raw Execution Receipt / Node JSON</div><pre class="raw-json mono">${esc(JSON.stringify({ receipt_event: ev || null, slot_node: node || null }, null, 2))}</pre></div>`;
  }
  el.innerHTML = html;
}

function renderMatrix() {
  const grid = document.getElementById("domain-grid");
  grid.innerHTML = ALL_DOMAINS.map((dom, idx) => {
    const cnt = state.domainCounts[dom] || 0;
    const last = state.latestByDomain[dom];
    const [fg, bg] = DOM_COLORS[dom] || ["#94a3b8", "rgba(148,163,184,0.16)"];
    return `
      <div class="dom-card ${cnt > 0 ? "active" : ""}">
        <div style="display:flex; justify-content:space-between; align-items:center;">
          <span class="badge mono" style="color:${fg}; background:${bg};">${idx}: ${dom}</span>
          <span class="mono" style="font-size:12px; font-weight:700; color:${cnt > 0 ? "#34d399" : "var(--muted)"};">${cnt} receipts</span>
        </div>
        <div class="mono" style="font-size:11px; color:var(--fg);">
          ${last ? `last seq #${last.seq_no} · slot=${last.slot_id}` : "No receipt in current runtime"}
        </div>
        <div class="mono" style="font-size:10.5px; color:var(--muted);">
          ${last ? `a=${Number(last.metric_a).toFixed(4)}  b=${Number(last.metric_b).toFixed(4)}  c=${Number(last.metric_c).toFixed(4)}` : "Waiting for real C11 kernel execution"}
        </div>
      </div>`;
  }).join("");
}

function renderGraph() {
  const canvas = document.getElementById("territory-canvas");
  if (!canvas || canvas.offsetParent === null) return;
  const dpr = window.devicePixelRatio || 1;
  const w = canvas.clientWidth;
  const h = canvas.clientHeight;
  if (canvas.width !== Math.floor(w * dpr) || canvas.height !== Math.floor(h * dpr)) {
    canvas.width = Math.floor(w * dpr);
    canvas.height = Math.floor(h * dpr);
  }
  const ctx = canvas.getContext("2d");
  ctx.save();
  ctx.scale(dpr, dpr);
  ctx.clearRect(0, 0, w, h);

  const q = (document.getElementById("graph-search")?.value || "").trim().toLowerCase();
  const visibleNodes = state.nodes.filter(n => {
    const r = n.room || (String(n.subject || "").match(/\[(\w+)\//)?.[1]) || "project";
    if (state.roomFilter !== "all" && r !== state.roomFilter) return false;
    if (q && !`${n.id} ${n.subject} ${n.preview}`.toLowerCase().includes(q)) return false;
    return true;
  });
  const visSet = new Set(visibleNodes.map(n => n.id));
  const visibleEdges = state.edges.filter(e => visSet.has(e.from) && visSet.has(e.to));
  document.getElementById("graph-counts").textContent = `${visibleNodes.length} nodes · ${visibleEdges.length} CSR edges`;

  ctx.translate(w / 2 + state.camera.x, h / 2 + state.camera.y);
  ctx.scale(state.camera.zoom, state.camera.zoom);

  // Draw room halos
  for (const [room, cfg] of Object.entries(ROOM_ANCHORS)) {
    if (state.roomFilter !== "all" && state.roomFilter !== room) continue;
    ctx.beginPath();
    ctx.ellipse(cfg.x, cfg.y, 130, 72, 0, 0, Math.PI * 2);
    ctx.fillStyle = cfg.color;
    ctx.fill();
    ctx.strokeStyle = "rgba(148,163,184,0.18)";
    ctx.lineWidth = 1;
    ctx.stroke();
    ctx.fillStyle = "rgba(226,232,240,0.55)";
    ctx.font = "600 10px Inter, sans-serif";
    ctx.fillText(cfg.label, cfg.x - 110, cfg.y - 52);
  }

  // Draw CSR edges
  for (const e of visibleEdges) {
    const p1 = state.nodePositions.get(e.from);
    const p2 = state.nodePositions.get(e.to);
    if (!p1 || !p2) continue;
    ctx.beginPath();
    ctx.moveTo(p1.x, p1.y);
    ctx.lineTo(p2.x, p2.y);
    ctx.strokeStyle = "rgba(34, 211, 238, 0.42)";
    ctx.lineWidth = Math.max(1, Math.min(3.5, (e.W || 0.5) * 2.2));
    ctx.stroke();
  }

  const now = performance.now();
  let needsAnim = false;
  for (const n of visibleNodes) {
    const p = state.nodePositions.get(n.id);
    if (!p) continue;
    const mtype = n.memory_type || (String(n.subject || "").split(" ")[0]) || "raw";
    const col = TYPE_COLORS[mtype] || "#60a5fa";
    const isSel = state.selectedNodeId === n.id;
    const pulseEnd = state.pulseSlots.get(n.id) || 0;
    if (pulseEnd > now) {
      needsAnim = true;
      const frac = (pulseEnd - now) / 1800;
      ctx.beginPath();
      ctx.arc(p.x, p.y, 9 + (1 - frac) * 14, 0, Math.PI * 2);
      ctx.strokeStyle = `rgba(245, 158, 11, ${frac.toFixed(2)})`;
      ctx.lineWidth = 2;
      ctx.stroke();
    }
    ctx.beginPath();
    ctx.arc(p.x, p.y, isSel ? 9 : 6.5, 0, Math.PI * 2);
    ctx.fillStyle = col;
    ctx.fill();
    ctx.lineWidth = isSel ? 2.5 : 1.2;
    ctx.strokeStyle = isSel ? "#fde68a" : "#080b12";
    ctx.stroke();

    ctx.fillStyle = isSel ? "#f8fafc" : "#cbd5e1";
    ctx.font = "500 9.5px ui-monospace, monospace";
    const shortLbl = (n.slot_id !== undefined ? `#${n.slot_id} ` : "") + String(n.preview || n.id).slice(0, 18);
    ctx.fillText(shortLbl, p.x + 10, p.y + 3);
  }
  ctx.restore();
  if (needsAnim) requestAnimationFrame(renderGraph);
}

function setupCanvasInteractions() {
  const canvas = document.getElementById("territory-canvas");
  let dragging = false, moved = false, lastX = 0, lastY = 0;
  canvas.addEventListener("mousedown", (e) => {
    dragging = true; moved = false; lastX = e.clientX; lastY = e.clientY;
  });
  window.addEventListener("mousemove", (e) => {
    if (!dragging) return;
    const dx = e.clientX - lastX, dy = e.clientY - lastY;
    if (Math.abs(dx) > 2 || Math.abs(dy) > 2) moved = true;
    state.camera.x += dx;
    state.camera.y += dy;
    lastX = e.clientX; lastY = e.clientY;
    renderGraph();
  });
  window.addEventListener("mouseup", (e) => {
    if (dragging && !moved) {
      const rect = canvas.getBoundingClientRect();
      const wx = (e.clientX - rect.left - rect.width / 2 - state.camera.x) / state.camera.zoom;
      const wy = (e.clientY - rect.top - rect.height / 2 - state.camera.y) / state.camera.zoom;
      let hit = null, bestD = 16 / state.camera.zoom;
      for (const n of state.nodes) {
        const p = state.nodePositions.get(n.id);
        if (!p) continue;
        const d = Math.hypot(wx - p.x, wy - p.y);
        if (d < bestD) { bestD = d; hit = n; }
      }
      if (hit) {
        state.selectedNodeId = hit.id;
        renderGraph();
        renderInspector();
      }
    }
    dragging = false;
  });
  canvas.addEventListener("wheel", (e) => {
    e.preventDefault();
    const factor = e.deltaY < 0 ? 1.12 : 0.89;
    state.camera.zoom = Math.max(0.35, Math.min(3.5, state.camera.zoom * factor));
    renderGraph();
  }, { passive: false });
  window.addEventListener("resize", renderGraph);
}

(async function boot() {
  setupCanvasInteractions();
  await consumeCapabilityHash();
  setMode(state.mode);
  await refreshAllData();
  connectSSE();
})();
</script>
</body>
</html>
"""


def render_modern_observer_html(initial_mode: str = "studio") -> str:
    """Return the modernized offline-ready Ember Memory Fabric Studio HTML."""
    mode = "graph" if initial_mode == "graph" else "studio"
    return _STUDIO_HTML.replace("__INITIAL_MODE_JSON__", json.dumps(mode))
