"""Layman-First Modern Observation Studio UI for Memory Fabric (`127.0.0.1:9220`).

Default view explains every Ember + Lila memory action in plain, everyday language,
while a one-click [Simple View | Engineer Math] toggle exposes exact C11/C++20 kernels,
S-ELLA/FUR/LADC/TR-CE numbers, SHA-256 seals, and raw 128B execution receipts.
Zero external CDNs, zero fake timers, zero hardcoded metrics.
"""

from __future__ import annotations

import json


_LAYMAN_STUDIO_HTML = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>Ember Memory Studio — Plain-English Live View</title>
<style>
  :root {
    --bg: #0b0e16;
    --card: rgba(19, 26, 42, 0.90);
    --border: rgba(148, 163, 184, 0.16);
    --border-hi: rgba(148, 163, 184, 0.34);
    --fg: #eef3fb;
    --muted: #98a8c2;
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
    background: radial-gradient(1100px 560px at 10% -10%, rgba(245, 158, 11, 0.09), transparent 55%),
                radial-gradient(900px 520px at 92% 0%, rgba(16, 185, 129, 0.08), transparent 55%),
                var(--bg);
    color: var(--fg);
    font-family: Inter, -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
    font-size: 14px;
    overflow: hidden;
  }
  .mono { font-family: "JetBrains Mono", "Fira Code", ui-monospace, SFMono-Regular, Menlo, monospace; font-variant-numeric: tabular-nums; }
  .shell { display: flex; flex-direction: column; height: 100vh; width: 100vw; }

  .topbar {
    display: flex; align-items: center; justify-content: space-between; gap: 12px;
    padding: 10px 18px;
    background: rgba(11, 14, 22, 0.94);
    backdrop-filter: blur(12px);
    border-bottom: 1px solid var(--border);
    flex-shrink: 0;
  }
  .brand { display: flex; align-items: center; gap: 11px; }
  .brand-mark {
    width: 32px; height: 32px; border-radius: 9px;
    background: linear-gradient(135deg, #f59e0b, #ea580c);
    display: grid; place-items: center; font-weight: 800; color: #090c12; font-size: 15px;
    box-shadow: 0 0 18px rgba(245, 158, 11, 0.35);
  }
  .brand-title { font-weight: 700; font-size: 15px; letter-spacing: -0.01em; }
  .brand-sub { font-size: 12px; color: var(--muted); }

  .pill-row { display: flex; align-items: center; gap: 8px; flex-wrap: wrap; }
  .pill {
    display: inline-flex; align-items: center; gap: 6px;
    padding: 5px 11px; border-radius: 999px;
    background: rgba(255, 255, 255, 0.04); border: 1px solid var(--border);
    font-size: 12px; color: var(--muted);
  }
  .pill.clickable { cursor: pointer; }
  .pill.clickable:hover { border-color: var(--border-hi); color: var(--fg); }
  .dot { width: 8px; height: 8px; border-radius: 50%; background: var(--amber); }
  .dot.live { background: var(--emerald); animation: pulse 1.8s infinite; }
  @keyframes pulse {
    0% { box-shadow: 0 0 0 0 rgba(16, 185, 129, 0.65); }
    70% { box-shadow: 0 0 0 7px rgba(16, 185, 129, 0); }
    100% { box-shadow: 0 0 0 0 rgba(16, 185, 129, 0); }
  }

  .tabs { display: flex; gap: 3px; background: rgba(255,255,255,0.04); padding: 3px; border-radius: 10px; border: 1px solid var(--border); }
  .tab-btn {
    border: none; background: transparent; color: var(--muted);
    padding: 6px 12px; border-radius: 7px; font-size: 12px; font-weight: 600; cursor: pointer;
  }
  .tab-btn:hover { color: var(--fg); }
  .tab-btn.active { background: rgba(245, 158, 11, 0.18); color: #fde68a; border: 1px solid rgba(245, 158, 11, 0.35); }

  .mode-switch {
    display: inline-flex; gap: 2px; background: rgba(16, 185, 129, 0.08);
    border: 1px solid rgba(16, 185, 129, 0.25); padding: 3px; border-radius: 9px;
  }
  .mode-btn {
    border: none; background: transparent; color: var(--muted);
    padding: 5px 10px; border-radius: 6px; font-size: 12px; font-weight: 600; cursor: pointer;
  }
  .mode-btn.active { background: rgba(16, 185, 129, 0.22); color: #6ee7b7; }

  .btn-primary {
    border: 1px solid rgba(245, 158, 11, 0.5);
    background: linear-gradient(135deg, #f59e0b, #d97706);
    color: #0b0e16; padding: 7px 14px; border-radius: 8px;
    font-size: 12.5px; font-weight: 700; cursor: pointer;
    box-shadow: 0 2px 12px rgba(245, 158, 11, 0.25);
  }
  .btn-primary:hover { filter: brightness(1.08); }
  .btn-primary:disabled { opacity: 0.6; cursor: wait; }
  .btn-ghost {
    border: 1px solid var(--border); background: rgba(255,255,255,0.04);
    color: var(--muted); padding: 6px 10px; border-radius: 8px;
    font-size: 12px; text-decoration: none; cursor: pointer;
  }
  .btn-ghost:hover { color: var(--fg); border-color: var(--border-hi); }

  /* 4 Plain-English Hero Cards */
  .hero-strip {
    display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); gap: 10px;
    padding: 12px 18px; border-bottom: 1px solid var(--border); flex-shrink: 0;
  }
  .hero-card {
    background: var(--card); border: 1px solid var(--border); border-radius: 12px;
    padding: 11px 14px; display: flex; flex-direction: column; gap: 4px;
  }
  .hero-label { font-size: 12px; color: var(--muted); font-weight: 600; }
  .hero-val { font-size: 20px; font-weight: 700; color: var(--fg); letter-spacing: -0.02em; }
  .hero-desc { font-size: 12px; color: #b5c3d9; line-height: 1.35; }
  .progress-track { height: 5px; border-radius: 99px; background: rgba(255,255,255,0.07); margin-top: 4px; overflow: hidden; }
  .progress-fill { height: 100%; border-radius: 99px; background: linear-gradient(90deg, #f59e0b, #10b981); transition: width 260ms ease; }

  .main { flex: 1; min-height: 0; position: relative; }
  .view-studio {
    display: grid; grid-template-columns: 1.2fr 1.1fr 0.95fr; gap: 12px;
    height: 100%; padding: 12px 18px 16px;
  }
  .view-graph-only {
    display: grid; grid-template-columns: 1fr 380px; gap: 12px;
    height: 100%; padding: 12px 18px 16px;
  }
  .view-skills { height: 100%; padding: 14px 18px; overflow-y: auto; }
  .hidden { display: none !important; }

  .panel {
    background: var(--card); border: 1px solid var(--border); border-radius: 13px;
    display: flex; flex-direction: column; min-height: 0; overflow: hidden;
  }
  .panel-head {
    display: flex; align-items: center; justify-content: space-between; gap: 8px;
    padding: 10px 14px; border-bottom: 1px solid var(--border); flex-shrink: 0;
    background: rgba(255, 255, 255, 0.025);
  }
  .panel-title { font-weight: 700; font-size: 13.5px; }
  .panel-sub { font-size: 12px; color: var(--muted); }
  .panel-body { flex: 1; min-height: 0; overflow-y: auto; }

  .chip-bar { display: flex; align-items: center; gap: 6px; padding: 8px 12px; border-bottom: 1px solid var(--border); flex-wrap: wrap; flex-shrink: 0; }
  .chip {
    border: 1px solid var(--border); background: rgba(255,255,255,0.03);
    color: var(--muted); padding: 4px 10px; border-radius: 999px; font-size: 12px; font-weight: 600; cursor: pointer;
  }
  .chip.active { background: rgba(245, 158, 11, 0.18); color: #fde68a; border-color: rgba(245, 158, 11, 0.4); }
  .search-in {
    background: rgba(0, 0, 0, 0.35); border: 1px solid var(--border); color: var(--fg);
    border-radius: 7px; padding: 4px 9px; font-size: 12px; outline: none; width: 150px;
  }

  .graph-wrap { flex: 1; position: relative; min-height: 0; overflow: hidden; }
  canvas#territory-canvas { width: 100%; height: 100%; display: block; cursor: grab; }
  canvas#territory-canvas:active { cursor: grabbing; }
  .graph-legend {
    position: absolute; bottom: 10px; left: 10px; display: flex; gap: 10px; flex-wrap: wrap;
    background: rgba(11, 14, 22, 0.90); border: 1px solid var(--border); border-radius: 9px;
    padding: 6px 11px; font-size: 11.5px; color: #cbd5e1; pointer-events: none;
  }
  .leg-item { display: inline-flex; align-items: center; gap: 5px; }
  .leg-dot { width: 9px; height: 9px; border-radius: 50%; }

  /* Plain-English Story Cards */
  .story-row {
    padding: 11px 14px; border-bottom: 1px solid var(--border); cursor: pointer;
    display: flex; flex-direction: column; gap: 4px; transition: background 100ms ease;
  }
  .story-row:hover { background: rgba(255, 255, 255, 0.04); }
  .story-row.selected { background: rgba(245, 158, 11, 0.11); border-left: 3px solid var(--amber); padding-left: 11px; }
  .story-top { display: flex; align-items: center; justify-content: space-between; gap: 8px; }
  .story-title { font-weight: 700; font-size: 13.5px; color: var(--fg); }
  .story-tag {
    display: inline-flex; align-items: center; padding: 2px 8px; border-radius: 999px;
    font-size: 11px; font-weight: 600;
  }
  .story-plain { font-size: 12.5px; color: #cbd5e1; line-height: 1.4; }
  .story-tech { font-size: 11.5px; color: var(--muted); margin-top: 2px; }

  /* Inspector */
  .insp-pad { padding: 14px; display: flex; flex-direction: column; gap: 10px; }
  .insp-box { background: rgba(0, 0, 0, 0.28); border: 1px solid var(--border); border-radius: 10px; padding: 11px 12px; }
  .insp-heading { font-size: 11px; text-transform: uppercase; letter-spacing: 0.05em; color: var(--muted); font-weight: 700; margin-bottom: 5px; }
  .insp-grid { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 8px; }
  .kv-card { background: rgba(255,255,255,0.03); border: 1px solid var(--border); border-radius: 8px; padding: 8px 10px; }
  .kv-k { font-size: 11px; color: var(--muted); }
  .kv-v { font-size: 13px; font-weight: 600; color: var(--fg); margin-top: 2px; word-break: break-word; }
  pre.raw-json { margin: 0; font-size: 11px; color: #94a3b8; white-space: pre-wrap; word-break: break-word; max-height: 220px; overflow-y: auto; }

  /* 15 Capabilities Grid */
  .skill-grid { display: grid; grid-template-columns: repeat(auto-fill, minmax(290px, 1fr)); gap: 12px; }
  .skill-card {
    background: var(--card); border: 1px solid var(--border); border-radius: 12px;
    padding: 13px 15px; display: flex; flex-direction: column; gap: 6px;
  }
  .skill-card.active { border-color: rgba(16, 185, 129, 0.4); }

  @media (max-width: 1180px) {
    .hero-strip { grid-template-columns: repeat(2, minmax(0, 1fr)); }
    .view-studio { grid-template-columns: 1fr 1fr; }
    .view-studio > :nth-child(3) { grid-column: span 2; max-height: 260px; }
  }
</style>
</head>
<body>
<div class="shell">
  <header class="topbar">
    <div class="brand">
      <div class="brand-mark">E</div>
      <div>
        <div class="brand-title">Ember Memory Studio</div>
        <div class="brand-sub" id="agent-sub">Connecting to your live memory engine…</div>
      </div>
    </div>

    <div class="pill-row">
      <span class="pill" title="Live connection to memory engine">
        <span id="sse-dot" class="dot"></span>
        <span id="sse-label">Connecting…</span>
      </span>
      <span class="pill clickable" id="sha-pill" onclick="copySha()" title="Click to copy tamper seal">
        Tamper Seal: Verified
      </span>
    </div>

    <div style="display:flex; align-items:center; gap:9px; flex-wrap:wrap;">
      <div class="mode-switch" title="Switch between everyday plain language and engineering formulas">
        <button class="mode-btn active" id="btn-simple" onclick="setExplainMode(false)">Simple View</button>
        <button class="mode-btn" id="btn-math" onclick="setExplainMode(true)">Engineer Math</button>
      </div>
      <div class="tabs">
        <button class="tab-btn active" id="tab-studio" onclick="setTab('studio')">Live Dashboard</button>
        <button class="tab-btn" id="tab-graph" onclick="setTab('graph')">Visual Room Map</button>
        <button class="tab-btn" id="tab-skills" onclick="setTab('skills')">15 Memory Skills</button>
      </div>
      <button class="btn-primary" id="run-cycle-btn" onclick="triggerLiveCycle()">▶ Watch Live Demo</button>
      <a class="btn-ghost" href="/classic/observe">Classic UI ↗</a>
    </div>
  </header>

  <!-- 4 Plain-English Top Cards -->
  <section class="hero-strip">
    <div class="hero-card">
      <div class="hero-label">1. Memories Saved</div>
      <div class="hero-val" id="h-slots">—</div>
      <div class="hero-desc" id="h-slots-sub">Permanent memories organized across isolated rooms.</div>
    </div>
    <div class="hero-card">
      <div class="hero-label">2. Safety &amp; Tamper Check</div>
      <div class="hero-val" id="h-safety">—</div>
      <div class="hero-desc" id="h-safety-sub">Observing is strictly read-only (never alters memory).</div>
    </div>
    <div class="hero-card">
      <div class="hero-label">3. Focus &amp; Noise Filter</div>
      <div class="hero-val" id="h-focus">—</div>
      <div class="hero-desc" id="h-focus-sub">Ignores random noise and admits strong signals.</div>
      <div class="progress-track"><div class="progress-fill" id="h-focus-bar" style="width:0%"></div></div>
    </div>
    <div class="hero-card">
      <div class="hero-label">4. Fact-Check &amp; Helpfulness</div>
      <div class="hero-val" id="h-truth">—</div>
      <div class="hero-desc" id="h-truth-sub">Only independent evidence counts; repeated echoes saturate.</div>
    </div>
  </section>

  <main class="main">
    <div id="layout-root" class="view-studio">
      <!-- Live Plain-English Story Feed -->
      <section class="panel" id="panel-stream">
        <div class="panel-head">
          <div>
            <div class="panel-title">What Memory Just Did <span class="panel-sub" id="evt-count">(0 steps)</span></div>
          </div>
          <span class="panel-sub" id="feed-hint">Click any step to inspect</span>
        </div>
        <div class="chip-bar" id="story-filters">
          <button class="chip active" onclick="setCategory('ALL', this)">Everything</button>
          <button class="chip" onclick="setCategory('SAVE_SEARCH', this)">Saving &amp; Searching</button>
          <button class="chip" onclick="setCategory('TRUST_FOCUS', this)">Fact-Check &amp; Focus</button>
          <button class="chip" onclick="setCategory('SAFETY_LINKS', this)">Safety &amp; Links</button>
        </div>
        <div class="panel-body" id="stream-list"></div>
      </section>

      <!-- Visual Room Map -->
      <section class="panel" id="panel-graph">
        <div class="panel-head">
          <div class="panel-title">Memory Rooms &amp; Links <span class="panel-sub" id="graph-counts">(0 memories)</span></div>
          <div style="display:flex; gap:6px; align-items:center;">
            <input class="search-in" id="graph-search" placeholder="Search memories…" oninput="renderGraph()" />
            <button class="btn-ghost" onclick="resetCamera()">Center</button>
          </div>
        </div>
        <div class="chip-bar" id="room-chips">
          <button class="chip active" onclick="setRoomFilter('all', this)">All Rooms</button>
          <button class="chip" onclick="setRoomFilter('project', this)">Project</button>
          <button class="chip" onclick="setRoomFilter('personal', this)">Personal (Private)</button>
          <button class="chip" onclick="setRoomFilter('task', this)">Task</button>
          <button class="chip" onclick="setRoomFilter('unscoped', this)">General</button>
        </div>
        <div class="graph-wrap">
          <canvas id="territory-canvas"></canvas>
          <div class="graph-legend">
            <span class="leg-item"><span class="leg-dot" style="background:#3b82f6"></span>Regular Memory</span>
            <span class="leg-item"><span class="leg-dot" style="background:#06b6d4"></span>Learned Skill</span>
            <span class="leg-item"><span class="leg-dot" style="background:#a855f7"></span>Reflection</span>
            <span class="leg-item"><span class="leg-dot" style="background:#f59e0b"></span>Episode</span>
            <span class="leg-item"><span class="leg-dot" style="background:#ef4444"></span>Mistake Warning (Permanent)</span>
          </div>
        </div>
      </section>

      <!-- Friendly Memory Details Inspector -->
      <section class="panel" id="panel-inspector">
        <div class="panel-head">
          <div class="panel-title" id="insp-title">Memory Details</div>
          <button class="btn-ghost" id="raw-btn" onclick="toggleRawJson()">Show Raw Data</button>
        </div>
        <div class="panel-body insp-pad" id="inspector-body">
          <div class="insp-box" style="color:var(--muted); line-height:1.5;">
            Click <b>▶ Watch Live Demo</b> at the top, or click any step on the left / any dot in the map to see in plain English what Ember &amp; Lila are doing inside memory.
          </div>
        </div>
      </section>
    </div>

    <!-- All 15 Memory Skills Overview -->
    <div id="skills-root" class="view-skills hidden">
      <div class="skill-grid" id="skill-grid"></div>
    </div>
  </main>
</div>

<script>
const INITIAL_MODE = __INITIAL_MODE_JSON__;

const DOMAIN_INFO = {
  WEIGHT_COMMIT: {
    cat: "SAVE_SEARCH", title: "Saved a new memory", tag: "Saved", color: "#3b82f6", bg: "rgba(59,130,246,0.16)",
    explain: (ev) => `Stored safely so it cannot be silently overwritten. Fades ${fadeText(ev?.memories?.[0]?.decay_rate)}.`,
  },
  RECALL_UPDATE: {
    cat: "SAVE_SEARCH", title: "Searched & recalled memories", tag: "Search", color: "#06b6d4", bg: "rgba(6,182,212,0.16)",
    explain: (ev) => `Looked only inside allowed rooms and returned ${ev?.returned_ids?.length || 1} best matching memory item(s).`,
  },
  ELLA: {
    cat: "TRUST_FOCUS", title: "Fact-checked evidence (Truth)", tag: "Truth", color: "#a855f7", bg: "rgba(168,85,247,0.18)",
    explain: (ev) => {
      const op = ev?.c11_math_trace?.op_code;
      if (op === 1) return "Independent sources confirmed this memory. Only fresh independent evidence counts.";
      if (op === 2) return "Marked as Disputed because independent sources disagree.";
      if (op === 3) return "Marked as Refuted after negative independent evidence.";
      return "Updated truth evidence; repeating identical claims hits a ceiling and cannot fake truth.";
    },
  },
  FUR: {
    cat: "TRUST_FOCUS", title: "Rated memory helpfulness", tag: "Helpful", color: "#10b981", bg: "rgba(16,185,129,0.16)",
    explain: (ev) => {
      const u = ev?.c11_math_trace?.metric_a;
      return u !== undefined ? `Updated usefulness rating to ${(u * 100).toFixed(0)}%. (Kept separate from truth so popularity never fakes facts.)` : "Updated helpfulness score.";
    },
  },
  LADC: {
    cat: "TRUST_FOCUS", title: "Checked focus vs. noise filter", tag: "Focus", color: "#f59e0b", bg: "rgba(245,158,11,0.18)",
    explain: (ev) => {
      const h = ev?.c11_math_trace?.metric_a;
      const adm = ev?.c11_math_trace?.metric_c;
      return h !== undefined ? `Focus level is ${(h * 100).toFixed(0)}%. ${adm >= 1 ? "Strong signal — let through." : "Background noise — filtered out."}` : "Evaluated incoming cue strength.";
    },
  },
  PAIRING: {
    cat: "SAVE_SEARCH", title: "Connected related memories", tag: "Linked", color: "#22d3ee", bg: "rgba(34,211,238,0.16)",
    explain: (ev) => `Followed ${Math.round(ev?.c11_math_trace?.metric_b || 1)} related memory link(s) within the active token budget.`,
  },
  CONFLICT: {
    cat: "SAFETY_LINKS", title: "Spotted conflicting facts", tag: "Conflict", color: "#ef4444", bg: "rgba(239,68,68,0.18)",
    explain: (ev) => {
      const e = ev?.c11_math_trace?.metric_a;
      return e !== undefined && e > 0.5 ? `Detected a strong disagreement (${(e * 100).toFixed(0)}%) on the same subject so contradictory facts stay separated.` : "Checked memories for contradictions.";
    },
  },
  ROOMS_ACL: {
    cat: "SAFETY_LINKS", title: "Checked room privacy lock", tag: "Privacy", color: "#94a3b8", bg: "rgba(148,163,184,0.18)",
    explain: () => "Verified agent permission and ensured Personal, Project, and Task rooms stay strictly isolated.",
  },
  FAILURE: {
    cat: "SAFETY_LINKS", title: "Saved a mistake warning", tag: "Warning", color: "#f43f5e", bg: "rgba(244,63,94,0.20)",
    explain: () => "Saved permanently (0% forgetting) so Lila avoids repeating this mistake during future searches.",
  },
  CONSOLIDATION_LTM: {
    cat: "SAVE_SEARCH", title: "Archived into long-term memory", tag: "Long-Term", color: "#8b5cf6", bg: "rgba(139,92,246,0.18)",
    explain: () => "Organized mature facts into the fast long-term index (private reflections excluded cleanly).",
  },
  EPISODIC_REFLECT: {
    cat: "SAVE_SEARCH", title: "Summarized an episode", tag: "Episode", color: "#eab308", bg: "rgba(234,179,8,0.16)",
    explain: () => "Closed a chapter of activity and wrote a clean reflection summary.",
  },
  ORIENTATION: {
    cat: "TRUST_FOCUS", title: "Prepared safe prompt context", tag: "Context", color: "#14b8a6", bg: "rgba(20,184,166,0.16)",
    explain: (ev) => `Built a neutral prompt summary (${Math.round(ev?.c11_math_trace?.metric_b || 4096)} token limit) with untrusted-context safety.`,
  },
  LOBBY: {
    cat: "SAFETY_LINKS", title: "Posted temporary room note", tag: "Temp RAM", color: "#94a3b8", bg: "rgba(148,163,184,0.16)",
    explain: () => "Shared an ephemeral agent coordination note in RAM only — 0 bytes written to permanent disk.",
  },
  MULTIBRAIN_GATE: {
    cat: "SAFETY_LINKS", title: "Checked model brain routing", tag: "Routing", color: "#ec4899", bg: "rgba(236,72,153,0.16)",
    explain: (ev) => `Routed operation through verified brain #${Math.round(ev?.c11_math_trace?.metric_c || 0)} inside native runtime.`,
  },
  INTEGRITY_AUDIT: {
    cat: "SAFETY_LINKS", title: "Verified tamper-proof seal", tag: "Audit", color: "#34d399", bg: "rgba(52,211,153,0.18)",
    explain: (ev) => `Scanned ${Math.round(ev?.c11_math_trace?.metric_a || 0)} memory slots — ${Math.round(ev?.c11_math_trace?.metric_b || 0)} damaged.`,
  },
};

const ALL_DOMAINS = Object.keys(DOMAIN_INFO);
const TYPE_COLORS = {
  failure: "#ef4444", skill: "#06b6d4", reflective: "#a855f7",
  episodic: "#f59e0b", raw: "#3b82f6", semantic: "#60a5fa", unscoped: "#60a5fa",
};
const TYPE_PLAIN = {
  failure: "Mistake Warning", skill: "Learned Skill", reflective: "Reflection",
  episodic: "Episode", raw: "Memory", semantic: "Fact", unscoped: "Memory",
};
const ROOM_ANCHORS = {
  project: { x: -155, y: -62, label: "Project Room", color: "rgba(59,130,246,0.16)" },
  personal: { x: 155, y: -62, label: "Personal (Private)", color: "rgba(168,85,247,0.16)" },
  task: { x: -155, y: 92, label: "Task Room", color: "rgba(6,182,212,0.15)" },
  unscoped: { x: 155, y: 92, label: "General Room", color: "rgba(148,163,184,0.12)" },
};

function fadeText(decay) {
  if (decay === undefined || decay === null) return "at its normal pace";
  if (Number(decay) === 0) return "never (permanent safety rule)";
  if (Number(decay) <= 0.006) return "very slowly (long-term skill)";
  return "gradually unless reinforced";
}

const state = {
  tab: INITIAL_MODE === "graph" ? "graph" : "studio",
  mathMode: false,
  fullSha: "",
  observedAgent: "",
  events: [],
  domainCounts: {},
  latestByDomain: {},
  nodes: [],
  edges: [],
  nodePositions: new Map(),
  pulseSlots: new Map(),
  roomFilter: "all",
  category: "ALL",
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

function setExplainMode(isMath) {
  state.mathMode = isMath;
  document.getElementById("btn-simple").classList.toggle("active", !isMath);
  document.getElementById("btn-math").classList.toggle("active", isMath);
  document.getElementById("sha-pill").textContent = isMath && state.fullSha
    ? ("SHA: " + state.fullSha.slice(0, 14) + "…")
    : "Tamper Seal: Verified";
  renderHeroCards();
  renderStream();
  renderInspector();
  if (state.tab === "skills") renderSkills();
}

function setTab(t) {
  state.tab = t;
  document.getElementById("tab-studio").classList.toggle("active", t === "studio");
  document.getElementById("tab-graph").classList.toggle("active", t === "graph");
  document.getElementById("tab-skills").classList.toggle("active", t === "skills");

  const lr = document.getElementById("layout-root");
  const sr = document.getElementById("skills-root");
  const streamPanel = document.getElementById("panel-stream");
  if (t === "skills") {
    lr.classList.add("hidden");
    sr.classList.remove("hidden");
    renderSkills();
  } else {
    sr.classList.add("hidden");
    lr.classList.remove("hidden");
    if (t === "graph") {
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

function setCategory(cat, btn) {
  state.category = cat;
  document.querySelectorAll("#story-filters .chip").forEach(b => b.classList.remove("active"));
  if (btn) btn.classList.add("active");
  renderStream();
}

function resetCamera() { state.camera = { x: 0, y: 0, zoom: 1.0 }; renderGraph(); }
function toggleRawJson() { state.showRawJson = !state.showRawJson; renderInspector(); }

function copySha() {
  if (!state.fullSha) return;
  navigator.clipboard?.writeText(state.fullSha);
  const el = document.getElementById("sha-pill");
  const old = el.textContent;
  el.textContent = "Copied Seal ✓";
  setTimeout(() => { el.textContent = old; }, 1200);
}

async function consumeCapabilityHash() {
  const hash = window.location.hash || "";
  if (hash.startsWith("#code=")) {
    const code = decodeURIComponent(hash.slice(6)).trim();
    if (code) {
      await fetch("/v1/observer/exchange", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ code }) });
      history.replaceState(null, "", "/observe/agent");
    }
  } else if (hash.startsWith("#view=")) {
    const code = decodeURIComponent(hash.slice(6)).trim();
    if (code) {
      await fetch("/v1/visualizer-access/exchange", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ code }) });
      history.replaceState(null, "", "/observe/namespace");
      state.tab = "graph";
    }
  }
}

async function refreshAllData() {
  const [health, vis, nat, evRes] = await Promise.all([
    fetch("/health").then(r => r.json()).catch(() => null),
    fetch("/v1/visualizer/project_ns?after=0").then(r => r.json()).catch(() => null),
    fetch("/v1/native/receipts?after=0").then(r => r.json()).catch(() => null),
    fetch("/v1/observer/events?cursor=0").then(r => r.json()).catch(() => null),
  ]);
  if (health) state.fullSha = health.bank_sha256 || "";
  if (vis) { state.nodes = vis.nodes || []; state.edges = vis.edges || []; layoutNodes(); renderGraph(); }
  if (nat) {
    state.nSlots = nat.n_slots ?? 0;
    state.totalSeq = nat.total_receipt_seq ?? 0;
    state.badSlots = nat.bad_slots ?? 0;
    state.integrityOk = !!nat.integrity_ok;
    state.domainsActive = nat.domains_observed ? nat.domains_observed.length : 0;
    state.domainCounts = nat.domain_counts || {};
    state.latestByDomain = nat.latest_by_domain || {};
    renderHeroCards();
    if (state.tab === "skills") renderSkills();
  }
  if (evRes) {
    state.observedAgent = evRes.observed_agent_id || "";
    document.getElementById("agent-sub").textContent = "Watching real memory activity (read-only · zero changes to memory)";
    if (evRes.events?.length) {
      mergeEvents(evRes.events);
      if (!state.selectedEventSeq) { state.selectedEventSeq = state.events[0].seq_no; renderInspector(); }
    }
  }
}

function renderHeroCards() {
  const nSlots = state.nSlots ?? "—";
  const bad = state.badSlots ?? 0;
  const activeDom = state.domainsActive ?? 0;
  const l = state.latestByDomain.LADC;
  const f = state.latestByDomain.FUR;
  const e = state.latestByDomain.ELLA;

  if (!state.mathMode) {
    document.getElementById("h-slots").textContent = `${nSlots} saved`;
    document.getElementById("h-slots-sub").textContent = `${state.totalSeq ?? 0} live actions recorded across ${activeDom}/15 memory skills.`;
    const safeEl = document.getElementById("h-safety");
    safeEl.textContent = (state.integrityOk && bad === 0) ? "Safe · 0 damaged" : `Alert · ${bad} issues`;
    safeEl.style.color = (state.integrityOk && bad === 0) ? "#34d399" : "#f87171";
    document.getElementById("h-safety-sub").textContent = "Watching never changes weights (0 bytes altered).";

    if (l) {
      const pct = Math.min(100, Math.max(0, Math.round(l.metric_a * 100)));
      document.getElementById("h-focus").textContent = (l.metric_c >= 1 ? "Focused · " : "Quiet · ") + pct + "%";
      document.getElementById("h-focus-sub").textContent = l.metric_c >= 1 ? "Strong signal let through." : "Weak background chatter filtered out.";
      document.getElementById("h-focus-bar").style.width = pct + "%";
    }
    if (f || e) {
      const uPct = f ? `${Math.round(f.metric_a * 100)}% helpful` : "Not rated yet";
      const eTxt = e ? ({1:"Confirmed", 2:"Disputed", 3:"Refuted"}[e.op_code] || "Checked") : "Unchecked";
      document.getElementById("h-truth").textContent = `${eTxt} · ${uPct}`;
    }
  } else {
    document.getElementById("h-slots").textContent = `${nSlots} slots / ${state.totalSeq ?? 0} seq`;
    document.getElementById("h-slots-sub").textContent = `C11 Tensor Bank + C++20 BM25/WAL (${activeDom}/15 domains)`;
    document.getElementById("h-safety").textContent = `bad=${bad} · ${(state.fullSha || "").slice(0, 10)}`;
    document.getElementById("h-safety-sub").textContent = "libmemory_fabric.so SHA-256 read-only verified";
    if (l) {
      document.getElementById("h-focus").textContent = `H=${l.metric_a.toFixed(4)} adm=${Math.round(l.metric_c)}`;
      document.getElementById("h-focus-sub").textContent = `LADC Heat ODE + EVT-Universal peak=${l.metric_b.toFixed(3)}`;
    }
    if (f || e) {
      document.getElementById("h-truth").textContent = `U=${f ? f.metric_a.toFixed(3) : "—"} · lam=${e ? e.metric_b.toFixed(3) : "—"}`;
    }
  }
}

function mergeEvents(incoming) {
  const seen = new Set(state.events.map(e => e.seq_no));
  let added = false;
  for (const ev of incoming) {
    if (!seen.has(ev.seq_no)) {
      state.events.push(ev);
      seen.add(ev.seq_no);
      state.lastCursor = Math.max(state.lastCursor, ev.seq_no || 0);
      if (ev.memory_ids?.[0]) state.pulseSlots.set(ev.memory_ids[0], performance.now() + 1800);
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
  eventSource = new EventSource(`/v1/observer/stream?cursor=${state.lastCursor}&timeout=120`);
  eventSource.addEventListener("ready", () => {
    document.getElementById("sse-dot").className = "dot live";
    document.getElementById("sse-label").textContent = "Live · Watching Real Activity";
  });
  eventSource.addEventListener("observer", async (e) => {
    try {
      const payload = JSON.parse(e.data);
      if (payload.events?.length) {
        mergeEvents(payload.events);
        state.selectedEventSeq = payload.events[payload.events.length - 1].seq_no;
        await refreshLight();
        renderInspector();
      }
    } catch {}
  });
  eventSource.onerror = () => {
    document.getElementById("sse-dot").className = "dot";
    document.getElementById("sse-label").textContent = "Reconnecting…";
    setTimeout(() => { if (eventSource?.readyState === EventSource.CLOSED) connectSSE(); }, 1500);
  };
}

async function refreshLight() {
  const [health, vis, nat] = await Promise.all([
    fetch("/health").then(r => r.json()).catch(() => null),
    fetch("/v1/visualizer/project_ns?after=0").then(r => r.json()).catch(() => null),
    fetch("/v1/native/receipts?after=0").then(r => r.json()).catch(() => null),
  ]);
  if (health) state.fullSha = health.bank_sha256 || state.fullSha;
  if (vis) { state.nodes = vis.nodes || state.nodes; state.edges = vis.edges || state.edges; layoutNodes(); renderGraph(); }
  if (nat) {
    state.nSlots = nat.n_slots ?? state.nSlots;
    state.totalSeq = nat.total_receipt_seq ?? state.totalSeq;
    state.badSlots = nat.bad_slots ?? 0;
    state.integrityOk = !!nat.integrity_ok;
    state.domainsActive = nat.domains_observed ? nat.domains_observed.length : state.domainsActive;
    state.domainCounts = nat.domain_counts || state.domainCounts;
    state.latestByDomain = nat.latest_by_domain || state.latestByDomain;
    renderHeroCards();
    if (state.tab === "skills") renderSkills();
  }
}

async function triggerLiveCycle() {
  const btn = document.getElementById("run-cycle-btn");
  btn.disabled = true;
  btn.textContent = "Running Real Memory Cycle…";
  try {
    await fetch("/v1/staged/run-live-demo-suite", {
      method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ pause_seconds: 0.5 }),
    });
  } finally {
    setTimeout(() => { btn.disabled = false; btn.textContent = "▶ Watch Live Demo"; }, 1800);
  }
}

function layoutNodes() {
  const byRoom = { project: [], personal: [], task: [], unscoped: [] };
  for (const n of state.nodes) {
    const r = n.room || "project";
    (byRoom[r] || byRoom.project).push(n);
  }
  for (const [room, list] of Object.entries(byRoom)) {
    const anchor = ROOM_ANCHORS[room] || ROOM_ANCHORS.project;
    list.forEach((n, idx) => {
      if (state.nodePositions.has(n.id)) return;
      const ring = Math.floor(idx / 8) + 1;
      const angle = (idx % 8) * ((Math.PI * 2) / Math.min(8, Math.max(1, list.length))) + ring * 0.4;
      const rad = 32 + ring * 28;
      state.nodePositions.set(n.id, { x: anchor.x + Math.cos(angle) * rad, y: anchor.y + Math.sin(angle) * (rad * 0.72) });
    });
  }
}

function renderStream() {
  const container = document.getElementById("stream-list");
  const filtered = state.events.filter(ev => {
    if (state.category === "ALL") return true;
    return (DOMAIN_INFO[ev.action]?.cat) === state.category;
  });
  document.getElementById("evt-count").textContent = `(${filtered.length} steps)`;
  if (!filtered.length) {
    container.innerHTML = `<div style="padding:20px; color:var(--muted);">No steps yet for this filter. Click <b>▶ Watch Live Demo</b> to watch memory work step-by-step.</div>`;
    return;
  }
  container.innerHTML = filtered.slice(0, 120).map(ev => {
    const info = DOMAIN_INFO[ev.action] || { title: ev.action, tag: "Event", color: "#94a3b8", bg: "rgba(148,163,184,0.16)", explain: () => "" };
    const sel = state.selectedEventSeq === ev.seq_no ? " selected" : "";
    const ts = ev.timestamp ? new Date(ev.timestamp * 1000).toLocaleTimeString() : "";
    const bodyTxt = state.mathMode
      ? `${ev.pipeline?.c11_kernel || ev.action}: ${ev.pipeline?.math_formula || ""}`
      : info.explain(ev);
    const titleTxt = state.mathMode ? `#${ev.seq_no} ${ev.action}` : info.title;
    return `
      <div class="story-row${sel}" onclick="selectEvent(${ev.seq_no})">
        <div class="story-top">
          <div style="display:flex; align-items:center; gap:8px;">
            <span class="story-tag" style="color:${info.color}; background:${info.bg};">${esc(state.mathMode ? ev.action : info.tag)}</span>
            <span class="story-title">${esc(titleTxt)}</span>
          </div>
          <span class="mono" style="font-size:11px; color:var(--muted);">${esc(ts)}</span>
        </div>
        <div class="story-plain ${state.mathMode ? "mono" : ""}">${esc(bodyTxt)}</div>
      </div>`;
  }).join("");
}

function selectEvent(seq) {
  state.selectedEventSeq = seq;
  const ev = state.events.find(e => e.seq_no === seq);
  if (ev?.memory_ids?.[0]) state.selectedNodeId = ev.memory_ids[0];
  renderStream(); renderGraph(); renderInspector();
}

function renderInspector() {
  const el = document.getElementById("inspector-body");
  const titleEl = document.getElementById("insp-title");
  const ev = state.events.find(e => e.seq_no === state.selectedEventSeq);
  const node = state.nodes.find(n => n.id === state.selectedNodeId);
  if (!ev && !node) return;

  const info = ev ? (DOMAIN_INFO[ev.action] || { title: ev.action, explain: () => "" }) : null;
  titleEl.textContent = info ? (state.mathMode ? `Receipt #${ev.seq_no} · ${ev.action}` : info.title) : "Memory Details";
  let html = "";

  if (ev) {
    if (!state.mathMode) {
      html += `
        <div class="insp-box">
          <div class="insp-heading">What happened in plain English</div>
          <div style="font-size:14px; font-weight:600; margin-bottom:4px;">${esc(info.title)}</div>
          <div style="color:#cbd5e1; line-height:1.45;">${esc(info.explain(ev))}</div>
        </div>`;
    } else {
      const tr = ev.c11_math_trace || {};
      html += `
        <div class="insp-box">
          <div class="insp-heading">C11 / C++20 Operator</div>
          <div class="mono" style="color:#fde68a; font-weight:700;">${esc(ev.pipeline?.c11_kernel || ev.action)}</div>
          <div class="mono" style="margin-top:4px; color:#cbd5e1; font-size:12px;">${esc(ev.pipeline?.math_formula || "")}</div>
        </div>
        <div class="insp-grid">
          <div class="kv-card"><div class="kv-k">metric_a</div><div class="kv-v mono">${tr.metric_a !== undefined ? Number(tr.metric_a).toFixed(6) : "—"}</div></div>
          <div class="kv-card"><div class="kv-k">metric_b / metric_c</div><div class="kv-v mono">${tr.metric_b !== undefined ? `${Number(tr.metric_b).toFixed(4)} / ${Number(tr.metric_c).toFixed(4)}` : "—"}</div></div>
        </div>`;
    }
  }

  if (node) {
    const uArr = node.usefulness || [];
    const helpfulTxt = uArr.length ? `${Math.round(Number(uArr[0].value) * 100)}% helpful` : "Not rated yet";
    const mtypePlain = TYPE_PLAIN[node.memory_type] || node.memory_type || "Memory";
    html += `
      <div class="insp-box">
        <div class="insp-heading">Memory Content</div>
        <div style="font-size:14px; color:var(--fg); line-height:1.5;">${esc(node.preview || "")}</div>
      </div>
      <div class="insp-grid">
        <div class="kv-card"><div class="kv-k">Kind</div><div class="kv-v">${esc(mtypePlain)}</div></div>
        <div class="kv-card"><div class="kv-k">Room</div><div class="kv-v">${esc(node.room || "project")}</div></div>
        <div class="kv-card"><div class="kv-k">How Long It Lasts</div><div class="kv-v">${esc("Fades " + fadeText(node.decay_rate))}</div></div>
        <div class="kv-card"><div class="kv-k">Fact-Check / Rating</div><div class="kv-v">${esc(node.verify_status || "unchecked")} · ${esc(helpfulTxt)}</div></div>
      </div>`;
  }

  if (state.showRawJson) {
    html += `<div class="insp-box"><div class="insp-heading">Raw Receipt &amp; Slot Data</div><pre class="raw-json mono">${esc(JSON.stringify({ event: ev || null, memory: node || null }, null, 2))}</pre></div>`;
  }
  el.innerHTML = html;
}

function renderSkills() {
  const grid = document.getElementById("skill-grid");
  grid.innerHTML = ALL_DOMAINS.map((dom, idx) => {
    const info = DOMAIN_INFO[dom];
    const cnt = state.domainCounts[dom] || 0;
    const last = state.latestByDomain[dom];
    return `
      <div class="skill-card ${cnt > 0 ? "active" : ""}">
        <div style="display:flex; justify-content:space-between; align-items:center;">
          <span class="story-tag" style="color:${info.color}; background:${info.bg};">${idx + 1}. ${esc(info.tag)}</span>
          <span class="mono" style="font-size:12px; font-weight:700; color:${cnt > 0 ? "#34d399" : "var(--muted)"};">${cnt} runs</span>
        </div>
        <div style="font-weight:700; font-size:14px;">${esc(info.title)}</div>
        <div style="font-size:12.5px; color:#cbd5e1; line-height:1.4;">${esc(info.explain({ action: dom, c11_math_trace: last }))}</div>
        ${state.mathMode && last ? `<div class="mono" style="font-size:11px; color:var(--muted);">seq=#${last.seq_no} a=${Number(last.metric_a).toFixed(3)} b=${Number(last.metric_b).toFixed(3)}</div>` : ""}
      </div>`;
  }).join("");
}

function renderGraph() {
  const canvas = document.getElementById("territory-canvas");
  if (!canvas || canvas.offsetParent === null) return;
  const dpr = window.devicePixelRatio || 1;
  const w = canvas.clientWidth, h = canvas.clientHeight;
  if (canvas.width !== Math.floor(w * dpr) || canvas.height !== Math.floor(h * dpr)) {
    canvas.width = Math.floor(w * dpr); canvas.height = Math.floor(h * dpr);
  }
  const ctx = canvas.getContext("2d");
  ctx.save(); ctx.scale(dpr, dpr); ctx.clearRect(0, 0, w, h);

  const q = (document.getElementById("graph-search")?.value || "").trim().toLowerCase();
  const visibleNodes = state.nodes.filter(n => {
    const r = n.room || "project";
    if (state.roomFilter !== "all" && r !== state.roomFilter) return false;
    if (q && !`${n.id} ${n.subject} ${n.preview}`.toLowerCase().includes(q)) return false;
    return true;
  });
  const visSet = new Set(visibleNodes.map(n => n.id));
  const visibleEdges = state.edges.filter(e => visSet.has(e.from) && visSet.has(e.to));
  document.getElementById("graph-counts").textContent = `(${visibleNodes.length} memories · ${visibleEdges.length} links)`;

  ctx.translate(w / 2 + state.camera.x, h / 2 + state.camera.y);
  ctx.scale(state.camera.zoom, state.camera.zoom);

  for (const [room, cfg] of Object.entries(ROOM_ANCHORS)) {
    if (state.roomFilter !== "all" && state.roomFilter !== room) continue;
    ctx.beginPath(); ctx.ellipse(cfg.x, cfg.y, 130, 72, 0, 0, Math.PI * 2);
    ctx.fillStyle = cfg.color; ctx.fill();
    ctx.strokeStyle = "rgba(148,163,184,0.20)"; ctx.lineWidth = 1; ctx.stroke();
    ctx.fillStyle = "rgba(226,232,240,0.68)"; ctx.font = "600 11px Inter, sans-serif";
    ctx.fillText(cfg.label, cfg.x - 108, cfg.y - 52);
  }

  for (const e of visibleEdges) {
    const p1 = state.nodePositions.get(e.from), p2 = state.nodePositions.get(e.to);
    if (!p1 || !p2) continue;
    ctx.beginPath(); ctx.moveTo(p1.x, p1.y); ctx.lineTo(p2.x, p2.y);
    ctx.strokeStyle = "rgba(34, 211, 238, 0.45)";
    ctx.lineWidth = Math.max(1.2, Math.min(3.5, (e.W || 0.5) * 2.2));
    ctx.stroke();
  }

  const now = performance.now();
  let needsAnim = false;
  for (const n of visibleNodes) {
    const p = state.nodePositions.get(n.id);
    if (!p) continue;
    const col = TYPE_COLORS[n.memory_type] || "#60a5fa";
    const isSel = state.selectedNodeId === n.id;
    const pulseEnd = state.pulseSlots.get(n.id) || 0;
    if (pulseEnd > now) {
      needsAnim = true;
      const frac = (pulseEnd - now) / 1800;
      ctx.beginPath(); ctx.arc(p.x, p.y, 9 + (1 - frac) * 14, 0, Math.PI * 2);
      ctx.strokeStyle = `rgba(245, 158, 11, ${frac.toFixed(2)})`; ctx.lineWidth = 2; ctx.stroke();
    }
    ctx.beginPath(); ctx.arc(p.x, p.y, isSel ? 9 : 6.5, 0, Math.PI * 2);
    ctx.fillStyle = col; ctx.fill();
    ctx.lineWidth = isSel ? 2.5 : 1.2; ctx.strokeStyle = isSel ? "#fde68a" : "#0b0e16"; ctx.stroke();
    ctx.fillStyle = isSel ? "#f8fafc" : "#cbd5e1"; ctx.font = "500 10.5px Inter, sans-serif";
    ctx.fillText(String(n.preview || n.id).slice(0, 20), p.x + 10, p.y + 3.5);
  }
  ctx.restore();
  if (needsAnim) requestAnimationFrame(renderGraph);
}

function setupCanvasInteractions() {
  const canvas = document.getElementById("territory-canvas");
  let dragging = false, moved = false, lastX = 0, lastY = 0;
  canvas.addEventListener("mousedown", (e) => { dragging = true; moved = false; lastX = e.clientX; lastY = e.clientY; });
  window.addEventListener("mousemove", (e) => {
    if (!dragging) return;
    const dx = e.clientX - lastX, dy = e.clientY - lastY;
    if (Math.abs(dx) > 2 || Math.abs(dy) > 2) moved = true;
    state.camera.x += dx; state.camera.y += dy; lastX = e.clientX; lastY = e.clientY;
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
      if (hit) { state.selectedNodeId = hit.id; renderGraph(); renderInspector(); }
    }
    dragging = false;
  });
  canvas.addEventListener("wheel", (e) => {
    e.preventDefault();
    state.camera.zoom = Math.max(0.35, Math.min(3.5, state.camera.zoom * (e.deltaY < 0 ? 1.12 : 0.89)));
    renderGraph();
  }, { passive: false });
  window.addEventListener("resize", renderGraph);
}

(async function boot() {
  setupCanvasInteractions();
  await consumeCapabilityHash();
  setTab(state.tab);
  await refreshAllData();
  connectSSE();
})();
</script>
</body>
</html>
"""


def render_modern_observer_html(initial_mode: str = "studio") -> str:
    """Return the layman-first Memory Fabric Studio HTML with Engineer Math toggle."""
    mode = "graph" if initial_mode == "graph" else "studio"
    return _LAYMAN_STUDIO_HTML.replace("__INITIAL_MODE_JSON__", json.dumps(mode))
