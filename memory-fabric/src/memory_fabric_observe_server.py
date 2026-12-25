"""Pure-Stdlib HTTP + SSE Server wiring Layer-2 Memory Fabric to Ember's Real /observe UI.

Serves Ember's actual, unmodified frontend files directly (read-only) from
`embers-diaries/embers/api/` across `/observe`, `/observe/agent`, `/observe/namespace`,
`/status`, `/research/settings`, `/v1/observer/*`, and `/v1/visualizer*`.
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import html
import json
import sys
import tempfile
import threading
import time
import uuid
from http.cookies import SimpleCookie
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, unquote, urlparse

import numpy as np

SRC_DIR = Path(__file__).resolve().parent
MF_ROOT = SRC_DIR.parent
DEFAULT_API_DIR = MF_ROOT / "embers-diaries" / "embers" / "api"

if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from memory_fabric import MemoryRoom, MemoryType
from memory_fabric_complete import AccessLevel, CompleteMemoryFabric
from memory_fabric_observe import (
    AttemptLimited,
    EmberRealObserverBridge,
    ObservationSessionStore,
    public_payload,
    sse_frame,
)


# ---------------------------------------------------------------------------
# Read-Only Loader for Ember's Real Frontend Assets (mirrors observer_build.py)
# ---------------------------------------------------------------------------

class EmberRealAssets:
    """Loads Ember's real /observe UI assets read-only from embers-diaries/embers/api."""

    LOBBY_PANEL = (
        '<section id="lobbyView" hidden><div class="section-title">'
        '<b>Live Lobby · delegated shared task</b><span id="lobbyState">NOT CONNECTED</span>'
        '</div><div id="lobbyScope" class="notice"></div>'
        '<div class="filters" id="lobbyFilters">'
        '<input data-filter="agent_id" placeholder="Agent" aria-label="Filter agent">'
        '<input data-filter="task" placeholder="Task" aria-label="Filter task">'
        '<input data-filter="namespace" placeholder="Namespace" aria-label="Filter namespace">'
        '<select data-filter="status" aria-label="Filter status"><option value="">All statuses</option>'
        '<option>active</option><option>withdrawn</option><option>expired</option><option>closed</option></select>'
        '<select data-filter="kind" aria-label="Filter finding type"><option value="">All finding types</option>'
        '<option>finding</option><option>failure</option><option>question</option><option>outcome</option></select></div>'
        '<p class="notice">Provisional shared work, not durable verified memory. Viewing never publishes, joins or promotes.</p>'
        '<div id="lobbyItems"></div>'
        '<details><summary>Lobby transport diagnostics</summary><div id="lobbyDiagnostics"></div></details>'
        '<div id="lobbyNotice" class="notice">Open a delegated Lobby observation to see shared working memories.</div></section>'
    )
    LOBBY_STYLE = (
        "<style>#lobbyView{padding:16px;max-height:calc(100dvh - 130px);overflow:auto}"
        "#lobbyView[hidden],#observerWorkspace[hidden],#filters[hidden]{display:none}"
        ".lobby-card{padding:12px 16px;margin:8px 0;border:1px solid var(--line,#345);border-radius:10px;background:var(--panel,#15212b);overflow-wrap:anywhere}"
        ".lobby-card h3{margin:0 0 8px}.lobby-card p{margin:4px 0}.lobby-card small{display:block;opacity:.8;margin:3px 0}#lobbyState{font:inherit}"
        ".lobby-pulse{animation:lobbyPulse .8s ease-out}@keyframes lobbyPulse{from{border-color:#cab66b}to{border-color:var(--line,#345)}}"
        "body.lobby-active #researchDashboard,body.lobby-active>.activity,body.lobby-active>.metrics,body.lobby-active>.filters,body.lobby-active>.workspace,body.lobby-active>.pipeline,body.lobby-active>.layout{display:none!important}"
        "body.lobby-active #lobbyView{height:calc(100dvh - 64px);max-height:none}</style>"
    )

    def __init__(self, api_dir: Path = DEFAULT_API_DIR) -> None:
        self.api_dir = Path(api_dir)
        self.transport_bytes = (self.api_dir / "observer_transport.js").read_text(encoding="utf-8").encode("utf-8")
        self.transport_sha256 = hashlib.sha256(self.transport_bytes).hexdigest()
        self.theme = (self.api_dir / "visualizer_theme.css").read_text(encoding="utf-8")
        self.dashboard_js = (self.api_dir / "research_dashboard.js").read_text(encoding="utf-8")
        self.dashboard_css = (self.api_dir / "research_dashboard.css").read_text(encoding="utf-8")
        self.status_monitor_js = (self.api_dir / "status_monitor.js").read_text(encoding="utf-8")
        self.responsive_css = (self.api_dir / "observation_responsive.css").read_text(encoding="utf-8")
        self.lobby_observer_js = (self.api_dir / "lobby_observer.js").read_text(encoding="utf-8")
        self.shell_tpl = (self.api_dir / "observe.html").read_text(encoding="utf-8")
        self.agent_tpl = (self.api_dir / "observer.html").read_text(encoding="utf-8")
        self.ns_tpl = (self.api_dir / "visualizer.html").read_text(encoding="utf-8")
        self.status_tpl = (self.api_dir / "server_status.html").read_text(encoding="utf-8")
        self.settings_tpl = (self.api_dir / "research_settings.html").read_text(encoding="utf-8")

        self.client_version = "shared-transport-v4 / sha256:" + self.transport_sha256[:12]
        self.asset_url = "/v1/observer/transport.js?v=" + self.transport_sha256
        self.server_build = "sha256:" + hashlib.sha256(self.transport_bytes + self.dashboard_js.encode("utf-8")).hexdigest()

    def build_metadata(self) -> dict[str, Any]:
        return {
            "transport_client_version": self.client_version,
            "transport_sha256": self.transport_sha256,
            "transport_asset_url": self.asset_url,
            "server_build": self.server_build,
            "server_build_kind": "layer2-memory-fabric-observer",
            "package_version": "memory-fabric-layer2",
        }

    def headers(self) -> dict[str, str]:
        return {
            "Cache-Control": "no-store, no-cache, must-revalidate, no-transform",
            "X-Ember-Observer-Build": self.server_build,
            "X-Ember-Transport-SHA256": self.transport_sha256,
            "X-Ember-Transport-Version": self.client_version,
        }

    def _fill(self, page: str) -> str:
        label = f"Observer client: {self.client_version} · Layer-2 Memory Fabric"
        integrity = "sha256-" + base64.b64encode(bytes.fromhex(self.transport_sha256)).decode("ascii")
        return (
            page.replace("__OBSERVER_BUILD_LABEL__", html.escape(label))
            .replace("__OBSERVER_BUILD_JSON__", json.dumps(self.build_metadata()).replace("<", "\\u003c"))
            .replace("__OBSERVER_ASSET_URL__", html.escape(self.asset_url, quote=True))
            .replace("__OBSERVER_ASSET_INTEGRITY__", integrity)
            .replace("__VISUALIZER_THEME__", self.theme)
        )

    def render_shell(self) -> str:
        return self._fill(self.shell_tpl).replace("__RESEARCH_DASHBOARD__", "<script>" + self.status_monitor_js + "</script>")

    def render_agent(self) -> str:
        scripts = "<style>" + self.dashboard_css + "</style><script>" + self.dashboard_js + "</script><script>" + self.status_monitor_js + "</script><script>" + self.lobby_observer_js + "</script>"
        page = self._fill(self.agent_tpl).replace("__RESEARCH_DASHBOARD__", scripts)
        page = page.replace("</body>", '<style id="observation-responsive">' + self.responsive_css + "</style></body>", 1)
        return (
            page.replace('<button id="themeToggle"', '<button id="lobbyToggle" hidden>Live Lobby</button><button id="themeToggle"', 1)
            .replace('<div class="workspace">', '<div class="workspace" id="observerWorkspace">', 1)
            .replace('<div class="overlay" id="access">', self.LOBBY_STYLE + self.LOBBY_PANEL + '<div class="overlay" id="access">', 1)
            .replace("grant=data;", "grant=data;window.EmberLobbyObserver?.open(grant);", 1)
        )

    def render_namespace(self) -> str:
        scripts = "<style>" + self.dashboard_css + "</style><script>" + self.dashboard_js + "</script><script>" + self.status_monitor_js + "</script>"
        page = self._fill(self.ns_tpl).replace("__RESEARCH_DASHBOARD__", scripts)
        return page.replace("</body>", '<style id="observation-responsive">' + self.responsive_css + "</style></body>", 1)

    def render_status(self) -> str:
        return self.status_tpl.replace("__STATUS_MONITOR__", self.status_monitor_js)


# ---------------------------------------------------------------------------
# HTTP + SSE Server implementing Ember's exact routes & semantics
# ---------------------------------------------------------------------------

class EmberObserveServer:
    """Thread-safe HTTP/1.1 + SSE server binding Ember's real /observe UI to Layer-2."""

    def __init__(
        self,
        bridge: EmberRealObserverBridge,
        *,
        host: str = "127.0.0.1",
        port: int = 8765,
        api_dir: Path = DEFAULT_API_DIR,
        agent_tokens: dict[str, str] | None = None,
    ) -> None:
        self.bridge = bridge
        self.host = host
        self.port = port
        self.assets = EmberRealAssets(api_dir)
        self.agent_tokens = agent_tokens or {}
        self.stop_event = threading.Event()
        self._httpd = ThreadingHTTPServer((host, port), self._make_handler())
        self._httpd.daemon_threads = True
        self.port = int(self._httpd.server_address[1])
        self._thread: threading.Thread | None = None

    def start(self, *, blocking: bool = False) -> None:
        if blocking:
            try:
                self._httpd.serve_forever()
            finally:
                self.stop_event.set()
                self._httpd.server_close()
        else:
            self._thread = threading.Thread(target=self._httpd.serve_forever, daemon=True)
            self._thread.start()

    def stop(self) -> None:
        self.stop_event.set()
        self._httpd.shutdown()
        self._httpd.server_close()
        if self._thread is not None:
            self._thread.join(timeout=2.0)

    def _make_handler(self) -> type[BaseHTTPRequestHandler]:
        srv = self
        bridge = self.bridge
        assets = self.assets

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, format: str, *args: Any) -> None:
                return

            # ── Response helpers ────────────────────────────────────────
            def _send_bytes(self, code: int, body: bytes, ctype: str, extra_headers: dict[str, str] | None = None, cookies: list[str] | None = None) -> None:
                self.send_response(code)
                self.send_header("Content-Type", ctype)
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Cache-Control", "no-store")
                if extra_headers:
                    for k, v in extra_headers.items():
                        self.send_header(k, v)
                if cookies:
                    for ck in cookies:
                        self.send_header("Set-Cookie", ck)
                self.end_headers()
                self.wfile.write(body)
                self.wfile.flush()

            def _send_json(self, code: int, obj: Any, extra_headers: dict[str, str] | None = None, cookies: list[str] | None = None) -> None:
                raw = json.dumps(obj, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
                self._send_bytes(code, raw, "application/json; charset=utf-8", extra_headers, cookies)

            def _send_html(self, html_text: str, *, framed: bool = False) -> None:
                ancestors = "'self'" if framed else "'none'"
                hdrs = {
                    **assets.headers(),
                    "Referrer-Policy": "no-referrer",
                    "Content-Security-Policy": (
                        "default-src 'self'; script-src 'self' 'unsafe-inline'; style-src 'self' 'unsafe-inline'; "
                        f"connect-src 'self'; img-src 'self' data:; frame-src 'self'; frame-ancestors {ancestors}"
                    ),
                }
                self._send_bytes(200, html_text.encode("utf-8"), "text/html; charset=utf-8", hdrs)

            def _read_json_body(self) -> dict[str, Any]:
                ln = int(self.headers.get("Content-Length") or "0")
                if ln <= 0:
                    return {}
                raw = self.rfile.read(ln)
                return json.loads(raw.decode("utf-8"))

            def _cookies(self) -> dict[str, str]:
                hdr = self.headers.get("Cookie")
                if not hdr:
                    return {}
                c = SimpleCookie()
                c.load(hdr)
                return {k: v.value for k, v in c.items()}

            def _cookie_str(self, name: str, value: str, max_age: int) -> str:
                return f"{name}={value}; Path=/; Max-Age={max_age}; HttpOnly; SameSite=Lax"

            def _client_key(self) -> str:
                return self.client_address[0] if self.client_address else "local"

            # ── Auth helpers ────────────────────────────────────────────
            def _auth_observer(self) -> tuple[str | None, dict[str, Any]]:
                cookies = self._cookies()
                tok = cookies.get(ObservationSessionStore.AGENT_COOKIE)
                if tok:
                    sess = bridge.obs_sessions.resolve(tok)
                    if sess.get("kind") != "observer":
                        raise PermissionError("Invalid observer session")
                    return tok, bridge.verify_observer_id(sess["grant_id"])
                code = cookies.get("ember_observer")
                if code:
                    return code, bridge.verify_observer_code(code)
                raise PermissionError("Observer capability unavailable")

            def _auth_visualizer(self, namespace: str) -> tuple[str, dict[str, Any]]:
                aid = self.headers.get("X-Ember-Agent-Id")
                tok = self.headers.get("X-Ember-Token")
                if aid and tok and srv.agent_tokens.get(aid) == tok:
                    bridge.fabric.acl.require_read(namespace, aid)
                    return aid, {"namespace": namespace, "actor": aid, "expires_at": time.time() + 900}
                cookies = self._cookies()
                ns_tok = cookies.get(ObservationSessionStore.NS_COOKIE)
                if ns_tok:
                    sess = bridge.obs_sessions.resolve(ns_tok)
                    if sess.get("kind") != "visualizer":
                        raise PermissionError("Invalid visualizer session")
                    data = bridge.vis_access.verify_id(sess["grant_id"], namespace)
                    return data["actor"], data
                raise PermissionError("Enter an agent-created viewing code")

            # ── HTTP Routing ────────────────────────────────────────────
            def do_GET(self) -> None:
                parsed = urlparse(self.path)
                path = parsed.path
                qs = parse_qs(parsed.query)

                try:
                    if path == "/health":
                        self._send_json(200, {"status": "ok", "engine": "layer2-memory-fabric"})
                        return
                    if path == "/observe":
                        self._send_html(assets.render_shell(), framed=False)
                        return
                    if path == "/observe/agent":
                        self._send_html(assets.render_agent(), framed=True)
                        return
                    if path == "/observe/namespace":
                        self._send_html(assets.render_namespace(), framed=True)
                        return
                    if path == "/status":
                        self._send_html(assets.render_status(), framed=True)
                        return
                    if path == "/research/settings":
                        self._send_html(assets.settings_tpl, framed=False)
                        return
                    if path in ("/visualizer", "/observer"):
                        tab = "agent" if (path == "/observer" or qs.get("mode", [""])[0] == "observer") else "namespace"
                        self.send_response(307)
                        self.send_header("Location", f"/observe?tab={tab}")
                        self.send_header("Content-Length", "0")
                        self.send_header("Cache-Control", "no-store")
                        self.end_headers()
                        return
                    if path == "/v1/observer/transport.js":
                        v = qs.get("v", [None])[0]
                        if v is not None and v != assets.transport_sha256:
                            self._send_json(409, {"detail": "Observer asset version mismatch"}, assets.headers())
                            return
                        self._send_bytes(200, assets.transport_bytes, "application/javascript; charset=utf-8", assets.headers())
                        return
                    if path == "/v1/observer/build":
                        self._send_json(200, assets.build_metadata(), assets.headers())
                        return
                    if path == "/v1/observe/session":
                        obs_pub = None
                        vis_pub = None
                        try:
                            _, g = self._auth_observer()
                            obs_pub = {
                                "observer_id": g["observer_id"],
                                "authorized_observer": g["authorized_observer"],
                                "observed_agent_id": g["observed_agent_id"],
                                "scope": g["scope"],
                                "span_sessions": g["span_sessions"],
                                "expires_at": g["expires_at"],
                                "lobby_scope_id": g.get("lobby_scope_id"),
                                "remaining_seconds": max(0.0, g["expires_at"] - time.time()),
                            }
                        except PermissionError:
                            pass
                        try:
                            cookies = self._cookies()
                            ns_tok = cookies.get(ObservationSessionStore.NS_COOKIE)
                            if ns_tok:
                                sess = bridge.obs_sessions.resolve(ns_tok)
                                if sess.get("kind") == "visualizer":
                                    vdata = bridge.vis_access.verify_id(sess["grant_id"])
                                    vis_pub = {
                                        "namespace": vdata["namespace"],
                                        "expires_at": vdata["expires_at"],
                                        "scope": "visualizer:read",
                                        "remaining_seconds": max(0.0, vdata["expires_at"] - time.time()),
                                    }
                        except PermissionError:
                            pass
                        self._send_json(200, {"observer": obs_pub, "visualizer": vis_pub})
                        return

                    if path == "/v1/observer/status":
                        _, g = self._auth_observer()
                        self._send_json(200, {
                            "observed_agent_id": g["observed_agent_id"],
                            "expires_at": g["expires_at"],
                            "remaining_seconds": max(0.0, g["expires_at"] - time.time()),
                            "scope": g["scope"],
                        })
                        return

                    if path == "/v1/observer/events":
                        _, g = self._auth_observer()
                        cur = qs.get("cursor", [None])[0]
                        flt = {k: qs[k][0] for k in ("namespace", "session", "context", "memory", "event_type") if qs.get(k) and qs[k][0]}
                        self._send_json(200, bridge.observer_page(g, cursor=cur, filters=flt))
                        return

                    if path == "/v1/observer/lobby":
                        _, g = self._auth_observer()
                        sid, sess_id = g.get("lobby_scope_id"), g.get("lobby_session_id")
                        if not sid or not sess_id:
                            raise PermissionError("Lobby observation was not delegated")
                        snap = bridge.fabric.lobby_v2.observation_snapshot(sid, sess_id, g["observed_agent_id"])
                        self._send_json(200, snap)
                        return

                    if path == "/v1/observer/lobby/stream":
                        self._handle_lobby_stream(qs)
                        return

                    if path == "/v1/observer/stream":
                        self._handle_observer_stream(qs)
                        return

                    if path.startswith("/v1/visualizer-status/"):
                        ns = unquote(path[len("/v1/visualizer-status/") :])
                        _, data = self._auth_visualizer(ns)
                        self._send_json(200, {
                            "namespace": ns,
                            "expires_at": data["expires_at"],
                            "remaining_seconds": max(0.0, data["expires_at"] - time.time()),
                        })
                        return

                    if path.startswith("/v1/visualizer-tokenization/"):
                        ns = unquote(path[len("/v1/visualizer-tokenization/") :])
                        actor, _ = self._auth_visualizer(ns)
                        mem_id = qs.get("memory_id", [""])[0]
                        self._send_json(200, bridge.tokenize_preview(ns, actor, mem_id))
                        return

                    if path.startswith("/v1/visualizer-stream/"):
                        ns = unquote(path[len("/v1/visualizer-stream/") :])
                        self._handle_visualizer_stream(ns, qs)
                        return

                    if path.startswith("/v1/visualizer/"):
                        ns = unquote(path[len("/v1/visualizer/") :])
                        actor, _ = self._auth_visualizer(ns)
                        after = int(qs.get("after", ["0"])[0])
                        limit = min(200, max(1, int(qs.get("limit", ["100"])[0])))
                        req_id = qs.get("request_id", [None])[0]
                        sess_id = qs.get("session_id", [None])[0]
                        snap = bridge.visualizer_snapshot(ns, actor, after=after, limit=limit, request_id=req_id, session_id=sess_id)
                        self._send_json(200, snap)
                        return

                    self._send_json(404, {"detail": "Not found"})
                except PermissionError as exc:
                    self._send_json(403, {"detail": str(exc)})
                except (ValueError, KeyError) as exc:
                    self._send_json(400, {"detail": str(exc)})

            def do_POST(self) -> None:
                path = urlparse(self.path).path
                try:
                    body = self._read_json_body()
                    if path == "/v1/observer/exchange":
                        ckey = self._client_key()
                        bridge.obs_sessions.begin_attempt(ckey)
                        code = body.get("code")
                        try:
                            grant = bridge.verify_observer_code(code)
                        except PermissionError as err:
                            bridge.obs_sessions.note_failure(ckey)
                            raise err
                        bridge.obs_sessions.clear_failures(ckey)
                        tok = bridge.obs_sessions.issue(
                            kind="observer", grant_id=grant["observer_id"], expires_at=grant["expires_at"]
                        )
                        max_age = max(0, int(grant["expires_at"] - time.time()))
                        pub = {
                            "observer_id": grant["observer_id"],
                            "authorized_observer": grant["authorized_observer"],
                            "observed_agent_id": grant["observed_agent_id"],
                            "scope": grant["scope"],
                            "span_sessions": grant["span_sessions"],
                            "expires_at": grant["expires_at"],
                            "lobby_scope_id": grant.get("lobby_scope_id"),
                            "remaining_seconds": max(0.0, grant["expires_at"] - time.time()),
                        }
                        self._send_json(200, pub, cookies=[self._cookie_str(ObservationSessionStore.AGENT_COOKIE, tok, max_age)])
                        return

                    if path == "/v1/visualizer-access/exchange":
                        ckey = self._client_key()
                        bridge.obs_sessions.begin_attempt(ckey)
                        code = body.get("code")
                        try:
                            data = bridge.vis_access.verify(code)
                        except PermissionError as err:
                            bridge.obs_sessions.note_failure(ckey)
                            raise err
                        bridge.obs_sessions.clear_failures(ckey)
                        tok = bridge.obs_sessions.issue(
                            kind="visualizer", grant_id=data["grant_id"], expires_at=data["expires_at"], namespace=data["namespace"]
                        )
                        max_age = max(0, int(data["expires_at"] - time.time()))
                        self._send_json(
                            200,
                            {"namespace": data["namespace"], "expires_at": data["expires_at"], "scope": "visualizer:read"},
                            cookies=[self._cookie_str(ObservationSessionStore.NS_COOKIE, tok, max_age)],
                        )
                        return

                    if path == "/v1/observe/exchange":
                        code = body.get("code") if isinstance(body, dict) else None
                        if isinstance(code, str) and len(code) == 48 and all(c in "0123456789abcdef" for c in code):
                            self.path = "/v1/observer/exchange"
                        else:
                            self.path = "/v1/visualizer-access/exchange"
                        # Re-run dispatch with already-parsed body handled directly:
                        self._send_json(400, {"detail": "Use /v1/observer/exchange or /v1/visualizer-access/exchange"})
                        return

                    if path == "/v1/observer-access":
                        aid = self.headers.get("X-Ember-Agent-Id")
                        tok = self.headers.get("X-Ember-Token")
                        if not aid or srv.agent_tokens.get(aid) != tok:
                            raise PermissionError("Authenticated agent required")
                        action = body.get("action", "create")
                        if action == "revoke":
                            self._send_json(200, bridge.revoke_observer(body.get("observer_id", ""), aid))
                            return
                        res = bridge.issue_observer(
                            aid,
                            ttl_seconds=int(body.get("ttl_seconds", 3600)),
                            namespaces=body.get("namespaces"),
                            session_id=body.get("session_id"),
                            span_sessions=bool(body.get("span_sessions", True)),
                            observer_target=body.get("observer_target"),
                            lobby_scope_id=body.get("lobby_scope_id"),
                            lobby_session_id=body.get("lobby_session_id"),
                        )
                        self._send_json(200, res)
                        return

                    if path == "/v1/visualizer-access":
                        aid = self.headers.get("X-Ember-Agent-Id")
                        tok = self.headers.get("X-Ember-Token")
                        if not aid or srv.agent_tokens.get(aid) != tok:
                            raise PermissionError("Authenticated agent required")
                        action = body.get("action", "create")
                        if action == "revoke":
                            self._send_json(200, bridge.vis_access.revoke(body.get("grant_id", ""), aid))
                            return
                        res = bridge.vis_access.issue(
                            body["namespace"], aid, ttl_seconds=int(body.get("ttl_seconds", 900)), session_id=body.get("session_id")
                        )
                        self._send_json(200, res)
                        return

                    self._send_json(404, {"detail": "Not found"})
                except AttemptLimited:
                    self._send_json(429, {"detail": "Too many access code attempts"})
                except PermissionError as exc:
                    self._send_json(403, {"detail": str(exc)})
                except (ValueError, KeyError) as exc:
                    self._send_json(400, {"detail": str(exc)})

            # ── SSE Handlers ────────────────────────────────────────────
            def _begin_sse(self, protocol_hdr: str) -> str:
                stream_id = uuid.uuid4().hex
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Cache-Control", "no-store, no-cache, no-transform")
                self.send_header("Connection", "close")
                self.send_header("X-Accel-Buffering", "no")
                self.send_header("X-Ember-Stream-Id", stream_id)
                self.send_header("X-Ember-Observation-Protocol", protocol_hdr)
                self.end_headers()
                self.close_connection = True
                return stream_id

            def _write_sse(self, chunk: bytes) -> bool:
                try:
                    self.wfile.write(chunk)
                    self.wfile.flush()
                    return True
                except (BrokenPipeError, ConnectionResetError, OSError):
                    return False

            def _handle_observer_stream(self, qs: dict[str, list[str]]) -> None:
                _, grant = self._auth_observer()
                cursor = self.headers.get("Last-Event-ID") or qs.get("cursor", [None])[0]
                bridge.decode_observer_cursor(cursor, grant)
                flt = {k: qs[k][0] for k in ("namespace", "session", "context", "memory", "event_type") if qs.get(k) and qs[k][0]}
                stream_id = self._begin_sse(bridge.OBSERVER_PROTOCOL)

                tok, wake = bridge.bus.register("observer", None)
                try:
                    hello = {
                        "transport": "SSE",
                        "protocol": bridge.OBSERVER_PROTOCOL,
                        "observed_agent_id": grant["observed_agent_id"],
                        "stream_id": stream_id,
                        "expires_at": grant["expires_at"],
                        "remaining_seconds": max(0.0, grant["expires_at"] - time.time()),
                    }
                    if not self._write_sse(sse_frame("ready", hello)):
                        return
                    while not srv.stop_event.is_set():
                        try:
                            grant = bridge.verify_observer_id(grant["observer_id"])
                        except PermissionError:
                            self._write_sse(sse_frame("denied", {"reason": "authorization_ended"}))
                            return
                        wake.clear()
                        page = bridge.observer_page(grant, cursor=cursor, filters=flt, limit=20)
                        nxt = page["cursor"]
                        if page["events"] or nxt != cursor:
                            if not self._write_sse(sse_frame("observer", page, nxt)):
                                return
                            cursor = nxt
                            if page["more"]:
                                continue
                        else:
                            if not self._write_sse(b": heartbeat\n\n" + sse_frame("keepalive", {"stream_id": stream_id})):
                                return
                        wake.wait(timeout=1.0)
                finally:
                    bridge.bus.unregister("observer", None, tok)

            def _handle_visualizer_stream(self, ns: str, qs: dict[str, list[str]]) -> None:
                actor, data = self._auth_visualizer(ns)
                raw_after = self.headers.get("Last-Event-ID") or qs.get("after", ["0"])[0]
                cursor = int(raw_after)
                if cursor < 0:
                    raise ValueError("negative revision")
                stream_id = self._begin_sse(bridge.VISUALIZER_PROTOCOL)
                tok, wake = bridge.bus.register("ns", ns)
                previous: dict[str, Any] = {}
                try:
                    hello = {
                        "transport": "SSE",
                        "protocol": bridge.VISUALIZER_PROTOCOL,
                        "namespace": ns,
                        "stream_id": stream_id,
                        "expires_at": data["expires_at"],
                        "remaining_seconds": max(0.0, data["expires_at"] - time.time()),
                    }
                    if not self._write_sse(sse_frame("ready", hello)):
                        return
                    while not srv.stop_event.is_set():
                        try:
                            actor, data = self._auth_visualizer(ns)
                        except PermissionError:
                            self._write_sse(b"event: denied\ndata: {}\n\n")
                            return
                        wake.clear()
                        cur_rev = len(bridge._events_by_ns.get(ns, []))
                        if cursor > cur_rev:
                            self._write_sse(sse_frame("reset", {"reason": "cursor_ahead_of_journal"}))
                            return
                        if cur_rev > cursor:
                            current = bridge.visualizer_snapshot(ns, actor, after=cursor, limit=50)
                            if current["events"]:
                                payload = bridge.visualizer_patch(previous, current)
                                nxt = current["next_after"]
                                if not self._write_sse(sse_frame("patch", payload, nxt)):
                                    return
                                previous = current
                                cursor = nxt
                                if cursor < current["revision"]:
                                    continue
                        else:
                            if not self._write_sse(b": heartbeat\n\n" + sse_frame("keepalive", {"stream_id": stream_id})):
                                return
                        wake.wait(timeout=1.0)
                finally:
                    bridge.bus.unregister("ns", ns, tok)

            def _handle_lobby_stream(self, qs: dict[str, list[str]]) -> None:
                _, g = self._auth_observer()
                sid, sess_id = g.get("lobby_scope_id"), g.get("lobby_session_id")
                if not sid or not sess_id:
                    raise PermissionError("Lobby observation was not delegated")
                cursor = int(self.headers.get("Last-Event-ID") or qs.get("after", ["0"])[0])
                stream_id = self._begin_sse("ember-lobby-v2")
                tok, wake = bridge.bus.register("lobby", sid)
                try:
                    if not self._write_sse(sse_frame("ready", {"protocol": "ember-lobby-v2", "scope_id": sid, "stream_id": stream_id})):
                        return
                    while not srv.stop_event.is_set():
                        try:
                            g = bridge.verify_observer_id(g["observer_id"])
                            page = bridge.fabric.lobby_v2.observation(sid, sess_id, g["observed_agent_id"], after=cursor)
                        except PermissionError:
                            self._write_sse(sse_frame("denied", {"reason": "authorization_ended"}))
                            return
                        wake.clear()
                        if page["reset"]:
                            self._write_sse(sse_frame("reset", {"reason": page["reason"]}))
                            return
                        if page["events"]:
                            for ev in page["events"]:
                                ev_name = (
                                    "working_memory_changed"
                                    if ev["change"] == "changed"
                                    else "working_memory_removed"
                                    if ev["change"] == "removed"
                                    else "scope_changed"
                                )
                                if not self._write_sse(sse_frame(ev_name, ev, ev["cursor"])):
                                    return
                                cursor = ev["cursor"]
                            continue
                        if not self._write_sse(b": heartbeat\n\n"):
                            return
                        wake.wait(timeout=1.0)
                finally:
                    bridge.bus.unregister("lobby", sid, tok)

        return Handler


# ---------------------------------------------------------------------------
# Live Demo CLI (Layer-2 Memory Fabric streaming real events into /observe)
# ---------------------------------------------------------------------------

def run_live_demo(host: str, port: int) -> None:
    rng = np.random.default_rng(2026112755)
    fab = CompleteMemoryFabric(d_k=32, d_v=32)
    tmp_dir = Path(tempfile.mkdtemp(prefix="ember-layer2-observe-"))
    bridge = EmberRealObserverBridge(fab, tmp_dir)

    actor = "lila-layer2-agent"
    peer = "brain-specialist-a"
    for ns in ("research-alpha", "research-beta"):
        fab.acl.create(ns, access_level=AccessLevel.PUBLIC, owner=actor)

    sess_a = fab.sessions.start_session(namespace="research-alpha", agent_id=actor, task="layer2_study")
    sess_peer = fab.sessions.start_session(namespace="research-alpha", agent_id=peer, task="layer2_study")

    def _u() -> np.ndarray:
        v = rng.standard_normal(32)
        return v / max(float(np.linalg.norm(v)), 1e-12)

    # Seed memories, relationships, ELLA, FUR, LADC Heat (H), and Lobby V2
    k_ladc, k_pair, k_cold = _u(), _u(), _u()
    bridge.commit_write(
        "mem_ladc_law", k_ladc, np.eye(1, 32, 0)[0], namespace="research-alpha", room=MemoryRoom.PROJECT,
        memory_type=MemoryType.SKILL, subject="LADC", primary_context="mathematics",
        agent_id=actor, session_id=sess_a.session_id,
        content_text="Continuous-time LADC ODE re-excites suppressed memories when strong cues appear even at U=0.",
        tags=("ladc", "heat", "ode"),
    )
    bridge.commit_write(
        "mem_pair_guard", k_pair, np.eye(1, 32, 1)[0], namespace="research-alpha", room=MemoryRoom.PROJECT,
        memory_type=MemoryType.CONNECTIVE, subject="Pairing Matrix", primary_context="mathematics",
        agent_id=actor, session_id=sess_a.session_id,
        content_text="Pairing Matrix V1 checks outgoing 1-hop contextual edges with W > w0 without polluting direct LADC rank.",
        tags=("pairing", "matrix"), data={"derived_from": ["mem_ladc_law"]},
    )
    bridge.commit_write(
        "mem_ella_rule", _u(), np.eye(1, 32, 2)[0], namespace="research-beta", room=MemoryRoom.PROJECT,
        memory_type=MemoryType.SKILL, subject="ELLA", primary_context="experiments",
        agent_id=actor, session_id=sess_a.session_id,
        content_text="ELLA collapses correlated paraphrased evidence before log-odds verification and demands dual assessors.",
        tags=("ella", "truth"),
    )
    bridge.commit_write(
        "mem_cold_recover", k_cold, np.eye(1, 32, 3)[0], namespace="research-alpha", room=MemoryRoom.TASK,
        memory_type=MemoryType.EPISODIC, subject="Strong-Cue Recovery", primary_context="mathematics",
        agent_id=actor, session_id=sess_a.session_id,
        content_text="Cold U=0 recovery test memory restored across threshold H >= 0.40 under persistent strong cue.",
        tags=("cold", "recovery"),
    )

    fab.bank.edges.append({
        "edge_id": "edge_ladc_pair",
        "source": "mem_ladc_law",
        "target": "mem_pair_guard",
        "edge_type": "requires",
        "metadata": {"primary_context": "mathematics"},
    })

    # Seed ELLA VERIFIED + FUR U/W + LADC Heat
    bridge.record_ella_assessment(
        namespace="research-alpha", actor=actor, target_memory_id="mem_ladc_law",
        evidence=[{"id": "ev_1", "evidence_id": "e1", "reference": "https://harboria/1"}, {"id": "ev_2", "evidence_id": "e2", "reference": "https://harboria/2"}],
        assessments=[
            {"assessment_id": "a1", "evidence_id": "ev_1", "target_memory_id": "mem_ladc_law", "target_memory_version": "1", "assessor_id": "brain_1", "polarity": "SUPPORTS", "strength": "STRONG", "status": "accepted"},
            {"assessment_id": "a2", "evidence_id": "ev_2", "target_memory_id": "mem_ladc_law", "target_memory_version": "1", "assessor_id": "brain_2", "polarity": "SUPPORTS", "strength": "STRONG", "status": "accepted"},
        ],
        session_id=sess_a.session_id,
    )
    bridge.record_fur_feedback(namespace="research-alpha", actor=actor, target={"kind": "memory", "memory_ids": ["mem_ladc_law"]}, context="mathematics", feedback_type="CONTRIBUTED", session_id=sess_a.session_id)
    bridge.record_fur_feedback(namespace="research-alpha", actor=actor, target={"kind": "pair", "memory_ids": ["mem_ladc_law", "mem_pair_guard"], "relation": "requires"}, context="mathematics", feedback_type="PAIR_HELPED", session_id=sess_a.session_id)
    bridge.record_fur_feedback(namespace="research-alpha", actor=actor, target={"kind": "memory", "memory_ids": ["mem_cold_recover"]}, context="mathematics", feedback_type="MISLEADING", session_id=sess_a.session_id)
    bridge.record_research_recall(namespace="research-alpha", actor=actor, query_text="LADC Heat strong-cue recovery", context="mathematics", query_vec=k_ladc, elapsed=2.0, session_id=sess_a.session_id)
    bridge.record_fur_feedback(namespace="research-beta", actor=actor, target={"kind": "memory", "memory_ids": ["mem_ella_rule"]}, context="experiments", feedback_type="CONTRIBUTED", session_id=sess_a.session_id)

    # Seed Lobby V2 scope & post
    scope = fab.lobby_v2.create_scope(sess_a.session_id, actor, task="layer2_study", namespace="research-alpha", room="project")
    fab.lobby_v2.grant(scope["scope_id"], sess_a.session_id, actor, peer)
    lobby_item = fab.lobby_v2.submit(scope["scope_id"], sess_a.session_id, actor, {
        "client_submission_id": "demo_item_1", "share": True, "kind": "finding",
        "claim": "Layer-2 LADC ODE matches Rust reference to 1.11e-16 across 16 steps",
        "uncertainty": "observed",
    })
    fab.lobby_v2.contribute(scope["scope_id"], sess_peer.session_id, peer, lobby_item["item_id"], {
        "client_contribution_id": "demo_c1", "kind": "support", "note": "Verified on C kernel",
    })

    # Issue BOTH real Ember capability links (Agent Observer w/ baseline=0 + Live Lobby, and Namespace View)
    obs_cap = bridge.issue_observer(
        actor, ttl_seconds=3600, lobby_scope_id=scope["scope_id"], lobby_session_id=sess_a.session_id, include_existing_baseline=True
    )
    ns_cap = bridge.vis_access.issue("research-alpha", actor, ttl_seconds=3600)

    server = EmberObserveServer(bridge, host=host, port=port, agent_tokens={actor: "demo-tok"})
    base = f"http://{host}:{server.port}"
    print("=" * 78)
    print("EMBER REAL /OBSERVE SERVER BACKED BY LAYER-2 MEMORY FABRIC")
    print("=" * 78)
    print(f"Research Observer (+ Live Lobby) : {base}{obs_cap['viewer_path']}")
    print(f"Namespace Memory Observatory     : {base}{ns_cap['viewer_path']}")
    print(f"Manual Observer Code             : {obs_cap['code']}")
    print(f"Manual Namespace Code            : {ns_cap['code']}")
    print(f"Read-only State Hash Lock        : {fab.snapshot_state_hash()[:24]}...")
    print("Press Ctrl-C to stop.")
    print("=" * 78)

    # Live background ticker driving real LADC + FUR + Lobby updates so the UI pulses live
    def _pulse_loop() -> None:
        step = 0
        while not server.stop_event.is_set():
            if server.stop_event.wait(timeout=3.5):
                break
            step += 1
            try:
                if step % 3 == 1:
                    bridge.record_research_recall(
                        namespace="research-alpha", actor=actor,
                        query_text=f"Live LADC probe #{step}", context="mathematics",
                        query_vec=k_cold if step % 2 == 0 else k_ladc, elapsed=0.8, session_id=sess_a.session_id,
                    )
                elif step % 3 == 2:
                    bridge.record_fur_feedback(
                        namespace="research-beta" if step % 6 == 5 else "research-alpha",
                        actor=actor,
                        target={"kind": "memory", "memory_ids": ["mem_ella_rule" if step % 6 == 5 else "mem_ladc_law"]},
                        context="experiments" if step % 6 == 5 else "mathematics",
                        feedback_type="CONTRIBUTED",
                        session_id=sess_a.session_id,
                    )
                else:
                    fab.lobby_v2.contribute(
                        scope["scope_id"], sess_peer.session_id, peer, lobby_item["item_id"],
                        {"client_contribution_id": f"pulse_{step}", "kind": "support", "note": f"Live check #{step}"},
                    )
                    bridge.bus.notify_lobby(scope["scope_id"])
            except Exception:
                pass

    t = threading.Thread(target=_pulse_loop, daemon=True)
    t.start()
    try:
        server.start(blocking=True)
    except KeyboardInterrupt:
        server.stop()


def main() -> None:
    parser = argparse.ArgumentParser(description="Serve Ember's real /observe UI over Layer-2 Memory Fabric")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--live-demo", action="store_true", help="Seed Layer-2 demo & print live capability links")
    args = parser.parse_args()
    if args.live_demo:
        run_live_demo(args.host, args.port)
    else:
        print("Pass --live-demo to launch the interactive Layer-2 Memory Fabric observatory.")


if __name__ == "__main__":
    main()
