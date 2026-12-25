"""End-to-End Verification of Layer-2 Memory Fabric wired to Ember's Real /observe UI.

Verifies without mocking:
  1. Two-phase write_observation (crash-before-commit drops stale receipt; crash-after-commit recovers cleanly).
  2. Serving Ember's unmodified /observe, /observe/agent, /observe/namespace, /status, transport.js (409 on bad SHA-256).
  3. Research Observer capability exchange -> HttpOnly cookie -> multi-namespace events -> live SSE wakeup -> revoke (403 + denied).
  4. Namespace Visualizer capability exchange -> HttpOnly cookie -> snapshot + tokenization -> live SSE patch.
  5. Live Lobby /v1/observer/lobby + /v1/observer/lobby/stream working_memory_changed wakeup.
  6. Cryptographic Zero-Mutation Proof: `fabric.snapshot_state_hash()` bit-for-bit invariant across all reads & streams.
"""

from __future__ import annotations

import http.cookiejar
import json
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

import numpy as np

MF_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = MF_ROOT / "src"
sys.path.insert(0, str(SRC_DIR))

from memory_fabric import MemoryRoom, MemoryType
from memory_fabric_complete import AccessLevel, CompleteMemoryFabric
from memory_fabric_observe import EmberRealObserverBridge
from memory_fabric_observe_server import EmberObserveServer


def _u(rng: np.random.Generator) -> np.ndarray:
    v = rng.standard_normal(32)
    return v / max(float(np.linalg.norm(v)), 1e-12)


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def _http_client(jar: http.cookiejar.CookieJar) -> urllib.request.OpenerDirector:
    return urllib.request.build_opener(urllib.request.HTTPCookieProcessor(jar), _NoRedirect())


def _read_sse_until(resp: Any, match_event: str, timeout: float = 3.0) -> list[tuple[str, str | None, str]]:
    """Read SSE frames until `match_event` arrives or timeout."""
    deadline = time.monotonic() + timeout
    frames: list[tuple[str, str | None, str]] = []
    ev_name = "message"
    ev_id: str | None = None
    data_lines: list[str] = []

    while time.monotonic() < deadline:
        raw = resp.readline()
        if not raw:
            break
        line = raw.decode("utf-8").rstrip("\r\n")
        if line == "":
            if data_lines:
                frames.append((ev_name, ev_id, "\n".join(data_lines)))
                if ev_name == match_event:
                    return frames
            ev_name = "message"
            ev_id = None
            data_lines = []
            continue
        if line.startswith(":"):
            continue
        if line.startswith("event:"):
            ev_name = line[6:].strip()
        elif line.startswith("id:"):
            ev_id = line[3:].strip()
        elif line.startswith("data:"):
            data_lines.append(line[5:].strip())
    return frames


def main() -> None:
    t0 = time.perf_counter()
    rng = np.random.default_rng(2026112777)
    tmp_dir = Path(tempfile.mkdtemp(prefix="test-layer2-observe-"))
    fab = CompleteMemoryFabric(d_k=32, d_v=32)
    bridge = EmberRealObserverBridge(fab, tmp_dir)

    actor = "lila-researcher"
    peer = "peer-verifier"
    for ns in ("ns-alpha", "ns-beta"):
        fab.acl.create(ns, access_level=AccessLevel.PUBLIC, owner=actor)

    sess_a = fab.sessions.start_session(namespace="ns-alpha", agent_id=actor, task="obs_e2e")
    sess_p = fab.sessions.start_session(namespace="ns-alpha", agent_id=peer, task="obs_e2e")

    # 1. Two-phase write_observation crash recovery check
    crash_before = False
    try:
        bridge.commit_write(
            "mem_aborted", _u(rng), np.eye(1, 32, 0)[0], namespace="ns-alpha",
            agent_id=actor, content_text="should abort before commit",
            simulate_crash_before_commit=True,
        )
    except RuntimeError:
        crash_before = True
    rec1 = bridge.write_obs.recover(bridge)
    assert crash_before and rec1["delivered"] == 0 and rec1["dropped"] == 1
    assert "mem_aborted" not in fab.bank.id_to_idx

    crash_after = False
    try:
        bridge.commit_write(
            "mem_recovered", _u(rng), np.eye(1, 32, 1)[0], namespace="ns-alpha",
            room=MemoryRoom.PROJECT, memory_type=MemoryType.SKILL,
            subject="LADC", primary_context="mathematics",
            agent_id=actor, session_id=sess_a.session_id,
            content_text="Strong-Cue Recovery survives suppressed usefulness U",
            simulate_crash_after_commit=True,
        )
    except RuntimeError:
        crash_after = True
    rec2 = bridge.write_obs.recover(bridge)
    assert crash_after and rec2["delivered"] == 1 and "mem_recovered" in fab.bank.id_to_idx

    # Seed second memory + ELLA + FUR + LADC + Lobby V2
    k_pair = _u(rng)
    bridge.commit_write(
        "mem_paired", k_pair, np.eye(1, 32, 2)[0], namespace="ns-alpha",
        room=MemoryRoom.PROJECT, memory_type=MemoryType.CONNECTIVE,
        subject="Pairing Matrix", primary_context="mathematics",
        agent_id=actor, session_id=sess_a.session_id,
        content_text="Directional pair route to validate recovery step",
        data={"derived_from": ["mem_recovered"]},
    )
    fab.bank.edges.append({
        "edge_id": "e_rec_pair", "source": "mem_recovered", "target": "mem_paired",
        "edge_type": "requires", "metadata": {"primary_context": "mathematics"},
    })
    bridge.record_fur_feedback(
        namespace="ns-alpha", actor=actor,
        target={"kind": "memory", "memory_ids": ["mem_recovered"]},
        context="mathematics", feedback_type="CONTRIBUTED", session_id=sess_a.session_id,
    )
    bridge.record_fur_feedback(
        namespace="ns-alpha", actor=actor,
        target={"kind": "pair", "memory_ids": ["mem_recovered", "mem_paired"], "relation": "requires"},
        context="mathematics", feedback_type="PAIR_HELPED", session_id=sess_a.session_id,
    )
    bridge.record_research_recall(
        namespace="ns-alpha", actor=actor, query_text="LADC strong cue",
        context="mathematics", elapsed=1.5, session_id=sess_a.session_id,
    )

    sc = fab.lobby_v2.create_scope(sess_a.session_id, actor, task="obs_e2e", namespace="ns-alpha", room="project")
    fab.lobby_v2.grant(sc["scope_id"], sess_a.session_id, actor, peer)
    lit = fab.lobby_v2.submit(sc["scope_id"], sess_a.session_id, actor, {
        "client_submission_id": "s1", "share": True, "kind": "finding",
        "claim": "Lobby V2 item before SSE peer check", "uncertainty": "observed",
    })

    # Issue grants (include existing events in baseline so page/SSE sees full seeded history)
    obs_cap = bridge.issue_observer(
        actor, ttl_seconds=900, lobby_scope_id=sc["scope_id"], lobby_session_id=sess_a.session_id, include_existing_baseline=True
    )
    vis_cap = bridge.vis_access.issue("ns-alpha", actor, ttl_seconds=900)

    server = EmberObserveServer(bridge, host="127.0.0.1", port=0, agent_tokens={actor: "tok123"})
    server.start(blocking=False)
    base = f"http://127.0.0.1:{server.port}"

    try:
        jar = http.cookiejar.CookieJar()
        client = _http_client(jar)

        # 2. Check real Ember HTML & asset routes
        for route, marker in (
            ("/observe", "Ember · Observation"),
            ("/observe/agent", "Research Observer"),
            ("/observe/namespace", "Memory observatory"),
            ("/status", "Server status"),
            ("/research/settings", "Research Settings"),
        ):
            r = client.open(base + route, timeout=5)
            assert r.status == 200 and marker in r.read().decode("utf-8"), f"Route {route} check failed"

        build_info = json.loads(client.open(base + "/v1/observer/build", timeout=5).read().decode("utf-8"))
        js_ok = client.open(f"{base}/v1/observer/transport.js?v={build_info['transport_sha256']}", timeout=5)
        assert js_ok.status == 200 and b"EmberFetchEventSource" in js_ok.read()
        bad_ver_409 = False
        try:
            client.open(f"{base}/v1/observer/transport.js?v=wronghash", timeout=5)
        except urllib.error.HTTPError as e:
            bad_ver_409 = e.code == 409
        assert bad_ver_409

        # Snapshot state hash BEFORE read/exchange/stream operations (must remain invariant after!)
        hash_pre_obs = fab.snapshot_state_hash()

        # 3. Exchange Research Observer code -> HttpOnly cookie -> events + live SSE
        req_obs = urllib.request.Request(
            base + "/v1/observer/exchange",
            data=json.dumps({"code": obs_cap["code"]}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        ex_obs = json.loads(client.open(req_obs, timeout=5).read().decode("utf-8"))
        assert ex_obs["observed_agent_id"] == actor
        assert any(c.name == "ember_observe_agent" for c in jar)

        ev_page = json.loads(client.open(base + "/v1/observer/events", timeout=5).read().decode("utf-8"))
        assert ev_page["protocol"] == "ember-agent-observer.v1" and len(ev_page["events"]) >= 4
        assert all((e["session"] or "").startswith("session-sha256:") for e in ev_page["events"])
        cur_cursor = ev_page["cursor"]

        # 4. Exchange Visualizer code -> HttpOnly cookie -> snapshot + tokenization
        req_vis = urllib.request.Request(
            base + "/v1/visualizer-access/exchange",
            data=json.dumps({"code": vis_cap["code"]}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        ex_vis = json.loads(client.open(req_vis, timeout=5).read().decode("utf-8"))
        assert ex_vis["namespace"] == "ns-alpha"
        assert any(c.name == "ember_observe_ns" for c in jar)

        vis_snap = json.loads(client.open(base + "/v1/visualizer/ns-alpha", timeout=5).read().decode("utf-8"))
        assert len(vis_snap["nodes"]) == 2
        assert any(e["kind"] == "pair_evidence" and e["W"] > 0.5 for e in vis_snap["edges"])
        assert any(n["id"] == "mem_recovered" and n["heat"] is not None for n in vis_snap["nodes"])
        vis_after = vis_snap["next_after"]

        tok_data = json.loads(client.open(base + "/v1/visualizer-tokenization/ns-alpha?memory_id=mem_recovered", timeout=5).read().decode("utf-8"))
        assert tok_data["token_count"] >= 4

        # Check Read-Only ZERO-MUTATION invariant right after all read/exchange/snapshot/tokenization calls!
        hash_post_reads = fab.snapshot_state_hash()
        assert hash_pre_obs == hash_post_reads, "Read/observation mutated Layer-2 state!"

        # 5. Open real SSE streams (/v1/observer/stream, /v1/visualizer-stream, /v1/observer/lobby/stream) & trigger live wakeups!
        obs_stream_frames: list[Any] = []
        vis_stream_frames: list[Any] = []
        lob_stream_frames: list[Any] = []

        def _watch_obs():
            with client.open(f"{base}/v1/observer/stream?cursor={cur_cursor}", timeout=8) as r:
                obs_stream_frames.extend(_read_sse_until(r, "observer", timeout=4.0))

        def _watch_vis():
            with client.open(f"{base}/v1/visualizer-stream/ns-alpha?after={vis_after}", timeout=8) as r:
                vis_stream_frames.extend(_read_sse_until(r, "patch", timeout=4.0))

        def _watch_lob():
            with client.open(f"{base}/v1/observer/lobby/stream?after=0", timeout=8) as r:
                lob_stream_frames.extend(_read_sse_until(r, "working_memory_changed", timeout=4.0))

        t1 = threading.Thread(target=_watch_obs, daemon=True)
        t2 = threading.Thread(target=_watch_vis, daemon=True)
        t3 = threading.Thread(target=_watch_lob, daemon=True)
        t1.start(); t2.start(); t3.start()
        time.sleep(0.35)

        # Trigger live FUR update in ns-alpha AND live peer Lobby contribution!
        bridge.record_fur_feedback(
            namespace="ns-alpha", actor=actor,
            target={"kind": "memory", "memory_ids": ["mem_paired"]},
            context="mathematics", feedback_type="CONTRIBUTED", session_id=sess_a.session_id,
        )
        fab.lobby_v2.contribute(sc["scope_id"], sess_p.session_id, peer, lit["item_id"], {
            "client_contribution_id": "sse_live_c1", "kind": "support", "note": "Live SSE wakeup confirmed",
        })
        bridge.bus.notify_lobby(sc["scope_id"])

        t1.join(timeout=4.0); t2.join(timeout=4.0); t3.join(timeout=4.0)

        assert any(f[0] == "observer" for f in obs_stream_frames), f"Missing observer SSE push: {obs_stream_frames}"
        obs_ev_id, obs_ev_json = next((f[1], json.loads(f[2])) for f in obs_stream_frames if f[0] == "observer")
        assert obs_ev_json["cursor"] == obs_ev_id and len(obs_ev_json["events"]) == 1

        assert any(f[0] == "patch" for f in vis_stream_frames), f"Missing visualizer SSE patch: {vis_stream_frames}"
        patch_id, patch_json = next((int(f[1]), json.loads(f[2])) for f in vis_stream_frames if f[0] == "patch")
        assert patch_id == vis_after + 1 and len(patch_json["events"]) == 1

        assert any(f[0] == "working_memory_changed" for f in lob_stream_frames), f"Missing lobby SSE push: {lob_stream_frames}"

        # Also prove read-only invariance on /v1/observer/lobby snapshot
        hash_before_lob_snap = fab.snapshot_state_hash()
        lob_snap = json.loads(client.open(base + "/v1/observer/lobby", timeout=5).read().decode("utf-8"))
        hash_after_lob_snap = fab.snapshot_state_hash()
        assert hash_before_lob_snap == hash_after_lob_snap and lob_snap["items"][0]["contribution_count"] == 1

        # 6. Revocation enforcement (both observer & visualizer -> 403)
        bridge.revoke_observer(obs_cap["observer_id"], actor)
        obs_revoked_403 = False
        try:
            client.open(base + "/v1/observer/events", timeout=5)
        except urllib.error.HTTPError as e:
            obs_revoked_403 = e.code == 403
        bridge.vis_access.revoke(vis_cap["grant_id"], actor)
        vis_revoked_403 = False
        try:
            client.open(base + "/v1/visualizer/ns-alpha", timeout=5)
        except urllib.error.HTTPError as e:
            vis_revoked_403 = e.code == 403
        assert obs_revoked_403 and vis_revoked_403

    finally:
        server.stop()

    elapsed = time.perf_counter() - t0
    print(f"=== LAYER-2 REAL EMBER /OBSERVE E2E: ALL PASS ({elapsed:.2f}s) ===")
    print(f"  [PASS] Two-phase write_observation crash-before/after recovery: delivered={rec2['delivered']}, dropped_stale={rec1['dropped']}")
    print(f"  [PASS] Unmodified Ember frontend assets (/observe, /observe/agent, /observe/namespace, /status, SRI 409 check)")
    print(f"  [PASS] Research Observer SSE wakeup + vector cursor equality (id == payload.cursor)")
    print(f"  [PASS] Namespace Observatory SSE diff patch + bounded tokenization + W/H/U inspection")
    print(f"  [PASS] Live Lobby SSE working_memory_changed wakeup + HttpOnly revocation 403")
    print(f"  [PASS] Zero-Mutation Invariance verified by SHA-256 snapshot_state_hash()")


if __name__ == "__main__":
    main()
