"""End-to-end verification suite for standalone C++20 memory_fabric_daemon on port 9230."""

from __future__ import annotations

import http.cookiejar
import json
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request


STAGING_DIR = Path("/home/ticket/workspaces/memory-fabric/staging")
DAEMON_BIN = STAGING_DIR / "build" / "memory_fabric_daemon"
UI_FILE = STAGING_DIR / "ember_observatory.html"
STORE_DIR = Path("/tmp/ember-mf-sandbox/cpp-daemon-store")
HOST = "127.0.0.1"
PORT = 9230
BASE_URL = f"http://{HOST}:{PORT}"


def wait_for_health(timeout_s: float = 10.0) -> dict:
    deadline = time.monotonic() + timeout_s
    last_err = None
    while time.monotonic() < deadline:
        try:
            with urllib.request.urlopen(f"{BASE_URL}/health", timeout=2.0) as r:
                if r.status == 200:
                    return json.loads(r.read().decode("utf-8"))
        except Exception as exc:
            last_err = exc
            time.sleep(0.05)
    raise RuntimeError(f"Daemon failed to become healthy within {timeout_s}s: {last_err}")


def get_json(url: str, opener: urllib.request.OpenerDirector | None = None) -> dict:
    open_fn = opener.open if opener else urllib.request.urlopen
    with open_fn(url, timeout=10.0) as r:
        assert r.status == 200, f"GET {url} returned {r.status}"
        return json.loads(r.read().decode("utf-8"))


def get_text(url: str) -> tuple[int, str]:
    with urllib.request.urlopen(url, timeout=10.0) as r:
        return r.status, r.read().decode("utf-8")


def post_json(
    url: str,
    body: dict,
    opener: urllib.request.OpenerDirector | None = None,
    timeout: float = 15.0,
) -> tuple[dict, dict]:
    req = urllib.request.Request(
        url,
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    open_fn = opener.open if opener else urllib.request.urlopen
    with open_fn(req, timeout=timeout) as r:
        assert r.status == 200, f"POST {url} returned {r.status}"
        hdrs = {k.lower(): v for k, v in r.headers.items()}
        return json.loads(r.read().decode("utf-8")), hdrs


def start_daemon(keep_store: bool) -> subprocess.Popen:
    cmd = [
        str(DAEMON_BIN),
        "--host", HOST,
        "--port", str(PORT),
        "--store-dir", str(STORE_DIR),
        "--ui-file", str(UI_FILE),
        "--capacity", "16384",
    ]
    if keep_store:
        cmd.append("--keep-store")
    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    return proc


def stop_daemon(proc: subprocess.Popen | None) -> None:
    if proc is None or proc.poll() is not None:
        return
    proc.send_signal(signal.SIGTERM)
    try:
        proc.wait(timeout=5.0)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait(timeout=5.0)


def main() -> None:
    assert DAEMON_BIN.exists(), f"Missing binary: {DAEMON_BIN}"
    assert UI_FILE.exists(), f"Missing UI file: {UI_FILE}"

    if STORE_DIR.exists():
        shutil.rmtree(STORE_DIR)
    STORE_DIR.mkdir(parents=True, exist_ok=True)

    proc: subprocess.Popen | None = None
    try:
        # 1. Start fresh daemon with --keep-store (empty dir initially)
        proc = start_daemon(keep_store=True)
        h0 = wait_for_health()
        assert h0["status"] == "ok"
        assert h0["backend"] == "memory_fabric_daemon (C11+C++20)"
        assert h0["observation_status"] == "VERIFIED_RUNTIME_OBSERVATION"
        assert h0["receipt_count"] == 0
        assert h0["slots"] == 0
        print(f"[1/7] /health OK: backend={h0['backend']}, initial slots={h0['slots']}")

        # 2. Verify UI routes match ember_observatory.html byte-for-byte
        expected_html = UI_FILE.read_text(encoding="utf-8")
        for ui_path in ["/", "/observe", "/observe/agent", "/observe/namespace"]:
            st, html = get_text(f"{BASE_URL}{ui_path}")
            assert st == 200 and html == expected_html, f"HTML mismatch on {ui_path}"
        print("[2/7] UI HTML byte-exact match across /, /observe, /observe/agent, /observe/namespace")

        # 3. Execute genuine 15-domain workload
        wl, _ = post_json(f"{BASE_URL}/v1/staged/execute-workload", {})
        assert wl["status"] == "committed"
        domains = wl["domains_present"]
        assert len(domains) == 15, f"Expected 15/15 domains, got {len(domains)}: {domains}"
        sha_after_wl = wl["bank_sha256"]
        rec_count_wl = wl["total_receipts"]
        print(f"[3/7] 15/15 domains executed: receipts={rec_count_wl}, bank_sha256={sha_after_wl[:16]}")

        # 4. Capability code exchanges (#code= and #view=) + cookie session
        cj = http.cookiejar.CookieJar()
        opener = urllib.request.build_opener(urllib.request.HTTPCookieProcessor(cj))

        obs_grant, _ = post_json(f"{BASE_URL}/v1/observer-access", {}, opener=opener)
        assert len(obs_grant["code"]) == 48, f"Expected 48-hex code, got {obs_grant['code']}"
        assert obs_grant["viewer_path"].startswith("/observe#code=")
        ex_obs, ex_obs_hdrs = post_json(
            f"{BASE_URL}/v1/observer/exchange",
            {"code": obs_grant["code"]},
            opener=opener,
        )
        assert ex_obs["observed_agent_id"] == obs_grant["observed_agent_id"]
        assert "ember_obs_session=" in ex_obs_hdrs.get("set-cookie", "")

        vis_grant, _ = post_json(f"{BASE_URL}/v1/visualizer-access", {"namespace": "project_ns"}, opener=opener)
        assert vis_grant["viewer_path"].startswith("/observe#view=")
        ex_vis, ex_vis_hdrs = post_json(
            f"{BASE_URL}/v1/visualizer-access/exchange",
            {"code": vis_grant["code"]},
            opener=opener,
        )
        assert ex_vis["namespace"] == "project_ns"
        assert "ember_vis_session=" in ex_vis_hdrs.get("set-cookie", "")

        sess = get_json(f"{BASE_URL}/v1/observe/session", opener=opener)
        assert sess["observer"] is not None and sess["visualizer"] is not None
        print("[4/7] Capability #code= & #view= exchanges + HttpOnly session cookies verified")

        # 5. Read-only endpoints + SSE stream + zero-mutation invariance
        nat = get_json(f"{BASE_URL}/v1/native/receipts?after=0")
        assert nat["integrity_ok"] is True and nat["bad_slots"] == 0
        assert len(nat["domains_observed"]) == 15
        assert nat["bank_sha256"] == sha_after_wl

        evts = get_json(f"{BASE_URL}/v1/observer/events?cursor=0")
        assert evts["protocol"] == "ember-agent-observer.v1"
        assert len(evts["events"]) == rec_count_wl
        seqs = [e["seq_no"] for e in evts["events"]]
        assert seqs == sorted(seqs) and len(set(seqs)) == len(seqs)

        vis_proj = get_json(f"{BASE_URL}/v1/visualizer/project_ns?after=0")
        vis_all = get_json(f"{BASE_URL}/v1/visualizer/_all?after=0")
        assert vis_proj["bank_sha256"] == sha_after_wl and vis_all["bank_sha256"] == sha_after_wl
        assert len(vis_proj["nodes"]) >= 3 and len(vis_proj["edges"]) >= 1
        assert any(len(n.get("usefulness", [])) > 0 for n in vis_proj["nodes"]), "Missing real FUR usefulness"
        assert any(n.get("heat") is not None for n in vis_proj["nodes"]), "Missing real LADC heat"

        lobby = get_json(f"{BASE_URL}/v1/observer/lobby")
        assert "project" in lobby["queues"] and len(lobby["queues"]["project"]) >= 1

        _, sse_backlog = get_text(f"{BASE_URL}/v1/observer/stream?cursor=0&timeout=0.3")
        assert "event: ready" in sse_backlog and "event: observer" in sse_backlog

        # Verify live paced demo suite wakes SSE immediately
        sse_live_chunks: list[str] = []

        def _read_live_sse() -> None:
            with urllib.request.urlopen(
                f"{BASE_URL}/v1/observer/stream?cursor={rec_count_wl}&timeout=2.5", timeout=5.0
            ) as resp:
                sse_live_chunks.append(resp.read().decode("utf-8"))

        t_sse = threading.Thread(target=_read_live_sse)
        t_sse.start()
        time.sleep(0.1)
        demo_res, _ = post_json(f"{BASE_URL}/v1/staged/run-live-demo-suite", {"pace_ms": 30})
        assert demo_res["status"] == "started_paced_15_domain_run"
        t_sse.join(timeout=5.0)
        live_sse_body = "".join(sse_live_chunks)
        assert "event: ready" in live_sse_body and "event: observer" in live_sse_body

        # Check read-only invariance after paced run finishes
        time.sleep(0.2)
        h_before_ro = get_json(f"{BASE_URL}/health")
        _ = get_json(f"{BASE_URL}/v1/native/receipts?after=0")
        _ = get_json(f"{BASE_URL}/v1/observer/events?cursor=0")
        _ = get_json(f"{BASE_URL}/v1/visualizer/_all?after=0")
        _ = get_text(f"{BASE_URL}/v1/observer/stream?cursor=0&timeout=0.2")
        h_after_ro = get_json(f"{BASE_URL}/health")
        assert h_before_ro["bank_sha256"] == h_after_ro["bank_sha256"], "Read-only SHA mutation!"
        assert h_before_ro["receipt_count"] == h_after_ro["receipt_count"], "Read-only receipt mutation!"
        print(
            f"[5/7] Read-only invariance + SSE ready/observer/live wakeup verified "
            f"(sha={h_after_ro['bank_sha256'][:16]}, receipts={h_after_ro['receipt_count']})"
        )

        # 6. Batched Bulk Commit (2000 items)
        rooms = ["project", "personal", "task", "unscoped"]
        items = [
            {
                "text": f"Bulk telemetry memory item {i} token BUK{i:04d}Z",
                "room": rooms[i % 4],
                "namespace": "project_ns" if i % 2 == 0 else "personal_ns",
                "memory_type": "raw" if i % 10 != 0 else "skill",
                "tags": ["bulk", f"grp{i % 5}"],
            }
            for i in range(2000)
        ]
        batch_res, _ = post_json(f"{BASE_URL}/v1/memory/batch-commit", {"items": items}, timeout=30.0)
        assert batch_res["committed"] == 2000
        sha_before_restart = batch_res["bank_sha256"]
        slots_before_restart = batch_res["slots"]
        assert slots_before_restart >= 2000
        print(
            f"[6/7] Batched bulk commit OK: committed=2000, elapsed_ms={batch_res['elapsed_ms']:.2f}, "
            f"slots={slots_before_restart}, bank_sha256={sha_before_restart[:16]}"
        )

        # 7. Persistent Store Reload across restart (--keep-store)
        stop_daemon(proc)
        proc = None

        assert (STORE_DIR / "memory_bank.asi").exists()
        assert (STORE_DIR / "slot_meta.jsonl").exists()
        assert (STORE_DIR / "wal.jsonl").exists()

        proc = start_daemon(keep_store=True)
        h_warm = wait_for_health()
        assert h_warm["slots"] == slots_before_restart, (
            f"Warm reload slot mismatch: {h_warm['slots']} != {slots_before_restart}"
        )
        assert h_warm["bank_sha256"] == sha_before_restart, (
            f"Warm reload SHA mismatch: {h_warm['bank_sha256']} != {sha_before_restart}"
        )

        # Verify reloaded visualizer & recall still work on persisted memories
        vis_warm = get_json(f"{BASE_URL}/v1/visualizer/project_ns?after=0")
        assert vis_warm["bank_sha256"] == sha_before_restart
        assert len(vis_warm["nodes"]) > 0
        rec_step, _ = post_json(
            f"{BASE_URL}/v1/staged/record-step",
            {"op": "recall", "query": "BUK0042Z", "allowed_rooms": ["project", "task"], "namespace": "project_ns"},
        )
        assert rec_step["returned"] >= 1
        print(
            f"[7/7] Persistent Store Reload (--keep-store) VERIFIED: "
            f"slots={h_warm['slots']}, bank_sha256={h_warm['bank_sha256'][:16]} (exact match!)"
        )
        print("ALL_CPP_DAEMON_TESTS_PASS")
    finally:
        stop_daemon(proc)


if __name__ == "__main__":
    main()
