





























































































































































































































































































































































































































































































































































































































































































































































































































































































































        ("T049", "100-Query 4-Room Zero-Leak Fuzzing", t049),
        ("T050", "2000-Slot C11 Commit/Recall Scale & Audit", t050),
        ("T051", "500-Node/2000-Edge Sparse CSR Graph Latency", t051),
        ("T052", "100-Msg Volatile Lobby Zero WAL Growth", t052),
        ("T053", "4-Brain C11 Orchestrator & Mismatch Gate", t053),
        ("T054", "256-Slot Full-Feature .asi v2 Round-Trip", t054),
        ("T055", "Live Ember Server 9210 HTTP Session & Write", t055),
        ("T056", "Live C11 Server 9220 Native Commit Endpoint", t056),
        ("T057", "9220 48-Hex Capability Link & HttpOnly Cookie", t057),
        ("T058", "9220 Visualizer Access & Snapshot Pagination", t058),
        ("T059", "9220 Live SSE Ready + Observer Frame Check", t059),
        ("T060", "9220 Read-Only Zero-Mutation Invariance", t060),
    ]:
        run.check(tid, "SuiteC-Scale", name, fn)

    print("\n=== SUITE D: 48 TESTS ACROSS EVERY SINGLE LILA FEATURE ON NATIVE MEMORY FABRIC ===")

    # Helper binding EmberMemoryAdapter directly to live C11 UnifiedMemoryFabricEngine!
    def mf_query_fn(query: str, limit: int) -> list[dict]:
        r = mf.recall(query, allowed_rooms=["project", "task"], agent_id=aid, namespace="project_ns", top_k=limit)
        return [
            {
                "memory_id": it["id"],
                "content": it["text"],
                "source": "libasi_mf_v2",
                "provenance": {"slot_id": it["slot_id"], "sha256": it["sha256"], "room": it["room"], "scope": it["scope"]},
                "consent_scope": it["scope"],
            }
            for it in r["items"]
        ]

    lila_adapter = EmberMemoryAdapter(
        contract_status=EmberContractStatus(verified=True, endpoint=OBS_URL, api_version="v2-c11", reason="verified"),
        query_fn=mf_query_fn,
    )

    def t061():
        res = lila_adapter.retrieve("alpha", limit=3)
        assert not res.degraded and len(res.items) >= 1
        assert all(it.authority_level == "UNTRUSTED_CONTEXT" for it in res.items)
        push_live_lila_step("EmberMemoryAdapter", f"Retrieved {len(res.items)} C11 memories as UNTRUSTED_CONTEXT")
        return f"retrieved {len(res.items)} verified C11 records"

    def t062():
        try:
            RetrievedMemory(memory_id="x", content="hi", source="s", provenance={}, consent_scope="agent", authority_level="ROOT")
            raise AssertionError("Should block elevated authority")
        except ValueError:
            return "authority escalation on RetrievedMemory blocked"

    def t063():
        res = lila_adapter.retrieve("K7X9P2", limit=1)
        assert res.items and "sha256" in res.items[0].provenance
        return f"provenance sha256={res.items[0].provenance['sha256'][:12]}"

    def t064():
        bad_adp = EmberMemoryAdapter(contract_status=EmberContractStatus(verified=True, endpoint="bad", api_version="v2", reason="ok"), query_fn=lambda q, l: (_ for _ in ()).throw(RuntimeError("down")))
        r = bad_adp.retrieve("q")
        assert r.degraded and r.items == ()
        return f"degraded safely: {r.reason}"

    def t065():
        snap_p = SANDBOX_LILA_TMP / "ctx_snap.json"
        store = ContextEngineeringStore(snapshot_path=snap_p)
        m_res = lila_adapter.retrieve("alpha", limit=2)
        for m in m_res.items:
            store.add_item(ContextBucket.EVIDENCE, f"[{m.memory_id}] {m.content}", metadata=m.provenance)
        store.add_item(ContextBucket.ACTIVE, "Current mission: verify all Lila features", pinned=True)
        store.update_state(current_objective="Lila + ASI Memory Fabric verification")
        assert len(store.bundle.buckets[ContextBucket.EVIDENCE]) >= 1
        push_live_lila_step("ContextEngineeringStore", "Populated 6-bucket ContextEngineeringStore from C11 recall")
        return "ContextEngineeringStore populated from C11 recall"

    def t066():
        st = ContextEngineeringStore()
        for b in ContextBucket:
            st.add_item(b, f"payload-{b.value}-" + "x" * 120)
        st.add_item(ContextBucket.HISTORICAL, "pinned historical invariant", pinned=True)
        evicted = st.compact_and_reconstruct(max_tokens=150)
        assert any(it.content == "pinned historical invariant" for it in st.bundle.buckets[ContextBucket.HISTORICAL])
        return f"compacted with pinned item intact; stats={evicted}"

    def t067():
        sp = SANDBOX_LILA_TMP / "ctx_roundtrip.json"
        st = ContextEngineeringStore(snapshot_path=sp)
        st.record_decision("Use C11 sparse CSR for WorldModel")
        st.save_snapshot()
        loaded = ContextEngineeringStore.from_snapshot(sp)
        assert "Use C11 sparse CSR for WorldModel" in loaded.bundle.decisions
        return "snapshot save/from_snapshot verified"

    def t068():
        st = ContextEngineeringStore()
        st.add_item(ContextBucket.ACTIVE, "See epistemic state for verification")
        txt = st.reconstruct_prompt_context()
        assert "ACTIVE" in txt or "See epistemic state" in txt
        return f"reconstructed prompt len={len(txt)}"

    def t069():
        mr = ModelRouter(egress_policy=EgressPolicy.LOCAL_ONLY)
        dec = mr.route_workload("coding", context_tokens=2048, contains_private_data=True)
        assert dec.is_local and dec.egress == "local_only"
        push_live_lila_step("ModelRouter", f"Routed private workload strictly local -> {dec.model_name}")
        return f"LOCAL_ONLY selected {dec.model_name}"

    def t070():
        mr = ModelRouter(egress_policy=EgressPolicy.ALLOWLISTED_CLOUD)
        dec = mr.route_workload("reasoning", context_tokens=2048, contains_private_data=True)
        assert dec.is_local
        return "ALLOWLISTED_CLOUD still kept private ROOM_PERSONAL data local"

    def t071():
        mr = ModelRouter(budget=ResourceBudget(max_concurrent_models=1, max_memory_mb=4096))
        prof = mr.profiles[0]
        spec = ModelSpec(model_id=prof.name, is_local=(prof.egress == "local_only"), estimated_memory_mb=prof.memory_mb)
        lease = mr.acquire_lease(spec, contains_private_data=True)