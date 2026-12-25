#ifndef _Static_assert
#define _Static_assert static_assert
#endif

#include "memory_fabric_ember_pipeline.h"

#include <cassert>
#include <cmath>
#include <cstdio>
#include <iostream>
#include <vector>

static std::vector<double> make_unit_vec(uint32_t dim, uint32_t hot_idx) {
    std::vector<double> v(dim, 0.0);
    v[hot_idx % dim] = 1.0;
    return v;
}

int main() {
    using namespace ember_mf;
    const char *bank_path = "/tmp/test_ember_pipeline.mf";
    std::remove(bank_path);

    AsiMfContext *ctx = asi_mf_create(128u, 1024u, 8u, 8u, 64u);
    assert(ctx != nullptr);

    int64_t t0 = 1000000000LL;

    // 1. Lobby TTL expiry + close() returns unpromoted failures (0 slots written to ASIMF002)
    EmberLobbyBoard lobby(ASI_MF_ROOM_PROJECT);
    int32_t p_disc = lobby.publish("agent-a", "sess-1", ASI_MF_ROOM_PROJECT, LobbyPostKind::DISCOVERY, "casual_chat", make_unit_vec(1024, 1), t0);
    assert(p_disc >= 0);
    assert(lobby.publish("agent-a", "sess-1", ASI_MF_ROOM_PERSONAL, LobbyPostKind::DISCOVERY, "wrong_room", make_unit_vec(1024, 2), t0) < 0);
    size_t expired = lobby.expire(t0 + 5000LL, 1000LL);
    assert(expired == 1 && lobby.size() == 0);

    int32_t p_fail = lobby.publish("agent-a", "sess-1", ASI_MF_ROOM_PROJECT, LobbyPostKind::FAILURE, "bad_route", make_unit_vec(1024, 3), t0 + 6000LL);
    assert(p_fail >= 0);

    // 2. Self-corroboration rejection + distinct agent corroboration
    assert(lobby.corroborate(p_fail, "agent-a", "sess-99") < 0); // same agent_id
    assert(lobby.corroborate(p_fail, "agent-b", "sess-1") < 0);  // same session_id
    assert(lobby.corroborate(p_fail, "agent-b", "sess-2") == 0); // distinct
    assert(lobby.find(p_fail)->corroborating_agents.size() == 1);

    auto unpromoted_failures = lobby.close();
    assert(unpromoted_failures.size() == 1 && unpromoted_failures[0].post_id == p_fail);

    uint32_t n_slots = 0, n_fail = 0, dk = 0, dv = 0;
    asi_mf_get_dims(ctx, &n_slots, &n_fail, &dk, &dv);
    assert(n_slots == 0);
    std::cout << "[PASS 1/8 & 2/8] Lobby TTL expiry, room gate, self-corroboration rejection, unpromoted failures (0 slots committed)\n";

    // 3. Ungrounded proposal (0 evidence) under AUTOMATIC -> HOLD (0 slots written)
    EmberPromotionEngine engine(PromotionMode::AUTOMATIC);
    EmberProposal prop1;
    prop1.proposal_id = 1; prop1.room_id = ASI_MF_ROOM_PROJECT; prop1.agent_id = "agent-a";
    prop1.confidence = 0.95; prop1.k_vec = make_unit_vec(1024, 10); prop1.v_vec = make_unit_vec(8, 1);

    int32_t sid1 = -1;
    PromotionDecision dec1;
    assert(engine.submit(ctx, prop1, t0 + 7000LL, sid1, &dec1) == 1);
    assert(dec1.outcome == PromotionOutcome::HOLD && sid1 == -1 && prop1.status == ProposalStatus::PENDING);
    asi_mf_get_dims(ctx, &n_slots, &n_fail, &dk, &dv);
    assert(n_slots == 0);
    std::cout << "[PASS 3/8] Ungrounded proposal held (0 slots written)\n";

    // 4. Grounded proposal under AUTOMATIC -> PROMOTE -> commits + records AsiMfLobbyDecision
    prop1.evidence.push_back(EmberEvidence::make_sealed("agent-a", "turn_1", "fact_1"));
    assert(engine.submit(ctx, prop1, t0 + 8000LL, sid1, &dec1) == 0);
    assert(dec1.outcome == PromotionOutcome::PROMOTE && sid1 == 0 && prop1.status == ProposalStatus::PROMOTED);
    assert(asi_mf_get_lobby_decision_count(ctx) == 1);
    std::cout << "[PASS 4/8] Grounded proposal promoted (slot=#" << sid1 << ", lobby_decisions=1)\n";

    // 5. CONSENSUS mode: 1 agent -> HOLD; 2nd distinct agent -> PROMOTE
    engine.set_mode(PromotionMode::CONSENSUS);
    EmberProposal prop2;
    prop2.proposal_id = 2; prop2.room_id = ASI_MF_ROOM_PROJECT; prop2.agent_id = "agent-a";
    prop2.confidence = 0.85; prop2.k_vec = make_unit_vec(1024, 20); prop2.v_vec = make_unit_vec(8, 2);
    prop2.evidence.push_back(EmberEvidence::make_sealed("agent-a", "src_a", "claim_2"));

    int32_t sid2 = -1;
    PromotionDecision dec2;
    assert(engine.submit(ctx, prop2, t0 + 9000LL, sid2, &dec2) == 1 && dec2.outcome == PromotionOutcome::HOLD);
    prop2.evidence.push_back(EmberEvidence::make_sealed("agent-b", "src_b", "claim_2"));
    assert(engine.submit(ctx, prop2, t0 + 10000LL, sid2, &dec2) == 0 && dec2.outcome == PromotionOutcome::PROMOTE && sid2 == 1);
    std::cout << "[PASS 5/8] CONSENSUS mode gated 1-agent HOLD -> 2-agent PROMOTE (slot=#" << sid2 << ")\n";

    // 6. HYBRID mode: low-confidence / untrusted -> HOLD; trusted high-confidence -> PROMOTE
    PromotionPolicy hpol;
    hpol.trusted_agents = {"trusted-agent"};
    hpol.risk_confidence = 0.50;
    engine.set_mode(PromotionMode::HYBRID);
    engine.set_policy(hpol);

    EmberProposal prop3;
    prop3.proposal_id = 3; prop3.room_id = ASI_MF_ROOM_PROJECT; prop3.agent_id = "trusted-agent";
    prop3.confidence = 0.45; prop3.k_vec = make_unit_vec(1024, 30); prop3.v_vec = make_unit_vec(8, 3);
    prop3.evidence.push_back(EmberEvidence::make_sealed("trusted-agent", "src_c", "claim_3"));
    int32_t sid3 = -1; PromotionDecision dec3;
    assert(engine.submit(ctx, prop3, t0 + 11000LL, sid3, &dec3) == 1 && dec3.outcome == PromotionOutcome::HOLD);

    prop3.agent_id = "rogue-agent"; prop3.confidence = 0.95;
    assert(engine.submit(ctx, prop3, t0 + 11500LL, sid3, &dec3) == 1 && dec3.outcome == PromotionOutcome::HOLD);

    prop3.agent_id = "trusted-agent"; prop3.confidence = 0.92;
    assert(engine.submit(ctx, prop3, t0 + 12000LL, sid3, &dec3) == 0 && dec3.outcome == PromotionOutcome::PROMOTE && sid3 == 2);
    std::cout << "[PASS 6/8] HYBRID mode held low-conf & untrusted, promoted trusted high-conf (slot=#" << sid3 << ")\n";

    // 7. Canonical conflict dedup + Conflict Hold + resolve_supersede
    engine.set_mode(PromotionMode::AUTOMATIC);
    engine.set_policy(PromotionPolicy{});
    uint32_t conf_id = 0, conf_dup = 0;
    assert(EmberConflictManager::open_conflict(ctx, sid2, sid1, "assessor-1", "contradiction", t0 + 13000LL, &conf_id) == 0);
    assert(EmberConflictManager::open_conflict(ctx, sid1, sid2, "assessor-1", "contradiction", t0 + 13001LL, &conf_dup) == 1 && conf_dup == conf_id);

    EmberProposal prop_derived;
    prop_derived.proposal_id = 4; prop_derived.room_id = ASI_MF_ROOM_PROJECT; prop_derived.agent_id = "agent-a";
    prop_derived.confidence = 0.95; prop_derived.k_vec = make_unit_vec(1024, 40); prop_derived.v_vec = make_unit_vec(8, 4);
    prop_derived.derivation_slots = {sid1};
    prop_derived.evidence.push_back(EmberEvidence::make_sealed("agent-a", "src_d", "derived_claim"));
    int32_t sid4 = -1; PromotionDecision dec4;
    assert(engine.submit(ctx, prop_derived, t0 + 14000LL, sid4, &dec4) == 1 && dec4.outcome == PromotionOutcome::HOLD);

    assert(EmberConflictManager::resolve_supersede(ctx, conf_id, sid1, sid2, "assessor-1", "sid2_wins", t0 + 15000LL) == 0);
    uint32_t life1 = 0;
    assert(asi_mf_get_slot_lifecycle(ctx, sid1, &life1) == 0 && life1 == ASI_MF_LIFE_SUPERSEDED);
    std::cout << "[PASS 7/8] Canonical conflict dedup, derivation HOLD on OPEN conflict, resolve_supersede -> LIFE_SUPERSEDED\n";

    // 8. Cold reload integrity
    assert(asi_mf_pack_asi_v2(ctx, bank_path, 0) == 0);
    asi_mf_destroy(ctx);

    AsiMfContext *reloaded = nullptr;
    char err[256]{};
    assert(asi_mf_load_asi_v2(bank_path, &reloaded, err, sizeof(err)) == 0 && reloaded != nullptr);
    asi_mf_get_dims(reloaded, &n_slots, &n_fail, &dk, &dv);
    assert(n_slots == 3);
    assert(asi_mf_get_lobby_decision_count(reloaded) == 3);
    assert(asi_mf_get_conflict_decision_count(reloaded) == 1);
    uint32_t rlife1 = 0;
    assert(asi_mf_get_slot_lifecycle(reloaded, sid1, &rlife1) == 0 && rlife1 == ASI_MF_LIFE_SUPERSEDED);
    AsiMfConflictDecision rcd{};
    assert(asi_mf_get_conflict_decision(reloaded, 0, &rcd) == 0 && rcd.status == ASI_MF_CONF_RESOLVED && rcd.winner_slot == sid2);
    uint8_t bsha[32]{}; uint32_t integrity = 1;
    assert(asi_mf_audit_integrity(reloaded, 0, bsha, &integrity) == 0 && integrity == 0);
    asi_mf_destroy(reloaded);
    std::remove(bank_path);
    std::cout << "[PASS 8/8] Cold reload preserved 3 slots, 3 lobby_decisions, 1 SUPERSEDED conflict, integrity=OK\n";
    std::cout << "TEST_EMBER_PIPELINE_ALL_8_PASS\n";
    return 0;
}
