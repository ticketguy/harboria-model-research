#pragma once

#include "memory_fabric_core.h"
#include "sha256_hash.h"

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <string>
#include <unordered_set>
#include <vector>

namespace ember_mf {

enum class LobbyPostKind { DISCOVERY = 0, FAILURE = 1, QUESTION = 2 };

struct LobbyPost {
    int32_t post_id = -1;
    std::string agent_id;
    std::string session_id;
    uint32_t room_id = ASI_MF_ROOM_PROJECT;
    LobbyPostKind kind = LobbyPostKind::DISCOVERY;
    uint8_t payload_hash[32]{};
    std::vector<double> k_vec;
    int64_t created_ns = 0;
    std::vector<std::string> corroborating_agents;
    std::vector<std::string> corroborating_sessions;
    int32_t promoted_proposal_id = -1;
};

/* Ephemeral working board ("Outside the WAL. Allowed to forget.") */
class EmberLobbyBoard {
public:
    explicit EmberLobbyBoard(uint32_t room_id = ASI_MF_ROOM_PROJECT)
        : room_id_(room_id) {}

    uint32_t room_id() const { return room_id_; }
    bool is_open() const { return open_; }
    size_t size() const { return posts_.size(); }

    int32_t publish(const std::string &agent_id,
                    const std::string &session_id,
                    uint32_t room_id,
                    LobbyPostKind kind,
                    const std::string &payload_tag,
                    const std::vector<double> &k_vec,
                    int64_t now_ns) {
        if (!open_ || room_id != room_id_ || agent_id.empty() || session_id.empty()) return -1;
        LobbyPost p;
        p.post_id = next_id_++;
        p.agent_id = agent_id;
        p.session_id = session_id;
        p.room_id = room_id;
        p.kind = kind;
        p.k_vec = k_vec;
        p.created_ns = now_ns;
        AsiSha256Ctx hctx;
        asi_sha256_init(&hctx);
        asi_sha256_update(&hctx, payload_tag.data(), payload_tag.size());
        asi_sha256_final(&hctx, p.payload_hash);
        posts_.push_back(std::move(p));
        return posts_.back().post_id;
    }

    int corroborate(int32_t post_id, const std::string &agent_id, const std::string &session_id) {
        if (!open_) return -1;
        for (auto &p : posts_) {
            if (p.post_id != post_id) continue;
            if (p.agent_id == agent_id || p.session_id == session_id) return -1; /* no self-corroboration */
            for (size_t i = 0; i < p.corroborating_agents.size(); ++i) {
                if (p.corroborating_agents[i] == agent_id || p.corroborating_sessions[i] == session_id) return 0;
            }
            p.corroborating_agents.push_back(agent_id);
            p.corroborating_sessions.push_back(session_id);
            return 0;
        }
        return -1;
    }

    size_t expire(int64_t now_ns, int64_t ttl_ns) {
        size_t before = posts_.size();
        posts_.erase(
            std::remove_if(posts_.begin(), posts_.end(),
                           [&](const LobbyPost &p) { return (now_ns - p.created_ns) > ttl_ns; }),
            posts_.end());
        return before - posts_.size();
    }

    std::vector<LobbyPost> close() {
        open_ = false;
        std::vector<LobbyPost> unpromoted_failures;
        for (const auto &p : posts_) {
            if (p.kind == LobbyPostKind::FAILURE && p.promoted_proposal_id < 0) {
                unpromoted_failures.push_back(p);
            }
        }
        return unpromoted_failures;
    }

    const LobbyPost *find(int32_t post_id) const {
        for (const auto &p : posts_) if (p.post_id == post_id) return &p;
        return nullptr;
    }

    void mark_promoted(int32_t post_id, int32_t proposal_id) {
        for (auto &p : posts_) if (p.post_id == post_id) { p.promoted_proposal_id = proposal_id; return; }
    }

private:
    uint32_t room_id_;
    bool open_ = true;
    int32_t next_id_ = 0;
    std::vector<LobbyPost> posts_;
};

struct EmberEvidence {
    std::string agent_id;
    uint8_t source_hash[32]{};
    uint8_t content_hash[32]{};

    static EmberEvidence make_sealed(const std::string &agent_id, const std::string &source_tag, const std::string &claim_tag) {
        EmberEvidence ev;
        ev.agent_id = agent_id;
        AsiSha256Ctx c1, c2;
        asi_sha256_init(&c1); asi_sha256_update(&c1, source_tag.data(), source_tag.size()); asi_sha256_final(&c1, ev.source_hash);
        asi_sha256_init(&c2);
        asi_sha256_update(&c2, agent_id.data(), agent_id.size());
        asi_sha256_update(&c2, ev.source_hash, 32u);
        asi_sha256_update(&c2, claim_tag.data(), claim_tag.size());
        asi_sha256_final(&c2, ev.content_hash);
        return ev;
    }
};

enum class ProposalStatus { PENDING = 0, PROMOTED = 1, REJECTED = 2 };

struct EmberProposal {
    int32_t proposal_id = 0;
    uint32_t room_id = ASI_MF_ROOM_PROJECT;
    uint32_t scope_id = ASI_MF_SCOPE_AGENT;
    std::string agent_id;
    double confidence = 0.5;
    std::vector<double> k_vec;
    std::vector<double> v_vec;
    std::vector<uint16_t> proto_codes;
    AsiMfTypedSlot typed_slot{};
    std::vector<EmberEvidence> evidence;
    std::vector<int32_t> derivation_slots;
    ProposalStatus status = ProposalStatus::PENDING;
    uint8_t content_fingerprint[32]{};

    bool is_grounded() const { return !evidence.empty(); }

    void compute_fingerprint() {
        AsiSha256Ctx ctx;
        asi_sha256_init(&ctx);
        asi_sha256_update(&ctx, &room_id, sizeof(room_id));
        asi_sha256_update(&ctx, agent_id.data(), agent_id.size());
        if (!k_vec.empty()) asi_sha256_update(&ctx, k_vec.data(), k_vec.size() * sizeof(double));
        for (const auto &ev : evidence) asi_sha256_update(&ctx, ev.content_hash, 32u);
        asi_sha256_final(&ctx, content_fingerprint);
    }
};

enum class PromotionMode { AUTOMATIC = 0, CONSENSUS = 1, HUMAN = 2, HYBRID = 3 };
enum class PromotionOutcome { PROMOTE = 0, HOLD = 1, REJECT = 2 };

struct PromotionPolicy {
    double min_confidence = 0.70;
    bool require_evidence = true;
    size_t minimum_evidence_items = 1;
    size_t consensus_threshold = 2;
    double risk_confidence = 0.50;
    std::unordered_set<std::string> trusted_agents; /* empty = trust all */

    bool is_trusted(const std::string &agent_id) const {
        if (trusted_agents.empty()) return true;
        return trusted_agents.count(agent_id) > 0;
    }
};

struct PromotionDecision {
    int32_t proposal_id = 0;
    PromotionOutcome outcome = PromotionOutcome::HOLD;
    PromotionMode mode = PromotionMode::AUTOMATIC;
    PromotionMode method = PromotionMode::AUTOMATIC;
    std::vector<std::string> reasons;

    bool will_promote() const { return outcome == PromotionOutcome::PROMOTE; }
};

class EmberPromotionEngine {
public:
    EmberPromotionEngine(PromotionMode mode = PromotionMode::AUTOMATIC, PromotionPolicy policy = PromotionPolicy{})
        : mode_(mode), policy_(std::move(policy)) {}

    void set_mode(PromotionMode m) { mode_ = m; }
    void set_policy(const PromotionPolicy &p) { policy_ = p; }

    static std::vector<std::string> conflict_hold_reasons(const AsiMfContext *ctx, const EmberProposal &prop) {
        std::vector<std::string> issues;
        if (!ctx) return issues;
        uint32_t n_conf = asi_mf_get_conflict_decision_count(ctx);
        for (int32_t src : prop.derivation_slots) {
            for (uint32_t i = 0; i < n_conf; ++i) {
                AsiMfConflictDecision cd{};
                if (asi_mf_get_conflict_decision(ctx, i, &cd) != 0) continue;
                if (cd.slot_a != src && cd.slot_b != src) continue;
                if (cd.status == ASI_MF_CONF_OPEN || cd.status == ASI_MF_CONF_INVESTIGATING) {
                    issues.push_back("open conflict on derivation slot #" + std::to_string(src));
                } else if (cd.status == ASI_MF_CONF_RESOLVED && cd.winner_slot != src) {
                    issues.push_back("derivation slot #" + std::to_string(src) + " lost conflict resolution");
                }
            }
        }
        return issues;
    }

    PromotionDecision route(const AsiMfContext *ctx, const EmberProposal &prop) const {
        PromotionDecision d;
        d.proposal_id = prop.proposal_id;
        d.mode = mode_;
        if (prop.status != ProposalStatus::PENDING) {
            d.outcome = PromotionOutcome::HOLD;
            d.reasons.push_back("proposal is not pending");
            return d;
        }
        if (mode_ == PromotionMode::HUMAN) {
            d.outcome = PromotionOutcome::HOLD;
            d.reasons.push_back("human approval required");
            auto ch = conflict_hold_reasons(ctx, prop);
            d.reasons.insert(d.reasons.end(), ch.begin(), ch.end());
            return d;
        }
        if (mode_ == PromotionMode::CONSENSUS) {
            std::unordered_set<std::string> distinct_agents;
            for (const auto &ev : prop.evidence) if (!ev.agent_id.empty()) distinct_agents.insert(ev.agent_id);
            if (policy_.require_evidence && prop.evidence.size() < policy_.minimum_evidence_items) {
                d.outcome = PromotionOutcome::HOLD;
                d.reasons.push_back("insufficient evidence");
                return d;
            }
            auto ch = conflict_hold_reasons(ctx, prop);
            if (!ch.empty()) { d.outcome = PromotionOutcome::HOLD; d.reasons = std::move(ch); return d; }
            if (distinct_agents.size() >= policy_.consensus_threshold) {
                d.outcome = PromotionOutcome::PROMOTE;
                d.method = PromotionMode::CONSENSUS;
                d.reasons.push_back("consensus reached");
            } else {
                d.outcome = PromotionOutcome::HOLD;
                d.reasons.push_back("awaiting distinct agent corroboration");
            }
            return d;
        }
        if (mode_ == PromotionMode::HYBRID) {
            std::vector<std::string> risks;
            if (prop.confidence <= policy_.risk_confidence) risks.push_back("low confidence <= risk threshold");
            if (!policy_.is_trusted(prop.agent_id)) risks.push_back("untrusted agent");
            auto ch = conflict_hold_reasons(ctx, prop);
            risks.insert(risks.end(), ch.begin(), ch.end());
            if (!risks.empty()) {
                d.outcome = PromotionOutcome::HOLD;
                d.reasons = std::move(risks);
                return d;
            }
        }
        // AUTOMATIC (or non-high-risk HYBRID)
        auto ch = conflict_hold_reasons(ctx, prop);
        bool ok_ev = !policy_.require_evidence || (prop.evidence.size() >= policy_.minimum_evidence_items);
        bool ok_conf = prop.confidence >= policy_.min_confidence;
        bool ok_agent = policy_.is_trusted(prop.agent_id);
        bool ok_conflict = ch.empty();
        if (!ok_ev) d.reasons.push_back("no evidence");
        if (!ok_conf) d.reasons.push_back("confidence below min_confidence");
        if (!ok_agent) d.reasons.push_back("agent not trusted");
        if (!ok_conflict) d.reasons.insert(d.reasons.end(), ch.begin(), ch.end());
        if (ok_ev && ok_conf && ok_agent && ok_conflict) {
            d.outcome = PromotionOutcome::PROMOTE;
            d.method = PromotionMode::AUTOMATIC;
            d.reasons.push_back("all automatic gates passed");
        } else {
            d.outcome = PromotionOutcome::HOLD;
        }
        return d;
    }

    int submit(AsiMfContext *ctx, EmberProposal &prop, int64_t now_ns, int32_t &out_slot_id, PromotionDecision *out_dec = nullptr) const {
        out_slot_id = -1;
        PromotionDecision dec = route(ctx, prop);
        if (out_dec) *out_dec = dec;
        if (!dec.will_promote()) return 1; /* HOLD: nothing written */

        uint8_t slot_sha[32]{};
        int32_t sid = asi_mf_commit_slot_deferred(
            ctx, prop.k_vec.data(), prop.v_vec.data(),
            prop.room_id, prop.scope_id, ASI_MF_TYPE_RAW, ASI_MF_STAGE_LTM,
            1.0, prop.confidence, 0.0, now_ns, 0, INT64_MAX, -1, UINT64_MAX, slot_sha);
        if (sid < 0) return -1;

        if (!prop.proto_codes.empty()) {
            if (asi_mf_slot_set_proto_codes_deferred(ctx, sid, static_cast<uint32_t>(prop.proto_codes.size()), prop.proto_codes.data()) != 0) return -1;
        }
        if (prop.typed_slot.type_tag != ASI_MF_TYPED_NONE) {
            if (asi_mf_slot_set_typed_deferred(ctx, sid, &prop.typed_slot) != 0) return -1;
        }
        if (asi_mf_finalize_batch(ctx, 1u, sid, prop.room_id, prop.scope_id) != 0) return -1;

        prop.compute_fingerprint();
        uint8_t board_h[32]{}, auth_h[32]{};
        AsiSha256Ctx c1, c2;
        asi_sha256_init(&c1); asi_sha256_update(&c1, &prop.room_id, sizeof(prop.room_id)); asi_sha256_final(&c1, board_h);
        asi_sha256_init(&c2); asi_sha256_update(&c2, prop.agent_id.data(), prop.agent_id.size()); asi_sha256_final(&c2, auth_h);

        uint32_t corr = static_cast<uint32_t>(prop.evidence.size());
        if (asi_mf_record_lobby_decision(ctx, sid, prop.room_id, prop.scope_id, corr, now_ns, board_h, prop.content_fingerprint, auth_h) < 0) {
            return -1;
        }
        prop.status = ProposalStatus::PROMOTED;
        out_slot_id = sid;
        return 0;
    }

private:
    PromotionMode mode_;
    PromotionPolicy policy_;
};

class EmberConflictManager {
public:
    static int open_conflict(AsiMfContext *ctx,
                             int32_t slot_a,
                             int32_t slot_b,
                             const std::string &assessor_tag,
                             const std::string &rationale_tag,
                             int64_t now_ns,
                             uint32_t *out_conf_id) {
        if (!ctx || slot_a == slot_b || !out_conf_id) return -1;
        int32_t a = std::min(slot_a, slot_b), b = std::max(slot_a, slot_b);
        uint32_t n = asi_mf_get_conflict_decision_count(ctx);
        for (uint32_t i = 0; i < n; ++i) {
            AsiMfConflictDecision cd{};
            if (asi_mf_get_conflict_decision(ctx, i, &cd) == 0 && cd.slot_a == a && cd.slot_b == b) {
                *out_conf_id = cd.decision_id;
                return 1; /* already mapped */
            }
        }
        uint8_t ah[32]{}, rh[32]{};
        AsiSha256Ctx c1, c2;
        asi_sha256_init(&c1); asi_sha256_update(&c1, assessor_tag.data(), assessor_tag.size()); asi_sha256_final(&c1, ah);
        asi_sha256_init(&c2); asi_sha256_update(&c2, rationale_tag.data(), rationale_tag.size()); asi_sha256_final(&c2, rh);
        return asi_mf_conflict_open(ctx, a, b, ah, rh, now_ns, out_conf_id);
    }

    static int resolve_supersede(AsiMfContext *ctx,
                                 uint32_t conf_id,
                                 int32_t loser_slot,
                                 int32_t winner_slot,
                                 const std::string &assessor_tag,
                                 const std::string &rationale_tag,
                                 int64_t now_ns) {
        if (!ctx) return -1;
        uint8_t ah[32]{}, rh[32]{};
        AsiSha256Ctx c1, c2;
        asi_sha256_init(&c1); asi_sha256_update(&c1, assessor_tag.data(), assessor_tag.size()); asi_sha256_final(&c1, ah);
        asi_sha256_init(&c2); asi_sha256_update(&c2, rationale_tag.data(), rationale_tag.size()); asi_sha256_final(&c2, rh);
        if (asi_mf_conflict_transition(ctx, conf_id, ASI_MF_CONF_RESOLVED, winner_slot, ah, rh, now_ns) != 0) return -1;
        if (asi_mf_deprecate_slot(ctx, loser_slot, UINT64_MAX) != 0) return -1;
        return asi_mf_set_slot_lifecycle(ctx, loser_slot, ASI_MF_LIFE_SUPERSEDED);
    }
};

} // namespace ember_mf
