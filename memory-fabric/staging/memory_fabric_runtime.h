#ifndef MEMORY_FABRIC_RUNTIME_H
#define MEMORY_FABRIC_RUNTIME_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Deterministic FIPS-SHA256 projection embedding in native C++20. */
int mf_cpp_deterministic_embed(const char *text, uint32_t dim, double *out_vec);

/* Native C++20 Sparse BM25 Full-Text Index (k1=1.2, b=0.75 + rare code rescue). */
typedef struct MfBm25Handle MfBm25Handle;

MfBm25Handle *mf_cpp_bm25_create(double k1, double b);
void mf_cpp_bm25_destroy(MfBm25Handle *h);
void mf_cpp_bm25_add_doc(MfBm25Handle *h, int32_t slot_id, const char *text, const char *tags_joined);
int mf_cpp_bm25_search(
    MfBm25Handle *h,
    const char *query,
    const int32_t *active_slots,
    uint32_t n_active,
    uint32_t limit,
    int32_t *out_slots,
    double *out_scores
);

/* Native C++20 Crash-Safe Disk WAL + Recursive Symlink-Free Byte Quota Guard. */
typedef struct MfWalHandle MfWalHandle;

/* Error codes returned cleanly across ABI:
 *  -4: symlink encountered in quota-managed store
 *  -5: max_record_bytes exceeded
 *  -6: max_total_bytes exceeded
 *  -7: persisted storage-limits policy mismatch
 *  -8: immutable duplicate record exists
 */
MfWalHandle *mf_cpp_wal_create(
    const char *store_dir,
    int64_t max_record_bytes,
    int64_t max_total_bytes,
    int *out_err
);
void mf_cpp_wal_destroy(MfWalHandle *h);
int64_t mf_cpp_wal_usage_bytes(MfWalHandle *h);
int mf_cpp_wal_append_line_fsync(MfWalHandle *h, const char *raw_line, size_t len);
int mf_cpp_wal_admit_and_write(
    MfWalHandle *h,
    const char *record_id,
    const char *canonical_json,
    size_t json_len,
    const char *timestamp_iso,
    int64_t *out_attempted_bytes
);
int mf_cpp_wal_recover_pending_json(MfWalHandle *h, char *out_buf, size_t buf_cap, size_t *out_len);

/* Native C++20 Namespace ACL Table (1=read, 2=write). */
typedef struct MfAclHandle MfAclHandle;

MfAclHandle *mf_cpp_acl_create(void);
void mf_cpp_acl_destroy(MfAclHandle *h);
void mf_cpp_acl_grant(MfAclHandle *h, const char *ns, const char *agent_id, uint32_t ops_mask);
int mf_cpp_acl_check(MfAclHandle *h, const char *ns, const char *agent_id, uint32_t op_bit);

/* Native C++20 Volatile Non-WAL Lobby Queues (0B disk growth). */
typedef struct MfLobbyHandle MfLobbyHandle;

MfLobbyHandle *mf_cpp_lobby_create(void);
void mf_cpp_lobby_destroy(MfLobbyHandle *h);
int32_t mf_cpp_lobby_post(MfLobbyHandle *h, const char *room, const char *agent_id, const char *message);
int32_t mf_cpp_lobby_count(MfLobbyHandle *h, const char *room);
int mf_cpp_lobby_read_json(MfLobbyHandle *h, char *out_buf, size_t buf_cap, size_t *out_len);

#ifdef __cplusplus
}
#endif

#endif /* MEMORY_FABRIC_RUNTIME_H */
