#define _GNU_SOURCE
#define _POSIX_C_SOURCE 200809L

#include <errno.h>
#include <fcntl.h>
#include <immintrin.h>
#include <math.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

/* ============================================================================
 * Phase 8 Systems Benchmark: Real Cold-Slab Storage Streaming & Overlap Proof
 *
 * Tests storage-native inference physics on the real host filesystem:
 *   1. Probes O_DIRECT first; if filesystem (e.g. overlayfs) returns EINVAL,
 *      falls back cleanly to posix_fadvise(POSIX_FADV_DONTNEED) + pread and
 *      logs exact io_mode in stdout and CSV.
 *   2. Sequential cold-slab streaming: 4 KiB .. 1 MiB.
 *   3. Random sparse-slab reads + physical read amplification:
 *      useful payload 512 B .. 1 MiB at queue depths QD = 1, 4, 8, 16.
 *   4. Warm page-cache baseline (4 KiB, 64 KiB, 256 KiB, 1 MiB).
 *   5. Overlapped double-buffered async prefetch vs blocking serial decode
 *      across 64 synthetic layers (64 KiB & 256 KiB slabs) with real AVX-512
 *      FMA dot-product compute.
 *   6. Always unlinks temporary 256 MiB slab file on every exit path.
 * ============================================================================ */

static const char *SLAB_PATH = "/tmp/khl_slab_stream_bench.bin";
static const size_t SLAB_FILE_BYTES = 256ULL * 1024ULL * 1024ULL; /* 256 MiB */
static const size_t SECTOR_BYTES = 4096ULL;

static double now_sec(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

static uint64_t xorshift64(uint64_t *s) {
    uint64_t x = *s;
    if (x == 0) x = 0x9e3779b97f4a7c15ULL;
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    *s = x;
    return x;
}

static void *alloc_aligned4k(size_t bytes) {
    size_t sz = (bytes + SECTOR_BYTES - 1ULL) & ~(SECTOR_BYTES - 1ULL);
    if (sz == 0) sz = SECTOR_BYTES;
    void *p = NULL;
    if (posix_memalign(&p, SECTOR_BYTES, sz) != 0) {
        fprintf(stderr, "FATAL: posix_memalign(%zu) failed\n", sz);
        return NULL;
    }
    memset(p, 0, sz);
    return p;
}

static ssize_t pread_full(int fd, void *buf, size_t count, off_t offset) {
    uint8_t *dst = (uint8_t *)buf;
    size_t done = 0;
    while (done < count) {
        ssize_t n = pread(fd, dst + done, count - done, offset + (off_t)done);
        if (n < 0) {
            if (errno == EINTR) continue;
            return -1;
        }
        if (n == 0) break;
        done += (size_t)n;
    }
    return (ssize_t)done;
}

static int write_slab_file(const char *path, size_t total_bytes) {
    int fd = open(path, O_WRONLY | O_CREAT | O_TRUNC, 0600);
    if (fd < 0) {
        perror("open write slab");
        return -1;
    }
    const size_t chunk = 4ULL * 1024ULL * 1024ULL;
    float *buf = (float *)alloc_aligned4k(chunk);
    if (!buf) {
        close(fd);
        return -1;
    }
    uint64_t rng = 0x20261230ULL;
    size_t n_floats = chunk / sizeof(float);
    for (size_t i = 0; i < n_floats; ++i) {
        buf[i] = (float)((double)(xorshift64(&rng) & 0xFFFFULL) / 65535.0 - 0.5) * 0.1f;
    }
    size_t written = 0;
    while (written < total_bytes) {
        size_t to_w = (total_bytes - written < chunk) ? (total_bytes - written) : chunk;
        /* Slightly perturb first word per 4 MiB chunk so pages cannot deduplicate */
        buf[0] = (float)(written >> 20) * 1e-3f + 0.01f;
        ssize_t n = write(fd, buf, to_w);
        if (n < 0) {
            if (errno == EINTR) continue;
            perror("write slab");
            free(buf);
            close(fd);
            return -1;
        }
        written += (size_t)n;
    }
    if (fsync(fd) != 0) {
        perror("fsync slab");
        free(buf);
        close(fd);
        return -1;
    }
    free(buf);
    close(fd);
    return 0;
}

static int open_cold_fd(const char *path, const char **out_mode, int *out_direct) {
    int fd = open(path, O_RDONLY | O_DIRECT);
    if (fd >= 0) {
        /* Test one aligned 4 KiB read to ensure filesystem truly supports O_DIRECT */
        void *tmp = alloc_aligned4k(SECTOR_BYTES);
        if (tmp && pread(fd, tmp, SECTOR_BYTES, 0) == (ssize_t)SECTOR_BYTES) {
            free(tmp);
            *out_mode = "O_DIRECT";
            *out_direct = 1;
            return fd;
        }
        free(tmp);
        close(fd);
    }
    fd = open(path, O_RDONLY);
    if (fd < 0) {
        perror("open read slab");
        return -1;
    }
    *out_mode = "DONTNEED_PREAD";
    *out_direct = 0;
    return fd;
}

static void drop_cache_if_needed(int fd, int is_direct, size_t file_bytes) {
    if (!is_direct) {
        (void)posix_fadvise(fd, 0, (off_t)file_bytes, POSIX_FADV_DONTNEED);
    }
}

/* ---------- Random Queue-Depth Worker Pool ---------- */

typedef struct {
    int fd;
    size_t phys_bytes;
    size_t n_ops;
    const off_t *offsets;
    uint8_t *buf;
    volatile size_t *next_idx;
    int err;
    uint64_t sink;
} RandWorkerArg;

static void *rand_worker_fn(void *arg) {
    RandWorkerArg *w = (RandWorkerArg *)arg;
    uint64_t local_sink = 0;
    for (;;) {
        size_t i = __sync_fetch_and_add(w->next_idx, 1ULL);
        if (i >= w->n_ops) break;
        ssize_t n = pread_full(w->fd, w->buf, w->phys_bytes, w->offsets[i]);
        if (n != (ssize_t)w->phys_bytes) {
            w->err = 1;
            break;
        }
        local_sink += w->buf[0] + w->buf[w->phys_bytes - 1];
    }
    w->sink = local_sink;
    return NULL;
}

/* ---------- Real AVX-512 FP32 Vector Compute on Loaded Slab ---------- */

static float avx512_slab_gemv_passes(const float *slab, const float *x, size_t n_floats, int passes) {
    const size_t vec_len = 512; /* 512 floats = 2 KiB row */
    size_t n_rows = n_floats / vec_len;
    if (n_rows == 0) return 0.0f;
    float total = 0.0f;
    for (int p = 0; p < passes; ++p) {
        for (size_t r = 0; r < n_rows; ++r) {
            const float *w = slab + r * vec_len;
            __m512 acc0 = _mm512_setzero_ps();
            __m512 acc1 = _mm512_setzero_ps();
            for (size_t k = 0; k < vec_len; k += 32) {
                __m512 wk0 = _mm512_loadu_ps(w + k);
                __m512 xk0 = _mm512_loadu_ps(x + k);
                __m512 wk1 = _mm512_loadu_ps(w + k + 16);
                __m512 xk1 = _mm512_loadu_ps(x + k + 16);
                acc0 = _mm512_fmadd_ps(wk0, xk0, acc0);
                acc1 = _mm512_fmadd_ps(wk1, xk1, acc1);
            }
            total += _mm512_reduce_add_ps(_mm512_add_ps(acc0, acc1));
        }
    }
    return total;
}

/* ---------- Double-Buffered Async Prefetch Engine ---------- */

typedef struct {
    int fd;
    size_t slab_bytes;
    int n_layers;
    const off_t *offsets;
    uint8_t *buf[2];
    pthread_mutex_t mu;
    pthread_cond_t cv_req;
    pthread_cond_t cv_done;
    int req_layer;   /* -1 idle, -2 stop, >=0 layer to load */
    int req_slot;
    int done_layer;
    int err;
    double io_busy_sec;
} PrefetchState;

static void *prefetch_thread_fn(void *arg) {
    PrefetchState *ps = (PrefetchState *)arg;
    for (;;) {
        pthread_mutex_lock(&ps->mu);
        while (ps->req_layer == -1) {
            pthread_cond_wait(&ps->cv_req, &ps->mu);
        }
        int layer = ps->req_layer;
        int slot = ps->req_slot;
        ps->req_layer = -1;
        pthread_mutex_unlock(&ps->mu);

        if (layer == -2) break;

        double t0 = now_sec();
        ssize_t n = pread_full(ps->fd, ps->buf[slot], ps->slab_bytes, ps->offsets[layer]);
        double dt = now_sec() - t0;

        pthread_mutex_lock(&ps->mu);
        if (n != (ssize_t)ps->slab_bytes) ps->err = 1;
        ps->io_busy_sec += dt;
        ps->done_layer = layer;
        pthread_cond_signal(&ps->cv_done);
        pthread_mutex_unlock(&ps->mu);
    }
    return NULL;
}

int main(int argc, char **argv) {
    const char *csv_path = (argc > 1) ? argv[1] : "results/ssd_slab_stream.csv";
    int rc = 1;
    int fd = -1;
    int fd_warm = -1;
    FILE *csv = NULL;
    uint8_t *seq_buf = NULL;
    float *x_vec = NULL;
    uint64_t volatile_sink = 0;
    float float_sink = 0.0f;

    printf("=== Phase 8 Systems: Real Cold-Slab Storage Streaming Benchmark ===\n");
    printf("Creating %.0f MiB temporary weight slab at %s ...\n",
           (double)SLAB_FILE_BYTES / (1024.0 * 1024.0), SLAB_PATH);
    if (write_slab_file(SLAB_PATH, SLAB_FILE_BYTES) != 0) goto cleanup;

    const char *io_mode = "UNKNOWN";
    int is_direct = 0;
    fd = open_cold_fd(SLAB_PATH, &io_mode, &is_direct);
    if (fd < 0) goto cleanup;
    fd_warm = open(SLAB_PATH, O_RDONLY);
    if (fd_warm < 0) {
        perror("open warm fd");
        goto cleanup;
    }

    printf("Active cold-read mode: %s (O_DIRECT probe %s)\n",
           io_mode, is_direct ? "SUCCEEDED" : "fell back on overlayfs/EINVAL to POSIX_FADV_DONTNEED + pread");

    csv = fopen(csv_path, "w");
    if (!csv) {
        perror("fopen csv");
        goto cleanup;
    }
    fprintf(csv, "regime,io_mode,useful_bytes,phys_bytes,read_amp,qd,ops,secs,useful_MB_s,phys_MB_s,us_per_op,overlap_speedup,io_stall_pct,note\n");

    seq_buf = (uint8_t *)alloc_aligned4k(1024ULL * 1024ULL);
    x_vec = (float *)alloc_aligned4k(512ULL * sizeof(float));
    if (!seq_buf || !x_vec) goto cleanup;
    for (int i = 0; i < 512; ++i) x_vec[i] = 0.05f * sinf((float)i * 0.13f);

    /* ------------------------------------------------------------------------
     * 1. Sequential Cold-Slab Streaming (4 KiB .. 1 MiB, full 256 MiB pass)
     * ------------------------------------------------------------------------ */
    printf("\n[1/4] Sequential Cold-Slab Streaming (256 MiB pass, mode=%s):\n", io_mode);
    {
        const size_t sizes[] = { 4096, 16384, 65536, 262144, 1048576 };
        const int n_sizes = (int)(sizeof(sizes) / sizeof(sizes[0]));
        for (int si = 0; si < n_sizes; ++si) {
            size_t sz = sizes[si];
            size_t total_pass = (sz == 4096) ? (64ULL * 1024ULL * 1024ULL) : SLAB_FILE_BYTES;
            size_t n_ops = total_pass / sz;
            drop_cache_if_needed(fd, is_direct, SLAB_FILE_BYTES);

            double t0 = now_sec();
            for (size_t i = 0; i < n_ops; ++i) {
                off_t off = (off_t)(i * sz);
                ssize_t n = pread_full(fd, seq_buf, sz, off);
                if (n != (ssize_t)sz) {
                    fprintf(stderr, "FATAL: seq pread failed\n");
                    goto cleanup;
                }
                volatile_sink += seq_buf[0];
            }
            double secs = now_sec() - t0;
            double mb_s = ((double)total_pass / (1024.0 * 1024.0)) / secs;
            double us_op = (secs * 1e6) / (double)n_ops;

            printf("  seq_cold  %7zu B: %8.1f MB/s | %7.2f us/read (%zu ops, %.3fs)\n",
                   sz, mb_s, us_op, n_ops, secs);
            fprintf(csv, "seq_cold,%s,%zu,%zu,1.000,1,%zu,%.4f,%.2f,%.2f,%.2f,1.000,100.0,pass_MiB=%.0f\n",
                    io_mode, sz, sz, n_ops, secs, mb_s, mb_s, us_op, (double)total_pass / (1024.0 * 1024.0));
        }
    }

    /* ------------------------------------------------------------------------
     * 2. Random Sparse-Slab Reads + Read Amplification (QD = 1, 4, 8, 16)
     * ------------------------------------------------------------------------ */
    printf("\n[2/4] Random Sparse-Slab Reads & Sector Read Amplification (mode=%s):\n", io_mode);
    {
        const size_t useful_sizes[] = { 512, 1024, 2048, 4096, 16384, 65536, 262144, 1048576 };
        const int n_sizes = (int)(sizeof(useful_sizes) / sizeof(useful_sizes[0]));
        const int qds[] = { 1, 4, 8, 16 };
        const int n_qds = (int)(sizeof(qds) / sizeof(qds[0]));
        uint64_t rng = 0xCAFEBABE1234ULL;

        for (int si = 0; si < n_sizes; ++si) {
            size_t useful = useful_sizes[si];
            /* Physical I/O granularity is at least 4 KiB sector-aligned block */
            size_t phys = (useful < SECTOR_BYTES) ? SECTOR_BYTES : ((useful + SECTOR_BYTES - 1ULL) & ~(SECTOR_BYTES - 1ULL));
            double read_amp = (double)phys / (double)useful;
            size_t max_blocks = SLAB_FILE_BYTES / phys;
            /* Target ~64 MiB physical traffic for small sizes, capped at 256 ops for 1 MiB */
            size_t n_ops = (64ULL * 1024ULL * 1024ULL) / phys;
            if (n_ops > 2048) n_ops = 2048;
            if (n_ops < 128) n_ops = 128;

            off_t *offsets = (off_t *)malloc(n_ops * sizeof(off_t));
            if (!offsets) goto cleanup;
            for (size_t i = 0; i < n_ops; ++i) {
                offsets[i] = (off_t)((xorshift64(&rng) % max_blocks) * phys);
            }

            for (int qi = 0; qi < n_qds; ++qi) {
                int qd = qds[qi];
                drop_cache_if_needed(fd, is_direct, SLAB_FILE_BYTES);

                volatile size_t next_idx = 0;
                pthread_t threads[16];
                RandWorkerArg args[16];
                for (int t = 0; t < qd; ++t) {
                    args[t].fd = fd;
                    args[t].phys_bytes = phys;
                    args[t].n_ops = n_ops;
                    args[t].offsets = offsets;
                    args[t].buf = (uint8_t *)alloc_aligned4k(phys);
                    args[t].next_idx = &next_idx;
                    args[t].err = 0;
                    args[t].sink = 0;
                    if (!args[t].buf) { free(offsets); goto cleanup; }
                }

                double t0 = now_sec();
                for (int t = 0; t < qd; ++t) pthread_create(&threads[t], NULL, rand_worker_fn, &args[t]);
                int any_err = 0;
                for (int t = 0; t < qd; ++t) {
                    pthread_join(threads[t], NULL);
                    any_err |= args[t].err;
                    volatile_sink += args[t].sink;
                    free(args[t].buf);
                }
                double secs = now_sec() - t0;
                if (any_err) {
                    fprintf(stderr, "FATAL: rand pread worker failed\n");
                    free(offsets);
                    goto cleanup;
                }
                double phys_mb = ((double)n_ops * (double)phys) / (1024.0 * 1024.0);
                double useful_mb = ((double)n_ops * (double)useful) / (1024.0 * 1024.0);
                double phys_mb_s = phys_mb / secs;
                double useful_mb_s = useful_mb / secs;
                double us_op = (secs * 1e6) / (double)n_ops;

                if (qd == 1 || qd == 8 || qd == 16) {
                    printf("  rand_cold useful=%7zu B phys=%7zu B (amp=%.1fx) QD=%2d: useful=%7.1f MB/s phys=%7.1f MB/s | %7.2f us/op\n",
                           useful, phys, read_amp, qd, useful_mb_s, phys_mb_s, us_op);
                }
                fprintf(csv, "rand_cold,%s,%zu,%zu,%.3f,%d,%zu,%.4f,%.2f,%.2f,%.2f,1.000,100.0,sector_4KiB_aligned\n",
                        io_mode, useful, phys, read_amp, qd, n_ops, secs, useful_mb_s, phys_mb_s, us_op);
            }
            free(offsets);
        }
    }

    /* ------------------------------------------------------------------------
     * 3. Warm Page-Cache Baseline (RAM bandwidth comparison)
     * ------------------------------------------------------------------------ */
    printf("\n[3/4] Warm Page-Cache Baseline (RAM-cached pread):\n");
    {
        const size_t sizes[] = { 4096, 65536, 262144, 1048576 };
        const int n_sizes = (int)(sizeof(sizes) / sizeof(sizes[0]));
        /* Touch entire 256 MiB file once to warm page cache */
        for (size_t off = 0; off < SLAB_FILE_BYTES; off += 1048576ULL) {
            if (pread_full(fd_warm, seq_buf, 1048576ULL, (off_t)off) != 1048576) goto cleanup;
        }
        for (int si = 0; si < n_sizes; ++si) {
            size_t sz = sizes[si];
            size_t total_pass = (sz == 4096) ? (64ULL * 1024ULL * 1024ULL) : SLAB_FILE_BYTES;
            size_t n_ops = total_pass / sz;
            double t0 = now_sec();
            for (size_t i = 0; i < n_ops; ++i) {
                if (pread_full(fd_warm, seq_buf, sz, (off_t)(i * sz)) != (ssize_t)sz) goto cleanup;
                volatile_sink += seq_buf[0];
            }
            double secs = now_sec() - t0;
            double mb_s = ((double)total_pass / (1024.0 * 1024.0)) / secs;
            double us_op = (secs * 1e6) / (double)n_ops;
            printf("  seq_warm  %7zu B: %8.1f MB/s | %7.2f us/read\n", sz, mb_s, us_op);
            fprintf(csv, "seq_warm,PAGE_CACHE,%zu,%zu,1.000,1,%zu,%.4f,%.2f,%.2f,%.2f,1.000,0.0,ram_cached\n",
                    sz, sz, n_ops, secs, mb_s, mb_s, us_op);
        }
    }

    /* ------------------------------------------------------------------------
     * 4. Double-Buffered Async Prefetch + Real AVX-512 Compute (64 layers)
     * ------------------------------------------------------------------------ */
    printf("\n[4/4] Double-Buffered Prefetch Overlap (64 layers, cold I/O + AVX-512 GEMV):\n");
    {
        const size_t slab_sizes[] = { 65536, 262144, 1048576 };
        const int gemv_passes[]   = { 4, 4, 2 }; /* Keep compute comparable to cold read time */
        const int n_cfg = (int)(sizeof(slab_sizes) / sizeof(slab_sizes[0]));
        const int n_layers = 64;
        const int trials = 4;
        uint64_t rng = 0xDEADBEEF55AAULL;

        for (int ci = 0; ci < n_cfg; ++ci) {
            size_t sz = slab_sizes[ci];
            int passes = gemv_passes[ci];
            size_t max_blk = SLAB_FILE_BYTES / sz;
            off_t offsets[64];
            for (int l = 0; l < n_layers; ++l) {
                offsets[l] = (off_t)((xorshift64(&rng) % max_blk) * sz);
            }
            uint8_t *buf0 = (uint8_t *)alloc_aligned4k(sz);
            uint8_t *buf1 = (uint8_t *)alloc_aligned4k(sz);
            if (!buf0 || !buf1) goto cleanup;

            double ser_total = 0.0, ser_io = 0.0, ser_comp = 0.0;
            double ov_total = 0.0, ov_wait = 0.0, ov_comp = 0.0, ov_io_busy = 0.0;

            for (int tr = 0; tr < trials; ++tr) {
                /* Serial blocking baseline */
                drop_cache_if_needed(fd, is_direct, SLAB_FILE_BYTES);
                double t_s0 = now_sec();
                for (int l = 0; l < n_layers; ++l) {
                    double ti0 = now_sec();
                    if (pread_full(fd, buf0, sz, offsets[l]) != (ssize_t)sz) goto cleanup;
                    double ti1 = now_sec();
                    float_sink += avx512_slab_gemv_passes((const float *)buf0, x_vec, sz / sizeof(float), passes);
                    double ti2 = now_sec();
                    ser_io += (ti1 - ti0);
                    ser_comp += (ti2 - ti1);
                }
                ser_total += (now_sec() - t_s0);

                /* Overlapped double-buffered async prefetch */
                drop_cache_if_needed(fd, is_direct, SLAB_FILE_BYTES);
                PrefetchState ps;
                memset(&ps, 0, sizeof(ps));
                ps.fd = fd;
                ps.slab_bytes = sz;
                ps.n_layers = n_layers;
                ps.offsets = offsets;
                ps.buf[0] = buf0;
                ps.buf[1] = buf1;
                ps.req_layer = -1;
                ps.done_layer = -1;
                pthread_mutex_init(&ps.mu, NULL);
                pthread_cond_init(&ps.cv_req, NULL);
                pthread_cond_init(&ps.cv_done, NULL);
                pthread_t pth;
                pthread_create(&pth, NULL, prefetch_thread_fn, &ps);

                double t_o0 = now_sec();
                /* Kick layer 0 */
                pthread_mutex_lock(&ps.mu);
                ps.req_layer = 0;
                ps.req_slot = 0;
                pthread_cond_signal(&ps.cv_req);
                pthread_mutex_unlock(&ps.mu);

                for (int l = 0; l < n_layers; ++l) {
                    int cur_slot = l & 1;
                    double tw0 = now_sec();
                    pthread_mutex_lock(&ps.mu);
                    while (ps.done_layer < l) {
                        pthread_cond_wait(&ps.cv_done, &ps.mu);
                    }
                    pthread_mutex_unlock(&ps.mu);
                    ov_wait += (now_sec() - tw0);

                    if (l + 1 < n_layers) {
                        pthread_mutex_lock(&ps.mu);
                        ps.req_layer = l + 1;
                        ps.req_slot = (l + 1) & 1;
                        pthread_cond_signal(&ps.cv_req);
                        pthread_mutex_unlock(&ps.mu);
                    }
                    double tc0 = now_sec();
                    float_sink += avx512_slab_gemv_passes((const float *)ps.buf[cur_slot], x_vec, sz / sizeof(float), passes);
                    ov_comp += (now_sec() - tc0);
                }
                ov_total += (now_sec() - t_o0);
                ov_io_busy += ps.io_busy_sec;

                pthread_mutex_lock(&ps.mu);
                ps.req_layer = -2;
                pthread_cond_signal(&ps.cv_req);
                pthread_mutex_unlock(&ps.mu);
                pthread_join(pth, NULL);
                pthread_mutex_destroy(&ps.mu);
                pthread_cond_destroy(&ps.cv_req);
                pthread_cond_destroy(&ps.cv_done);
                if (ps.err) goto cleanup;
            }

            double avg_ser = ser_total / trials;
            double avg_ov = ov_total / trials;
            double spd = avg_ser / avg_ov;
            double stall_pct = 100.0 * (ov_wait / ov_total);
            double tot_mb = ((double)n_layers * (double)sz) / (1024.0 * 1024.0);
            double ser_mbs = tot_mb / avg_ser;
            double ov_mbs = tot_mb / avg_ov;

            printf("  slab=%7zu B (%d passes): serial=%.2f ms (io=%.2f, comp=%.2f) | overlap=%.2f ms (stall=%.1f%%, io_busy=%.2f) | %.2fx\n",
                   sz, passes, avg_ser * 1e3, (ser_io / trials) * 1e3, (ser_comp / trials) * 1e3,
                   avg_ov * 1e3, stall_pct, (ov_io_busy / trials) * 1e3, spd);

            fprintf(csv, "overlap_serial,%s,%zu,%zu,1.000,1,%d,%.5f,%.2f,%.2f,%.2f,1.000,%.2f,io_ms=%.3f;comp_ms=%.3f;passes=%d\n",
                    io_mode, sz, sz, n_layers * trials, ser_total, ser_mbs, ser_mbs, (avg_ser * 1e6) / n_layers,
                    100.0 * ser_io / ser_total, (ser_io / trials) * 1e3, (ser_comp / trials) * 1e3, passes);
            fprintf(csv, "overlap_async2,%s,%zu,%zu,1.000,2,%d,%.5f,%.2f,%.2f,%.2f,%.3f,%.2f,wait_ms=%.3f;comp_ms=%.3f;io_busy_ms=%.3f;passes=%d\n",
                    io_mode, sz, sz, n_layers * trials, ov_total, ov_mbs, ov_mbs, (avg_ov * 1e6) / n_layers,
                    spd, stall_pct, (ov_wait / trials) * 1e3, (ov_comp / trials) * 1e3, (ov_io_busy / trials) * 1e3, passes);

            free(buf0);
            free(buf1);
        }
    }

    (void)volatile_sink;
    (void)float_sink;
    printf("\nSaved SSD slab streaming CSV to: %s\n", csv_path);
    rc = 0;

cleanup:
    if (csv) fclose(csv);
    if (fd >= 0) close(fd);
    if (fd_warm >= 0) close(fd_warm);
    free(seq_buf);
    free(x_vec);
    if (unlink(SLAB_PATH) == 0) {
        printf("Cleaned up temporary slab file: %s\n", SLAB_PATH);
    }
    return rc;
}
