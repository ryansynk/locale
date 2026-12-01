/*
 * lcp_shim: the one call the benchmark needs from lcptools
 * (https://github.com/BilkentCompGen/lcptools): the [start, end) intervals of
 * a sequence's LCP cores at a given level. Built into a shared object with the
 * lcptools sources by `python -m src.lcp` and loaded through ctypes (src/lcp.py).
 */

#include <limits.h>
#include <stdint.h>
#include <stdlib.h>

#include "lps.h"

/* Not declared in lps.h, but defined in lps.c. */
int lcp_dct_iters(struct lps *lps_ptr, int dct_iteration_count);
int parse3(struct core *begin, struct core *end, struct core *cores);

/* Result buffers, owned by the shim and reused across calls (per thread). */
static __thread int64_t *out_starts = NULL;
static __thread int64_t *out_ends = NULL;
static __thread int64_t out_cap = 0;
static __thread ublock **snapshot = NULL;
static __thread int64_t snapshot_cap = 0;

static int initialized = 0;

/* Set up the default A/C/G/T encoding. Safe to call more than once. */
void lcp_shim_init(void) {
    if (!initialized) {
        LCP_INIT();
        initialized = 1;
    }
}

/* The build's lcptools configuration, so callers can record what made an index. */
int lcp_shim_label_bits(void) { return LCP_LABEL_BITS; }
int lcp_shim_pos_bits(void) { return LCP_POS_BITS; }
int lcp_shim_dct_iterations(void) { return LCP_DCT_ITERATION_COUNT; }

static inline int is_acgt(char c) {
    switch (c) {
    case 'A': case 'C': case 'G': case 'T':
    case 'a': case 'c': case 'g': case 't':
        return 1;
    default:
        return 0;
    }
}

static int reserve_out(int64_t n) {
    if (n <= out_cap)
        return 0;
    int64_t cap = out_cap ? out_cap : 1024;
    while (cap < n)
        cap *= 2;
    int64_t *s = (int64_t *)realloc(out_starts, (size_t)cap * sizeof(int64_t));
    if (!s)
        return -1;
    out_starts = s;
    int64_t *e = (int64_t *)realloc(out_ends, (size_t)cap * sizeof(int64_t));
    if (!e)
        return -1;
    out_ends = e;
    out_cap = cap;
    return 0;
}

/*
 * One level of deepening. Same result as lcptools' lps_deepen1(), but it also
 * frees the cores that are dropped: lps_deepen1() leaks their bit_rep buffers,
 * about 12 bytes per input base, which a whole-dataset pass cannot afford.
 * Returns 1 if the structure was deepened, 0 if there were too few cores, -1
 * on allocation failure.
 */
static int deepen1(struct lps *p) {
    if (lcp_dct_iters(p, LCP_DCT_ITERATION_COUNT) < 0) {
        for (int i = 0; i < p->size; i++)
            free(p->cores[i].bit_rep);
        p->size = 0;
        p->level++;
        return 0;
    }
    /* parse3 writes the new cores into slots [0, new_size) and frees the buffer
     * each of those slots held; the buffers in the remaining slots are ours. */
    if (p->size > snapshot_cap) {
        ublock **s = (ublock **)realloc(snapshot, (size_t)p->size * sizeof(ublock *));
        if (!s)
            return -1;
        snapshot = s;
        snapshot_cap = p->size;
    }
    for (int i = 0; i < p->size; i++)
        snapshot[i] = p->cores[i].bit_rep;

    int new_size = parse3(p->cores + LCP_DCT_ITERATION_COUNT, p->cores + p->size, p->cores);
    for (int i = new_size; i < p->size; i++)
        free(snapshot[i]);

    p->size = new_size;
    p->level++;
    return 1;
}

/* Cores of one run of A/C/G/T characters, appended to the output at `offset`. */
static int64_t run_cores(const char *s, int64_t len, int64_t offset, int level, int64_t n) {
    if (len < 3)
        return n;
    if (len > INT_MAX)
        return -2;

    struct lps p;
    init_lps(&p, s, (int)len);
    int ok = 1;
    while (p.level < level) {
        ok = deepen1(&p);
        if (ok <= 0)
            break;
    }
    if (ok < 0) {
        free_lps(&p);
        return -1;
    }
    if (p.level == level && p.size > 0) {
        if (reserve_out(n + p.size) < 0) {
            free_lps(&p);
            return -1;
        }
        for (int i = 0; i < p.size; i++) {
            out_starts[n] = offset + (int64_t)p.cores[i].start;
            out_ends[n] = offset + (int64_t)p.cores[i].end;
            n++;
        }
    }
    free_lps(&p);
    return n;
}

/*
 * LCP cores of seq[0, len) at `level` (>= 1).
 *
 * The sequence is split at every character that is not A/C/G/T (either case)
 * and each piece is parsed on its own, so no core spans such a character.
 * Returns the number of cores and points *starts / *ends at arrays of that
 * length holding each core's [start, end) offsets in seq, ordered by start.
 * The arrays belong to the shim and are overwritten by the next call on the
 * same thread. Returns -1 if memory ran out, -2 if a piece is longer than
 * lcptools can take (INT_MAX), -3 on a bad argument.
 */
int64_t lcp_shim_cores(const char *seq, int64_t len, int level, const int64_t **starts, const int64_t **ends) {
    if (!seq || len < 0 || level < 1 || !starts || !ends)
        return -3;
    lcp_shim_init();

    int64_t n = 0, run_start = 0;
    for (int64_t i = 0; i <= len; i++) {
        if (i == len || !is_acgt(seq[i])) {
            n = run_cores(seq + run_start, i - run_start, run_start, level, n);
            if (n < 0)
                return n;
            run_start = i + 1;
        }
    }
    *starts = out_starts;
    *ends = out_ends;
    return n;
}
