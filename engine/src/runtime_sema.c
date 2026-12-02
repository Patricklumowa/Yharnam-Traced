#define _GNU_SOURCE
#include "runtime.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <errno.h>
#include <time.h>

#define ERR(n) ((int32_t)(UINT32_C(0x80020000) | (n)))

// Packed 64-bit atomic state per semaphore:
//   bits [0..31]  : count (0..maximum)
//   bits [32..60] : waiters count (number of WaitNodes currently enqueued in s->first)
//   bit  61       : SLOW_BIT (set while s->lock is actively mutating count/waiters)
//   bit  62       : DELETED_BIT (set permanently by sem_delete)
// Fast paths (uncontended wait/poll/signal) only succeed via CAS when
// (state & FAST_BLOCKED_MASK) == 0 (waiters == 0, SLOW_BIT == 0, DELETED_BIT == 0).
#define COUNT_MASK        0x00000000FFFFFFFFULL
#define WAITERS_SHIFT     32
#define WAITERS_MASK      0x1FFFFFFF00000000ULL
#define SLOW_BIT          (1ULL << 61)
#define DELETED_BIT       (1ULL << 62)
#define FAST_BLOCKED_MASK (WAITERS_MASK | SLOW_BIT | DELETED_BIT)

// Chunked O(1) lock-free semaphore table (256 * 1024 = 262,144 IDs max).
// Sema chunks stay allocated for the process lifetime so concurrent lookups and
// post-unlock signals never risk use-after-free on delete.
enum {
    SEMA_CHUNK_BITS = 10,
    SEMA_CHUNK_SIZE = 1 << SEMA_CHUNK_BITS,
    SEMA_CHUNK_MASK = SEMA_CHUNK_SIZE - 1,
    SEMA_MAX_CHUNKS = 256,
    SEMA_MAX_IDS    = SEMA_CHUNK_SIZE * SEMA_MAX_CHUNKS,
};

// Immortal per-thread wait node (a thread can block in at most one sem_wait at a time).
// Keeping each thread's WaitNode alive forever lets sem_signal/cancel/delete wake
// waiters AFTER releasing the per-semaphore mutex with zero stack UAF, zero lock
// convoy, and zero thundering herd.
typedef struct SemaWaitNode {
    _Alignas(64) int32_t need;
    int32_t result;
    int done;
    HostCond event;
    struct SemaWaitNode *next;
} SemaWaitNode;

typedef struct Sema {
    _Alignas(64) uint64_t state; // atomic: count | (waiters << 32) | SLOW_BIT | DELETED_BIT
    HostMutex lock;
    SemaWaitNode *first;
    SemaWaitNode *last;
    uint32_t waiters_cnt;
    uint32_t id;
    uint32_t attr;
    int32_t initial;
    int32_t maximum;
    int ready; // atomic release flag once metadata is initialized
    uint64_t acquired;
    uint64_t signaled;
    uint64_t timed_out;
    uint64_t lookups;
    char name[32];
} Sema;

static HostMutex create_lock = HOST_MUTEX_INIT;
static Sema *g_chunks[SEMA_MAX_CHUNKS];
static uint32_t g_next_id = 1; // atomic
static size_t g_created = 0;
static size_t g_deleted = 0;

static _Thread_local SemaWaitNode *tls_wait_node = NULL;

static inline void sema_cpu_pause(void) {
#ifdef _WIN32
    YieldProcessor();
#elif defined(__x86_64__) || defined(__i386__)
    __builtin_ia32_pause();
#endif
}

static unsigned sema_spin_limit(void) {
    static int cached = -1;
    if (__builtin_expect(cached < 0, 0)) {
        const char *e = getenv("BB_SEMA_SPIN");
        if (e && e[0]) {
            long v = strtol(e, NULL, 10);
            cached = (int)(v < 0 ? 0 : (v > 8192 ? 8192 : v));
        } else {
            // Brief user-space spin (~5-15 us) eliminates Windows kernel transitions
            // on short GX / Havok job-barrier handoffs without burning idle CPU.
            cached = 256;
        }
    }
    return (unsigned)cached;
}

static inline int sema_trace_enabled(void) {
    static int cached = -1;
    if (__builtin_expect(cached < 0, 0)) {
        const char *e = getenv("BB_TRACE_SEMA");
        cached = (e && e[0] && e[0] != '0') ? 1 : 0;
    }
    return cached;
}

static void host_check(int e) {
    if (e) {
        fprintf(stderr, "STOP: semaphore host error %d\n", e);
        exit(21);
    }
}

static uint64_t now_ns(void) { return host_monotonic_ns(); }

static SemaWaitNode *get_wait_node(void) {
    SemaWaitNode *w = tls_wait_node;
    if (__builtin_expect(w != NULL, 1)) return w;
    w = (SemaWaitNode *)calloc(1, sizeof(*w));
    if (!w) {
        fputs("STOP: out of memory allocating semaphore wait node\n", stderr);
        exit(21);
    }
#ifdef _WIN32
    host_cond_init(&w->event);
#else
    pthread_condattr_t attr;
    host_check(pthread_condattr_init(&attr));
    host_check(pthread_condattr_setclock(&attr, CLOCK_MONOTONIC));
    host_check(pthread_cond_init(&w->event, &attr));
    host_check(pthread_condattr_destroy(&attr));
#endif
    tls_wait_node = w;
    return w;
}

static inline Sema *sema_lookup(uint32_t id) {
    if (__builtin_expect(id == 0 || id >= SEMA_MAX_IDS, 0)) return NULL;
    uint32_t limit = __atomic_load_n(&g_next_id, __ATOMIC_ACQUIRE);
    if (__builtin_expect(id >= limit, 0)) return NULL;
    Sema *chunk = __atomic_load_n(&g_chunks[id >> SEMA_CHUNK_BITS], __ATOMIC_ACQUIRE);
    if (__builtin_expect(!chunk, 0)) return NULL;
    Sema *s = &chunk[id & SEMA_CHUNK_MASK];
    if (__builtin_expect(!__atomic_load_n(&s->ready, __ATOMIC_ACQUIRE), 0)) return NULL;
    return s;
}

static inline void enqueue_waiter(Sema *s, SemaWaitNode *w) {
    w->next = NULL;
    if (s->last) {
        s->last->next = w;
        s->last = w;
    } else {
        s->first = s->last = w;
    }
    ++s->waiters_cnt;
}

static inline void remove_waiter(Sema *s, SemaWaitNode *w) {
    SemaWaitNode *prev = NULL;
    SemaWaitNode *cur = s->first;
    while (cur && cur != w) {
        prev = cur;
        cur = cur->next;
    }
    if (!cur) return;
    if (prev) prev->next = cur->next;
    else s->first = cur->next;
    if (s->last == cur) s->last = prev;
    cur->next = NULL;
    --s->waiters_cnt;
}

static inline uint64_t pack_state(int32_t count, uint32_t waiters, uint64_t deleted_flag) {
    return (uint64_t)(uint32_t)count | ((uint64_t)waiters << WAITERS_SHIFT) | deleted_flag;
}

static ABI int32_t sem_create(uint32_t *out, const char *name, uint32_t attr,
                              int32_t initial, int32_t maximum, const void *options) {
    if (!out || !name || attr > 2 || initial < 0 || maximum <= 0 || initial > maximum)
        return ERR(22);
    if (options) {
        fputs("STOP: semaphore options are not implemented\n", stderr);
        exit(21);
    }
    host_lock(&create_lock);
    uint32_t id = g_next_id;
    if (id >= SEMA_MAX_IDS) {
        host_unlock(&create_lock);
        return ERR(28);
    }
    uint32_t ci = id >> SEMA_CHUNK_BITS;
    Sema *chunk = g_chunks[ci];
    if (!chunk) {
#ifdef _WIN32
        chunk = (Sema *)_aligned_malloc(sizeof(Sema) * SEMA_CHUNK_SIZE, 64);
#else
        if (posix_memalign((void **)&chunk, 64, sizeof(Sema) * SEMA_CHUNK_SIZE) != 0) chunk = NULL;
#endif
        if (!chunk) {
            host_unlock(&create_lock);
            return ERR(12);
        }
        memset(chunk, 0, sizeof(Sema) * SEMA_CHUNK_SIZE);
        __atomic_store_n(&g_chunks[ci], chunk, __ATOMIC_RELEASE);
    }
    Sema *s = &chunk[id & SEMA_CHUNK_MASK];
    host_mutex_init(&s->lock);
    s->id = id;
    s->attr = attr;
    s->initial = initial;
    s->maximum = maximum;
    s->first = s->last = NULL;
    s->waiters_cnt = 0;
    s->acquired = s->signaled = s->timed_out = s->lookups = 0;
    snprintf(s->name, sizeof s->name, "%s", name);
    __atomic_store_n(&s->state, (uint64_t)(uint32_t)initial, __ATOMIC_RELAXED);
    __atomic_store_n(&s->ready, 1, __ATOMIC_RELEASE);
    __atomic_store_n(&g_next_id, id + 1, __ATOMIC_RELEASE);
    ++g_created;
    *out = id;
    printf("Runtime: semaphore id=%u, attr=%u, initial=%d, max=%d\n", s->id, attr, initial, maximum);
    host_unlock(&create_lock);
    return 0;
}

static int32_t wait_count(uint32_t id, int32_t need, uint32_t *timeout, int block) {
    Sema *s = sema_lookup(id);
    if (__builtin_expect(!s, 0)) return ERR(3);
    const int32_t maximum = s->maximum;

    // 1) Lock-free atomic fast path: zero mutex, zero kernel syscalls when uncontended.
    uint64_t st = __atomic_load_n(&s->state, __ATOMIC_ACQUIRE);
    for (;;) {
        if (__builtin_expect((st & DELETED_BIT) != 0, 0)) return ERR(3);
        if (__builtin_expect(need <= 0 || need > maximum, 0)) return ERR(22);
        if (__builtin_expect((st & FAST_BLOCKED_MASK) == 0, 1)) {
            int32_t cur = (int32_t)(uint32_t)st;
            if (cur >= need) {
                uint64_t next = (uint64_t)(uint32_t)(cur - need);
                if (__atomic_compare_exchange_n(&s->state, &st, next, 1,
                                                     __ATOMIC_ACQ_REL, __ATOMIC_ACQUIRE)) {
                    return 0;
                }
                continue;
            }
            if (!block) return ERR(16);
            if (timeout && !*timeout) {
                __atomic_fetch_add(&s->timed_out, 1, __ATOMIC_RELAXED);
                return ERR(60);
            }
        }
        break;
    }

    // 2) Brief lock-free adaptive user-space spin (only when no FIFO waiters are queued ahead).
    if (block && !(timeout && !*timeout)) {
        const unsigned spin_max = sema_spin_limit();
        for (unsigned spin = 0; spin < spin_max; ++spin) {
            if ((st & FAST_BLOCKED_MASK) != 0) break;
            int32_t cur = (int32_t)(uint32_t)st;
            if (cur >= need) {
                uint64_t next = (uint64_t)(uint32_t)(cur - need);
                if (__atomic_compare_exchange_n(&s->state, &st, next, 1,
                                                     __ATOMIC_ACQ_REL, __ATOMIC_ACQUIRE)) {
                    return 0;
                }
                continue;
            }
            sema_cpu_pause();
            st = __atomic_load_n(&s->state, __ATOMIC_RELAXED);
        }
    }

    // 3) Per-semaphore slow path (isolated from all other semaphores).
    host_lock(&s->lock);
    st = __atomic_fetch_or(&s->state, SLOW_BIT, __ATOMIC_ACQ_REL) | SLOW_BIT;
    if (st & DELETED_BIT) {
        __atomic_fetch_and(&s->state, ~SLOW_BIT, __ATOMIC_RELEASE);
        host_unlock(&s->lock);
        return ERR(3);
    }
    int32_t cur = (int32_t)(uint32_t)st;
    if (need <= 0 || need > maximum) {
        __atomic_store_n(&s->state, pack_state(cur, s->waiters_cnt, 0), __ATOMIC_RELEASE);
        host_unlock(&s->lock);
        return ERR(22);
    }
    if (cur >= need) {
        cur -= need;
        ++s->acquired;
        __atomic_store_n(&s->state, pack_state(cur, s->waiters_cnt, 0), __ATOMIC_RELEASE);
        host_unlock(&s->lock);
        return 0;
    }
    if (!block) {
        __atomic_store_n(&s->state, pack_state(cur, s->waiters_cnt, 0), __ATOMIC_RELEASE);
        host_unlock(&s->lock);
        return ERR(16);
    }
    if (timeout && !*timeout) {
        ++s->timed_out;
        __atomic_store_n(&s->state, pack_state(cur, s->waiters_cnt, 0), __ATOMIC_RELEASE);
        host_unlock(&s->lock);
        return ERR(60);
    }

    if (sema_trace_enabled()) {
        fprintf(stderr, "Runtime: blocking wait on semaphore %u (need %d, count %d)\n", id, need, cur);
    }
    SemaWaitNode *w = get_wait_node();
    w->need = need;
    w->result = 0;
    w->done = 0;
    enqueue_waiter(s, w);
    // Publish waiters_cnt >= 1 (which keeps FAST_BLOCKED_MASK non-zero) and clear SLOW_BIT.
    __atomic_store_n(&s->state, pack_state(cur, s->waiters_cnt, 0), __ATOMIC_RELEASE);

    const uint64_t wait_start = runtime_wait_clock();
    const int slot = runtime_block_begin(RUNTIME_BLOCK_SEMA, id);
    uint64_t deadline = timeout ? now_ns() + (uint64_t)*timeout * 1000 : 0;
    while (!w->done) {
#ifdef _WIN32
        int e = 0;
        if (timeout) {
            uint64_t now = now_ns();
            e = now < deadline ? host_cond_timedwait(&w->event, &s->lock, deadline - now) : ETIMEDOUT;
        } else {
            host_cond_wait(&w->event, &s->lock);
        }
#else
        struct timespec end = { .tv_sec = (time_t)(deadline / 1000000000), .tv_nsec = (long)(deadline % 1000000000) };
        int e = timeout ? pthread_cond_timedwait(&w->event, &s->lock, &end) : pthread_cond_wait(&w->event, &s->lock);
#endif
        if (e == ETIMEDOUT && !w->done) {
            uint64_t cur_st = __atomic_fetch_or(&s->state, SLOW_BIT, __ATOMIC_ACQ_REL);
            remove_waiter(s, w);
            w->result = ERR(60);
            w->done = 1;
            ++s->timed_out;
            __atomic_store_n(&s->state,
                             pack_state((int32_t)(uint32_t)cur_st, s->waiters_cnt, cur_st & DELETED_BIT),
                             __ATOMIC_RELEASE);
        } else if (e != 0 && e != ETIMEDOUT) {
            host_check(e);
        }
    }
    runtime_block_end(slot);
    runtime_wait_note(2, runtime_wait_clock() - wait_start);
    int32_t result = w->result;
    if (!result) ++s->acquired;
    if (timeout) {
        uint64_t now = now_ns();
        *timeout = result ? 0 : (uint32_t)(now >= deadline ? 0 : (deadline - now) / 1000);
    }
    host_unlock(&s->lock);
    return result;
}

static ABI int32_t sem_wait(uint32_t id, int32_t need, uint32_t *timeout) {
    return wait_count(id, need, timeout, 1);
}

static ABI int32_t sem_poll(uint32_t id, int32_t need) {
    return wait_count(id, need, NULL, 0);
}

static ABI int32_t sem_signal(uint32_t id, int32_t count) {
    Sema *s = sema_lookup(id);
    if (__builtin_expect(!s, 0)) return ERR(3);
    const int32_t maximum = s->maximum;

    // 1) Lock-free atomic fast path when no waiters are parked in the kernel.
    uint64_t st = __atomic_load_n(&s->state, __ATOMIC_ACQUIRE);
    for (;;) {
        if (__builtin_expect((st & DELETED_BIT) != 0, 0)) return ERR(3);
        if (__builtin_expect((st & FAST_BLOCKED_MASK) == 0, 1)) {
            int32_t cur = (int32_t)(uint32_t)st;
            if (__builtin_expect(count <= 0 || count > maximum - cur, 0)) return ERR(22);
            uint64_t next = (uint64_t)(uint32_t)(cur + count);
            if (__atomic_compare_exchange_n(&s->state, &st, next, 1,
                                                 __ATOMIC_ACQ_REL, __ATOMIC_ACQUIRE)) {
                return 0;
            }
            continue;
        }
        break;
    }

    // 2) Slow path: per-semaphore lock; collect satisfied waiters and wake AFTER unlock!
    SemaWaitNode *to_wake[64];
    unsigned wake_count = 0;

    host_lock(&s->lock);
    st = __atomic_fetch_or(&s->state, SLOW_BIT, __ATOMIC_ACQ_REL) | SLOW_BIT;
    if (st & DELETED_BIT) {
        __atomic_fetch_and(&s->state, ~SLOW_BIT, __ATOMIC_RELEASE);
        host_unlock(&s->lock);
        return ERR(3);
    }
    int32_t cur = (int32_t)(uint32_t)st;
    int32_t result = 0;
    if (count <= 0 || count > maximum - cur) {
        result = ERR(22);
    } else {
        cur += count;
        ++s->signaled;
        SemaWaitNode *prev = NULL;
        SemaWaitNode *w = s->first;
        while (w) {
            SemaWaitNode *next = w->next;
            if (w->need > cur) {
                prev = w;
                w = next;
                continue;
            }
            cur -= w->need;
            if (prev) prev->next = next;
            else s->first = next;
            if (s->last == w) s->last = prev;
            w->next = NULL;
            --s->waiters_cnt;
            w->done = 1;
            if (wake_count < 64) {
                to_wake[wake_count++] = w;
            } else {
                host_cond_signal(&w->event);
            }
            w = next;
        }
    }
    __atomic_store_n(&s->state, pack_state(cur, s->waiters_cnt, 0), __ATOMIC_RELEASE);
    host_unlock(&s->lock);

    // Wake waiters outside s->lock to eliminate Windows SRWLOCK lock convoys!
    for (unsigned i = 0; i < wake_count; ++i) {
        host_cond_signal(&to_wake[i]->event);
    }
    return result;
}

static unsigned wake_all_locked(Sema *s, int32_t result, SemaWaitNode *to_wake[64]) {
    unsigned wake_count = 0;
    while (s->first) {
        SemaWaitNode *w = s->first;
        s->first = w->next;
        w->next = NULL;
        w->result = result;
        w->done = 1;
        --s->waiters_cnt;
        if (wake_count < 64) {
            to_wake[wake_count++] = w;
        } else {
            host_cond_signal(&w->event);
        }
    }
    s->last = NULL;
    return wake_count;
}

static ABI int32_t sem_cancel(uint32_t id, int32_t count, int32_t *waiters) {
    Sema *s = sema_lookup(id);
    if (!s) return ERR(3);
    SemaWaitNode *to_wake[64];
    unsigned wake_count = 0;

    host_lock(&s->lock);
    uint64_t st = __atomic_fetch_or(&s->state, SLOW_BIT, __ATOMIC_ACQ_REL) | SLOW_BIT;
    if (st & DELETED_BIT) {
        __atomic_fetch_and(&s->state, ~SLOW_BIT, __ATOMIC_RELEASE);
        host_unlock(&s->lock);
        return ERR(3);
    }
    int32_t cur = (int32_t)(uint32_t)st;
    int32_t result = 0;
    if (count > s->maximum) {
        result = ERR(22);
    } else {
        int32_t n = (int32_t)s->waiters_cnt;
        wake_count = wake_all_locked(s, ERR(85), to_wake);
        if (waiters) *waiters = n;
        cur = count < 0 ? s->initial : count;
    }
    __atomic_store_n(&s->state, pack_state(cur, s->waiters_cnt, 0), __ATOMIC_RELEASE);
    host_unlock(&s->lock);

    for (unsigned i = 0; i < wake_count; ++i) {
        host_cond_signal(&to_wake[i]->event);
    }
    return result;
}

static ABI int32_t sem_delete(uint32_t id) {
    Sema *s = sema_lookup(id);
    if (!s) return ERR(3);
    SemaWaitNode *to_wake[64];
    unsigned wake_count = 0;

    host_lock(&s->lock);
    uint64_t st = __atomic_fetch_or(&s->state, SLOW_BIT, __ATOMIC_ACQ_REL) | SLOW_BIT;
    if (st & DELETED_BIT) {
        __atomic_fetch_and(&s->state, ~SLOW_BIT, __ATOMIC_RELEASE);
        host_unlock(&s->lock);
        return ERR(3);
    }
    wake_count = wake_all_locked(s, ERR(13), to_wake);
    __atomic_store_n(&s->state, pack_state(0, 0, DELETED_BIT), __ATOMIC_RELEASE);
    host_unlock(&s->lock);

    __atomic_fetch_add(&g_deleted, 1, __ATOMIC_RELAXED);
    for (unsigned i = 0; i < wake_count; ++i) {
        host_cond_signal(&to_wake[i]->event);
    }
    return 0;
}

void runtime_sema_describe(uint32_t id, char *out, size_t size) {
    Sema *s = sema_lookup(id);
    if (!s) {
        snprintf(out, size, "semaphore %u (deleted)", id);
        return;
    }
    host_lock(&s->lock);
    uint64_t st = __atomic_load_n(&s->state, __ATOMIC_ACQUIRE);
    if (st & DELETED_BIT) {
        snprintf(out, size, "semaphore %u (deleted)", id);
    } else {
        int32_t cur = (int32_t)(uint32_t)st;
        int n = snprintf(out, size, "semaphore %u '%s', count %d of %d, waiters needing",
                         id, s->name, cur, s->maximum);
        for (SemaWaitNode *w = s->first; w && n > 0 && (size_t)n < size; w = w->next) {
            n += snprintf(out + n, size - (size_t)n, " %d", w->need);
        }
    }
    host_unlock(&s->lock);
}

unsigned runtime_sema_waiters(uint32_t id) {
    Sema *s = sema_lookup(id);
    if (!s) return 0;
    uint64_t st = __atomic_load_n(&s->state, __ATOMIC_ACQUIRE);
    if (st & DELETED_BIT) return 0;
    return (unsigned)((st & WAITERS_MASK) >> WAITERS_SHIFT);
}

uintptr_t runtime_sema_resolve(const char *name) {
    if (!strcmp(name, "188x57JYp0g#p#J")) return (uintptr_t)sem_create;
    if (!strcmp(name, "Zxa0VhQVTsk#p#J")) return (uintptr_t)sem_wait;
    if (!strcmp(name, "4czppHBiriw#p#J")) return (uintptr_t)sem_signal;
    if (!strcmp(name, "12wOHk8ywb0#p#J")) return (uintptr_t)sem_poll;
    if (!strcmp(name, "4DM06U2BNEY#p#J")) return (uintptr_t)sem_cancel;
    if (!strcmp(name, "R1Jvn8bSCW8#p#J")) return (uintptr_t)sem_delete;
    return 0;
}

void runtime_sema_census(uint64_t *live, uint64_t *found, uint64_t *steps) {
    size_t c = __atomic_load_n(&g_created, __ATOMIC_RELAXED);
    size_t d = __atomic_load_n(&g_deleted, __ATOMIC_RELAXED);
    *live = c >= d ? (uint64_t)(c - d) : 0;
    *found = 0;
    *steps = 0;
}

void runtime_sema_report(void) {
    uint64_t acq = 0, sig = 0, to = 0;
    uint32_t limit = __atomic_load_n(&g_next_id, __ATOMIC_ACQUIRE);
    for (uint32_t id = 1; id < limit && id < SEMA_MAX_IDS; ++id) {
        Sema *s = sema_lookup(id);
        if (!s) continue;
        acq += s->acquired;
        sig += s->signaled;
        to += s->timed_out;
    }
    size_t c = __atomic_load_n(&g_created, __ATOMIC_RELAXED);
    size_t d = __atomic_load_n(&g_deleted, __ATOMIC_RELAXED);
    printf("Runtime: semaphores created=%zu, deleted=%zu, slow_acquired=%llu, slow_signals=%llu, timeouts=%llu\n",
           c, d, (unsigned long long)acq, (unsigned long long)sig, (unsigned long long)to);
}
