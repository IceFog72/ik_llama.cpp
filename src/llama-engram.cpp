#include "llama-engram.h"
#include "llama-impl.h"

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <cstdio>
#include <condition_variable>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <functional>
#include <mutex>
#include <thread>
#include <unordered_map>

#if defined(__linux__)
#include <fcntl.h>
#include <sys/mman.h>
#include <unistd.h>
#endif

namespace {

// Index tasks on a fixed set of threads. The caller also works on its own batch, so a batch
// always finishes. Urgent batches (a ubatch waiting on its rows) go ahead of prefetch.
struct task_pool {
    struct batch {
        std::function<void(size_t)> fn;
        size_t n = 0;
        std::atomic<size_t> next{0};
        std::atomic<size_t> done{0};
        std::mutex m;
        std::condition_variable cv;
    };

    explicit task_pool(int n_threads) {
        for (int i = 0; i < n_threads; ++i) {
            threads.emplace_back([this] { worker(); });
        }
    }

    ~task_pool() {
        {
            std::lock_guard<std::mutex> lk(m);
            stop = true;
        }
        cv.notify_all();
        for (auto & t : threads) {
            t.join();
        }
    }

    void run(size_t n, std::function<void(size_t)> fn, bool urgent) {
        if (n == 0) {
            return;
        }
        if (n == 1) {
            fn(0);
            return;
        }
        auto b = std::make_shared<batch>();
        b->fn = std::move(fn);
        b->n  = n;
        {
            std::lock_guard<std::mutex> lk(m);
            if (urgent) {
                q.push_front(b);
            } else {
                q.push_back(b);
            }
        }
        cv.notify_all();
        work(*b);
        std::unique_lock<std::mutex> lk(b->m);
        b->cv.wait(lk, [&] { return b->done.load() == b->n; });
    }

private:
    static void work(batch & b) {
        for (size_t i; (i = b.next.fetch_add(1)) < b.n; ) {
            b.fn(i);
            if (b.done.fetch_add(1) + 1 == b.n) {
                std::lock_guard<std::mutex> lk(b.m);
                b.cv.notify_all();
            }
        }
    }

    void worker() {
        for (;;) {
            std::shared_ptr<batch> b;
            {
                std::unique_lock<std::mutex> lk(m);
                cv.wait(lk, [&] { return stop || !q.empty(); });
                if (stop) {
                    return;
                }
                b = q.front();
                if (b->next.load() >= b->n) {
                    q.pop_front();
                    continue;
                }
            }
            work(*b);
        }
    }

    std::vector<std::thread> threads;
    std::deque<std::shared_ptr<batch>> q;
    std::mutex m;
    std::condition_variable cv;
    bool stop = false;
};

// 32 reads in flight reach ~90% of the random 4 KiB IOPS of a consumer NVMe (970 EVO Plus:
// 131k at 32, 146k at 128); the threads sleep between batches.
constexpr int    N_IO_THREADS    = 32;
constexpr size_t DIRECT_ALIGN    = 4096;
constexpr int    WAYS            = 8;
constexpr size_t READY_CHUNK     = 256;  // prefetch marks rows ready this many reads at a time
constexpr size_t DEQUANT_CHUNK   = 2048;

enum slot_state : uint8_t { SLOT_EMPTY = 0, SLOT_LOADING = 1, SLOT_READY = 2 };

#if defined(__linux__)
struct aligned_buf {
    void * p = nullptr;
    size_t size = 0;
    ~aligned_buf() { free(p); }
    uint8_t * get(size_t n) {
        if (size < n) {
            free(p);
            p = nullptr;
            if (posix_memalign(&p, DIRECT_ALIGN, n) != 0) {
                GGML_ABORT("engram: out of memory for a read buffer");
            }
            size = n;
        }
        return (uint8_t *) p;
    }
};
#endif

} // namespace

struct llama_engram_reader::impl {
    table_info info;
    size_t row_bytes = 0;
    ggml_to_float_t to_float = nullptr;

    int  fd     = -1;
    bool direct = false;

    // set-associative row cache; n_sets == 0 disables it
    size_t n_sets = 0;
    std::vector<int32_t>  tag;
    std::vector<uint32_t> stamp;
    std::vector<uint8_t>  state;
    std::vector<uint8_t>  data;
    uint32_t clock = 0;
    std::mutex cm;
    std::condition_variable ccv;

    std::unique_ptr<task_pool> pool;

    // prefetch job, guarded by jm
    bool use_prefetch = false;
    std::mutex jm;
    std::condition_variable jcv;
    std::vector<int32_t> job_ids;
    size_t   job_segment = 0;
    uint64_t job_gen     = 0;   // newest job
    bool     job_pending = false;
    uint64_t req_gen     = 0;   // job the prefetcher works on
    size_t   requested   = 0;   // ids [0, requested) of req_gen are requested or cached
    bool     stop        = false;
    std::thread prefetcher;

    ~impl() {
        if (prefetcher.joinable()) {
            {
                std::lock_guard<std::mutex> lk(jm);
                stop = true;
            }
            jcv.notify_all();
            prefetcher.join();
        }
        pool.reset();
#if defined(__linux__)
        if (fd >= 0) {
            close(fd);
        }
#endif
    }

    uint8_t * slot_ptr(size_t s) { return data.data() + s * row_bytes; }

    size_t set_of(int32_t id) const {
        return (size_t) (((uint64_t) (uint32_t) id * 0x9E3779B97F4A7C15ull) >> 32) % n_sets;
    }

    // cm held
    ptrdiff_t find(int32_t id) const {
        const size_t base = set_of(id) * WAYS;
        for (int w = 0; w < WAYS; ++w) {
            if (state[base + w] != SLOT_EMPTY && tag[base + w] == id) {
                return (ptrdiff_t) (base + w);
            }
        }
        return -1;
    }

    // cm held. Takes an empty way, else the least recently used ready way; -1 when all are loading.
    ptrdiff_t claim(int32_t id) {
        const size_t base = set_of(id) * WAYS;
        ptrdiff_t best = -1;
        for (int w = 0; w < WAYS; ++w) {
            const size_t s = base + w;
            if (state[s] == SLOT_EMPTY) {
                best = (ptrdiff_t) s;
                break;
            }
            if (state[s] == SLOT_READY && (best < 0 || (int32_t) (stamp[s] - stamp[best]) < 0)) {
                best = (ptrdiff_t) s;
            }
        }
        if (best >= 0) {
            tag[best]   = id;
            state[best] = SLOT_LOADING;
            stamp[best] = ++clock;
        }
        return best;
    }

    void read_row(int32_t id, uint8_t * out) const {
#if defined(__linux__)
        if (id < 0 || id >= info.n_rows) {
            GGML_ABORT("engram: row %d outside the table (%lld rows)", id, (long long) info.n_rows);
        }
        const uint64_t off = info.file_offset + (uint64_t) id * row_bytes;
        uint8_t * dst = out;
        uint64_t  pos = off;
        size_t    len = row_bytes;
        size_t    skip = 0;
        thread_local aligned_buf tb;
        if (direct) {
            pos  = off & ~(uint64_t) (DIRECT_ALIGN - 1);
            skip = (size_t) (off - pos);
            len  = (skip + row_bytes + DIRECT_ALIGN - 1) / DIRECT_ALIGN * DIRECT_ALIGN;
            dst  = tb.get(len);
        }
        size_t got = 0;
        while (got < skip + row_bytes) {
            const ssize_t r = pread(fd, dst + got, len - got, (off_t) (pos + got));
            if (r < 0 && errno == EINTR) {
                continue;
            }
            if (r <= 0) {
                GGML_ABORT("engram: reading row %d of %s failed: %s", id, info.path.c_str(),
                        r < 0 ? strerror(errno) : "unexpected end of file");
            }
            got += (size_t) r;
        }
        if (direct) {
            memcpy(out, dst + skip, row_bytes);
        }
#else
        GGML_UNUSED(id);
        GGML_UNUSED(out);
#endif
    }

    void dequant(const uint8_t * raw, size_t n, float * dst) {
        const int64_t ne0 = info.ne0;
        pool->run((n + DEQUANT_CHUNK - 1) / DEQUANT_CHUNK, [&](size_t c) {
            const size_t first = c * DEQUANT_CHUNK;
            const size_t last  = std::min(n, first + DEQUANT_CHUNK);
            for (size_t i = first; i < last; ++i) {
                if (info.type == GGML_TYPE_F32) {
                    memcpy(dst + i * ne0, raw + i * row_bytes, row_bytes);
                } else {
                    to_float(raw + i * row_bytes, dst + i * ne0, ne0);
                }
            }
        }, true);
    }

    // background: request one segment's pages from the page cache
    void request_pages(const int32_t * ids, size_t n) {
#if defined(__linux__)
        const size_t page = (size_t) sysconf(_SC_PAGESIZE);
        std::vector<uintptr_t> pages;
        pages.reserve(n + n / 8);
        for (size_t i = 0; i < n; ++i) {
            const uintptr_t a = (uintptr_t) info.mapped + (size_t) ids[i] * row_bytes;
            for (uintptr_t p = a & ~(uintptr_t) (page - 1); p < a + row_bytes; p += page) {
                pages.push_back(p);
            }
        }
        std::sort(pages.begin(), pages.end());
        pages.erase(std::unique(pages.begin(), pages.end()), pages.end());
        constexpr size_t per_task = 64;
        pool->run((pages.size() + per_task - 1) / per_task, [&](size_t t) {
            const size_t last = std::min(pages.size(), (t + 1) * per_task);
            for (size_t i = t * per_task; i < last; ) {
                size_t j = i + 1;  // merge runs of adjacent pages into one call
                while (j < last && pages[j] == pages[j - 1] + page) {
                    ++j;
                }
                posix_madvise((void *) pages[i], (j - i) * page, POSIX_MADV_WILLNEED);
                i = j;
            }
        }, false);
#else
        GGML_UNUSED(ids);
        GGML_UNUSED(n);
#endif
    }

    // background: read one segment's missing rows into the cache
    void fill(const int32_t * ids, size_t n) {
        std::vector<int32_t> uniq(ids, ids + n);
        std::sort(uniq.begin(), uniq.end());
        uniq.erase(std::unique(uniq.begin(), uniq.end()), uniq.end());

        std::vector<std::pair<int32_t, size_t>> claims;
        {
            std::lock_guard<std::mutex> lk(cm);
            for (int32_t id : uniq) {
                if (find(id) >= 0) {
                    continue;
                }
                const ptrdiff_t s = claim(id);
                if (s >= 0) {
                    claims.emplace_back(id, (size_t) s);
                }
            }
        }
        // a claimed slot is loading: no other thread writes or evicts it, so its bytes fill unlocked
        for (size_t first = 0; first < claims.size(); first += READY_CHUNK) {
            const size_t last = std::min(claims.size(), first + READY_CHUNK);
            pool->run(last - first, [&](size_t k) {
                const auto & c = claims[first + k];
                read_row(c.first, slot_ptr(c.second));
            }, false);
            {
                std::lock_guard<std::mutex> lk(cm);
                for (size_t k = first; k < last; ++k) {
                    state[claims[k].second] = SLOT_READY;
                }
            }
            ccv.notify_all();
        }
    }

    void prefetch_loop() {
        for (;;) {
            std::vector<int32_t> ids;
            size_t   seg;
            uint64_t gen;
            {
                std::unique_lock<std::mutex> lk(jm);
                jcv.wait(lk, [&] { return stop || job_pending; });
                if (stop) {
                    return;
                }
                ids = std::move(job_ids);
                seg = job_segment;
                gen = job_gen;
                job_pending = false;
                req_gen   = gen;
                requested = 0;
            }
            bool superseded = false;
            for (size_t first = 0; first < ids.size(); first += seg) {
                {
                    std::lock_guard<std::mutex> lk(jm);
                    superseded = stop || job_gen != gen;
                }
                if (superseded) {
                    break;
                }
                const size_t last = std::min(ids.size(), first + seg);
                if (n_sets > 0) {
                    fill(ids.data() + first, last - first);
                } else {
                    request_pages(ids.data() + first, last - first);
                }
                {
                    std::lock_guard<std::mutex> lk(jm);
                    if (req_gen == gen) {
                        requested = last;
                    }
                }
                jcv.notify_all();
            }
            if (!superseded) {
                std::lock_guard<std::mutex> lk(jm);
                if (req_gen == gen) {
                    requested = SIZE_MAX;  // a waiter asking past the job's end must not block
                }
            }
            jcv.notify_all();
        }
    }
};

llama_engram_reader::llama_engram_reader() : p(std::make_unique<impl>()) {}
llama_engram_reader::~llama_engram_reader() = default;

std::unique_ptr<llama_engram_reader> llama_engram_reader::create(const table_info & info, size_t cache_bytes, bool prefetch) {
#if defined(__linux__)
    const size_t row_bytes = ggml_row_size(info.type, info.ne0);
    const auto traits = ggml_internal_get_type_traits(info.type);
    if (info.type != GGML_TYPE_F32 && traits.to_float == nullptr) {
        LLAMA_LOG_WARN("%s: the %s table type has no dequantizer; engram cache and prefetch are off\n",
                __func__, ggml_type_name(info.type));
        return nullptr;
    }
    if (cache_bytes == 0 && info.mapped == nullptr) {
        LLAMA_LOG_WARN("%s: the table is not mapped from the file, so --engram-prefetch has nothing to load\n", __func__);
        return nullptr;
    }

    std::unique_ptr<llama_engram_reader> r(new llama_engram_reader());
    impl & d = *r->p;
    d.info      = info;
    d.row_bytes = row_bytes;
    d.to_float  = traits.to_float;

    if (cache_bytes > 0) {
        d.fd = open(info.path.c_str(), O_RDONLY | O_DIRECT | O_CLOEXEC);
        if (d.fd >= 0) {
            // a file system can accept O_DIRECT at open and still reject the reads
            aligned_buf probe;
            const off_t at = (off_t) (info.file_offset & ~(uint64_t) (DIRECT_ALIGN - 1));
            if (pread(d.fd, probe.get(DIRECT_ALIGN), DIRECT_ALIGN, at) < 0) {
                close(d.fd);
                d.fd = -1;
            } else {
                d.direct = true;
            }
        }
        if (d.fd < 0) {
            d.fd = open(info.path.c_str(), O_RDONLY | O_CLOEXEC);
            if (d.fd < 0) {
                LLAMA_LOG_WARN("%s: cannot open %s (%s); engram cache is off\n", __func__, info.path.c_str(), strerror(errno));
                return nullptr;
            }
            LLAMA_LOG_WARN("%s: O_DIRECT is not available for %s; cache misses go through the page cache\n",
                    __func__, info.path.c_str());
        }
        d.n_sets = std::max<size_t>(1, cache_bytes / (row_bytes * WAYS));
        const size_t n_slots = d.n_sets * WAYS;
        d.tag.assign(n_slots, -1);
        d.stamp.assign(n_slots, 0);
        d.state.assign(n_slots, SLOT_EMPTY);
        d.data.resize(n_slots * row_bytes);
    }

    d.pool = std::make_unique<task_pool>(N_IO_THREADS);
    d.use_prefetch = prefetch;
    if (prefetch) {
        d.prefetcher = std::thread([&d] { d.prefetch_loop(); });
    }

    char cache_desc[96] = "off";
    if (cache_bytes > 0) {
        snprintf(cache_desc, sizeof(cache_desc), "%.0f MiB, %zu rows, %d-way, %s", d.data.size() / 1048576.0,
                d.n_sets * WAYS, WAYS, d.direct ? "O_DIRECT" : "buffered");
    }
    LLAMA_LOG_INFO("%s: engram table %s, %lld rows x %zu B; cache %s; prefetch %s\n", __func__,
            ggml_type_name(info.type), (long long) info.n_rows, row_bytes, cache_desc, prefetch ? "on" : "off");
    return r;
#else
    GGML_UNUSED(info);
    GGML_UNUSED(cache_bytes);
    GGML_UNUSED(prefetch);
    LLAMA_LOG_WARN("%s: --engram-cache and --engram-prefetch are only supported on Linux; ignoring them\n", __func__);
    return nullptr;
#endif
}

bool llama_engram_reader::caching() const { return p->n_sets > 0; }
bool llama_engram_reader::prefetching() const { return p->use_prefetch; }
int64_t llama_engram_reader::row_dim() const { return p->info.ne0; }

uint64_t llama_engram_reader::prefetch(std::vector<int32_t> ids, size_t segment) {
    impl & d = *p;
    uint64_t gen;
    {
        std::lock_guard<std::mutex> lk(d.jm);
        d.job_ids     = std::move(ids);
        d.job_segment = std::max<size_t>(1, segment);
        d.job_pending = true;
        gen = ++d.job_gen;
    }
    d.jcv.notify_all();
    return gen;
}

bool llama_engram_reader::wait_requested(uint64_t job, size_t end) {
    impl & d = *p;
    std::unique_lock<std::mutex> lk(d.jm);
    d.jcv.wait(lk, [&] { return d.stop || d.job_gen != job || (d.req_gen == job && d.requested >= end); });
    return !d.stop && d.job_gen == job;
}

void llama_engram_reader::gather(const int32_t * ids, size_t n, float * dst) {
    impl & d = *p;
    GGML_ASSERT(d.n_sets > 0);
    const size_t rb = d.row_bytes;

    std::vector<uint8_t> raw(n * rb);
    struct own { int32_t id; ptrdiff_t slot; };
    std::vector<own> mine;                              // rows this call reads
    std::unordered_map<int32_t, size_t> mine_of;
    std::vector<std::pair<size_t, size_t>> users;       // (position, index into mine)
    std::vector<size_t> waits;                          // positions another thread is loading
    {
        std::lock_guard<std::mutex> lk(d.cm);
        for (size_t i = 0; i < n; ++i) {
            const int32_t id = ids[i];
            if (auto it = mine_of.find(id); it != mine_of.end()) {
                users.emplace_back(i, it->second);
                continue;
            }
            ptrdiff_t s = d.find(id);
            if (s >= 0 && d.state[s] == SLOT_READY) {
                memcpy(raw.data() + i * rb, d.slot_ptr(s), rb);
                d.stamp[s] = ++d.clock;
                continue;
            }
            if (s >= 0) {
                waits.push_back(i);
                continue;
            }
            s = d.claim(id);  // -1: every way of the set is loading, read without caching
            mine_of.emplace(id, mine.size());
            users.emplace_back(i, mine.size());
            mine.push_back({ id, s });
        }
    }

    std::vector<uint8_t> mine_raw(mine.size() * rb);
    d.pool->run(mine.size(), [&](size_t k) { d.read_row(mine[k].id, mine_raw.data() + k * rb); }, true);
    if (!mine.empty()) {
        {
            std::lock_guard<std::mutex> lk(d.cm);
            for (size_t k = 0; k < mine.size(); ++k) {
                if (mine[k].slot >= 0) {
                    memcpy(d.slot_ptr(mine[k].slot), mine_raw.data() + k * rb, rb);
                    d.state[mine[k].slot] = SLOT_READY;
                }
            }
        }
        d.ccv.notify_all();
    }
    for (const auto & u : users) {
        memcpy(raw.data() + u.first * rb, mine_raw.data() + u.second * rb, rb);
    }

    // this call's own claims are ready now, so waiting here cannot cycle with another reader
    std::vector<size_t> fallback;
    if (!waits.empty()) {
        std::unique_lock<std::mutex> lk(d.cm);
        for (size_t i : waits) {
            for (;;) {
                const ptrdiff_t s = d.find(ids[i]);
                if (s >= 0 && d.state[s] == SLOT_READY) {
                    memcpy(raw.data() + i * rb, d.slot_ptr(s), rb);
                    d.stamp[s] = ++d.clock;
                    break;
                }
                if (s < 0) {  // evicted before this call saw it ready
                    fallback.push_back(i);
                    break;
                }
                d.ccv.wait(lk);
            }
        }
    }
    d.pool->run(fallback.size(), [&](size_t k) { d.read_row(ids[fallback[k]], raw.data() + fallback[k] * rb); }, true);

    d.dequant(raw.data(), n, dst);
}
