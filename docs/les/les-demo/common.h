// common.h —— LES 教学 demo 的公共部分
//
// 这个文件只做四件事：
//   1. 造一个"专家库"文件（假的权重，但大小、布局、访问方式和真的对齐）
//   2. 提供跨平台的"按偏移读一段"函数（等价于真实代码里的 pread）
//   3. 模拟路由（每层选 8 个专家）
//   4. 统计并打印，字段刻意模仿真实 LES 日志
//
// 关键设计：用无缓冲 IO（Windows: FILE_FLAG_NO_BUFFERING / Linux: O_DIRECT），
// 这样每次读真的打到盘上，不会被操作系统的 page cache 偷偷加速。
// 真实 LES 里的 LLAMA_MOE_F_NOCACHE 干的就是这件事。

#pragma once
#include <cstdio>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <chrono>
#include <random>
#include <vector>
#include <algorithm>
#include <thread>
#include <mutex>
#include <condition_variable>
#include <atomic>
#include <string>

#ifdef _WIN32
#  include <windows.h>
#  include <malloc.h>
#else
#  ifndef _GNU_SOURCE
#    define _GNU_SOURCE
#  endif
#  include <fcntl.h>
#  include <unistd.h>
#endif

// ─────────────────────────────────────────────────────────────
// 场景常量：和真实 LES 同比例缩小
//   真实：40 层 × 256 专家 × 1.95 MiB，K=8
//   demo： 8 层 × 256 专家 × 256 KiB，K=8
// 缩小是为了几十秒内跑完，但"读一个专家要花多久"这个比例保留
// ─────────────────────────────────────────────────────────────
constexpr int kNumLayers        = 8;
constexpr int kNumExperts       = 256;
constexpr int kExpertBytes      = 256 * 1024;   // 256 KiB
constexpr int kExpertsPerToken  = 8;            // K = 8
constexpr int kSteps            = 200;          // 模拟生成 200 个 token

inline int64_t now_ns() {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(
               std::chrono::steady_clock::now().time_since_epoch()).count();
}
inline double ms_of(int64_t ns) { return (double)ns / 1e6; }

// ─────────────────────────────────────────────────────────────
// 对齐内存分配：无缓冲 IO 要求缓冲区地址按扇区对齐
// ─────────────────────────────────────────────────────────────
inline char* alloc_aligned(size_t n) {
#ifdef _WIN32
    return (char*)_aligned_malloc(n, 4096);
#else
    void* p = nullptr;
    if (posix_memalign(&p, 4096, n) != 0) return nullptr;
    return (char*)p;
#endif
}
inline void free_aligned(char* p) {
#ifdef _WIN32
    _aligned_free(p);
#else
    free(p);
#endif
}

// ─────────────────────────────────────────────────────────────
// 按偏移读一段：这就是真实代码里的 pread 的等价物
// ─────────────────────────────────────────────────────────────
struct File {
#ifdef _WIN32
    HANDLE h = INVALID_HANDLE_VALUE;
    bool open(const char* p) {
        h = CreateFileA(p, GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE,
                        nullptr, OPEN_EXISTING,
                        FILE_ATTRIBUTE_NORMAL | FILE_FLAG_NO_BUFFERING, nullptr);
        if (h == INVALID_HANDLE_VALUE) {
            // 有些文件系统不支持无缓冲，退回普通模式
            h = CreateFileA(p, GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE,
                            nullptr, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
        }
        return h != INVALID_HANDLE_VALUE;
    }
    int pread_at(void* dst, int n, int64_t off) {
        OVERLAPPED ov{};
        ov.Offset     = (DWORD)(off & 0xFFFFFFFFULL);
        ov.OffsetHigh = (DWORD)(off >> 32);
        DWORD got = 0;
        if (!ReadFile(h, dst, (DWORD)n, &got, &ov)) return -1;
        return (int)got;
    }
    void close() { if (h != INVALID_HANDLE_VALUE) { CloseHandle(h); h = INVALID_HANDLE_VALUE; } }
#else
    int fd = -1;
    bool open(const char* p) {
        fd = ::open(p, O_RDONLY | O_DIRECT);
        if (fd < 0) fd = ::open(p, O_RDONLY);   // 退回普通模式
        return fd >= 0;
    }
    int pread_at(void* dst, int n, int64_t off) { return (int)::pread(fd, dst, n, off); }
    void close() { if (fd >= 0) { ::close(fd); fd = -1; } }
#endif
};

// 专家 id → 文件偏移。
// 真实 LES 的"打包布局"保证了这个公式成立：id 连号 = 地址连号。
// 这也是后面"合并读"能成立的前提。
inline int64_t expert_offset(int expert) { return (int64_t)expert * kExpertBytes; }

// ─────────────────────────────────────────────────────────────
// 造"专家库"：256 个专家，每个 256 KiB，共 64 MB
// ─────────────────────────────────────────────────────────────
inline void make_library(const char* path) {
    FILE* f = fopen(path, "wb");
    if (!f) { perror("造库失败"); exit(1); }
    std::vector<char> buf(kExpertBytes);
    for (int e = 0; e < kNumExperts; ++e) {
        for (int i = 0; i < kExpertBytes; ++i) buf[i] = (char)((e * 31 + i) & 0xFF);
        fwrite(buf.data(), 1, buf.size(), f);
    }
    fclose(f);
    printf("[init] 造库完成 %s : %d 专家 × %d KiB = %.0f MB\n",
           path, kNumExperts, kExpertBytes / 1024,
           (double)kNumExperts * kExpertBytes / 1048576.0);
}

// 文件不存在就造一个
inline void ensure_library(const char* path) {
    FILE* f = fopen(path, "rb");
    if (f) {
        fseek(f, 0, SEEK_END);
        long sz = ftell(f);
        fclose(f);
        if (sz == (long)kNumExperts * kExpertBytes) return;
    }
    make_library(path);
}

// ─────────────────────────────────────────────────────────────
// 模拟路由：每层从 256 个专家里挑 8 个
//
// 真实路由有两个特征，这里都模拟了：
//   1. 层间偏好：每层有 32 个"热门专家"更容易被选中
//   2. 固定种子：同样输入永远同样输出（对应真实命令里的 --temp 0 -s 42）
// ─────────────────────────────────────────────────────────────
struct Router {
    std::mt19937 rng;
    std::vector<std::vector<int>> pools;   // pools[layer] = 该层的 32 个热门

    explicit Router(uint32_t seed = 42) : rng(seed) {
        pools.resize(kNumLayers);
        for (int L = 0; L < kNumLayers; ++L) {
            for (int i = 0; i < 32; ++i) {
                int id = (L * 7 + i * 3) % kNumExperts;
                if (std::find(pools[L].begin(), pools[L].end(), id) == pools[L].end())
                    pools[L].push_back(id);
            }
        }
    }

    std::vector<int> route(int layer) {
        std::vector<int> ids;
        ids.reserve(kExpertsPerToken);
        while ((int)ids.size() < kExpertsPerToken) {
            int id;
            if (std::uniform_int_distribution<int>(0, 99)(rng) < 60) {
                const auto& p = pools[layer];
                id = p[std::uniform_int_distribution<int>(0, (int)p.size() - 1)(rng)];
            } else {
                id = std::uniform_int_distribution<int>(0, kNumExperts - 1)(rng);
            }
            if (std::find(ids.begin(), ids.end(), id) == ids.end()) ids.push_back(id);
        }
        std::sort(ids.begin(), ids.end());   // 升序，便于观察"连号"
        return ids;
    }
};

// 把所有 (step, layer) 的真实路由预先生成好。
// 这样"预测下一层"就能用未来的真实值来模拟（见 03/04）。
struct Truth {
    std::vector<std::vector<std::vector<int>>> ids;   // ids[step][layer]
    explicit Truth(uint32_t seed = 42) {
        Router r(seed);
        ids.resize(kSteps);
        for (int s = 0; s < kSteps; ++s) {
            ids[s].resize(kNumLayers);
            for (int L = 0; L < kNumLayers; ++L) ids[s][L] = r.route(L);
        }
    }
};

// ─────────────────────────────────────────────────────────────
// 统计：字段刻意模仿真实 LES 日志
//   miss / hit / bytes / syscalls / pread_wall / pread_sum / par
// ─────────────────────────────────────────────────────────────
struct Stats {
    uint64_t miss = 0, hit = 0;
    uint64_t bytes = 0, reads = 0, syscalls = 0;
    int64_t  wall_ns = 0, sum_ns = 0, max_ns = 0;

    void add_read(int64_t ns, int nbytes) {
        ++reads;
        ++syscalls;
        bytes += (uint64_t)nbytes;
        sum_ns += ns;
        wall_ns += ns;                 // 单线程时等于 sum；
        if (ns > max_ns) max_ns = ns;  // 多线程版本会单独维护 wall
    }
    void add_syscall() { ++syscalls; }

    double par() const { return wall_ns > 0 ? (double)sum_ns / (double)wall_ns : 0.0; }

    void print(const char* tag, uint64_t steps) const {
        printf("[stat] %-16s steps=%llu miss=%llu hit=%llu bytes=%.1fMiB "
               "syscalls=%llu pread_wall=%.1fms pread_sum=%.1fms max=%.2fms par=%.2f\n",
               tag,
               (unsigned long long)steps,
               (unsigned long long)miss,
               (unsigned long long)hit,
               (double)bytes / 1048576.0,
               (unsigned long long)syscalls,
               ms_of(wall_ns), ms_of(sum_ns), ms_of(max_ns), par());
    }
};

// ─────────────────────────────────────────────────────────────
// 每层的车位表（slot 缓存）+ LRU 淘汰
//
// 02 / 03 / 04 共用这一份。这样它们之间唯一的差别就只剩"预取策略"，
// 对比才干净。真实代码里这个结构叫 decode 窗口。
// ─────────────────────────────────────────────────────────────
constexpr int kSlotsPerLayer = 48;

struct LayerCache {
    std::vector<int>     experts;   // experts[i] = 车位 i 里的专家，-1 表示空
    std::vector<int64_t> age;       // 最近一次使用的时间戳
    int64_t  tick = 0;
    uint64_t evict = 0;

    LayerCache() : experts(kSlotsPerLayer, -1), age(kSlotsPerLayer, 0) {}

    int find(int e) const {
        for (int i = 0; i < kSlotsPerLayer; ++i)
            if (experts[i] == e) return i;
        return -1;
    }
    void touch(int slot) { age[slot] = ++tick; }

    int install(int e) {
        for (int i = 0; i < kSlotsPerLayer; ++i) {
            if (experts[i] < 0) { experts[i] = e; age[i] = ++tick; return i; }
        }
        int oldest = 0;
        for (int i = 1; i < kSlotsPerLayer; ++i)
            if (age[i] < age[oldest]) oldest = i;
        experts[oldest] = e;
        age[oldest] = ++tick;
        ++evict;
        return oldest;
    }
};

// ─────────────────────────────────────────────────────────────
// 常驻预读线程：供 03 / 04 复用
//
// 它只做一件事：主线程 submit(下一层的专家 id)，它去读。
// 读进自己的缓冲区，然后发布"这批 id 已就绪"。
//
// 注意：为了突出"等 vs 不等"的时序差别，demo 把"这批 id 已就绪"
// 直接当作"数据已在内存"。真实实现里数据要搬进 slot，会更复杂，
// 但那不影响这里要演示的结论。
// ─────────────────────────────────────────────────────────────
class Prefetcher {
public:
    explicit Prefetcher(const char* path) : path_(path) {
        buf_ = alloc_aligned(kExpertBytes);
        th_ = std::thread(&Prefetcher::loop, this);
    }
    ~Prefetcher() {
        { std::lock_guard<std::mutex> lk(m_); stop_ = true; }
        cv_.notify_all();
        if (th_.joinable()) th_.join();
        free_aligned(buf_);
    }

    // 提交作业。如果上一次还没读完，直接丢弃本次（这就是真实代码里的"背压"）。
    void submit(int layer, std::vector<int> ids) {
        std::lock_guard<std::mutex> lk(m_);
        if (busy_) { ++skipped_; return; }
        job_layer_ = layer;
        job_ids_   = std::move(ids);
        busy_      = true;
        cv_.notify_one();
    }

    // 不等：只拿"已经读完"的结果。没读完就返回 false，主路径自己读。
    bool try_take(int layer, std::vector<int>& out) {
        std::lock_guard<std::mutex> lk(m_);
        if (busy_ || done_layer_ != layer) return false;
        out = done_ids_;
        return true;
    }

    // 等：读完了才返回（03 这个反面教材用它）
    void wait_take(int layer, std::vector<int>& out) {
        std::unique_lock<std::mutex> lk(m_);
        cv_done_.wait(lk, [&] { return !busy_; });
        if (done_layer_ == layer) out = done_ids_;
        else out.clear();
    }

    uint64_t skipped() const { return skipped_.load(); }
    bool busy_now() { std::lock_guard<std::mutex> lk(m_); return busy_; }

    // 预读线程自己读了多少——真实 LES 日志里的 pfread / pfpub 就是这些
    uint64_t pref_reads() const { return pref_reads_.load(); }
    uint64_t pref_bytes() const { return pref_bytes_.load(); }
    int64_t  pref_ns()    const { return pref_ns_.load(); }

private:
    void loop() {
        File f;
        if (!f.open(path_.c_str())) { printf("[warn] 预读线程打不开文件\n"); return; }
        for (;;) {
            std::vector<int> ids;
            int layer = -1;
            {
                std::unique_lock<std::mutex> lk(m_);
                cv_.wait(lk, [&] { return busy_ || stop_; });
                if (stop_) break;
                ids   = job_ids_;
                layer = job_layer_;
            }
            for (int id : ids) {
                const int64_t a = now_ns();
                const int n = f.pread_at(buf_, kExpertBytes, expert_offset(id));
                pref_ns_ += now_ns() - a;
                if (n > 0) { ++pref_reads_; pref_bytes_ += (uint64_t)n; }
            }
            {
                std::lock_guard<std::mutex> lk(m_);
                done_ids_   = ids;
                done_layer_ = layer;
                busy_       = false;
            }
            cv_done_.notify_all();
        }
        f.close();
    }

    std::string path_;
    char* buf_ = nullptr;
    std::thread th_;
    std::mutex m_;
    std::condition_variable cv_, cv_done_;
    bool busy_ = false, stop_ = false;
    int job_layer_ = -1, done_layer_ = -1;
    std::vector<int> job_ids_, done_ids_;
    std::atomic<uint64_t> skipped_{0};
    std::atomic<uint64_t> pref_reads_{0}, pref_bytes_{0};
    std::atomic<int64_t>  pref_ns_{0};
};

// ─────────────────────────────────────────────────────────────
// 模拟"算一个专家"的耗时。真实里是做矩阵乘。
//
// 这个数很关键：计算耗时决定了预取有没有机会"藏在计算后面"。
// 如果计算太快，预读线程永远追不上，04 就会看起来毫无收益——
// 那不是机制没效，是场景不真实。
//
// 真实参考：40 层、每 token 约 147 ms → 每层约 3.7 ms，其中读盘 0.5-2.5 ms。
// demo 是 8 层，目标：每层算 8 个专家约 3 ms，读 8 个约 1.6 ms。
// 计算比读重，这样预取才有足够的时间窗口藏在计算后面——真实设备也是这样。
inline double compute_one_expert(int expert, int iters = 200000) {
    volatile double acc = 0.0;
    for (int i = 0; i < iters; ++i) acc += (double)((expert + i) & 0xFF) * 1e-9;
    return acc;
}

// 算一批专家。结果写进 g_sink，防止被编译器整个优化掉。
inline volatile double g_sink = 0.0;
inline void do_compute(const std::vector<int>& ids) {
    double acc = 0.0;
    for (int id : ids) acc += compute_one_expert(id);
    g_sink += acc;
}
