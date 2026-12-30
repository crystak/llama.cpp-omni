// 03_prefetch_wait.cpp —— 缓存 + 预取，但每层都"等预取读完"（反面教材）
//
// 和 02 相比多了预取：把下一层要用的专家提前读进来。
// 但主线程在进入下一层之前会 wait_take()，等预取**整批**读完。
//
// 这就是早期的做法。真实代码注释记着代价：
//   K=8  时每 token 白等 54.6 ms
//   K=16 时每 token 白等 259 ms（比整步还长）
//
// 为什么等整批这么贵？预取 8 个里本层真用到的大概 6 个，
// 剩下 2 个是预测错的噪声，你却在等它们一起读完。

#include "common.h"

inline std::vector<int> predict(const Truth& t, int step, int L, std::mt19937& rng) {
    std::vector<int> out;
    if (L < 0 || L >= kNumLayers) return out;
    const auto& real = t.ids[step][L];
    for (int i = 0; i < 6 && i < (int)real.size(); ++i) out.push_back(real[i]);
    while ((int)out.size() < kExpertsPerToken) {
        int id = std::uniform_int_distribution<int>(0, kNumExperts - 1)(rng);
        if (std::find(out.begin(), out.end(), id) == out.end()) out.push_back(id);
    }
    std::sort(out.begin(), out.end());
    return out;
}

int main(int argc, char** argv) {
    const char* lib = (argc > 1) ? argv[1] : "lib.bin";
    ensure_library(lib);

    File f;
    if (!f.open(lib)) { printf("打不开 %s\n", lib); return 1; }
    char* buf = alloc_aligned(kExpertBytes);

    Truth truth(42);
    Stats st;
    std::mt19937 rng(7);
    std::vector<LayerCache> cache(kNumLayers);

    Prefetcher pf(lib);
    int64_t  wait_total_ns = 0;
    uint64_t  pf_filled = 0;      // 靠预取装进缓存的次数
    uint64_t  pf_used   = 0;      // 其中本层真的用到的

    const int64_t t_all0 = now_ns();

    for (int step = 0; step < kSteps; ++step) {
        for (int L = 0; L < kNumLayers; ++L) {
            LayerCache& c = cache[L];

            // ── 问题就在这里：先等预取整批读完 ──
            std::vector<int> want;
            {
                const int64_t w0 = now_ns();
                pf.wait_take(L, want);
                wait_total_ns += now_ns() - w0;
            }
            for (int id : want) {
                if (c.find(id) < 0) { c.install(id); ++pf_filled; }
            }

            for (int id : truth.ids[step][L]) {
                const int slot = c.find(id);
                if (slot >= 0) {
                    c.touch(slot);
                    ++st.hit;
                    if (!want.empty() && std::find(want.begin(), want.end(), id) != want.end())
                        ++pf_used;
                    continue;
                }
                const int64_t a = now_ns();
                const int n = f.pread_at(buf, kExpertBytes, expert_offset(id));
                const int64_t d = now_ns() - a;
                if (n > 0) st.add_read(d, n);
                c.install(id);
                ++st.miss;
            }

            // arm 下一层，然后算本层
            if (L + 1 < kNumLayers) {
                pf.submit(L + 1, predict(truth, step, L + 1, rng));
            }
            do_compute(truth.ids[step][L]);
        }
    }

    const int64_t total = now_ns() - t_all0;

    st.print("03 预取+等待", kSteps);
    printf("[diag] 等预取累计 %.1f ms（占墙钟 %.0f%%）\n",
           ms_of(wait_total_ns), total ? 100.0 * wait_total_ns / total : 0.0);
    printf("[io]   主线程读 %.1f MiB / %llu 次，预读线程读 %.1f MiB / %llu 次（耗时 %.1f ms）\n",
           st.bytes / 1048576.0, (unsigned long long)st.reads,
           pf.pref_bytes() / 1048576.0, (unsigned long long)pf.pref_reads(),
           ms_of(pf.pref_ns()));
    printf("[io]   合计从盘上读了 %.1f MiB（%llu 次系统调用）\n",
           (st.bytes + pf.pref_bytes()) / 1048576.0,
           (unsigned long long)(st.reads + pf.pref_reads()));
    printf("[diag] 预取装进缓存 %llu 次，本层真用上 %llu 次\n",
           (unsigned long long)pf_filled, (unsigned long long)pf_used);
    printf("[diag] 预取作业被丢弃 %llu 次\n", (unsigned long long)pf.skipped());
    printf("[time] 总墙钟 %.1f ms，平均每 token %.2f ms\n",
           ms_of(total), ms_of(total) / kSteps);
    printf("[说明] 命中率 %.1f%%，比 02 高；但等预取吃掉了一部分时间。\n",
           (st.hit + st.miss) ? 100.0 * st.hit / (double)(st.hit + st.miss) : 0.0);

    f.close();
    free_aligned(buf);
    return 0;
}
