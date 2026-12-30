// 04_prefetch_async.cpp —— 缓存 + 预取，但主线程**不等**
//
// 和 03 相比只改了一处：
//   03: pf.wait_take(...)   ← 等预取整批读完
//   04: pf.try_take(...)    ← 只拿"已经读完"的，没读完就算了
//
// 这一处就是真实 LES 2.0 里最值钱的改动。真实代码注释原话：
//   缓存和预读之所以看起来"互斥"，真正原因是同步等待，不是两者本质冲突。
//
// 代价：预取可能没赶上，那部分读白做（浪费 IO，但不阻塞主线程）。
// 收益：主线程一秒都不等，读和算真正并行。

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
    uint64_t pf_ready_layers = 0;   // 主线程到这一层时预取已就绪
    uint64_t pf_late_layers  = 0;   // 到这一层时还没读完（只好自己读）
    uint64_t pf_filled = 0, pf_used = 0;
    uint64_t blocked = 0;           // 意外阻塞计数，应该为 0

    const int64_t t_all0 = now_ns();

    for (int step = 0; step < kSteps; ++step) {
        for (int L = 0; L < kNumLayers; ++L) {
            LayerCache& c = cache[L];

            // ── 关键：只问"好了没"，绝不等待 ──
            std::vector<int> want;
            const int64_t w0 = now_ns();
            const bool ready = pf.try_take(L, want);
            const int64_t wd = now_ns() - w0;
            if (wd > 1000000) ++blocked;      // 超过 1ms 说明意外阻塞了

            if (ready) {
                ++pf_ready_layers;
                for (int id : want) {
                    if (c.find(id) < 0) { c.install(id); ++pf_filled; }
                }
            } else {
                ++pf_late_layers;
            }

            for (int id : truth.ids[step][L]) {
                const int slot = c.find(id);
                if (slot >= 0) {
                    c.touch(slot);
                    ++st.hit;
                    if (ready && std::find(want.begin(), want.end(), id) != want.end())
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

            // 先 arm 下一层，再算本层 ——
            // "算本层"这段时间就是 worker 读下一层的窗口。
            if (L + 1 < kNumLayers) {
                pf.submit(L + 1, predict(truth, step, L + 1, rng));
            }
            do_compute(truth.ids[step][L]);
        }
    }

    const int64_t total = now_ns() - t_all0;

    st.print("04 预取+不等", kSteps);
    printf("[diag] 到层时预取已就绪 %llu 层，没赶上 %llu 层\n",
           (unsigned long long)pf_ready_layers, (unsigned long long)pf_late_layers);
    printf("[diag] 预取装进缓存 %llu 次，本层真用上 %llu 次，作业丢弃 %llu 次\n",
           (unsigned long long)pf_filled, (unsigned long long)pf_used,
           (unsigned long long)pf.skipped());
    printf("[diag] 意外阻塞 %llu 次（应该接近 0）\n", (unsigned long long)blocked);
    printf("[io]   主线程读 %.1f MiB / %llu 次，预读线程读 %.1f MiB / %llu 次（耗时 %.1f ms）\n",
           st.bytes / 1048576.0, (unsigned long long)st.reads,
           pf.pref_bytes() / 1048576.0, (unsigned long long)pf.pref_reads(),
           ms_of(pf.pref_ns()));
    printf("[io]   合计从盘上读了 %.1f MiB（%llu 次系统调用）\n",
           (st.bytes + pf.pref_bytes()) / 1048576.0,
           (unsigned long long)(st.reads + pf.pref_reads()));
    printf("[time] 总墙钟 %.1f ms，平均每 token %.2f ms\n",
           ms_of(total), ms_of(total) / kSteps);
    printf("[说明] 命中率 %.1f%%，和 03 接近；但主线程没有为预取等过一秒。\n",
           (st.hit + st.miss) ? 100.0 * st.hit / (double)(st.hit + st.miss) : 0.0);

    f.close();
    free_aligned(buf);
    return 0;
}
