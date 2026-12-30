// 02_cache.cpp —— 加一样东西：slot 缓存（带 LRU 淘汰）
//
// 这就是真实代码里"decode 窗口"的最小版本。
// 每个专家占一个 slot（车位）。要读之前先看车位里有没有，
// 有就直接用（命中），没有才读盘，读完了停进一个车位。
//
// 车位满了怎么办？赶走"最久没被用到"的那个（LRU）。
// 这一版先不区分"预测会不会用"，后面 03/04 再加。

#include "common.h"

// 车位表和淘汰逻辑已经挪到 common.h，02/03/04 共用同一份。
// 每层 48 个车位（真实默认 48 缓存 + 8 预读，这里只演示缓存部分）。

int main(int argc, char** argv) {
    const char* lib = (argc > 1) ? argv[1] : "lib.bin";
    ensure_library(lib);

    File f;
    if (!f.open(lib)) { printf("打不开 %s\n", lib); return 1; }

    char* buf = alloc_aligned(kExpertBytes);
    Truth truth(42);
    Stats st;

    std::vector<LayerCache> cache(kNumLayers);
    std::vector<uint64_t> miss_per_layer(kNumLayers, 0);
    std::vector<uint64_t> need_per_layer(kNumLayers, 0);

    const int64_t t_all0 = now_ns();

    for (int step = 0; step < kSteps; ++step) {
        for (int L = 0; L < kNumLayers; ++L) {
            for (int id : truth.ids[step][L]) {
                ++need_per_layer[L];
                const int slot = cache[L].find(id);
                if (slot >= 0) {
                    cache[L].touch(slot);        // 命中：只更新"最近用过"
                    ++st.hit;
                    continue;
                }
                // 未命中：真读
                const int64_t a = now_ns();
                const int n = f.pread_at(buf, kExpertBytes, expert_offset(id));
                const int64_t d = now_ns() - a;
                if (n > 0) st.add_read(d, n);
                cache[L].install(id);
                ++st.miss;
                ++miss_per_layer[L];
            }
            do_compute(truth.ids[step][L]);   // 本层计算
        }
    }

    const int64_t total = now_ns() - t_all0;

    st.print("02 加缓存", kSteps);
    printf("[time] 总墙钟 %.1f ms，平均每 token %.2f ms\n",
           ms_of(total), ms_of(total) / kSteps);

    uint64_t evict_sum = 0;
    for (int L = 0; L < kNumLayers; ++L) evict_sum += cache[L].evict;
    printf("[diag] 每层 %d 个车位，总淘汰 %llu 次\n",
           kSlotsPerLayer, (unsigned long long)evict_sum);
    printf("[diag] 每层 miss：");
    for (int L = 0; L < kNumLayers; ++L)
        printf("L%d=%llu(%.0f%%) ", L,
               (unsigned long long)miss_per_layer[L],
               need_per_layer[L] ? 100.0 * miss_per_layer[L] / need_per_layer[L] : 0.0);
    printf("\n");
    printf("[说明] 命中率 = %.1f%%，读盘次数从 %d 降到 %llu\n",
           need_per_layer[0] ? 100.0 * (double)st.hit / (double)(st.hit + st.miss) : 0.0,
           kSteps * kNumLayers * kExpertsPerToken,
           (unsigned long long)st.miss);

    f.close();
    free_aligned(buf);
    return 0;
}
