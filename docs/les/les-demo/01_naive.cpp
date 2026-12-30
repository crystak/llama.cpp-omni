// 01_naive.cpp —— 最原始的做法：每次要谁就去读谁
//
// 这就是"没有缓存、没有预取"的起点。后面每个 demo 都在这份逻辑上加一样东西，
// 所以你可以把 01 当作基准线，看每加一样东西带来多少变化。
//
// 一句话概括这一版：主线程在"读盘"和"等待"之间来回切换，没有一刻在算，
// 也没有一刻在偷偷读后面的东西。

#include "common.h"

int main(int argc, char** argv) {
    const char* lib = (argc > 1) ? argv[1] : "lib.bin";
    ensure_library(lib);

    File f;
    if (!f.open(lib)) { printf("打不开 %s\n", lib); return 1; }

    char* buf = alloc_aligned(kExpertBytes);
    Truth truth(42);          // 预先生成全部路由（固定种子，可复现）
    Stats st;

    const int64_t t_all0 = now_ns();

    for (int step = 0; step < kSteps; ++step) {
        for (int L = 0; L < kNumLayers; ++L) {
            for (int id : truth.ids[step][L]) {
                const int64_t a = now_ns();
                const int n = f.pread_at(buf, kExpertBytes, expert_offset(id));
                const int64_t d = now_ns() - a;
                if (n > 0) {
                    st.add_read(d, n);
                }
                ++st.miss;
            }
            // 本层专家算完（真实里这里是 8 次矩阵乘）
            do_compute(truth.ids[step][L]);
        }
    }

    const int64_t total = now_ns() - t_all0;

    st.print("01 无优化", kSteps);
    printf("[time] 总墙钟 %.1f ms，平均每 token %.2f ms\n",
           ms_of(total), ms_of(total) / kSteps);
    printf("[说明] 每一步都重读，没有任何东西被保留下来。\n");
    printf("       看 miss：等于 步数×层数×8 = %llu，命中率 0%%\n",
           (unsigned long long)((uint64_t)kSteps * kNumLayers * kExpertsPerToken));

    f.close();
    free_aligned(buf);
    return 0;
}
