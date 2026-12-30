// 05_merge_read.cpp —— 合并读：能不能把 8 次小读并成 1 次大读？
//
// 动机：
//   一层要 8 个专家，每个 256 KiB。如果这 8 个在文件里是挨着的，
//   就没必要发 8 次 pread —— 一次读 2 MiB 就够了。
//   少 7 次系统调用，少 7 次寻道/提交开销。
//
// 真实代码里这叫 merge-scan，日志这么打：
//   [les] merge-scan: experts=4208 runs=4033 avg_run=1.04 max_run=5
//         zerocopy=92.5% scatter_experts=314 syscalls=95.8% of current
//                     (avg read = 1.04 experts)
//
// 注意 avg_run=1.04 和 syscalls=95.8% —— 也就是说，
// 合并只省了 4.2% 的系统调用。为什么这么少？
// 因为路由选出来的专家 id 是散开的，8 个里几乎没有一个挨着。
//
// 这个 demo 就是把这件事量化：
//   场景 A 理想（8 个连续）  → 1 次读  → 大幅省
//   场景 B 最坏（8 个全散）  → 8 次读  → 一次不省
//   场景 C 真实（真路由）    → 平均 run≈1 → 只省一点点
//
// 结论：合并读本身是对的，但"值不值"完全取决于路由的局部性。
// 这就是为什么真实代码里它只是一行日志，不是主优化。

#include "common.h"
#include <functional>

// 把已排序的 id 列表压成"连续段"：[start, end)，end 不含
inline std::vector<std::pair<int, int>> merge_runs(const std::vector<int>& sorted_ids) {
    std::vector<std::pair<int, int>> runs;
    size_t i = 0;
    while (i < sorted_ids.size()) {
        size_t j = i;
        while (j + 1 < sorted_ids.size() && sorted_ids[j + 1] == sorted_ids[j] + 1) ++j;
        runs.push_back({sorted_ids[i], sorted_ids[j] + 1});
        i = j + 1;
    }
    return runs;
}

struct MergeStat {
    const char* name = "";
    uint64_t layers = 0, syscalls = 0, runs = 0, experts = 0, bytes = 0;
    int64_t  read_ns = 0, compute_ns = 0, total_ns = 0;
    int max_run = 0;

    void print() const {
        printf("[merge] %-14s 层=%llu 专家=%llu 段=%llu avg_run=%.2f max_run=%d\n",
               name, (unsigned long long)layers, (unsigned long long)experts,
               (unsigned long long)runs,
               runs ? (double)experts / runs : 0.0, max_run);
        printf("        syscalls=%llu bytes=%.1fMiB 读=%.1fms 算=%.1fms 总=%.1fms 每层=%.2fms\n",
               (unsigned long long)syscalls, bytes / 1048576.0,
               ms_of(read_ns), ms_of(compute_ns), ms_of(total_ns),
               layers ? ms_of(total_ns) / layers : 0.0);
    }
};

// 跑一个场景：gen 负责给出"本层要哪 8 个专家"
static MergeStat run_scenario(const char* name, File& f, char* buf, size_t buf_bytes,
                              const std::function<std::vector<int>(int, int)>& gen) {
    MergeStat ms;
    ms.name = name;

    const int64_t t0 = now_ns();
    for (int step = 0; step < kSteps; ++step) {
        for (int L = 0; L < kNumLayers; ++L) {
            std::vector<int> ids = gen(step, L);
            std::sort(ids.begin(), ids.end());

            // ① 合并：连续的 id 压成一段
            const auto runs = merge_runs(ids);
            const int nbytes = (int)(ids.size() * kExpertBytes);
            if (nbytes > (int)buf_bytes) { printf("[err] 缓冲区不够\n"); return ms; }

            // ② 逐段读（每段一次 pread）
            for (const auto& r : runs) {
                const int count = r.second - r.first;
                const int64_t off = expert_offset(r.first);
                const int64_t a = now_ns();
                const int n = f.pread_at(buf, (int)(count * kExpertBytes), off);
                ms.read_ns += now_ns() - a;
                if (n > 0) ms.bytes += (uint64_t)n;
                ++ms.syscalls;
                ++ms.runs;
                ms.experts += (uint64_t)count;
                if (count > ms.max_run) ms.max_run = count;
            }

            // ③ 算（所有场景算的量一样，用来摊掉计算时间）
            const int64_t c0 = now_ns();
            do_compute(ids);
            ms.compute_ns += now_ns() - c0;
            ++ms.layers;
        }
    }
    ms.total_ns = now_ns() - t0;
    return ms;
}

int main(int argc, char** argv) {
    const char* lib = (argc > 1) ? argv[1] : "lib.bin";
    ensure_library(lib);

    File f;
    if (!f.open(lib)) { printf("打不开 %s\n", lib); return 1; }

    // 合并读最大可能一次读 8 个专家的量
    const size_t buf_bytes = (size_t)kExpertsPerToken * kExpertBytes;
    char* buf = alloc_aligned(buf_bytes);

    Router router(42);

    printf("=== 05 合并读：8 个专家能不能一次读完？ ===\n");
    printf("每层 8 个专家 x 256 KiB = 2 MiB；共 %d 层\n\n", kSteps * kNumLayers);

    // 场景 A：8 个全连续（理想情况，现实中几乎没有）
    auto gen_contig = [](int step, int L) {
        const int base = ((L * 37 + step * 11) % 240);
        std::vector<int> v;
        for (int i = 0; i < kExpertsPerToken; ++i) v.push_back(base + i);
        return v;
    };

    // 场景 B：8 个全散（最坏，每两个都隔开）
    auto gen_scatter = [](int step, int L) {
        std::vector<int> v;
        for (int i = 0; i < kExpertsPerToken; ++i)
            v.push_back(((L * 31 + step * 7 + i * 29) * 8 + i) % 248);
        return v;
    };

    // 场景 C：真实路由（用 demo 的路由器，带层内热门偏好）
    // Router 是有状态的，必须按 step/layer 顺序调用才能和 01-04 一致
    auto gen_real = [&router](int, int L) { return router.route(L); };

    MergeStat a = run_scenario("A 连续(理想)", f, buf, buf_bytes, gen_contig);
    MergeStat b = run_scenario("B 全散(最坏)", f, buf, buf_bytes, gen_scatter);
    MergeStat c = run_scenario("C 真实路由",  f, buf, buf_bytes, gen_real);

    a.print();
    printf("\n");
    b.print();
    printf("\n");
    c.print();
    printf("\n");

    // 关键对比：真实路由相对"全散"省了多少系统调用
    const double saved = b.syscalls ? 100.0 * (b.syscalls - c.syscalls) / b.syscalls : 0.0;
    printf("[结论1] 连续 8 个只需 %llu 次读，全散要 %llu 次——系统调用差 %.1fx\n",
           (unsigned long long)a.syscalls, (unsigned long long)b.syscalls,
           a.syscalls ? (double)b.syscalls / a.syscalls : 0.0);
    printf("[结论2] 真实路由 avg_run=%.2f，系统调用只比全散省 %.1f%%\n",
           c.runs ? (double)c.experts / c.runs : 0.0, saved);
    printf("        这正是真实日志 syscalls=95.8%% of current 的含义：只省 4.2%%。\n");
    printf("[结论3] 合并读的收益 = 路由的局部性。路由越散，合并越没用。\n");
    printf("        所以真实代码把它当成一行统计，而不是主优化。\n");

    f.close();
    free_aligned(buf);
    return 0;
}
