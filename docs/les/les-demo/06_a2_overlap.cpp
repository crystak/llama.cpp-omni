// 06_a2_overlap.cpp —— A2：把一层劈成两段，用"算前段"的时间读后段
//
// 前面 04 的思路是"跨层预取"：算第 L 层的时候读第 L+1 层。
// 但如果路由预测不准、或者干脆不想依赖预测，还有另一条路：
//
//   一层 8 个专家，能不能拆成 2 段？
//   读完前 4 个就先算前 4 个，趁算的时候让 worker 读后 4 个。
//   算完前 4 个，后 4 个已经到手，接着算。
//
// 这样不需要预测——完全靠"同一层内的两段"重叠。真实代码里这个机制
// 的判据在 llama-moe-slot.cpp 的 process() 里，按"名次"切：
//
//   前段的专家先算，后段由 IO 线程并发读；
//   图侧把 ids 切成两半，但 weights 不切（slice_ids 只切 ids）。
//
// 这个 demo 对比两件事：
//   串行版：8 个全读完 → 再算 8 个
//   A2 版 ：读 4 个 → 算 4 个（同时读另 4 个）→ 算 4 个

#include "common.h"
#include <functional>

constexpr int kSplit = kExpertsPerToken / 2;   // 前段 4 个，后段 4 个

struct A2Stat {
    const char* name = "";
    uint64_t layers = 0, late = 0;   // late = 后段没赶上、只好自己读
    int64_t  read_ns = 0, compute_ns = 0, total_ns = 0;
    double   tokens = 0;

    void print() const {
        printf("[a2] %-10s 层=%llu 读=%.1fms 算=%.1fms 总=%.1fms "
               "每token=%.2fms 后段没赶上=%llu\n",
               name, (unsigned long long)layers, ms_of(read_ns), ms_of(compute_ns),
               ms_of(total_ns), tokens ? ms_of(total_ns) / tokens : 0.0,
               (unsigned long long)late);
    }
};

// ── 串行版：先把 8 个全读完，再算 ──
static A2Stat run_serial(File& f, char* bufA, char* bufB, const Truth& t) {
    A2Stat s; s.name = "串行";
    const int64_t t0 = now_ns();

    for (int step = 0; step < kSteps; ++step) {
        for (int L = 0; L < kNumLayers; ++L) {
            const auto& ids = t.ids[step][L];

            const int64_t r0 = now_ns();
            for (size_t i = 0; i < ids.size(); ++i) {
                char* b = (i & 1) ? bufB : bufA;         // 两个缓冲区交替，模拟"一批槽位"
                f.pread_at(b, kExpertBytes, expert_offset(ids[i]));
            }
            s.read_ns += now_ns() - r0;

            const int64_t c0 = now_ns();
            do_compute(ids);
            s.compute_ns += now_ns() - c0;
            ++s.layers;
        }
    }
    s.total_ns = now_ns() - t0;
    s.tokens = kSteps;
    return s;
}

// ── A2 版：读前 4 → 算前 4（同时 worker 读后 4）→ 算后 4 ──
static A2Stat run_a2(File& f, char* bufA, char* bufB, const Truth& t, Prefetcher& pf) {
    A2Stat s; s.name = "A2 重叠";
    const int64_t t0 = now_ns();

    for (int step = 0; step < kSteps; ++step) {
        for (int L = 0; L < kNumLayers; ++L) {
            const auto& ids = t.ids[step][L];
            std::vector<int> front(ids.begin(), ids.begin() + kSplit);
            std::vector<int> back (ids.begin() + kSplit, ids.end());

            // ① 读前段（必须等，因为马上要算）
            const int64_t r0 = now_ns();
            for (size_t i = 0; i < front.size(); ++i)
                f.pread_at((i & 1) ? bufB : bufA, kExpertBytes, expert_offset(front[i]));
            s.read_ns += now_ns() - r0;

            // ② 立刻把后段丢给 worker —— 这就是 A2 的全部秘密
            pf.submit(L, back);

            // ③ 算前段。这段时间 worker 在后台读后段，两条路并行。
            const int64_t c0 = now_ns();
            do_compute(front);
            const int64_t c1 = now_ns();
            s.compute_ns += c1 - c0;

            // ④ 收后段：能拿到就直接用；没赶上就得自己补读
            std::vector<int> got;
            if (pf.try_take(L, got) && got.size() == back.size()) {
                // 好：worker 读完了
            } else {
                ++s.late;
                const int64_t r1 = now_ns();
                for (size_t i = 0; i < back.size(); ++i)
                    f.pread_at((i & 1) ? bufB : bufA, kExpertBytes, expert_offset(back[i]));
                s.read_ns += now_ns() - r1;
            }

            // ⑤ 算后段
            const int64_t c2 = now_ns();
            do_compute(back);
            s.compute_ns += now_ns() - c2;

            ++s.layers;
        }
    }
    s.total_ns = now_ns() - t0;
    s.tokens = kSteps;
    return s;
}

int main(int argc, char** argv) {
    const char* lib = (argc > 1) ? argv[1] : "lib.bin";
    ensure_library(lib);

    File f;
    if (!f.open(lib)) { printf("打不开 %s\n", lib); return 1; }
    char* bufA = alloc_aligned(kExpertBytes);
    char* bufB = alloc_aligned(kExpertBytes);

    Truth truth(42);

    printf("=== 06 A2 读算重叠：用'算前段'的时间读后段 ===\n");
    printf("每层 8 个专家，切成前 4 / 后 4；算总时间完全一样\n\n");

    // 先跑串行（不用 worker）
    A2Stat serial = run_serial(f, bufA, bufB, truth);
    serial.print();

    // 再跑 A2（用一个 worker）
    Prefetcher pf(lib);
    A2Stat a2 = run_a2(f, bufA, bufB, truth, pf);
    a2.print();

    printf("\n");
    const double gain = serial.total_ns ? 100.0 * (serial.total_ns - a2.total_ns) / serial.total_ns : 0.0;
    printf("[结论1] 算的总时间两版一样（%.1fms vs %.1fms），差别只在读怎么排。\n",
           ms_of(serial.compute_ns), ms_of(a2.compute_ns));
    printf("[结论2] A2 把读前段之外的 %d 次读藏进了计算里，总时间省 %.1f%%。\n", kSplit, gain);
    printf("[结论3] A2 不需要预测。代价是每层多一次线程同步，且后段没赶上要补读。\n");
    printf("        真实代码里这叫 split（前段/后段），图侧 slice_ids 切 ids 但不切 weights。\n");

    f.close();
    free_aligned(bufA);
    free_aligned(bufB);
    return 0;
}
