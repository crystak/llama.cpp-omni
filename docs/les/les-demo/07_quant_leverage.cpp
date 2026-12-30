// 07_quant_leverage.cpp —— 量化杠杆：把"每个专家多少字节"砍下去，会发生什么
//
// 前面 01-06 所有优化都在同一件事上打转：**怎么读得更聪明**。
//   - 缓存：少读
//   - 预取：早读
//   - A2：边算边读
//   - 合并读：一次读多点
//
// 但它们都动不了"一个专家本来要读 256 KiB"这个事实。
// 量化不一样 —— 它直接把 256 KiB 变成 128 KiB 或 64 KiB。
//
// 真实世界里，这是 LES 1.0 里最值钱的一档优化：
//   官方 iPhone 数据：布局+调度档 11.34 tok/s → 加逐层混合精度量化 17.16 tok/s，
//   单这一档就是 1.51x，比"前瞻调度"那一档本身还大。
//
// 为什么？因为 IO 时间正比于字节数：
//   T_io = bytes / bandwidth
// 调度优化最多能把 T_io 藏到计算后面（上限 = T_io 本身），
// 而量化是把 bytes 直接砍掉，IO 和内存带宽两头都赚。
//
// 这个 demo 就做一件事：同一套访问序列，专家大小换成 256 / 128 / 64 KiB，
// 看总时间怎么变。
//
// **实测结果和直觉不一样，而这正是最该学的一点**：
//   字节数 3200 → 1600 → 800 MiB（严格减半、再减半）
//   读耗时 2665 → 2232 → 1948 ms（只降 16%，不是 50%）
//   因为每次 pread 有固定开销（提交请求、寻道、完成中断），
//   读的量越小，固定开销占比越高 —— 有效带宽从 1201 掉到 717 再到 411 MiB/s。
//
// 这跟真实日志里一模一样的现象：
//   decode #1  410 MiB / 81ms  → io=5062 MiB/s
//   decode #8   74 MiB / 18ms  → io=4029 MiB/s
//   decode #32  62 MiB / 32ms  → io=1960 MiB/s
// 读得少反而"带宽"更低。
//
// 所以量化的收益不是免费的，它会被"系统调用固定开销"吃掉一部分。
// 想拿到量化的满额收益，必须同时减少 syscall 次数（合并读、批量读），
// 或者提高队列深度（io_uring / 多线程并发读）。
// 这就是为什么 1.0 把"量化"和"减少读取次数"放在同一档里一起发。

#include "common.h"

// 用同一个 lib.bin，但每次只读前 n 字节（模拟"量化后专家变小"）。
// 注意：这不是真的量化，读出来的字节也不是有效权重，
// 我们要的只是"每次都真打到盘、且读的字节数不同"这个行为。
struct QuantStat {
    int    bytes_per_expert;
    uint64_t miss = 0, hit = 0, bytes = 0, syscalls = 0;
    int64_t  read_ns = 0, compute_ns = 0, total_ns = 0;

    void print() const {
        const double mib = bytes / 1048576.0;
        const double io_ms = ms_of(read_ns);
        const double bw = io_ms > 0 ? mib / (io_ms / 1000.0) : 0.0;
        printf("[quant] %3d KiB/专家  miss=%llu bytes=%7.1fMiB 读=%7.1fms "
               "带宽=%6.0fMiB/s 算=%7.1fms 总=%7.1fms 每token=%6.2fms\n",
               bytes_per_expert / 1024,
               (unsigned long long)miss, mib, io_ms, bw,
               ms_of(compute_ns), ms_of(total_ns),
               total_ns ? ms_of(total_ns) / kSteps : 0.0);
    }
};

static QuantStat run_with_size(File& f, char* buf, int bytes_per_expert, const Truth& truth) {
    QuantStat s;
    s.bytes_per_expert = bytes_per_expert;

    const int64_t t0 = now_ns();
    for (int step = 0; step < kSteps; ++step) {
        for (int L = 0; L < kNumLayers; ++L) {
            const auto& ids = truth.ids[step][L];
            for (int id : ids) {
                const int64_t a = now_ns();
                // 关键一行：读多少由 bytes_per_expert 决定
                const int n = f.pread_at(buf, bytes_per_expert, expert_offset(id));
                s.read_ns += now_ns() - a;
                if (n > 0) s.bytes += (uint64_t)n;
                ++s.syscalls;
                ++s.miss;
            }
            // 计算量固定不变 —— 量化改变的是"读多少"，不是"算多少"
            const int64_t c0 = now_ns();
            do_compute(ids);
            s.compute_ns += now_ns() - c0;
        }
    }
    s.total_ns = now_ns() - t0;
    return s;
}

int main(int argc, char** argv) {
    const char* lib = (argc > 1) ? argv[1] : "lib.bin";
    ensure_library(lib);

    File f;
    if (!f.open(lib)) { printf("打不开 %s\n", lib); return 1; }
    char* buf = alloc_aligned(kExpertBytes);

    Truth truth(42);

    printf("=== 07 量化杠杆：把每个专家的字节数砍下去 ===\n");
    printf("同一套访问序列、同样的计算量，只改每次读多少字节\n");
    printf("（对应真实里的 Q4_K_M → Q3_K → Q2_K）\n\n");

    QuantStat a = run_with_size(f, buf, kExpertBytes,       truth);   // 256 KiB  ≈ Q4
    QuantStat b = run_with_size(f, buf, kExpertBytes / 2,   truth);   // 128 KiB  ≈ Q3
    QuantStat c = run_with_size(f, buf, kExpertBytes / 4,   truth);   //  64 KiB  ≈ Q2

    a.print();
    b.print();
    c.print();
    printf("\n");

    auto pct = [](double from, double to) { return from > 0 ? 100.0 * (from - to) / from : 0.0; };

    printf("[结论1] 读的字节数严格按比例下降：%.1f → %.1f → %.1f MiB（省 %.0f%% / %.0f%%）\n",
           a.bytes / 1048576.0, b.bytes / 1048576.0, c.bytes / 1048576.0,
           pct(a.bytes, b.bytes), pct(a.bytes, c.bytes));
    printf("[结论2] 但读耗时只降 %.0f%% / %.0f%% —— 不是线性的！\n",
           pct(a.read_ns, b.read_ns), pct(a.read_ns, c.read_ns));
    printf("        原因：每次 pread 有固定开销，读得越小，固定开销占比越高。\n");
    printf("        看带宽这一列：%.0f → %.0f → %.0f MiB/s，越读越\"慢\"。\n",
           a.bytes / 1048576.0 / (ms_of(a.read_ns) / 1000.0),
           b.bytes / 1048576.0 / (ms_of(b.read_ns) / 1000.0),
           c.bytes / 1048576.0 / (ms_of(c.read_ns) / 1000.0));
    printf("[结论3] 总时间只降 %.0f%% / %.0f%% —— 计算量没变，算的时间是硬底。\n",
           pct(a.total_ns, b.total_ns), pct(a.total_ns, c.total_ns));
    printf("\n");
    printf("[怎么读这组数 —— 三层结论]\n");
    printf("  1) 量化降字节是真的，字节严格减半；但降字节 ≠ 等比例省时间。\n");
    printf("     固定开销（syscall/寻道/完成中断）在小读上占比更高，把收益吃掉一部分。\n");
    printf("  2) 所以量化的满额收益需要配合\"减少 syscall 次数\"或\"加深队列\"才能拿到。\n");
    printf("     这就是为什么 1.0 把\"逐层混合精度量化\"和\"减少读取次数\"放同一档发布。\n");
    printf("  3) 如果计算占比大（这台 PC 就是这样，算 5000ms vs 读 2600ms），\n");
    printf("     量化对总时间的改善有限 —— 不是量化没用，是瓶颈不在 IO。\n");
    printf("     真实 decode 是 IO 受限的，所以 1.0 的量化档能拿 1.51x。\n");

    f.close();
    free_aligned(buf);
    return 0;
}
