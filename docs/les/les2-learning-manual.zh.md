# LES 2.0 学习手册：跟着源码和日志一步步看懂

> 这份手册替代上一版《原理与实验手册》。上一版是按"论文"写的，这一版按"带你上手"写。
>
> **怎么用**：第一次读，从第 0 章顺读到第 5 章，不要跳；第 4 章是配套 demo，建议边读第 3 章边跑；要动手做真实实验时翻第 6 章；写代码时查第 7 章的源码地图。
>
> **两条补充路线**：想搞清楚"这套东西的底子是什么"，读第 9 章（LES 1.0 基础）；想知道"还能快多少、下一步往哪走"，读第 10 章（把 147 ms 拆开算理论边界）。
>
> **需要什么基础**：会写代码、知道线程和文件读写就够了。MoE、ggml、page cache 这些我都会现讲。
>
> **配套材料**（都在本机，边读边打开）：
> - 源码：`K:\code\fork_llama.cpp-omni\llama.cpp-omni\src\llama-moe-slot.cpp`（4449 行，核心）
> - 日志：`K:\les-win\cli5_err.txt`（基线）、`cli7`、`cli9`、`cli10`、`cli11`
> - **可跑的 demo**：`K:\code\les-demo`（六个几百行的独立 C++ 文件，把第 3 章的机制逐个重放）
> - 官方说明：`K:\code\fork_llama.cpp-omni\llama.cpp-omni\docs\les\lookahead-expert-scheduling-2.0.md`（占位，没内容）

---

## 第 0 章 先建立直觉：四个类比

在看任何代码之前，先把四个东西装进脑子里。后面所有术语都从这里长出来。

### 0.1 模型 = 一栋 40 层的楼，每层有一间会诊室

这个大模型有 **40 层**，数据从第 0 层流到第 39 层，一层一层加工。

每一层里都有一间"会诊室"，里面坐着 **256 位专科医生**（这就是"专家"，expert）。

### 0.2 专家 = 专科医生，一个 token 只挂 8 个号

关键在于：**一个 token 进来，不会让 256 位医生全都看一遍**，只挑 **8 位**最对口的（K=8）。

挑选的过程叫"路由"（routing）：有个分诊台（router）看一眼病人，算出"这 8 位最合适"。

> 这就是 MoE（Mixture of Experts，混合专家）的核心：参数总量很大（256 位医生都很专业），但每次只用一小部分（8 位）。省算力，但代价是——**没被叫到的医生，他的资料不在手边**。

### 0.3 slot = 停车位，专家 = 车

256 位医生的资料都存在硬盘（其实是 SSD 上的 GGUF 文件）里。

内存里划了一块地方放"正在用的医生资料"，这块地方被切成一个个 **slot（槽位）**，你可以理解成**停车位**：

- 车位空着（`kSlotFree = -1`）：可以停新车
- 车位有车（存的是专家编号）：这专家已在内存，直接能用
- 车位正在被泊车员倒车进去（`kSlotPending = -2`）：**别动它**，还没停稳

一个 token 要用 8 位医生，所以每层要保证这 8 位都有车位。车位不够就得"赶走"一位（淘汰），把新车停进去。

### 0.4 预取 = 提前把书搬到桌上；page cache = 图书馆门口的还书车

你坐在桌前写东西，需要查 8 本书。

- **不预取**：写到需要时，起身去书架拿。每次都要走一趟（这就是"读盘延迟"）。
- **预取**：上一段写完时，猜一下"下一段大概要查哪几本"，先让助手去搬过来。等你写到，书已经在桌上了。

但这里有个坑：**"搬过来"有两种搬法**。

- 搬进**你自己的桌上**（= 读进程序的内存 buffer）：直接能用。
- 搬进**图书馆门口的还书车**（= 操作系统的 page cache）：看着"搬了"，但你如果从后门进馆、压根不看还书车，那就白搬了。

**这个坑在 LES 里真实存在**，而且你的 `cli7` 日志就是铁证，第 5.6 节会专门讲。

### 0.5 一句话把 LES 2.0 讲完

> **提前知道下一层大概要谁 → 提前把人叫来 → 叫人的时候别挡着正在看病的人 → 保证叫来的人算出来的结果和原来一模一样。**

四件事，对应四个关键词：**预测、预取、重叠、一致性**。

### 0.6 先看一眼全景：LES 1.0 是什么，2.0 又在它上面加了什么

很多人（包括我一开始）会以为 2.0 是"另一套方案"。**不是。2.0 是 1.0 的加速叠加层**——1.0 把"专家放 SSD 上流式读"这条路修通了，2.0 负责让这条路跑满。

**LES 1.0 的五个组成部分**（官方文档 `docs/les/lookahead-expert-scheduling.zh.md`）：

| 组成 | 做什么 | 效果 |
|---|---|---|
| 专家打包布局 | 把一个专家的 gate/up/down 三块权重在 GGUF 里排成连续一段，一次 `preadv` 读完一个专家 | 让"一个专家 = 一次系统调用"成立 |
| 跨层路由预测 | 用这一层的路由结果猜下一层要哪几个专家，提前加载 | 减少等待 |
| 加载与调度优化 | 权重布局重排、减少读取次数、**直接写进 GPU 可见内存** | 减少拷贝与读次数 |
| 逐层混合精度量化 | 不同层用不同精度的量化 | **减少权重体积本身** |
| DSpark 投机采样 | 一次验证多个候选 token | 摊薄每 token 的固定开销 |

官方公布的阶梯（iPhone 18 Pro Max 12 GB，基准 = 只用 SSD 加载专家、不开任何优化）：

| 阶段 | 解码速度 | 相比上一阶段 |
|---|---|---|
| 基准 | 3.38 tok/s | — |
| + 前瞻专家调度 | 6.57 tok/s | 1.94× |
| + 布局优化 / 减少读取 / 直写 GPU 可见内存 | 11.34 tok/s | 1.73× |
| + 逐层混合精度量化 | 17.16 tok/s | **1.51×** |
| + DSpark 投机采样 | 20.51 tok/s | 1.19× |

iPad Pro M4 上同样趋势：2.97 → 9.81 → 14.92 → 17.39 tok/s。

**这张表里最该记住的一件事**：**量化那一档贡献了 1.51×，比"调度优化"本身还大。** 因为它直接把"每个专家多少字节"砍下来，而 IO 时间∝字节数。这条在本手册第 10 章会变成"优化空间还剩多少"的核心依据。

**2.0 在 1.0 之上补了什么**（也就是本手册第 3 章那十个机制）：

- **缓存**：1.0 是"读完就用完"，2.0 加了跨 token 的 LRU 窗口，同一个专家下个 token 还在
- **不等**：1.0 的预取是同步的（等读完），2.0 改成提交后就不管了
- **decode 窗口**：给每层发专属的 slot 区，把"预取写哪儿"和"主路径读哪儿"分开
- **A2 切分**：同一层劈两段，算前段时读后段
- **统一的预取/缓存窗口**：不再"预取区"和"缓存区"分家（分家会互相冲掉热专家，实测更慢）

**一句话总结两者关系**：1.0 解决"能不能跑"（把 20 GB 专家放到 SSD 上还能用），2.0 解决"跑多快"（让 SSD 的带宽和 CPU 的算力真正重叠起来）。

> 1.0 的细节（GGUF 布局、量化、预测头、DSpark）放在第 9 章，因为读第 3 到 8 章时会反复用到"打包""预测"这些词，先有个印象就够。

---

## 第 1 章 问题到底出在哪（用你机器上的真实数字）

### 1.1 模型有多大

`LCO-MiniCPM-o-5_5-Q4_K_M.gguf`，Q4 量化后，光专家部分每层就有 256 个专家，每个专家约 **1.95 MiB**：

```
[les] init ... stride0=2039808 ...
```

`stride0 = 2039808 字节 ≈ 1.95 MiB`，意思是"每个专家在文件里占 1.95 MiB 的固定区间"。

40 层 × 256 专家 × 1.95 MiB ≈ **20 GB** 的专家权重。全塞进内存？机器只有 32 GB（日志里 `32641 MiB of total host memory`），塞不下。

### 1.2 一个 token 要读多少

一个 token 每层用 8 个专家，40 层 → 理论最多 320 个专家 → 最多 320 × 1.95 ≈ **624 MiB**。

看日志实测（`cli5` 第 84 行，第一个 decode 步）：

```
[les] decode #1 tok=1 used=8 layers=40 unique/l=8 miss=225 hit=95 ... bytes=410MiB
```

第一步读了 **410 MiB**。为什么不是 624？因为有些专家被多层共用（`hit=95`）。

到第 8 步（第 95 行）：

```
[les] decode #8 ... miss=40 hit=280 ... bytes=74MiB
```

只剩 **74 MiB** 了 —— 缓存起作用了，260 多个专家已经在内存里躺着。

**这就是整个优化的靶子：把这 410 MiB 的读，尽量变成 74 MiB 甚至更少，并且把剩下的读藏到计算后面去。**

### 1.3 三个瓶颈，三种药

| 瓶颈 | 通俗说 | 日志里看哪个数 | 对应的药 |
|---|---|---|---|
| **带宽** | SSD 一秒钟只能吐这么多字节，读得越多越慢 | `bytes`、`io=xxxx MiB/s` | 少读（缓存）、合并读 |
| **延迟** | 每次"起身拿书"有固定开销（约 2.5 ms） | `pread_max`、`pread_wall` | 预取、多线程 |
| **内存** | 装不下 20 GB，只能装一小部分 | `bank=`、`slots`、`MiB` | 窗口、淘汰 |

注意日志里一个很关键的旁证（第 95 行）：

```
par=1.87 io=4029MiB/s
```

`io` 只有 4029 MiB/s，而机器 SSD 能跑 7000+（同一行 `realio=11754MiB/s` 那是 page cache 命中时的虚高值）。说明**这一步压根没把带宽吃满，因为要读的东西太少了**。

这就是为什么第 1.4 节要说清楚一件事。

### 1.4 "少读"和"早读"是两件不同的事

很多人第一反应是"读得快一点就好了"。但对这个场景，真正有效的只有两条路：

1. **少读**：让读过的东西别丢（缓存）→ 降低 `miss`、降低 `bytes`
2. **藏起来**：读的时候别干等，让 CPU 去读、GPU 去算（重叠）→ 降低 `pread_wall` 对总时间的贡献

**注意：这两条路不一定同时变好。** 你的五组数据就是活例子（第 6.3 节），`miss` 最少的配置反而最慢。原因在 5.6 节讲。

---

## 第 2 章 一个 token 的完整旅程

这一章把日志从上到下走一遍，让你知道"每一行是什么时候打出来的"。

### 2.1 启动阶段：11 行配置（只打一次）

打开 `K:\les-win\cli5_err.txt`，第 9–19 行：

```
[les] init pack=on pack_layers=40/40 bank=256 shared=on experts=256 io_threads=8 stride0=2039808 preadv=on slot_io=direct staged_bindings=0 park_window=on
[les] lookahead-prefetch: on depth=8 reserved=[240,256)
[les] decode-cache: 预读与缓存共用一个 LRU 窗口（窗口 56 slot，K=8）
[les] decode-cache: 按层宽度 off（均匀）（前几个 MoE 层 0:56 1:56 2:56 3:56 4:56 5:56 ）
[les] decode-cache: 窗口覆盖批宽 1..1（只服务单 token decode）
[les] decode-cache: 预读保留，改为写进目标层窗口（depth=8）
[les] decode-cache: on cache=48 + prefetch=8 slots/layer × 40 层 = 1920 slots (3735 MiB，与 256-slot 的 prefill 共享 bank 同处一块 base)
[les] decode-cache: 40 层绑定 decode 张量（基础 cache 48 + prefetch 8 slot，pack 40/40）
[les] prefill-ahead: off (bank=256 < 2 x experts=256; need --moe-slot-bank >= 512)
[les] lookahead-split: read=8 predict=1 prefill_conc=2 prefill_prefetch=on io_threads=8
[les] prefill-prefetch-width: align=1 mean=8.00 [0:8,1:8,...]
```

**这 11 行是全篇最重要的地方**，因为它告诉你"这套机制这次到底有没有开、开多大"。逐行什么意思，第 5.2 节拆。

你现在只要记住一件事：**跑完实验第一件事，就是看这 11 行确认配置生效了**。

### 2.2 prefill 阶段：把 prompt 吃进去

你输入"用一句话介绍你自己。"（13 个 token），模型要先把这 13 个 token 全部算一遍，建立上下文。

这一段日志（第 74–78 行）：

```
[les] layer l=0 tok=13 used=8 unique=81 miss=81 hit=0 ...
[les] prefill #2 tok=13 used=8 layers=40 unique/l=47 miss=1211 hit=652 ... bytes=2209MiB ... io=6718MiB/s
```

**prefill 和 decode 是两种完全不同的工作**：

| | prefill | decode |
|---|---|---|
| 一次处理几个 token | 13 个（整个 prompt） | 1 个（每步生成一个字） |
| 每层要几个专家 | 13 × 8 = 104 个（去重后 47 个） | 8 个 |
| 瓶颈 | **带宽**（要读 2.2 GB） | **延迟**（读得不多但每步都要等） |
| 日志标记 | `tok=13` | `tok=1` |

因为瓶颈不同，优化手法也完全不同。这是 LES 2.0 把 prefill 和 decode 分开处理的原因。

### 2.3 阶段切换：一行日志说明"换挡了"

第 34 行（prefill 开始前）和第 79 行（decode 开始前）：

```
[les] experts 读绕过 page cache（prefill 阶段）
[les] experts 读经过 page cache（decode 阶段）
```

这两行是在说：**prefill 时我从后门进馆（绕过还书车），decode 时才看还书车**。

为什么这么设计？因为 prefill 是一次性大量读（2.2 GB），走 page cache 会把整个缓存冲垮，把 decode 需要的东西挤出去。所以 prefill 直接绕过。

**这个设计埋了一个大坑**，导致你 `cli7` 白读了 18 GB。第 5.6 节讲。

### 2.4 decode 阶段：主战场

第 80–84 行是第一步 decode，第 85–89 行是第二步……一直到 47 步。

每一步打两类日志：
- **单层行**（4 行，只抽样打 0/1/19/39 层）
- **汇总行**（1 行，`decode #N`，全 40 层合计）

看第 84 行（第一步）：

```
[les] decode #1 tok=1 used=8 layers=40 unique/l=8 miss=225 hit=95 wincopy=0 pack=40/40 nth=8 pread_wall=81ms pread_sum=437ms bytes=410MiB par=5.37 io=5050MiB/s ...
```

读法：**第一步要读 410 MiB，实际花在等读盘上的墙钟时间是 81 ms，8 个线程一起干，累计干活 437 ms（所以并行度 5.37）。**

第二步（第 89 行）：

```
[les] decode #2 ... miss=77 hit=243 ... bytes=142MiB par=3.40 io=4893MiB/s ... pfcached=185
```

**miss 从 225 掉到 77，bytes 从 410 掉到 142** —— 上一轮读进来的东西留下了。这就是 decode 窗口在起作用，肉眼可见。

### 2.5 退出时：6 行总结

程序结束前（第 103–116 行），最重要的几行：

```
0.09.679.173 I common_perf_print:        eval time =    6921.59 ms /    47 runs   (  147.27 ms per token,     6.79 tokens per second)
[les] lookahead-prefetch: armed=986 hits=0 (0.0% of predictions)
[les] miss position (score order, avg over 1920 steps): 0:0.11 1:0.13 ... 7:0.27
[les] total[final]: miss=7678 bytes=14040.5 MiB pread=13989ms
[les] merge-scan: experts=4208 runs=4033 avg_run=1.04 ... syscalls=95.8% of current
[les] prefill-from-decode-window: unique=2370 disk=1506 wincopy=0 (0.0%) slotprefetch=864 (36.5%)
```

`6.79 tokens per second` 是你唯一该拿来排名的数字。其余都是"为什么是这个数"的线索。

---

## 第 3 章 十个机制（统一模板）

每个机制都用同一套模板讲：**解决什么 → 类比 → 怎么做 → 源码在哪 → 日志长什么样 → 怎么判断好坏**。

### 3.1 打包布局：把同一科室的资料装进一个抽屉

**解决什么**：一次读一个专家，原来要读 3 个分散的文件位置（gate/up/down 三块权重），变成读 1 段连续区域。

**类比**：原来查一个病人的资料要跑 3 个柜子；现在把"张三的血压、心电图、化验单"装进同一个抽屉，拉开一次就全拿到。

**怎么做**：GGUF 文件在转换时就把同一个专家的三块权重排在一起，每专家固定占 `stride` 字节：

```
文件：  base ─────────────────────────────────────►
        │专家0: gate│up│down│专家1: gate│up│down│专家2...
        └──── 1.95 MiB ────┘
```

这样 **专家编号 +1，文件地址就 +stride**，连号的一组专家就是一段连续区域。

**源码在哪**：
- 校验逻辑：`src/llama-moe-slot.cpp` 搜 `bool finalize_pack`（约 2177 行）
- 不满足条件会抛异常，搜 `"MoE experts layer is not packed"`

**日志长什么样**：

```
[les] init pack=on pack_layers=40/40 ... stride0=2039808 ... preadv=on
```

**怎么判断**：
- `pack=on` 且 `pack_layers=40/40` → 好，40 层全部打包就绪
- `pack=off` 或 `pack_layers` 小于总层数 → 这个模型不是 LES 格式，后面所有优化都会退化甚至抛异常

---

### 3.2 跨层预测：用这一层的线索猜下一层要谁

**解决什么**：要在"还没算到下一层"的时候，就知道下一层大概要叫哪几位医生。

**类比**：你是护士长，看到这一层的病历（hidden state），就能估出"下一科大概要心内科"。于是提前打电话叫人。

**怎么做**：拿**本层的隐藏状态**乘上**下一层的 router 权重**，得到一个粗略的分数排名，取前 8 名去预取。

关键限制（很重要）：**第 0 层没有"上一层"，所以永远拿不到预测。** 40 层里只有 39 层能被预测覆盖，覆盖率上限就是 39/40。

**源码在哪**：
- 结构体和默认值：`llama-moe-slot.cpp` 搜 `struct lookahead_expert_prefetch`（约 446 行）
- 预测调用点：搜 `arm_lookahead`，以及 `routing_prediction_width`
- 注释里明确写了"层 0 永远拿不到预测"，搜 `39/40`

**日志长什么样**：

```
[les] lookahead-prefetch: on depth=8 reserved=[240,256)
```

结尾：

```
[les] lookahead-prefetch: armed=986 hits=0 (0.0% of predictions)
```

**怎么判断**：
- `on depth=8` → 开着，每次预取 8 个
- `armed` 有数 → 预测真的在跑（986 ≈ 39 层 × 25 步左右）
- **`hits=0` 是假的**，别被吓到，第 5.6 节专门解释

---

### 3.3 三种预取通道：泊车员把车停哪儿

**解决什么**：预取来的专家要放在哪，才既不会覆盖正在用的，又能被主路径用上。

**类比**：泊车员（worker 线程）提前把车挪进来，但**主路径（正在看病的人）也在用车位**，两者抢地方会出事。

**三条通道**：

| 通道 | 车位怎么分 | 用在哪 | 日志标志 |
|---|---|---|---|
| **乒乓** | 泊车员只用尾部一段 `[240,256)`，主路径用前面 | prefill、bank 不够大时 | `reserved=[240,256)` |
| **窗口共槽** | 两者共用同一片，靠"倒车中"标记隔离 | decode（默认） | `预读与缓存共用一个 LRU 窗口` |
| **prefill 前瞻** | 需要 bank ≥ 512，代价高 | 默认关 | `prefill-ahead: off (bank=256 < 2 x experts=256...)` |

**源码在哪**：
- `reserved=[240,256)` 的算法：搜 `slot_floor`，`slot_floor = n_slots - 2*depth`
- 共槽模式：搜 `kSlotPending`
- 三种通道的选择：搜 `prefetch_unified`

**日志长什么样**（`cli5` 是窗口模式，`cli7` 是乒乓模式）：

```
cli5: [les] decode-cache: 预读与缓存共用一个 LRU 窗口（窗口 56 slot，K=8）
cli7: [les] prefill-ahead: on k=2 bank=512 experts=256 workers=8
```

**怎么判断**：
- `reserved=[240,256)` 里 `240 = 256 - 2×8`，说明给预取留了 16 个位（双缓冲 × depth 8）
- `prefill-ahead: off (bank=256 < 2 x experts=256; need --moe-slot-bank >= 512)` → 这是**明确告诉你为什么没开**，想开就把 bank 加到 512（但第 6.3 节会告诉你加了反而慢）

---

### 3.4 【最关键】不等：预取真正的收益来源

**解决什么**：以前预取之后，主路径会"等泊车员停完"再走。这一等，把并行全毁了。

**类比**：你叫助手去拿 8 本书，然后**站在那儿等 8 本全到齐**才开始写。可你其实只需要其中 2 本，另外 6 本是"可能用"。

**代码注释里记着实测代价**（`llama-moe-slot.cpp` 搜 `54.6` 或 `259`）：

| 旧行为 | 每 token 白等 |
|---|---|
| 窗口模式等整批 K 个 | **43 ms** |
| 乒乓模式 K=8 等齐 | **54.6 ms** |
| 乒乓模式 K=16 等齐 | **259 ms**（比整步还长） |

**怎么做**：现在完全不等。
- 乒乓模式：泊车员写尾部专用区，主路径只读前区，**物理上不重叠**，所以不用等
- 窗口模式：共槽，但用 `kSlotPending` 标记"正在倒车"，主路径看到就跳过，也不用等

**源码在哪**：搜 `void take(`（约 638 行）。注释会解释为什么不需要 `wait()`。

**日志长什么样**：**没有专门的日志行**。这是它的特点——不等了，所以没东西可打。间接证据是 `pread_wall` 远小于 `pread_sum`：

```
pread_wall=81ms pread_sum=437ms par=5.37
```

墙钟 81 ms，累计干活 437 ms → 说明 8 个线程真并行，主线程只被挡了 81 ms。

**怎么判断**：
- `par`（= `pread_sum / pread_wall`）越接近 `nth` 说明并行越饱和
- 如果你自己改代码，看到 `take()` 里有 `cv.wait()`，那收益就废了

> **想亲手验证这一节？** 去第 4.4 节做实验 A：把 demo 的计算改轻，`03_prefetch_wait`（等）和 `04_prefetch_async`（不等）的差距会从 6.8% 拉开到 **44%**，而且你会看到 03 的等待时间涨到占墙钟 66%。这是整份手册里最值钱的一次实验。

---

### 3.5 decode 窗口：给每一层发一个专属停车区

**解决什么**：如果所有层共用一片车位，层和层会互相挤，缓存活不过一个 token。

**类比**：40 个科室共用一个停车场，谁都停不稳。改成每个科室有自己的 48 个车位，车就能过夜。

**怎么做**：每层分一段独立区间，段内按"最近最少使用"淘汰。窗口宽度默认 48（缓存）+ 8（预读）= 56。

**源码在哪**：
- 模式判定：搜 `const bool window_mode = pimpl->decode_window > 0`
- 窗口起点赋值：搜 `resolve_decode_window`。**这里有注释警告**：窗口起点必须在这个函数里统一赋值，否则所有层会共用 `[0, W)` 互相覆盖（搜 `曾经的实际 bug`）

**日志长什么样**：

```
[les] decode-cache: 窗口覆盖批宽 1..1（只服务单 token decode）
[les] decode-cache: on cache=48 + prefetch=8 slots/layer × 40 层 = 1920 slots (3735 MiB...)
```

**怎么判断**：
- `窗口覆盖批宽 1..1` → 只对单 token 生效。如果你跑 batch>1 且不投机采样，窗口不生效
- 效果看 `miss` 随步数下降：`225 → 77 → 40`（第 84、89、95 行），这就是窗口在攒货

---

### 3.6 淘汰：别赶走"下一层就要用"的医生

**解决什么**：车位满了要赶人。按"最久没用"赶，可能正好赶走下一层要用的。

**类比**：停车场满了，保安按"停得最久"往外赶。但门口正好有个病人要挂心内科，你把心内科医生赶走了。

**怎么做**：赶人分两轮。
- 第一轮：只考虑"**预测下一层不会用**"的（`keep[]==0`）
- 第二轮：实在找不到才放宽

**源码在哪**：搜 `for (int pass = 0; pass < 2 && slot < 0; ++pass)`（约 4174 行）。注释写了"两轮挑选"的原因。

**日志长什么样**（`decode #32`）：

```
pevsave=747 pevforced=0
```

**怎么判断**：
- `pevsave=747` → 有 747 次靠"保护预测专家"避免了赶错人，**这个机制在真干活**
- `pevforced` 大 → 说明车位太小，候选全在预测集里，被迫赶人，考虑加大 bank 或减小 depth

---

### 3.7 A2 切分：让"读后面几个"和"算前面几个"同时进行

> **配套 demo**：这是第 4 章里收益最大的一个机制（省 28%，而且不依赖预测），文件是 `06_a2_overlap.cpp`。看完这节就去跑它。

**解决什么**：一层的 8 个专家里，前几个已在内存（算得快），后几个要读盘（慢）。原来要等全读完才开始算。

**类比**：8 个病人，前 5 个资料在手，后 3 个要去档案室取。别干等，先给前 5 个看，同时让助手去取后 3 个的档案。

**怎么做**：把这一层的计算拆成两段：
1. 先算排名 0..split 的专家（已驻留）
2. 同时，CPU 去读排名 split..8 的专家
3. 读完了算第二段
4. **最后按原始顺序加权求和**

第 4 步是关键：虽然分两段算，但求和顺序没变，所以**输出和原来逐字节相同**。

**为什么按"排名"切而不是按"位置"切**：一层里 8 个专家有分数排名（第 1 名、第 2 名……）。实测**miss 集中在排名末尾**（日志 `miss position: 0:0.11 ... 7:0.27`，第 7 名 miss 率是第 0 名的 2.5 倍）。所以要切的是"排名末尾"，而且多行时要按 `排名 % 8` 算，不能按线性位置算，否则会读到还没写好的槽位（静默出错，最危险）。

**源码在哪**：
- 图侧拆两段：`src/llama-graph.cpp` 搜 `A2：把 MoE 拆成两段`（约 1921 行）
- 排名判据：`llama-moe-slot.cpp` 搜 `pos % (size_t) n_used_row`
- 第二阶段读盘：搜 `void llama_moe_slot_runtime::process_deferred`

**日志长什么样**：默认配置下 A2 是开的，但日志里没有专门的行，只能从 `miss position` 看分布：

```
[les] miss position (score order, avg over 1920 steps): 0:0.11 1:0.13 2:0.14 3:0.14 4:0.18 5:0.19 6:0.24 7:0.27
```

**怎么判断**：
- 这个序列**单调递增**（0.11 → 0.27）→ 符合"末尾更容易 miss"的假设，A2 切末尾是对的
- 如果这个序列是乱的或递减，说明模型路由特性和假设不符，A2 收益会变小

---

### 3.8 合并读：一次 syscall 读一整段

> **先给结论，免得你在这上面浪费热情**：这个机制在真实模型上基本无效，只省 4.2% 的系统调用。第 4.3 节的 demo 05 用三个场景把原因摆出来了（`avg_run ≈ 1.02`——路由选出的专家几乎是散开的）。但机制本身值得懂，因为它是理解"优化要看数据分布"的最好例子。

**解决什么**：每个专家一次 `pread`，40 层 200+ 次系统调用，每次都有开销。

**类比**：去仓库取 8 样东西，跑 8 趟 vs 一趟推车全拉回来。

**怎么做**：把要读的专家按编号排序，**编号连续的合并成一次读**（因为打包布局保证了编号连续 = 地址连续）。

**源码在哪**：搜 `accumulate_runs`（约 2729 行），返回 `run_stats`（记录合并了几段、最长段多长）。

**日志长什么样**（结尾）：

```
[les] merge-scan: experts=4208 runs=4033 avg_run=1.04 max_run=5 zerocopy=92.5% scatter_experts=314 syscalls=95.8% of current (avg read = 1.04 experts)
```

**怎么判断**（这行很容易误读，重点讲）：
- `avg_run=1.04` → **平均每段只有 1.04 个专家**，说明专家编号几乎不连续，合并读基本没用上
- `syscalls=95.8% of current` → 意思是"如果全按最优合并，能省下 4.2% 的 syscall"
- `scatter_experts=314` → 314 个专家落在"车位不连续"的情况，要多一次内存拷贝

**结论**：这条优化在当前模型上**收益很小（4.2%）**。这不是代码写错了，是路由本身太散。别在这上面花力气。

---

### 3.9 内存布局：把 20 GB 塞进 4 GB 的办法

**解决什么**：40 层 × 256 专家 = 20 GB，物理内存装不下。

**类比**：你家书房放不下 20 万本书，但你可以只把"最近要用的 2000 本"放在手边书架上，其余留在仓库。

**怎么做**：四件事
1. 只给 slot 分配内存，不预留全部专家 → 内存从 42.4 GiB 降到 7.58 GiB（官方数字）
2. 分配时不清零（alloc-only），省一次全 buffer 的 memset
3. 如果后端不是"能被 CPU 直接寻址"的（比如某些 GPU），走中转上传
4. 权重文件用只读映射，不复制

**源码在哪**：
- 中转判断：搜 `staged_bindings`
- 设备驻留：`src/llama-model.cpp` 搜 `make_alloc_only_buft`

**日志长什么样**：

```
[les] init ... slot_io=direct staged_bindings=0 park_window=on
```

**怎么判断**：
- `slot_io=direct staged_bindings=0` → 最优路径，CPU 直接读写，没有中转拷贝
- `staged_bindings > 0` → 每次安装专家多一次 memcpy，decode 会明显变慢

---

### 3.10 prefill → decode 交接：别让 decode 第一步从零开始

**解决什么**：prefill 结束时，内存里只剩最后一层的数据（因为逐层清空），decode 第一步要重新读 410 MiB。

**类比**：prompt 读完了，桌子被清空了，第一句话又得重新搬书。

**三条交接路径**：

| 方式 | 怎么做 | 日志标志 |
|---|---|---|
| **自动留种子** | prefill 最后一个 token 用的 8 个专家，留着 | `prefill-from-decode-window` |
| **预热表** | 你给一个"每层常用专家"的文件，启动时全读进来 | `prewarm: 表 ... 认领 1920 / 读入 1920` |
| **keep 开关** | 跨 prefill 保留整个 decode 窗口 | `LLAMA_MOE_KEEP_DECODE=1` |

**源码在哪**：
- 预热表解析：搜 `void prewarm_init()`（约 3347 行）。**注释里有关键约束**：空行和注释行不占层号，所以表必须从层 0 连续填
- 交接：搜 `promote_prefill_to_window`

**日志长什么样**（`cli9`，开了预热表）：

```
[les] prewarm: 表 K:/les-win/prewarm1.txt -> 40 层 / 1920 个专家, decode_window=48, enabled=on
[les] prewarm: 表 1920 专家 -> 认领 1920 / 读入 1920 / 发布 1920，3487.5 MiB，wall=730.4 ms (8 线程，缓存区)
```

**怎么判断**（这里有个大坑）：
- 三行都成功（认领/读入/发布 1920）→ 我以为会变快
- **结果反而变慢**：`cli9 final miss=8311`（比基线 7678 更差），`pread=18578ms`（比基线 13989 慢）
- 原因：这些预热数据在 prefill 阶段被 `clear_layer_cache` 清掉了大半，等于花 730 ms 白读 3.4 GB

**教训**：预热表必须在 **decode 阶段开始前**重新发布，而不是在启动时读。这是第 8 章"坑"的第 9 条。

---

## 第 4 章 亲手跑一遍：把 LES 2.0 从大工程里剥出来（配套 demo）

第 3 章讲的机制，全都在 `llama-moe-slot.cpp` 那 4400 行里。你想验证"去掉等待到底有没有用"，得改一行、重编整个工程、跑几十秒模型、再翻日志找数字——**学习成本太高，试错一次半小时**。

所以我把这套思路剥出来，做成了六个几百行的独立 C++ 文件，放在 `K:\code\les-demo`。编译 5 秒，跑 6 秒，屏幕上直接打印结论。

**这一章的目的**：让你在 40 分钟内，用自己的手，把第 3 章的机制一个一个做出来，看着数字变化。

### 4.1 六个文件，一句话各自证明什么

它们是一条演进线，**每个只比上一个多一个机制**。这是故意的——一次只改一个变量，你才知道是哪一步起了作用。

| 文件 | 一句话 | 对应第 3 章 |
|---|---|---|
| `01_naive.cpp` | 什么都不做，每次都从盘上读。这是被打败的目标 | 1.2 |
| `02_cache.cpp` | 加缓存（48 槽/层 + LRU）。省掉重复读 | 3.5 / 3.6 |
| `03_prefetch_wait.cpp` | 加预取，但每层**等**预取读完。反面教材 | 3.3 / 3.4 |
| `04_prefetch_async.cpp` | 预取但**不等**。真实方案，只改一行 | 3.4 |
| `05_merge_read.cpp` | 合并读：8 个小读能不能并成 1 个大读 | 3.8 |
| `06_a2_overlap.cpp` | A2：同一层拆两段，算前段时读后段 | 3.7 |
| `07_quant_leverage.cpp` | 量化杠杆：把每个专家的字节数砍下去 | 9.3 / 10.4③ |

### 4.2 怎么跑

```powershell
cd K:\code\les-demo
.\build.bat          # 编译全部六个，5 秒
.\01_naive.exe       # 想跑哪个跑哪个
.\04_prefetch_async.exe
```

**第一个坑（必踩）**：编译**必须**加 `-static`。不加，exe 会依赖 MSYS2 的 `libstdc++-6.dll`，从 PowerShell 直接跑时会**静默退出、什么都不打印**（退出码 127）。你会以为程序写错了，其实是找不到 DLL。`build.bat` / `build.sh` 里已经带上了。

**第二个坑**：改完 `common.h` 必须**全部重编**。六个 demo 共享这个头文件，只重编一个的话，你对比的是"新 02 vs 旧 03"，数据没意义。

### 4.3 六组实测数据（同一台机器，连续跑）

| demo | miss | 命中率 | 主线程读 | 总读（含预读） | 总墙钟 | 每 token | 相对 01 |
|---|---|---|---|---|---|---|---|
| 01 无优化 | 12800 | 0% | 3200 MiB | 3200 MiB | 8274 ms | 41.37 ms | — |
| 02 加缓存 | 6276 | 51.0% | 1569 MiB | 1569 MiB | 6225 ms | 31.13 ms | **−24.7%** |
| 03 预取+等 | 3087 | 75.9% | 772 MiB | 3572 MiB | 5900 ms | 29.50 ms | **−28.7%** |
| 04 预取+不等 | 3087 | 75.9% | 772 MiB | 3572 MiB | 5500 ms | 27.50 ms | **−33.5%** |
| 05 合并读（真实路由） | — | — | 3200 MiB | 3200 MiB | 7565 ms | 37.8 ms | −8.6% |
| 06 A2 重叠 | — | — | 1093 MiB | ≈2693 MiB | 5957 ms | 29.78 ms | **−28.0%** |
| 07 量化 64 KiB | 12800 | 0% | 800 MiB | 800 MiB | 7142 ms | 35.71 ms | −13.7% |

> 05、06、07 是**独立实验**，不叠加在 02–04 的缓存上，所以只能各自跟 01 比。真实工程里这些机制是叠加的。

**读这张表要抓三件事：**

1. **缓存最便宜**：一行 `if (hit) continue` 就省 25%
2. **预取要付 IO 代价**：总读量从 3200 涨到 3572 MiB（多读 372 MiB 白数据），但墙钟还是降了——**用 IO 换时间**
3. **A2 收益最大且不额外读**：读的量和串行完全一样，只是把"读完再算"改成"读一半就算"，省 28%

**第 07 行是个例外，值得单独说**：它不叠加缓存，而是把专家从 256 KiB 砍到 64 KiB（模拟 Q4→Q2），字节数严格 −75%，但**读耗时只降 27%**，因为每次 `pread` 有固定开销，读得越小固定开销占比越高——有效带宽从 1201 掉到 411 MiB/s。

```
[quant] 256 KiB → bytes=3200MiB 读=2665ms 带宽=1201MiB/s
[quant]  64 KiB → bytes= 800MiB 读=1948ms 带宽= 411MiB/s
```

这正好复现了真实日志的现象：`decode #1` 读 410 MiB 跑 5062 MiB/s，`decode #32` 读 62 MiB 只有 1960 MiB/s。**读得少，"带宽"反而低。**

所以拿量化的满额收益，必须同时减少 syscall 次数或加深队列——这是第 10.4 节③的判断依据。

**第 2 点是最容易忽略、也最重要的一点。** 真实日志里 `bytes` 和 `readall` 的差别就是这个：

```
真实 cli5 decode #32:  bytes=62MiB   readall=4286MiB
```

为了拿到 62 MiB 有用的数据，实际读了 4286 MiB —— **69 倍**。demo 里是 4.6 倍。真实比 demo 浪费得多，因为真实的预取窗口更大、跨层更多。这就是为什么真实日志里有 `pfskip=219`（丢掉 219 个预取作业）。

### 4.4 三个自己动手的实验（改完重编只要 5 秒）

#### 实验 A：把计算改轻，看"等"怎么变成灾难【最重要】

改 `common.h` 里这一行的 `200000`：

```cpp
inline double compute_one_expert(int expert, int iters = 200000)
```

改成 `20000`（算得快 10 倍），重编，跑 03 和 04。**实测结果：**

| | 03 等 | 04 不等 |
|---|---|---|
| 等预取累计 | **2102.4 ms（占墙钟 66%）** | 0 ms |
| 预取就绪 | — | **0 层 / 1600 层** |
| 每 token | 16.05 ms | **8.98 ms** |

**04 比 03 快了 44%。**

这就是真实代码注释里"K=8 白等 54.6 ms"的机制，一步一步看：

1. 计算变轻（每层只有约 0.3 ms），后台线程读 8 个专家要 1.6 ms —— **根本来不及**
2. 03 选择"等"，于是每层硬等 1.3 ms，累计 2102 ms，占掉三分之二的时间
3. 04 选择"不等"，结果"就绪 0 层"——**等于退化成不做预取**，但代价只是白读些数据，绝不会比串行慢

**这一条实验讲完了整个优化的哲学：**

> "不等"的最坏结果是**退化**（等于没预取），"等"的最坏结果是**灾难**（比不预取还慢）。
> 所以宁可不等。

真实 decode 正好落在"计算不够宽"这一侧（每层算得快、专家又大 1.95 MiB），所以"不等"是刚需，不是锦上添花。

反过来也成立：prefill 时 batch 大、计算重，等待的时间能被计算盖住，所以那一侧"等"反而可能更优——这就是为什么真实代码里 prefill 和 decode 用不同策略。

#### 实验 B：让预测变准 / 变不准

改 `03` / `04` 里 `predict()` 的 `i < 6`：改成 `i < 8`（100% 准确）或 `i < 2`（25% 准确）。

**实测结果有点反直觉：**

| 预测准确率 | 03 等 | 04 不等 | 谁赢 |
|---|---|---|---|
| 8/8 | 24.94 ms，等 0.3 ms | 24.85 ms | 04 略胜 |
| 6/8（默认） | 29.50 ms，等 0.7 ms | 27.50 ms | 04 胜 6.8% |
| 2/8 | 29.13 ms，等 0.3 ms | 29.32 ms | **03 略胜** |

准确率降到 2/8，两版都变慢了（白读变多），但"等"仍然只有 0.3 ms。**原因**：demo 默认参数下计算窗口（3.1 ms）远大于读 8 个的时间（1.6 ms），只要窗口够宽，后台线程总能读完，"等"就永远免费。

**结论**：光调预测准确率，看不到"等"的代价。要看那个，必须做实验 A。

#### 实验 C：让路由有局部性，看合并读起死回生

改 `05_merge_read.cpp` 里的 `gen_real`，让它从连续块取 id（而不是真实路由）：

```cpp
auto gen_real = [](int step, int L) {
    const int base = (step * 13 + L * 7) % 240;
    std::vector<int> v;
    for (int i = 0; i < 8; ++i) v.push_back(base + i);
    return v;
};
```

预期 `avg_run` 从 1.02 涨到 8.00，系统调用省 87%。

**这说明**：如果模型有"专家局部性"（相邻专家常一起激活），合并读就非常值。这也是为什么有些 MoE 实现会做"专家重排/聚类"。

### 4.5 demo 数字 ↔ 真实日志字段对照（学完就能看懂日志）

| demo 里的 | 真实日志里的 | 含义 |
|---|---|---|
| `st.miss` | `miss` | 主线程自己读盘的次数（缓存没命中） |
| `st.hit` | `hit` | 缓存命中次数 |
| `st.bytes` | `bytes` | 主线程读的字节（**只算被用上的**） |
| `st.bytes + pf.pref_bytes()` | `readall` | 实际从盘上读的总量（**含预取白读**） |
| `st.syscalls` | `calls` | 系统调用次数 |
| `st.pread_wall` | `pread_wall` | 主线程读的墙钟时间（并行后比 sum 小很多） |
| `st.max` | `pread_max` | 单次读最长耗时 |
| `st.par` | `par` | `pread_sum / pread_wall`，>1 说明多线程在读 |
| `pf.pref_reads()` | `pfread` | 后台线程真读的次数 |
| `pf.skipped()` | `pfskip` | 因背压被丢弃的预取作业数 |
| 就绪层数 / 没赶上 | `usedpf` / `pfcached` | 预取被用上 / 装进缓存的次数 |
| 等预取累计时间 | `pfwait` | **同步等待总时间，优化的目标就是让它变 0** |
| `merge_runs()` 的段数 | `runs` | 合并后的连续段数 |
| `avg_run` | `avg_run` | 平均每段几个专家（1.0x 说明合并没用） |

**背下这一行就够用了**：

```
pfwait=0/0.0ms   ← 等待为 0，说明"不等"生效了
readall >> bytes ← 预取在大量白读，比例越大越浪费
avg_run ≈ 1.0    ← 合并读基本无效
```

### 4.6 demo 和真实代码不一样的地方（别学歪）

| 方面 | demo | 真实 |
|---|---|---|
| 层数 | 8 | 40 |
| 专家大小 | 256 KiB | 1.95 MiB |
| 计算 | 空转循环模拟耗时 | 真实矩阵乘（CPU/GPU） |
| 缓存 | 48 槽/层，简单 LRU | 48 + 8 预取槽，窗口模式，按层宽度可变 |
| 预取 | 单 worker，单层作业 | 8 个 IO 线程，跨层跨批，带背压和丢弃 |
| 路由 | 固定种子 + 32 个热门池 | 真实模型路由器 |
| A2 切点 | 固定切一半 | 按专家名次动态切 |
| IO | `FILE_FLAG_NO_BUFFERING` / `O_DIRECT` 真读盘 | 同样，`LLAMA_MOE_F_NOCACHE` |

**最大的简化是"计算"。** demo 用空转循环，真实是矩阵乘。所以 demo 的**绝对数字不能搬到真实场景**，只能看趋势和机制。真实里计算更重、专家更大，预取的窗口更宽——所以真实里"不等"的收益比 demo 更明显。

**但有一件事 demo 是完全真实的：读盘。** 六个 demo 都走无缓冲 IO，每次真打到盘。如果你去掉这一层，第二次读同一个文件时操作系统会直接从 page cache 返回，读耗时掉到接近 0——你会误以为"缓存优化极其有效"。真实代码里 `LLAMA_MOE_F_NOCACHE` 就是为了避开这个陷阱，而且日志会明确打出：

```
[les] experts 读绕过 page cache（prefill 阶段）
[les] experts 读经过 page cache（decode 阶段）
```

**看到这两行切换，就知道当前阶段用的是哪种 IO 策略。**

### 4.7 从 demo 走到真实源码

学完 demo，按这个顺序看 `llama-moe-slot.cpp`（都在第 7 章的源码地图里）：

1. **`process()`（约 3836–4412 行）** —— 主循环。找 `window_mode` 的判定、淘汰的两轮 pass、A2 的名次判据。demo 的 02/03/04 全在这里。
2. **`lookahead_expert_prefetch`（约 446 行）** —— demo 的 `Prefetcher`。看 `take()` 怎么区分窗口/非窗口模式，以及注释里"去掉同步等待"那一段。
3. **`accumulate_runs`（约 2729 行）** —— demo 05 的 `merge_runs()`，几乎一样的逻辑。
4. **`llama-graph.cpp` 的 `build_decode_filter`（约 1847–2010 行）** —— A2 的图侧拆分：`slice_ids` 切 ids 不切 weights。
5. **`finalize_pack` / `F_NOCACHE`（约 2177–2295 行）** —— demo 的无缓冲 IO。

---

## 第 5 章 【重点】日志阅读指南

前面都是铺垫，这一章是你真正要带走的能力。

### 5.1 日志分四个区块

```
┌─ 区块 A：启动配置（11 行，只打一次）
│  [les] init ...
│  [les] decode-cache: ...
├─ 区块 B：prefill 阶段（层行 + 汇总行）
│  [les] layer l=0 tok=13 ...
│  [les] prefill #2 ... bytes=2209MiB
├─ 区块 C：decode 阶段（层行 + 汇总行 + total）
│  [les] decode #1 ... bytes=410MiB
│  [les] total[decode]: miss=4011 ...
└─ 区块 D：退出总结（6 行，最重要）
   [les] total[final]: miss=7678 bytes=14040.5 MiB pread=13989ms
```

**怎么找**：用 `Select-String` 过滤，别肉眼翻。

```powershell
# 只看配置
Select-String -LiteralPath K:\les-win\cli5_err.txt -Pattern '\[les\] init|decode-cache:|prefill-ahead|lookahead' | ForEach-Object { $_.Line }
# 只看 decode 汇总
Select-String -LiteralPath K:\les-win\cli5_err.txt -Pattern 'decode #' | ForEach-Object { $_.Line }
# 只看最终结论
Select-String -LiteralPath K:\les-win\cli5_err.txt -Pattern 'total\[final\]|merge-scan|armed=' | ForEach-Object { $_.Line }
```

### 5.2 初始化 11 行逐行解读

以 `cli5`（基线）为例：

| 行 | 原文 | 什么意思 | 正常值 |
|---|---|---|---|
| 1 | `init pack=on pack_layers=40/40 bank=256 shared=on experts=256 io_threads=8 stride0=2039808` | 打包就绪、40 层全打、车位 256、每层 256 专家、8 个 IO 线程、每专家 1.95 MiB | `pack=on`、`pack_layers` 满 |
| 2 | `lookahead-prefetch: on depth=8 reserved=[240,256)` | 跨层预取开着，每次预取 8 个，尾部 16 个位留给它 | `on` |
| 3 | `decode-cache: 预读与缓存共用一个 LRU 窗口（窗口 56 slot，K=8）` | 用的是"窗口共槽"通道，每层窗口 56 个位 | 与 `--moe-decode-window` 对得上 |
| 4 | `decode-cache: 按层宽度 off（均匀）（0:56 1:56 ...）` | 每层窗口一样宽。跨层宽度没开 | `off` = 均匀 |
| 5 | `decode-cache: 窗口覆盖批宽 1..1（只服务单 token decode）` | 只对单 token 生效 | 想跑 batch 要注意 |
| 6 | `decode-cache: 预读保留，改为写进目标层窗口（depth=8）` | 预取的专家直接写进目标层的窗口，不再单独占区 | - |
| 7 | `decode-cache: on cache=48 + prefetch=8 slots/layer × 40 层 = 1920 slots (3735 MiB...)` | 每层 48 缓存 + 8 预读；40 层共 1920 个物理位，占 3.7 GB | 数字与 bank 对得上 |
| 8 | `decode-cache: 40 层绑定 decode 张量（基础 cache 48 + prefetch 8 slot，pack 40/40）` | 40 层的 decode 专用张量都绑好了 | 满层 |
| 9 | `prefill-ahead: off (bank=256 < 2 x experts=256; need --moe-slot-bank >= 512)` | prefill 前瞻关着，**并告诉你原因和怎么开** | 默认关 |
| 10 | `lookahead-split: read=8 predict=1 prefill_conc=2 prefill_prefetch=on io_threads=8` | 预读 8 个、预测开、prefill 预取并发 2 | - |
| 11 | `prefill-prefetch-width: align=1 mean=8.00 [0:8 1:8 ... 39:8]` | 每层 prefill 预取宽度都是 8 | `mean=8.00` 说明均匀 |

**实战用法**：跑完一个实验，先看这 11 行，确认你改的东西真的生效了。90% 的"实验没效果"是因为配置压根没生效。

### 5.3 单层行逐字段解读

真实样本（`cli5` 第 80 行，decode 第 1 步第 0 层）：

```
[les] layer l=0 tok=1 used=8 unique=8 miss=8 hit=0 wincopy=0 pack=1 nth=8 pread_wall=2.5ms pread_sum=17.4ms pread_max=2.5ms bytes=15.6MiB par=6.89
```

14 个字段，逐个说：

| 字段 | 值 | 含义 | 怎么读 |
|---|---|---|---|
| `l=0` | 0 | 第几层（0–39） | 只有 0/1/19/39 会被抽样打印 |
| `tok=1` | 1 | 这一批有几个 token | `1` = decode，`>1` = prefill |
| `used=8` | 8 | 每个 token 用几个专家（K） | 模型固定 8 |
| `unique=8` | 8 | 这一层**实际需要几个不同**的专家 | prefill 时会远大于 8 |
| `miss=8` | 8 | 其中**要现读**几个 | 越小越好 |
| `hit=0` | 0 | **已在缓存**几个 | 越大越好；`miss+hit=unique` |
| `wincopy=0` | 0 | 从窗口零拷贝几个 | **恒 0，是 bug**，见 5.6 |
| `pack=1` | 1 | 打包布局在本层是否就绪 | 必须 1；0 说明这层没打包 |
| `nth=8` | 8 | **实际用了几个 IO 线程** | ≤ `io_threads`；miss 少时自然用不满 |
| `pread_wall` | 2.5ms | 读盘**实际耗时**（墙钟，主线程被挡的时间） | **核心指标** |
| `pread_sum` | 17.4ms | 所有线程干活时间**累加** | 反映总工作量 |
| `pread_max` | 2.5ms | 其中**最慢一次**读 | 抖动指标；远大于平均值说明有卡顿 |
| `bytes` | 15.6MiB | 这层读了多少字节 | `miss × 1.95` 大致对得上 |
| `par` | 6.89 | 并行度 = `pread_sum / pread_wall` | 越接近 `nth` 越饱和 |

**读懂这一行的关键**：`par=6.89`、`nth=8`、`pread_wall=2.5ms`、`pread_sum=17.4ms`。

翻译成人话：**8 个线程一起干了 17.4 ms 的活，但因为并行，我实际只等了 2.5 ms。** 并行度 6.89/8 还有余量，说明这一层读的量不够大，没完全喂饱 8 个线程——这不是坏事。

**对照 prefill 的同一层**（第 74 行）：

```
[les] layer l=0 tok=13 used=8 unique=81 miss=81 hit=0 ... bytes=157.6MiB par=7.64
```

`unique=81`（13 个 token × 8 = 104，去重后 81），`bytes=157.6MiB`（81 × 1.95），`par=7.64`（更饱和，因为读得多）。

**这就是 prefill 和 decode 的根本区别**：一个是"读得多、并行饱和"，一个是"读得少、并行有余"。

### 5.4 汇总行逐字段解读（最重要的 25 个字段）

真实样本（`cli5` 第 84 行，decode 第 1 步）：

```
[les] decode #1 tok=1 used=8 layers=40 unique/l=8 miss=225 hit=95 wincopy=0 pack=40/40 nth=8 pread_wall=81ms pread_sum=437ms bytes=410MiB par=5.37 io=5050MiB/s readall=730MiB calls=401 realio=8985MiB/s span=1 pmgmt=90.7ms pfskip=17 pfwait=0/0.0ms pfread=168 pfpub=168 pfhit=0 pfpredict=0 pevsave=0 pevforced=0 pfcached=0 usedpf=0 runs=225 avg_run=1.0 max_run=1 zerocopy=100% promote=0/0MiB flt=0 ...
```

**第一组：这一步读了多少（核心）**

| 字段 | 值 | 含义 | 读法 |
|---|---|---|---|
| `decode #1` | 1 | 第几步 decode | 从 1 开始 |
| `layers=40` | 40 | 一共算了 40 层 | 固定 |
| `miss=225` | 225 | 40 层合计要现读 225 个专家 | **越小越好** |
| `hit=95` | 95 | 已在缓存 95 个 | **越大越好** |
| `unique/l=8` | 8 | 平均每层要 8 个不同专家 | 与 `used=8` 一致说明没跨层复用 |
| `bytes=410MiB` | 410 | 读了 410 MiB | `225 × 1.95 ≈ 439`，接近 |

**第二组：读得多快（性能）**

| 字段 | 值 | 含义 | 读法 |
|---|---|---|---|
| `pread_wall=81ms` | 81 | **这一步总共被读盘挡住 81 ms** | **最该盯的数字** |
| `pread_sum=437ms` | 437 | 8 线程累计干活 437 ms | 工作总量 |
| `par=5.37` | 5.37 | 并行度 | `437/81` |
| `io=5050MiB/s` | 5050 | 有效吞吐 | `410MiB / 81ms ≈ 5062` |
| `readall=730MiB` | 730 | 包含重复读的总字节 | 大于 `bytes` 说明有重复 |
| `calls=401` | 401 | 发起了 401 次读调用 | `225` 个专家却 401 次调用 → 说明有额外调用（含预取） |
| `realio=8985MiB/s` | 8985 | 底层实际 IO 速率（含 page cache 命中） | 远高于 `io` 说明大量命中缓存 |
| `span=1` | 1 | 每 8 步打印一次时的累计跨度 | 第 1 步就是 1 |

**第三组：预取做了什么**

| 字段 | 值 | 含义 | 读法 |
|---|---|---|---|
| `pfskip=17` | 17 | 有 17 次预取被跳过（背压） | 有值说明预取在跑 |
| `pfwait=0/0.0ms` | 0 | 等预取的时间 | **必须 0**！非 0 说明又在等了 |
| `pfread=168` | 168 | 预读了 168 个专家 | 有值说明在真读 |
| `pfpub=168` | 168 | 发布了 168 个（读完了） | 与 `pfread` 相等说明都完成 |
| `pfhit=0` | 0 | 预取命中数 | **恒 0，是 bug**，见 5.6 |
| `pfpredict=0` | 0 | 预测命中 | 同上 |
| `pfcached=0` | 0 | 缓存里的预取数 | 第 2 步变成 185，说明攒下来了 |
| `usedpf=0` | 0 | 主路径真用了几个预取的 | 后面会涨到 748 |

**第四组：淘汰与合并**

| 字段 | 值 | 含义 | 读法 |
|---|---|---|---|
| `pevsave=0` | 0 | 靠保护预测避免了 0 次误淘汰 | 涨起来说明机制生效（第 32 步是 747） |
| `pevforced=0` | 0 | 被迫赶走 0 次 | 大说明车位不够 |
| `runs=225` | 225 | 合并了 225 段 | 与 `miss` 相等 → 每段 1 个 |
| `avg_run=1.0` | 1.0 | 平均每段 1 个专家 | 接近 1 说明合并没用上 |
| `max_run=1` | 1 | 最长段 1 个 | 同上 |
| `zerocopy=100%` | 100% | 100% 走了零拷贝 | 越高越好 |
| `promote=0/0MiB` | 0 | 从 prefill 升格来的量 | 看交接效果 |
| `pmgmt=90.7ms` | 90.7 | 槽位管理（分配/淘汰）耗时 | 占总时间比例 |

### 5.5 结尾 6 行解读

| 行 | 原文 | 意思 | 怎么用 |
|---|---|---|---|
| 1 | `eval time = 6921.59 ms / 47 runs (147.27 ms per token, 6.79 tok/s)` | **唯一该排名的数字** | 比它 |
| 2 | `armed=986 hits=0 (0.0%)` | 预取触发 986 次，命中记 0 | 命中数造假，别信 |
| 3 | `miss position: 0:0.11 ... 7:0.27` | 8 个排名各自的 miss 率 | 单调递增 = A2 切对了 |
| 4 | `total[final]: miss=7678 bytes=14040.5 MiB pread=13989ms` | 全程累计 | **第二个该排名的数字**：`pread` |
| 5 | `merge-scan: ... syscalls=95.8% of current` | 合并读只能省 4.2% | 别投资这块 |
| 6 | `prefill-from-decode-window: unique=2370 disk=1506 slotprefetch=864 (36.5%)` | prefill 时 36.5% 的专家来自内存而非磁盘 | 交接有效 |

**最该记住的对照**：`eval time 6921 ms` vs `pread 13989 ms`。

读盘累计 14 秒，但总 eval 只有 6.9 秒？因为 `pread` 是 8 个线程**累加**的时间，不是墙钟。这也说明：**别拿 `pread` 和 `eval` 直接比，要看 `pread` 的相对变化**。

### 5.6 三个会骗你的数字（重点）

#### 假的：#1 `pfhit=0`（预取命中率）

五组实验全是 `hits=0 (0.0% of predictions)`：

```
cli5: armed=986 hits=0
cli7: armed=? hits=0
cli9: armed=852 hits=0
cli10: armed=900 hits=0
cli11: armed=928 hits=0
```

**但预取明明在工作**：`usedpf` 从 0 涨到 748（decode #32），`pfcached` 涨到 7186。

**原因**（源码层面）：窗口模式下 `take()` 返回的命中数被丢进了一个 `ignored` 变量，而 `n_hits` 只在**非窗口**分支累加。所以窗口模式下这个计数器永远是 0。

**怎么办**：**看 `usedpf` 和 `pfcached`，别看 `hits`。**

#### 假的：#2 `wincopy=0`（零拷贝发布）

所有日志里 `wincopy=0`，连 `prefill-from-decode-window: wincopy=0 (0.0%)` 也是 0。

**原因**：`pending_install::window_slot` 这个字段在构造时初始化为 `-1`（约 896 行），然后**全文件 4000 多行里只有读取、没有赋值**。所以"从窗口零拷贝"这条路径永远不执行。

**影响**：不只是数字为 0，`accumulate_runs` 里"slot 也连号可以零拷贝"的分类判断也跟着退化。

**怎么办**：知道它有这个 bug 就行，不影响你解读其它数字。

#### 假的：#3 预热表"生效了"

`cli9` 日志看着很成功：

```
[les] prewarm: 表 1920 专家 -> 认领 1920 / 读入 1920 / 发布 1920，3487.5 MiB，wall=730.4 ms
```

三行全绿，3.4 GB 读进来了。**但结果更差**：

```
cli9: total[final]: miss=8311 bytes=15172.6 MiB pread=18578ms
cli5: total[final]: miss=7678 bytes=14040.5 MiB pread=13989ms
```

miss 多了 633，字节多了 1.1 GB，pread 慢了 4.6 秒。

**原因**：prefill 阶段会 `clear_layer_cache` 清掉这些数据（因为 prefill 要用整块 bank）。等你 decode 时，3.4 GB 白读了。

**怎么办**：预热表要用，必须保证它在 **decode 开始后**才发布。当前代码里这条路径没接通，所以现在开预热表是纯负收益。

### 5.7 五种病症对照表

跑完实验，对着这张表查：

| 症状（日志里看到的） | 可能原因 | 怎么办 |
|---|---|---|
| `pack=off` 或 `pack_layers` 不满 | 模型不是 LES 格式 | 用 `convert_les_gguf.py` 重新转换 |
| `slot_io=upload staged_bindings>0` | 后端不支持 CPU 直接寻址 | 换 CPU 后端，或接受一次拷贝 |
| `pfwait` 非 0 | 预取又在同步等待 | 检查 `take()` 是否被改回 `wait()` |
| `miss` 不随步数下降 | 窗口没生效 / 每步被清 | 确认 `decode-cache: on`，且 `窗口覆盖批宽` 包含你的批宽 |
| `pevforced` 很大 | 车位不够 | 加 `--moe-slot-bank`，或减小 `depth` |
| `par` 远小于 `nth` | 读得太少，吃不饱线程 | 正常现象（miss 少时） |
| `pread_max` 远大于 `pread_wall` | 有单次卡顿（可能被系统抢占） | 重跑确认，或减少并发线程 |
| `bytes` 远大于 `miss × 1.95` | 有重复读 | 检查是否开了 prefill-ahead 之类的额外预读 |

---

## 第 6 章 手把手做实验

### 6.1 怎么跑

**一条命令的完整形态**（在 MSYS2 bash 里跑，不能用 cmd）：

```bash
export PATH=/k/les-win/msys64/ucrt64/bin:$PATH
cd /k/code/fork_llama.cpp-omni/llama.cpp-omni
timeout 300 /k/les-win/build-241/bin/llama-completion.exe \
  -m models/LCO-MiniCPM-o-5_5-Q4_K_M.gguf \
  --moe-slot-bank 256 --moe-decode-window 48 \
  -ngl 0 -c 4096 -t 8 -f /k/les-win/prompt_zh.txt \
  -n 48 --temp 0 -s 42 --chat-template chatml < /dev/null \
  > /k/les-win/cliN_out.txt 2> /k/les-win/cliN_err.txt
echo rc=$?
```

**每个参数为什么这么写**（照抄，别改）：

| 参数 | 作用 | 不能改的原因 |
|---|---|---|
| `-ngl 0` | 纯 CPU 跑 | 你这台没可用 GPU（日志第 1 行就警告了） |
| `--moe-slot-bank 256` | 总车位数 | 改了就换了实验条件 |
| `--moe-decode-window 48` | 每层缓存位数 | 同上 |
| `-c 4096` | 上下文长度 | 同上 |
| `-t 8` | CPU 线程数 | 同上 |
| `-f 文件` | 从文件读 prompt | 中文必须走文件，否则乱码 |
| `-n 48` | 生成 48 个 token | 短一点省时间 |
| `--temp 0 -s 42` | 固定种子、不采样 | **保证可复现**，能逐字节对比 |
| `< /dev/null` | 不给 stdin | 不然会进交互模式卡住 |

**跑完立刻看三件事**：

```powershell
# 1. 配置生效了吗（11 行）
Select-String -LiteralPath K:\les-win\cliN_err.txt -Pattern '\[les\] init|decode-cache: on|prefill-ahead|按层宽度|窗口覆盖批宽' | ForEach-Object { $_.Line }
# 2. 速度是多少（最后一行 perf）
Select-String -LiteralPath K:\les-win\cliN_err.txt -Pattern 'eval time|prompt eval time' | ForEach-Object { $_.Line }
# 3. 读了多久（final）
Select-String -LiteralPath K:\les-win\cliN_err.txt -Pattern 'total\[final\]' | ForEach-Object { $_.Line }
```

### 6.2 五个实验，每个都写清"预期日志"

#### 实验 1：关掉预取，看差多少

```bash
LLAMA_MOE_LOOKAHEAD_PREFETCH=0 llama-completion.exe ...
```

**预期日志变化**：
- `[les] lookahead-prefetch: off`（或这行消失）
- `decode #1` 的 `pfread` 变成 0
- `total[final]` 的 `pread` **变大**（因为没提前读）
- `eval time` 的 tok/s **下降**

**为什么重要**：这是验证"预取确实在起作用"的对照实验。如果关掉后速度没变，说明预取白开了。

#### 实验 2：只预测不读盘

```bash
LLAMA_MOE_PREFETCH_READ=0 llama-completion.exe ...
```

**预期**：
- `pfread=0`（不读了）
- `pevsave` 仍然有值（预测还在指导淘汰）
- 速度略降但不会崩

**为什么重要**：证明"预测"和"读盘"是两件可分开的事。`pevsave` 不为 0 说明**预测用于淘汰是纯赚**（不花 IO）。

#### 实验 3：单线程顺序读

```bash
LLAMA_MOE_IO_THREADS=1 llama-completion.exe ...
```

**预期**：
- 初始化行 `io_threads=1`
- 层行 `nth=1`、`par=1.00`
- `io=` 数值可能**更高**（顺序读比随机读快）

**为什么重要**：SSD 顺序读比 8 线程随机交织快。这个实验能验证你的盘特性。

> **警告**：旧版本在 `io_threads=1` 时有个 bug（只装第一个专家，其余静默跳过，**权重错但不报错**）。当前版本已修，但跑之前先确认你的构建包含这个修复。

#### 实验 4：只给前 4 层加大窗口

```bash
LLAMA_MOE_LAYER_WINDOWS="0:96,1:96,2:96,3:96" --moe-decode-window 48 llama-completion.exe ...
```

**预期**（`cli10` 实测）：
- `[les] decode-cache: 按层宽度 on（前几个 MoE 层 0:104 1:104 2:104 3:104 4:56 5:56 ）`
- 注意 **104 = 96 + 8**（窗口宽度自动加上了预读位）
- `miss` 变少：7466（基线 7678）
- **但速度变慢**：6.61（基线 6.79），`pread` 15088（基线 13989）

**为什么**：前 4 层窗口从 48 加到 96，得多读 4 × 48 × 1.95 ≈ 374 MB 来填满新窗口。填满的代价大于省下的 miss。

**这条实测很重要**：它证明"miss 变少 ≠ 变快"。第 6.3 节详述。

#### 实验 5：开预热表（看它怎么坑你）

```bash
LLAMA_MOE_PREWARM=K:/les-win/prewarm1.txt llama-completion.exe ...
```

**预期**（`cli9` 实测）：
- `prewarm: 表 ... enabled=on`
- `prewarm: 表 1920 专家 -> 认领 1920 / 读入 1920 / 发布 1920，3487.5 MiB，wall=730.4 ms`
- **`total[final]` 的 miss 和 pread 都变差**（8311 / 18578，基线 7678 / 13989）

**为什么**：见 5.6 的假 #3。

### 6.3 你自己的五组数据，逐行读一遍

| 配置 | prompt eval | decode | final miss | bytes | pread |
|---|---|---|---|---|---|
| **cli5 基线** | 16.94 | **6.79** | 7678 | 14040.5 | 13989 |
| cli6 KEEP_DECODE=1 | 16.05 | 6.40 | 7760 | 14184 | 15030 |
| cli7 PREFILL_AHEAD + bank512 | 5.32 | 4.73 | **6598** | 12042 | **29585** |
| cli9 PREWARM | 13.91 | 6.34 | 8311 | 15172 | 18578 |
| cli10 LAYER_WINDOWS | 15.10 | 6.61 | 7466 | 13601 | 15088 |
| cli11 重建验证 | 12.73 | 5.92 | 7689 | 14045.9 | 17850 |

**按 miss 排序（从好到坏）**：cli7 (6598) → cli10 (7466) → cli5 (7678) → cli11 (7689) → cli6 (7760) → cli9 (8311)

**按速度排序（从快到慢）**：cli5 (6.79) → cli10 (6.61) → cli6 (6.40) → cli9 (6.34) → cli11 (5.92) → cli7 (4.73)

**两个排序几乎相反。** cli7 的 miss 最少，速度最慢。

#### cli7 为什么最慢？日志自己给了答案

```
[les] prefill-ahead: on k=2 bank=512 experts=256 workers=8 (warm page cache 1 layer(s) ahead)
[les] prefill-ahead: warm_layers=17 warmed=8110MiB ...
[les] prefill-ahead: warm_layers=39 warmed=18102MiB
```

它"暖"了 **18102 MiB ≈ 18 GB** 的 page cache。但同一份日志前面写着：

```
[les] experts 读绕过 page cache（prefill 阶段）
```

**它把 18 GB 读进了操作系统缓存，然后 prefill 自己从后门进馆、压根不看这个缓存。**

更糟的是：这 18 GB 读写本身要时间，`pread=29585ms`（是基线的 2.1 倍）。所以它是**多花了一倍时间做无用功**。

而且 `bank=512` 触发了另一个限制：

```
prefill-ahead: on k=2
```

`k=2` 意味着 `pf_k >= 2`，这个状态下 **prefill 的跨层前瞻会被禁用**。等于为了开 prefill-ahead，关掉了另一项优化。

#### cli11 为什么比 cli5 慢（5.92 vs 6.79）？

两者配置一模一样（`pack=40/40`、`bank=256`、`win=48`），但 miss 几乎相同（7689 vs 7678），速度差 13%。`pread` 17850 vs 13989，差 27%。

这说明**这台机器的读性能有波动**（可能后台有别的 IO）。结论：**单次结果不可信，至少跑 3 次取中位数**。

### 6.4 怎么正确比较两组实验

1. **只改一个变量**，其它全固定（尤其 `--temp 0 -s 42`）
2. **跑 3 次**，取中位数（cli11 的教训）
3. **先比 `eval time` 的 tok/s**，这是唯一终局指标
4. **再看 `pread`**，判断差异是"读得多少"还是"读得多快"
5. **最后看 `miss`**，它只是解释性指标，不是目标

---

## 第 7 章 源码地图：按"你想做什么"查

`src/llama-moe-slot.cpp` 有 4449 行，别从头读。按需求跳：

| 你想做什么 | 搜这个关键词 | 大概位置 |
|---|---|---|
| 看整体设计意图 | `lookahead_expert_prefetch`（结构体上方的长注释） | 446 |
| 改预取深度默认值 | `kMaxDepth` / `depth = 8` | 480 附近 |
| 改"等不等"的行为 | `void take(` | 638 |
| 改淘汰策略 | `for (int pass = 0; pass < 2` | 4174 |
| 改窗口大小 | `decode_window` | 多处；起点在 `resolve_decode_window` |
| 改合并读 | `accumulate_runs` | 2729 |
| 改 prefill 排序 | `order_prefill_reads` | 2780 |
| 改分波并发 | `install_packed_wave` | 2818 |
| 改预热表格式 | `prewarm_init` | 3347 |
| 改命中率 dump | `sweep_init` / `sweep_write` | 3401 |
| 看 A2 切分 | `matmul_split` / `defer_by_rank` | 981 / 4126 |
| 看主流程 | `process(` | 3836 |
| 看第二阶段读盘 | `process_deferred` | 4421 |
| 看图侧接线 | `llama-graph.cpp` 搜 `build_moe_ffn` 或 `A2：把 MoE 拆成两段` | 1921 |

**读源码的技巧**：`llama-moe-slot.cpp` 里**注释比代码多**，而且注释里写着大量"实测数字"和"曾经的实际 bug"。这些注释就是设计文档，值得逐条读。

几个高价值注释的位置：

| 注释内容 | 搜什么 |
|---|---|
| 为什么默认开预取 | `A default of "off"` |
| 白等 54.6 / 259 ms 的实测 | `54.6` / `259` |
| 窗口起点不能统一为 [0,W) | `曾经的实际 bug` |
| 单线程只装第一个专家的 bug | `silently` |
| 阶段判据必须用 window_mode | `实测那样会让窗口命中率归零` |
| A2 必须按名次切 | `静默读错` |
| 第 0 层拿不到预测 | `39/40` |

---

## 第 8 章 已知的坑（白话版）

按"你可能会踩"的顺序排：

| # | 坑 | 症状 | 怎么避开 |
|---|---|---|---|
| 1 | `io_threads=1` 时旧代码只装第一个专家 | **输出错但完全不报错** | 用当前版本；别在旧版上跑单线程实验 |
| 2 | 窗口起点被统一成 `[0,W)` | 层间互相覆盖，缓存无效 | 已在 `resolve_decode_window` 修正；改这块要小心 |
| 3 | 拿 `n_rows` 判 prefill/decode | 最后一层行数降到 1 被误判，结果改变 | 用 ubatch 级 `n_tokens_ub` |
| 4 | 用 `decode` 判阶段而不是 `window_mode` | 投机验证和 decode 之间清缓存，命中率归零 | 一律用 `window_mode` |
| 5 | 第一个 token 就 arm 预取 | 写进马上被清空的槽位，**权重错但不报错** | 首 token 跳过 arm |
| 6 | A2 用线性下标而不是名次 | 多行时静默读到未写好的槽位 | 用 `pos % n_used` |
| 7 | prefill 绕过 page cache，却去暖 page cache | 白读 18 GB（cli7 就是这样） | 预热只在 decode 阶段做 |
| 8 | prefill 结束 `clear_layer_cache` | 吃掉预热的 3.4 GB（cli9 就是这样） | 预热要在 decode 开始后重新发布 |
| 9 | filter 和 A2 同时开 | 重复 filler 被排进延后尾段，读未安装槽位 | filter 时 `split_at=0` |
| 10 | `bank ≥ 512` 触发 `pf_k>=2` | prefill 前瞻被自动禁用 | 想测 prefill 前瞻就别加 bank |
| 11 | 统计数字 `pfhit` / `wincopy` | 恒 0，误以为机制没生效 | 看 `usedpf` / `pfcached` 替代 |
| 12 | 单次跑就下结论 | cli11 和 cli5 同配置差 13% | 跑 3 次取中位数 |

---

## 第 9 章 LES 1.0 基础（2.0 的前置课）

第 0.6 节给了全景，这一章给细节。**为什么值得花时间**：2.0 的日志里那些看起来像天书的字段（`pack=40/40`、`stride0=2039808`、`preadv=on`、`pfpredict`），全部是 1.0 留下的基础，不懂 1.0 就只能背字段。

### 9.1 1.0 要解决的那一个问题

一台 12 GB 内存的手机，要跑 35B 参数的 MoE 模型。专家权重 20 GB 放不进内存，只能放 SSD。

最朴素的方案：需要哪个专家，就去 SSD 上读哪个。这样能跑，但慢——官方基准 iPhone 只有 **3.38 tok/s**。

慢在哪？不是算得慢，是**每次读都要等**。而读的前提是"能一次读完一个专家"，这件事在标准 GGUF 里居然不成立。

### 9.2 单文件布局：为什么专家必须重新打包

标准 GGUF 按"权重家族"排：先放所有层的 `ffn_gate_exps`，再放所有层的 `ffn_up_exps`，最后 `ffn_down_exps`。

于是一个专家的三块权重在文件里**相隔几百 MB**：

```
标准 GGUF：  [gate: 全部 256 个专家][up: 全部 256 个][down: 全部 256 个]
              ↑ 专家 5 的 gate 在这      ↑ 专家 5 的 up 在 256×450KB 之后
```

后果有两个：

1. **读一个专家要三次系统调用**，而且三次读的地址彼此远离，SSD 的预读和队列都用不上
2. 因为三块分散，**整个文件必须 mmap**——手机上 mmap 20 GB 是不可接受的

1.0 的做法：转换时把布局改成"专家优先"（expert-major），一个专家的三块挨在一起：

```
LES 布局：   [e0 gate|up|down][e1 gate|up|down]...[e255 gate|up|down]   ← 一层
              ↑ 一个专家 = expert_stride 字节的连续区间
```

这样 `region_base[L] + e * expert_stride` 一次 `preadv` 就读完一个专家，且不需要 mmap 整个文件。

**日志里对应的字段**：

```
[les] init pack=on pack_layers=40/40 ... stride0=2039808 ... preadv=on
```

- `pack=on`：这个文件是 LES 布局
- `stride0=2039808`：第 0 层每个专家占 2039808 字节 ≈ 1.95 MiB。**这就是"一个专家多大"的权威来源**
- `preadv=on`：用 `preadv` 一次读散向量

**两个对齐细节，值得单独记**（`docs/les/les-gguf-format.md` 第 2 节）：

- `general.alignment = 4096`（页大小）。因为 `expert_stride` 是 4096 的倍数，一次专家读正好覆盖 `stride/4096` 个整页。如果用 GGUF 默认的 32 字节对齐，每个专家读都会多跨一页
- `expert_stride` 同时是 32 的倍数（K-quant 的 block 大小），保证专家内部按家族切分时仍然对齐

**carrier tensor 的巧思**：这段连续区间在文件里挂在一个类型为 `I8` 的张量名下（`blk.{L}.moe_exps_packed.weight`）。`I8` 就是"一元素一字节"，所以张量大小恰好等于区间大小，不与任何其它张量重叠。这样 `gguf-dump`、`gguf-split` 这些标准工具看到的仍是一个结构合法的文件——它不理解 LES，但也不会读出垃圾。

校验不通过直接拒绝加载，一条都不能破：

```
expert_stride == sum(tensors[].bytes_per_expert)
offset_in_expert + bytes_per_expert <= expert_stride
carrier tensor nbytes == expert_stride * expert_count
packed region base % align == 0
packed region 必须排在所有常驻张量之后
```

**工具链**（`tools/moe/convert_les_gguf.py`）：

```bash
convert_les_gguf.py pack   --model in.gguf --out les.gguf     # 打包
convert_les_gguf.py verify --model in.gguf --packed les.gguf  # 逐字节比对，证明打包没改数值
convert_les_gguf.py probe  --packed les.gguf                  # 只读头，打印每层 slot 预算
```

`pack` 只是**搬字节**，不解码、不重新量化、不重排专家内部——同样的输入必然产出同样的字节，所以 `verify` 能做逐字节比对。

### 9.3 逐层混合精度量化：1.51× 的来源

1.0 的量化不是"整个模型统一 Q4"，而是**按层、按家族分别选精度**。布局 JSON 里每个家族都有自己的 `type`：

```json
"tensors": [
  {"tensor_family": "ffn_gate_exps", "bytes_per_expert": 450560, "type": "Q3_K"},
  {"tensor_family": "ffn_up_exps",   "bytes_per_expert": 450560, "type": "Q3_K"},
  {"tensor_family": "ffn_down_exps", "bytes_per_expert": 450560, "type": "Q3_K"}
]
```

**为什么它比调度优化更值钱**：

设每 token 要读 `B` 字节，SSD 有效带宽 `W`，则 IO 时间 `T_io = B / W`。调度优化能做的事是把 `T_io` **藏到计算后面**（上限就是 `T_io` 本身），而量化直接把 `B` 砍掉——**它同时降低 IO 时间和内存带宽压力**，两头都赚。

官方数据：从"布局+调度"档到"加量化"档，11.34 → 17.16 tok/s，**1.51×**。而"前瞻调度"那一档相对基准是 1.94×，看起来更大，但那 1.94× 里有一半是"从不重叠到重叠"的一次性收益，后面很难再复制。

**这正是第 10 章判断 3.0 方向的依据。**

### 9.4 预测头：可选的、只影响预取不影响输出

跨层预测有两种实现：

| `predictor.kind` | 含义 |
|---|---|
| `none` | 用引擎内置启发式（比如"下一层还用这一层刚用过的专家"） |
| `lookahead` | 用模型自带的小预测头 |
| `static_table` | 固定表 |

`predictor.scope` 表示"往前看几层"，默认 1。

**关键约束（官方文档明确写了）**：预测只用于"预取什么"和"调度顺序"，**实际计算仍严格按模型原本的 token 级路由**。预测错了，那些专家照样会被加载、照样参与计算，输出完全不变，也不需要额外训练。

所以"预测准确率"只影响速度，不影响正确性。这条对第 3.2 节和第 4 章 demo 03/04 的实验都很重要——你可以放心把准确率调到 2/8 去观察，模型不会因此算错。

**日志对应**：

```
pfpredict=0        # 预测头给出了多少次预测
armed=986 hits=0   # 预取武装了多少次、命中多少（hits 恒 0 是 bug，见 5.6）
```

### 9.5 DSpark 投机采样，以及 2.0 日志里的 `flt_*`

投机采样：先让一个小模型（或同一模型的草稿模式）猜出接下来 3-5 个 token，然后**一次前向验证全部候选**，接受对的部分。

**它为什么和 LES 天生合拍**：LES 的固定开销（调度、槽位管理、预取决策）是**按 token 计的**。一次验证 5 个候选，等于把这套开销摊到 5 个 token 上，单位成本直接降 5 倍。官方数据：完整 LES + DSpark 相对"仅 LES+量化"是 1.19×（17.16 → 20.51）。

2.0 的日志里有专门的字段（`cli5` 第 84 行末尾）：

```
flt=0 flt_pred=0.00 flt_hit=0.00 flt_fb=0.00 flt_used=0.00 flt_k=0.00
```

- `flt`：本步是否走了 filter（投机过滤）路径
- `flt_pred`：预测的候选比例
- `flt_hit` / `flt_fb`：命中率 / 回退率
- `flt_used` / `flt_k`：实际用到的候选数 / K

这次运行 `flt=0`，说明没用投机。**这也是第 10 章要提的一个空间：投机一旦开起来，2.0 的固定开销会被摊薄，收益可能比 1.0 时期更大。**

### 9.6 哪些日志字段是 1.0 的，哪些是 2.0 新增的

这个区分能帮你在读日志时快速定位"这条是基础，还是这套优化的增益"：

| 字段 | 出身 | 含义 |
|---|---|---|
| `pack=` / `pack_layers=` | 1.0 | 布局是否就绪 |
| `stride0=` | 1.0 | 每专家字节数 |
| `preadv=on` / `slot_io=direct` | 1.0 | 读路径形态 |
| `bank=` | 1.0 | slot bank 大小 |
| `experts=` | 1.0 | 每层专家数 |
| `pfpredict=` / 预测头 | 1.0（2.0 沿用） | 预测来源 |
| `decode-cache:` 那一组 | **2.0** | 缓存窗口 |
| `lookahead-prefetch: depth=` | **2.0** | 预取深度 |
| `lookahead-split:` | **2.0** | A2 切分参数 |
| `pfskip/pfwait/pfcached/usedpf/pevsave/pevforced` | **2.0** | 预取与淘汰的细账 |
| `wincopy` | **2.0**（当前恒 0，见 5.6） | 窗口零拷贝 |
| `runs/avg_run/max_run` | **2.0** | 合并读统计 |
| `flt*` | 2.0（承接 DSpark） | 投机过滤 |

**读法**：`pack=` / `stride0=` 不正常，说明 1.0 的基础就没通，后面所有 2.0 的东西都没意义；基础正常、但 `pfskip` 很大或 `usedpf` 很小，才是 2.0 层面该调的地方。

---

## 第 10 章 还有多少空间：把 147 ms 拆开看

这一章的结论不是猜的，全部来自你自己机器上的日志。

### 10.1 稳态一步到底花在哪

用 `cli5`（基线，`--temp 0 -s 42`，47 步 decode，147.27 ms/token）的稳态行来拆：

| 成本项 | 每 token | 占 147 ms | 数据来源 |
|---|---|---|---|
| 主线程读盘（`pread_wall`） | 18–32 ms | **约 20%** | `decode #8`/`#32` |
| 槽位管理（`pmgmt`） | 36 ms | **约 25%** | `decode #32` 873.4 ms ÷ 24 步 |
| 计算 + graph + 其它 | ≈ 80 ms | **约 55%** | 相减得出 |

**一个必须先说清的日志陷阱**：同一行里字段的时间口径不一样。`span=24` 的行，`miss`/`bytes`/`runs`/`pread_wall` 是**本步值**（可以用 `io = bytes/pread_wall` 验证：62 MiB ÷ 32 ms ≈ 1960 MiB/s，正好等于日志里的 `io=1960MiB/s`），而 `pmgmt`/`pfread`/`pfcached` 是**过去 24 步的累计值**。所以 `pmgmt=873.4ms` 要除以 24 才是每步 36 ms。直接把 873 当成一步的开销，会得出"总时间不够用"的荒谬结论。

**`pmgmt` 这个 25% 不是我编的，三组配置都对得上**：

| 配置 | `pmgmt`（窗口累计） | 每步 | 每 token 总时间 | 占比 |
|---|---|---|---|---|
| cli5 基线 | 873.4 ms / 24 步 | 36.4 ms | 147.3 ms | 24.7% |
| cli11 重建验证 | 1123.7 ms / 24 步 | 46.8 ms | 168.9 ms | 27.7% |
| cli7 prefill-ahead | 1620.2 ms / 24 步 | 67.5 ms | 211.3 ms | 31.9% |

跨配置一致、且随缓存窗口变大而变大（cli7 的窗口最激进，pmgmt 最高）。**这说明它是 2.0 自己引入的成本，不是模型固有的。**

### 10.2 有效带宽离硬件上限有多远

| 指标 | 数值 | 出处 |
|---|---|---|
| 稳态每步读量 | 57–74 MiB | `bytes=` |
| 稳态 `pread_wall` | 18–32 ms | `pread_wall=` |
| 有效带宽 | **1900–4000 MiB/s** | `io=` |
| 首步（读量大、队列深） | **5062 MiB/s** | `decode #1` 410 MiB ÷ 81 ms |
| 理论硬件上限 | 这块盘标称 7000+ MiB/s | — |

**读得少反而更慢**：首步一次读 410 MiB，跑到 5062 MiB/s；稳态一次只读 62 MiB，掉到 1960 MiB/s。因为每次 `pread` 有固定开销（提交、寻道、完成中断），读的量越小，这部分占比越高。

这就是"延迟"和"带宽"两个瓶颈的区别（第 1.3 节）：**稳态下你不是带宽不够，是单次请求的固定成本收不回来。**

### 10.3 理论下界：能到多少

把一步拆成三块，写成式子：

\[
T_{\text{token}} = \max(T_{io},\ T_{compute}) + T_{mgmt} + T_{serial}
\]

- \(T_{io}\)：读盘时间。若完全藏在计算后面，这一项被 \(\max\) 吃掉
- \(T_{compute}\)：真算的时间，压不下去（除非换量化/换硬件）
- \(T_{mgmt}\)：调度记账，理论上可以接近 0
- \(T_{serial}\)：还没被重叠掉的串行残余

代入实测（cli5 稳态）：

| 场景 | \(T_{io}\) | \(T_{compute}\) | \(T_{mgmt}\) | 合计 | 速度 |
|---|---|---|---|---|---|
| 现在 | 32 ms（未完全隐藏） | 80 ms | 36 ms | **147 ms** | 6.79 tok/s |
| IO 完全后台化 | 0（全藏） | 80 ms | 36 ms | 116 ms | 8.6 tok/s |
| 再把 pmgmt 压到 5 ms | 0 | 80 ms | 5 ms | **85 ms** | **11.8 tok/s** |
| 再把专家压到 Q3（−28% 字节） | 0 | 80→74 ms？ | 5 ms | ≈79 ms | ≈12.7 tok/s |

**所以理论上还有 1.7–1.9 倍，落在 11–13 tok/s 区间。** 现实里能达到的是 1.3–1.5 倍（8.8–10 tok/s），因为 IO 不可能 100% 隐藏、pmgmt 也不可能真的归零。

**注意最后一行的"？"**：量化能不能降低计算时间，取决于你的 CPU 是算力受限还是内存带宽受限。这台机器上 80 ms 里有多少是内存搬运、多少是乘加，日志里看不出来——必须自己 profile 才知道。这是 3.0 的第一件待办。

### 10.4 六个方向，按杠杆大小排序

#### ① 把 `pmgmt` 拆开（杠杆最大，25%）

`pmgmt` 现在是一个黑盒总数：槽位分配、LRU 淘汰两轮扫描、窗口绑定、和 IO 线程抢锁，全都算在里面。

40 层 × 56 槽 × 2 轮 = 4480 次比较，理论上应该是微秒级，实测却是 36 ms——**差 3 个数量级，说明瓶颈不在比较本身，而在锁竞争或缓存失效**。

- 预期：拆开后大概率能砍掉一半以上（−18 ms，+15%）
- 风险：低。不改算法，只加计时打点
- 怎么验证：在 `process()` 里把 pmgmt 的计时细分成 5-6 段（分配/淘汰/绑定/等待/写回），跑 cli5，看哪一段吃掉大头

**这是我认为 3.0 最该先做的一件事**：它不需要任何新算法，只需要把已有的开销看清楚。

#### ② 让 IO 彻底离开关键路径（20%）

现在 `pread_wall` 还有 18–32 ms 落在主线程上。原因是"没赶上就自己读"——这个兜底策略是对的，但兜底发生得太频繁，就等于没预取。

- 预期：−15 ~ −25 ms（+10 ~ +17%）
- 风险：中。要加深预取深度或增加 IO 线程，但过多会加剧 ①的锁竞争
- 怎么验证：盯 `usedpf / (usedpf + miss)` 这个比值，以及 `pfskip` 是否暴涨

#### ③ 量化杠杆（最硬，但需要质量评估）

第 9.3 节已经证明：1.0 里量化贡献 1.51×，比调度还大。2.0 的调度是在"Q4 的字节数"上做的优化，如果把专家再压到 Q3（−28%）或 Q2（−50%）：

- 预期：IO 时间同比降，且内存带宽压力同步降（+15 ~ +25%）
- 风险：**高**。量化会掉点，必须跑评测集（1.0 文档列了 MMMU、OCRBench、AIME 等 10 个）
- 怎么验证：先只对"冷门层/冷门专家"降精度，做分层量化，别一刀切

#### ④ 命中率（当前约 50%，是个大洞）

`miss=7678`，而理论总需求是 `47 步 × 40 层 × 8 = 15040` 次专家激活。命中率大概一半。

- 为什么低：窗口 56 slot / 每层 256 专家 = 22%。就算全用来存热专家，也覆盖不了多少
- 预期：窗口扩到"2-3 个 token 的量"（约 100-150 slot/层），命中率能上 70%，`bytes` 降 30%+
- 风险：内存。40 层 × 150 slot × 1.95 MiB = 11.4 GB，装不下
- 折中：**按层给不同宽度**（2.0 已经有 `按层宽度` 开关，cli10 试过 0-3 层给 96）。cli10 的结果是"miss 少了但更慢"，因为槽多了 pmgmt 更贵——**正好又指回 ①**

#### ⑤ 专家共现重排（让合并读复活）

第 4.3 节 demo 05 已经量化过：真实路由 `avg_run=1.02`，合并读只省 1.9%。

但如果**在转换时按"共现频率"重排专家 id**（经常一起被激活的专家排在一起），`avg_run` 就能上去。

- 预期：`syscalls` 降 40-60%，IO 时间降 10-20%
- 风险：中。重排要在 `convert_les_gguf.py` 里做，且必须同步改路由表映射；一旦映射错就是垃圾输出
- 怎么验证：先用离线统计跑一遍真实路由，算出"重排后 avg_run 能到多少"，再决定值不值

#### ⑥ 投机采样（摊薄一切固定开销）

`flt=0` 说明这次完全没开。一旦开起来，一次前向验证 3-5 个候选 token，第 ① ② 两项的固定开销直接除以 3-5。

- 预期：官方 1.19×，叠加在其它优化之上
- 风险：中。需要草稿模型或自投机配置，接受率决定实际收益
- 怎么验证：看 `flt_hit`（接受率），低于 0.6 就不划算

### 10.5 我的判断：3.0 大概率不是"再省一点 IO"

把上面三块摆在一起看：**稳态 IO 只占 20%，调度记账占 25%，计算占 55%。**

这意味着：

1. **继续在"少读一个专家"上抠，天花板很低**——最多再省 20% 的时间，而且 2.0 已经把能想到的重叠手段用得差不多了
2. **2.0 自己引入的 25% 调度成本，反而是最大的、纯度最高的可回收空间**——它不涉及模型正确性，也不受硬件限制
3. **真正的大杠杆还是"减少每个专家的字节"**，因为它是唯一能同时降低 IO 和内存带宽的项。1.0 的 1.51× 已经证明过一次

所以如果我来定 3.0，优先级是：

**先把 pmgmt 这 36 ms 拆开（可能白捡 15%），再把量化往下推一档（15-25%），最后用投机把剩下的固定开销摊掉（15-19%）。** 三者叠加，147 ms → 85-95 ms，8.5-10 tok/s，相对现在 1.3-1.5 倍。

至于"还有没有全新的方向"——有一个，但不在调度层：**把专家放进 GPU 显存/统一内存，只流式读冷专家**。iPhone 上 1.0 已经做过"直接写进 GPU 可见内存"这一档（11.34 tok/s 那一步）。在 32 GB 的 PC 上，如果把最热的 20% 专家常驻显存，稳态 IO 可能直接归零——那就不是优化调度了，是换架构。

---

## 附：一页速查

**日志四区块**：A 配置（11 行）→ B prefill → C decode → D 总结（6 行）

**只记 5 个数字**：

| 数字 | 在哪 | 意义 |
|---|---|---|
| `tokens per second` | perf 行 | 唯一终局指标 |
| `pread=xxxms` | total[final] | 读盘总代价（8 线程累加） |
| `miss=` | total[final] | 要现读的专家总数 |
| `bytes=` | total[final] | 读了多少字节 |
| `par=` | 汇总行 | 并行度，`sum/wall` |

**三个假数字**：`pfhit=0`、`wincopy=0`、`prewarm` 成功日志

**一个铁律**：`miss` 少 ≠ 快；`pread` 少 ≈ 快；`tok/s` 才是真的。

---

*所有日志原文来自 `K:\les-win\cli5/7/9/10/11_err.txt`，数字可直接核对。*
*源码行号对应 `93d0246`，改动后需重新搜索关键词定位。*
