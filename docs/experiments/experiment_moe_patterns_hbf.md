# MoE 专家访问规律与 HBF 影响实验

> 状态：组会阶段交付（2026-12-06）。画像六请求，主存储对照三请求；不代表完整论文复现。

## 当前阅读入口

本报告保留按阶段累积的实验细节：最初为代数单请求，之后扩展至三任务六请求。
各节结果只适用于其声明的数据范围；后续扩展不改变历史实验的样本量。
组会叙事见 [meeting_summary.md](meeting_summary.md)。离线汇报页面由
`python3 reports/moe/qwen_meeting_deck.py --out out/新目录` 生成。

| 研究问题 | 当前完成状态 | 证据边界 |
| --- | --- | --- |
| P1/P2/P3 | 六请求完成 | 每任务两请求，不作总体推断 |
| H2 容量 | 原代数请求4/8/16 GiB完成 | 同容量新准入只有离线筛选 |
| H3 顺序 | 三请求对齐规模完成 | 代数五种子，安全/代码各三种子 |
| H1 资源 | 默认负载和事件诊断完成 | 没有布局反事实或新调度加速 |
| P4 | 阶段热度和请求内条件覆盖完成 | 无及时预取；条件模型跨请求泛化未验证 |
| 热集合迁移 | 六请求30方向完成 | 固定源热集合，不等于条件预测泛化 |
| 交付 | 报告、讲稿、离线页面与轻量结果包 | 结果包不含全量复现档案 |

## 1. 输入、系统与研究范围

输入为 `data/moe/raw/0.json`，SHA-256
`19f09986b8288d1bc09fb356f1df8199f1fbe348c5670a7324a79189f294e149`。
一个 abstract_algebra 请求，25 个 Prefill Token、128 个 Decode 步、94 层，
每层 128 专家、Top-8，共 14,382 条路由记录。阶段解释来自数据集约定；
原始 JSON 不含真实到达时间、Token ID、GPU 算子时间或消费 Deadline。

Profiling 使用完整 94 层；主要存储实验截取前 16 层，执行完整 Prefill
再执行 128 步 Decode。资源竞争诊断仅使用前 1–2 层和选定批次。
不能将这些不同范围的平均值混合，也不能外推完整模型性能。

系统为 `configs/systems/server-hbm128-hbf512.cfg`：128 GiB HBM、512 GiB
HBF，缓存块 1 MiB，现有 address-only LRU。专家打包大小 18,882,560 B，
包含 FP8 权重、F32 scale 和 4 KiB 对齐假设。固定权重也竞争权重缓存。
完整模型对象约 220.25 GiB，128 GiB HBM 不可完整放置，HBM-only Oracle
不能作为该完整模型的实际部署基线。截取层模型的容量与计时另行核验。

## 2. 证据分类与指标定义

- `Derived from trace`：P1/P2/P3，以及完整集合保持、路由重叠。
- `Measured in simulator`：原生回执字节、请求数、批次时长和资源事件。
- `Derived from simulator receipts/events`：角色缓存复演、池化指标、区间求交。
- `Assumed`：Roofline 计算吞吐率、专家打包、缺失 Token ID 的替代索引。
- `Hypothesis`：新缓存准入或布局在更多请求上的收益。
- `Unsupported`：当前证据下的真实 GPU Stall、实测 TPOT、及时预取收益。

权重字节命中率 = hit_requested_bytes / requested_weight_bytes。
专家命中率只保留 routed-expert 角色。逻辑专家需求与 HBF fill 分开报告。
HBF logical read 是容量层父事务，不等同 NAND 页请求；physical read
包含实际物理读取与元数据。排队工作量是大量并发请求等待时长之和，
可以超过墙钟时间。资源忙碌时间必须对同资源服务区间取并集。

## 3. P1/P2/P3：模型固有特征

P1 分层、分阶段统计所有专家，包括零激活专家；Top 10%/20% 数量向上取整。
完整 Decode 样本各层最大/平均激活比均值约 10.97，13 个热专家平均贡献
51.63% 激活。32 Token 非重叠窗口提供样本内热点变化，不代表跨请求稳定性。

P2 只在同请求同层 Decode 上计算。距离 1/2/4/8/16 的平均重叠召回率为
36.77%/30.38%/31.11%/29.01%/29.36%；变化并非严格单调。
P3 保存不同专家无序对的次数与按有效 Token 数归一化概率，提供 Top pairs
和第 0 层代表热图；未引入保持边际频率的随机基线，不能仅由高共激活量
断言超出专家热度可以解释的特殊亲和性。

原始 CSV、6 张图及清单：[P1/P2/P3 输出](../../out/moe-patterns-20261205/)。
复现入口：`reports/moe/qwen_patterns.py` 与独立绘图脚本
`reports/moe/qwen_patterns_plot.py`。

## 4. H2/H3：容量与真实时间顺序

| 路由 | 缓存 GiB | 总权重字节命中率 | 专家字节命中率 | Decode HBF fill GiB | 平均批次 ms |
| --- | ---: | ---: | ---: | ---: | ---: |
| Real | 4 | 0.00% | 0.00% | 574.696 | 4.95948 |
| Real | 8 | 75.62% | 51.64% | 140.199 | 1.63962 |
| Real | 16 | 91.08% | 82.25% | 51.398 | 0.96627 |
| Fixed | 8 | 99.60% | 99.45% | 2.442 | 0.66744 |
| Shuffled，5 种子范围 | 8 | 70.68%–71.12% | 41.78%–42.66% | 166.085–168.617 | 1.85659–1.87654 |

以上只汇总 Decode，但缓存由 Prefill 执行建立，阶段边界不清空。
容量组只改变容量；路由组固定 8 GiB 和布局等其他参数。
Shuffled 在同请求同层打乱完整 Token 专家集合，保持集合多重集、热度和
同 Token 共激活，五个种子为 1–5。前 16 层相邻 Token 重叠召回率由
Real 的 35.53% 降到 Shuffled 的 23.22%–24.37%。

结论：当前样本的复用能转化为缓存收益；原始时间顺序比打乱顺序节省读取。
容量扫描不是同容量策略改进，Fixed 是人工重复路由，不能称为 Dense。
种子范围不是跨请求置信区间。没有实现静态热度缓存或新准入策略。

原始归档：[矩阵](../../out/moe-patterns-128-20261205/)，
[逐组审计、角色拆分及图表](../../out/moe-patterns-128-20261205/analysis/)。

## 5. 统一请求指标与未记录项

新增 `reports/moe/qwen_final_metrics.py`，从九组历史回执导出
[统一指标](../../out/moe-final-metrics-20261205/metrics.csv)。请求平均延迟
用总 latency_work / 总父读取数计算，不平均各批均值。

| Real 缓存 GiB | HBF 父读取数 | 平均父读取延迟 us | 读取活跃窗口 GB/s | 整个 Decode 窗口 GB/s |
| --- | ---: | ---: | ---: | ---: |
| 4 | 606848 | 200.755 | 972.655 | 972.058 |
| 8 | 151435 | 52.262 | 798.055 | 717.283 |
| 16 | 55519 | 36.835 | 567.615 | 446.210 |

读取活跃带宽的分母为各批父读取 active_span 之和；整个窗口带宽分母为
Decode 批次时长之和，包含计算与其他服务。缓存增大使实际读取量下降，
带宽值下降不能解释为性能变差。旧回执没有逐请求分布，P95 输出空值，
标为 `Unsupported from archive`；不把 Decode 批次 P95 冒充读取 P95。
Bandwidth utilization 没有统一、与此路径一致的峰值分母，本轮不报告。

## 6. H1：默认物理布局与瞬时竞争

16 层/128 步/8 GiB 的真实物理热图，每批读取字节和回执守恒。
1024 个 bin 正好对应 1024 Plane，Decode 最大/平均比为 Channel 1.009964、
Plane 1.011763。它包含元数据等全部读取，不能称为专家独立热度或利用率。
开启热图的基线汇总与未开启时一致。
[资源表和图](../../out/moe-h1-default-20261205/plane-analysis/)。

新增默认关闭的原生资源 JSONL、指定批次筛选，以及 ServeLoop 语义关联表。
物理核心只输出事务/资源/区间，不存专家语义。上层核对每条事件归属、
缓存过滤后的需求与装入字节，并将等待和同资源服务区间求交。
两层第 1/4/16 步显示，实际 miss 数不同导致竞争形态不同；存在同专家与
跨专家重叠，无法覆盖的等待单列，未强行归因。
[竞争探针](../../out/moe-contention-probes-20261205/)。

诊断对照保持 canonical DAG、缓存状态、事务地址/字节不变，仅增加依赖：

| 步 | 默认 ms | 保守串行 ms | Miss-only ms | 窗口 2 ms | 窗口 4 ms |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1 | 0.361135 | 0.373556 | 0.374228 | 0.361135 | 0.361135 |
| 4 | 0.356434 | 0.401771 | 0.388560 | 0.356434 | 0.356434 |
| 16 | 0.238670 | 0.246050 | 0.238670 | 未运行 | 未运行 |

保守串行等待前专家 HBM 消费；miss-only 只等待前 miss 专家 HBM 安装；
窗口是固定通道，非动态 Ready-Plane。等待工作量可减少而耗时不变或增加。
第 16 步仅一专家 miss，miss-only 无新增边，结果完全一致。
因此尚无新调度性能收益，不把时间重叠当作可消除的延迟百分比。
未实现默认与改进物理布局对照，不能声称布局研究已完成。

## 7. 八项真实性审计

| 问题 | 当前口径 |
| --- | --- |
| 到达时间来源 | 路由无时间戳；闭环由依赖、计算假设和物理完成推进 |
| 物理并行与冲突 | 建模 Channel/Die/Plane/Subarray 等日历资源；不是电气级模型 |
| 地址映射 | ServeLoop placement → host FTL `hbf_controller.*` → `hbf_device.*` 物理页/bank/channel |
| HBM hit / miss | 现有块 LRU；miss 发出 HBF→D2D→HBM install→HBM consumption |
| 预取流量 | 本轮 prefetch_depth=0；未验证预取收益或该配置下非零预取计数 |
| 延迟是否含等待 | 原生父请求 arrival→finish 包含等待；父入口等待与页级 scheduler work 不同 |
| 合并/去重 | Prefill 每层每批 unique expert 读一次；缓存过滤跨访问；物理 read buffer/MSHR 能力与配置另计，不能混称专家去重 |
| GPU deadline | 有假定 Roofline 依赖边界，无实测 GPU 消费 Deadline；不报告真实 TPOT/Timely Recall |

接口字段、事件范围及文件规模见
[observability](../reference/observability.md#opt-in-hbf-resource-events)。

## 8. 与论文的关系

[Patterns behind Chaos，作者预印本 v5，§III](https://arxiv.org/html/2510.05497v5)
区分时间相关与空间激活特征。本实验对应热度、跨 Token 复用、同 Token
专家对；已补单请求跨层条件概率与跨阶段热度相关性，只是单模型单请求样本上的复现与扩展，
不是论文全部结论或系统加速的复现。

[HBFWeave，v1，§III-A–C](https://arxiv.org/html/2611.39751v1)
研究稀疏 KV 的混合 DRAM/HBF：KV 在 HBF，MoE 权重位于 HBM 计算节点。
其按历史复用准入 KV 页，Ready-Plane 根据可用 Plane 与待处理量选读。
本项目是专家权重缓存；LRU 容量扫描和固定窗口都未复现这些机制。
因此不能宣称本实验发现其未解决的问题，或给出胜过 Ready-Plane 的收益。

## 9. 复现、归档和交付状态

逐组命令、输入/配置/程序/源码哈希在各 `workflow.json`；矩阵配置为
`configs/experiments/qwen_patterns_128.json`。详细命令见
[基线指南](moe/qwen_baseline_guide.md)，新输出目录不得覆盖。

```bash
python3 -m hbfsim build --all
ctest --test-dir build --output-on-failure -R 'qwen_|toy_moe|simulation_session_(contract|protocol_contract|provenance_contract|checkpoint_contract)'
python3 reports/moe/qwen_final_metrics.py out/moe-patterns-128-20261205 --out out/你自己命名的-final-metrics
```

历史程序已随后续开发重建，旧 scale audit 校验程序哈希时可能明确拒绝。
不要修改旧 workflow 来绕过：历史报告证明当时通过；新版本复现应输出新
目录并重新执行审计。统一指标导出只重读历史回执，不冒充重新运行模拟器。
`out/` 为本地实验档案，不随代码提交自动发布；共享结果前需单独归档。

已完成：数据审计、P1/P2/P3、H2 容量与 H3 顺序对照、默认物理负载审计、
竞争事件与发射诊断、原始结果索引和阶段总结。
部分完成：H1（没有布局对照）、统一指标（无历史请求 P95）。
未做：同容量新缓存策略、P4 跨请求推广、预测器、预取收益、完整 GPU TPOT、跨请求推广。
下一阶段先扩充请求/任务并验证缓存结果；再决定同容量准入策略对照。


本次交付核验：22 项选定 CTest 全部通过；P1/P2/P3 新目录重跑的五份
CSV 与原结果逐字节一致；两份最终报告共 20 个本地链接全部存在；九份历史
规模审计记录均为 pass。统一指标测试覆盖空读取批次，避免为零请求编造
平均延迟或带宽。此次未重新运行完整 128 步矩阵。


## P4 补充：Prefill–Decode 热度与候选覆盖

`Derived from trace`：完整 94 层单请求，按全部 128 个专家（含零频率）
计算含并列平均秩的 Spearman。全 Decode/前 16 步/后续 112 步的层均值
分别为 0.506/0.533/0.484。固定候选仅使用 Prefill 热度，按专家 ID 打破
并列；边界并列和未见候选数显式输出。没有将 Decode 热专家用于候选生成。

| Prefill 候选数/层 | 全 Decode 激活覆盖 | 前 16 步覆盖 | 后续覆盖 | 均匀候选期望 |
| --- | ---: | ---: | ---: | ---: |
| 8 | 26.35% | 32.16% | 25.53% | 6.25% |
| 16 | 38.89% | 46.94% | 37.74% | 12.50% |
| 32 | 56.26% | 66.13% | 54.85% | 25.00% |

候选字节预算按专家打包大小导出，是每层一次性候选集合大小，不是实际
缓存占用或新增预取流量。另有使用完整 Decode 的未来热度集合覆盖上界，
仅用于离线参考。以上没有消费 Deadline、Timely Recall 或仿真加速结论，
不代表完整跨阶段专家对相关性复现；跨层条件概率现已补充，见下节。

输出：[P4 CSV/清单](../../out/moe-p4-phase-20261205/)，
[图](../../out/moe-p4-phase-20261205/fig_p4_phase_similarity.png)。
统计入口 `reports/moe/qwen_phase_similarity.py --out out/新目录`，绘图入口
`reports/moe/qwen_phase_plot.py out/新目录`（需 matplotlib）。


## P4 补充：跨层条件概率与时间留出评估

`Derived from trace`：同请求、同 Decode Token，配对 93 对相邻层。
使用前 64 步统计 `P(目标层专家 j 激活 | 当前层专家 i 激活)`；分母是
训练期 i 的激活次数。Top-8 是集合，因此条件概率行和为 8，不是归一化
分类分布。未观察源专家的概率为空；预测打分时贡献显式为零并计数，
没有暗中回退到目标层热度。候选按当前源层激活专家的条件概率之和排序，
并列按目标层专家 ID 排序。目标层训练热度为同时间留出的对照。

| 候选数 | 条件候选后 64 步覆盖 | 训练期目标热度候选覆盖 | 均匀期望 |
| --- | ---: | ---: | ---: |
| 8 | 52.66% | 36.12% | 6.25% |
| 16 | 71.54% | 51.77% | 12.50% |
| 32 | 85.99% | 72.03% | 25.00% |

这是同一请求内的时间留出，而非独立请求测试；没有使用评估期目标路由来
训练或选候选。当前源层路由视为已知，不代表下一层实际发射/消费 Deadline。
没有实现在线预测器、及时预取或新的 HBF 缓存算法，也不声称性能收益。

输出：[跨层 CSV 和清单](../../out/moe-p4-cross-layer-20261205/)，
[覆盖率图](../../out/moe-p4-cross-layer-20261205/fig_p4_cross_layer_coverage.png)。
复现：`python3 reports/moe/qwen_cross_layer.py --out out/新目录`，
绘图：`python3 reports/moe/qwen_cross_layer_plot.py out/新目录`。
原始 CSV 包括全部源/目标专家组合、训练分母、联合次数、条件概率与
留出覆盖率。当前 P4 已有阶段热度及跨层覆盖统计；跨阶段专家对矩阵、
跨请求预测有效性和 Timely Recall 仍未完成。


## P4 补充：跨 Token 条件候选

同层前一 Decode Token 的专家集合预测后一 Token 集合。训练仅包括目标
索引小于 64 的 63 次转移，评估包括目标 64–127 的 64 次转移，特别是
63→64 不进入训练。其他定义与跨层相同：含零频率源专家、平均条件分数、
确定性专家 ID 打破并列，无源观察时零贡献并计数，不使用评估目标训练。

| 候选数 | 条件候选留出覆盖 | 训练目标热度覆盖 |
| --- | ---: | ---: |
| 8 | 43.54% | 36.02% |
| 16 | 61.79% | 51.68% |
| 32 | 79.93% | 71.99% |

`Derived from trace`：完整 94 层、单请求。与跨层评估的配对和训练样本数
不同，不把二者直接比较为系统收益。候选生成只使用当前可见源路由和训练
统计；仍是离线覆盖分析，没有在线预测控制器、Deadline 或预取加速。
输出：[跨 Token 统计](../../out/moe-p4-cross-token-20261205/)。
复现：`python3 reports/moe/qwen_cross_layer.py --relation token --out out/新目录`，
可复用 `qwen_cross_layer_plot.py` 绘图。跨层默认 `--relation layer`。
P4 当前包含跨层、跨 Token 和阶段热度，跨阶段条件矩阵/独立请求验证未完成。

## 多请求扩展准备与访问阻塞

预选配置 `configs/experiments/qwen_multirequest.json` 固定数据集提交
`27febb7b2d24169560a9f6f83d38eb53f94916cf`：abstract_algebra 的 0/1，
computer_security 的 1471/1472，livecodebench/execution 的 0/1。
按任务内最小数值文件 ID 选取，不依据实验结果筛选。现未下载成功：公开
目录 API 可列出文件，但 resolve/raw 均返回 HTTP 401，要求有权限的 HF 登录。
本环境未检测到 HF_TOKEN 或缓存登录，未用合成样本替代，未输出多请求结论。

配置有权限的 Hugging Face 登录后，选择新目录运行：

```bash
python3 workloads/moe/qwen/fetch_routing_set.py --out data/moe/raw/你自己命名的-set
python3 reports/moe/qwen_multirequest.py data/moe/raw/你自己命名的-set \
  --out out/你自己命名的-multirequest
```

下载器支持 HF_TOKEN 或 HF_HOME/token，凭据不写入输出。每文件存版本 URL、
大小和 SHA256。分析器先验证完整选择、身份、哈希、严格路由格式及分段
长度，再逐请求输出 P1/P2/P3/P4，按任务报告均值/范围。拒绝静默排除或
截断样本；两请求/任务不能当成总体置信区间。当前只验证错误输入测试，
尚未在新真实请求上完成端到端运行或 HBF 重放。


## 六请求离线验证结果

用户上传的预选六请求已全部通过格式与哈希审计，来自三个任务，每任务两条。
额外的 abstract_algebra/2.json 保留为未使用样本，没有混入预选集合。
本地来源清单标为 user supplied，上游 revision 未独立核验。Prefill 长度
20–102，Decode 均为 128，完整 94 层，无截断或静默过滤。

| 任务（各 2 请求） | Top 10% 激活份额均值 | 相邻重叠召回均值 | Prefill Top-16 覆盖均值 |
| --- | ---: | ---: | ---: |
| abstract_algebra | 51.29% | 36.71% | 39.23% |
| computer_security | 50.06% | 39.08% | 44.40% |
| livecodebench/execution | 49.48% | 39.38% | 28.95% |

`Derived from trace`：热度偏斜与时间复用在六请求中均可观测；Prefill 热度
候选的覆盖在任务和请求间存在变化，不能只用原 0.json 预测所有样本。
跨层 Top-16 条件留出覆盖范围为 58.91%–76.61%，跨 Token 为
45.72%–69.32%。这些条件模型仍分别在各请求内部训练/评估，不是跨请求
训练后泛化测试。两个请求/任务不是总体统计置信区间。

输出：[逐请求汇总](../../out/moe-multirequest-20261205/request_summary.csv)、
[逐任务均值/范围](../../out/moe-multirequest-20261205/task_summary.csv)，
各请求子目录保存完整 P1–P4 原始表。入口：
`python3 reports/moe/qwen_multirequest.py data/moe/raw/Qwen/Qwen3-235B-A22B-FP8 --out out/新目录`。
旧的 data/moe/raw/0.json 已移动；当前入口默认已更新为任务目录中的原代数样本。
本轮尚未对新增请求运行 HBF 对照；磁盘剩余空间有限，未启动大规模重放。

## 新任务 HBF 小规模对照

选择预选集合中 computer_security/1471 与 livecodebench/execution/0，
各执行两层、完整 Prefill、16 步 Decode，固定 8 GiB、1 MiB 块，Real 与
Shuffled(seed=1) 在同一 16 步前缀比较。四组均通过路由多重集、配置、
依赖、容量、装入字节及独立 LRU 审计。

| 任务 | Real / Shuffled 专家命中率 | 两组相同 HBF fill B |
| --- | ---: | ---: |
| computer_security/1471 | 89.453% | 526606336 |
| livecodebench/execution/0 | 98.438% | 89161728 |

`Measured in simulator`：每组有 32 个 Token×层集合，打乱改变 27 个位置，
但读取量不变，模拟批次时间仅有极小差异。较小工作集和高缓存命中下未观察
到顺序的流量收益。这与原 16 层实验范围不同，不能用来声称任务本身决定
顺序是否重要；下一步应在相同层数、长度、容量下比较。
输出：`out/moe-newtask-{0,1}-{real,shuffled}-20261205/`，审计汇总：
`out/moe-newtask-security-comparison-20261205/`、
`out/moe-newtask-code-comparison-20261205/`。

存储维护：经用户授权，旧全事件探针原始 JSONL 已删除；保留同目录
`resource_events.jsonl.gz` 与 `resource_events.jsonl.gz.verification.json`。
删除前重新验证解压 SHA256 与原文件一致；此前分析 CSV 均保留。


## 新任务对齐规模的 HBF 验证

将 computer_security/1471 与 livecodebench/execution/0 对齐至原基线的
16 层、128 步 Decode、8 GiB、1 MiB 块，完整执行各自 Prefill。
每请求 Real/Shuffled(seed=1) 仅改变 Decode 集合顺序。四组均完成，
成对路由、配置、依赖、容量和独立 LRU 审计通过。

| 请求 | 路由 | 专家字节命中率 | HBF fill GiB | 平均 Decode 批次 ms |
| --- | --- | ---: | ---: | ---: |
| computer_security/1471 | Real | 49.63% | 146.002 | 1.68718 |
| computer_security/1471 | Shuffled | 31.35% | 198.671 | 2.12256 |
| livecodebench/execution/0 | Real | 57.29% | 124.116 | 1.51190 |
| livecodebench/execution/0 | Shuffled | 33.86% | 191.628 | 2.06451 |

`Measured in simulator`：在这两个新增请求的对齐配置下，原始时间顺序
均减少了 HBF 读取并提高缓存命中。此前两层小实验的无差异没有在本配置
重现，说明工作集/容量和执行范围必须纳入结论。每个新增请求仅一个打乱
种子，各任务仅一个 HBF 请求，不能声称任务总体规律或独立请求预测泛化。
Prefill 长度保留原值，跨任务差异不能只归因任务标签。

完整运行目录 `out/moe-aligned-task{0,1}-{real,shuffled}-20261205/`；
最终审计和 CSV 位于 `out/moe-aligned-security-analysis-20261205/` 与
`out/moe-aligned-code-analysis-20261205/`。复现沿用 closed_loop，分别
传入新任务的 `--input`，指定 `--layers 16 --decode-steps 128
--cache-bytes 8589934592 --chunk-bytes 1048576 --route-mode real|shuffled
--seed 1 --scenarios weights-hbf-staged`，使用新的输出目录。


## 独立请求的固定热专家集合迁移

每任务两请求互换训练/测试方向，源请求完整 Decode 热度生成固定候选，
在另一请求完整 Decode 评估；每层专家身份独立，候选不使用目标热度。
Top-16 的双向层平均覆盖率：代数 40.11%、安全 33.69%、代码 46.88%；
均匀选 16/128 专家的覆盖期望为 12.5%。目标自身完整热度候选仅作为
未来信息上界，分别约 57.22%、56.45%、55.83%，不可用于在线选候选。

`Derived from trace`：热集合可部分迁移，但覆盖低于目标自身热集合；每任务
仅两请求，不能声称总体泛化。源完整 Decode 在目标之前可用是部署假设，
这不是单请求 Prefill 预测，也不是跨请求条件模型训练验证或 HBF 缓存收益。
输出：[迁移统计](../../out/moe-request-transfer-20261205/task_summary.csv)，
入口 `reports/moe/qwen_request_transfer.py DATASET --out out/新目录`。
新增测试使用互不重叠的源/目标热度，验证不从目标选择候选。


## 跨任务固定热集合迁移

六条请求的全部 30 个有向独立配对，保持源请求训练、目标请求评估。
以下为 Top-16 候选的目标激活覆盖率，行是训练任务、列是评估任务：

| 源 → 目标 | 代数 | 安全 | 代码 |
| --- | ---: | ---: | ---: |
| 代数 | 40.11% | 11.61% | 18.04% |
| 安全 | 11.58% | 33.69% | 26.82% |
| 代码 | 17.52% | 26.32% | 46.88% |

`Derived from trace`：同任务只使用不同请求，两个方向；跨任务各四个请求
方向。六请求、94 层、三种候选大小共 8460 行，核验无自身训练评估配对。
均匀 Top-16 的期望为 12.5%；代数与安全相互迁移低于该期望，固定热集合
并非普遍有利。每任务仅两请求且 Prefill/内容不同，不将差异解释为纯任务
标签因果效应。候选仅从源完整 Decode 得到，目标自身热度只是离线上界。
这不是系统缓存准入或预取收益，也不是跨请求条件模型验证。

输出：[任务迁移矩阵原始表](../../out/moe-task-transfer-20261205/task_summary.csv)、
[逐层配对](../../out/moe-task-transfer-20261205/transfer_by_layer.csv)。
复现继续使用 `reports/moe/qwen_request_transfer.py DATASET --out out/新目录`，
现默认输出所有不同请求的配对；此前同任务结果目录保留不覆盖。


## 逐目标请求迁移差异复核

六个目标分别比较一个同任务来源与四个跨任务来源的层平均 Top-16 覆盖率。
六个目标的同任务来源覆盖都更高，差值为 9.07–27.63 个百分点；这避免了
只看任务均值掩盖单个目标方向。但来源数不同、请求也少，仍不做显著性或
任务因果推断。尚未将热集合固定驻留到 HBM，不能称为缓存策略收益。

[任务矩阵图](../../out/moe-task-transfer-20261205/plots/fig_task_transfer.png)、
[逐目标图](../../out/moe-task-transfer-20261205/plots/fig_target_transfer.png)、
[逐目标原始值](../../out/moe-task-transfer-20261205/plots/target_comparison.csv)。
绘图入口 `reports/moe/qwen_transfer_plot.py INPUT --out NEW_OUTPUT`。

截至当前：必做画像、至少一项 HBF 扩展、受控路由、报告已交付；补充阶段/
跨层/跨 Token/独立请求热集合分析已完成。剩余实质缺口是同容量缓存准入
对照、布局反事实、跨请求条件模型泛化、预取时限和新任务多种子。现有数据
最支持优先做固定容量的缓存准入实验，不继续以等待工作量下降替代性能收益。


## 固定容量准入的离线筛选

在三条 16 层/128 步 Real 归档上，固定 8 GiB 数据容量、1 MiB 块，比较
LRU 与 second-reference：在最多缓存槽数个身份的 LRU 历史表内再次访问
才准入，驻留替换仍为 LRU。历史元数据额外开销未计入数据容量。
旁路读取仍按完整块计流量，不凭未准入虚构字节节省。

| 请求 | LRU 总权重命中率 | 第二次访问准入 |
| --- | ---: | ---: |
| 代数 0 | 75.62% | 76.43% |
| 安全 1471 | 74.61% | 75.45% |
| 代码 0 | 78.42% | 76.71% |

`Derived from archived operation order`：三组 LRU 每批 hit/miss/fill 均与原生
回执一致；新策略估计读取量在前两组略降，代码组增加。尚不能称为 HBF
性能优化：没有模拟旁路暂存、DMA、槽位时序和资源日历，没有批次时间结果。
该策略不是 HBFWeave 历史窗口频率准入，也未实现到实际 ServeLoop cache。
同容量策略的原生仿真对照仍未完成。结果不支持将此策略直接作为统一改进。

入口 `reports/moe/qwen_admission_replay.py RUN --out NEW_OUTPUT`，结果：
`out/moe-admission-offline-20261205/`（代数）、
`out/moe-admission-task0-20261205/`（安全）、
`out/moe-admission-task1-20261205/`（代码）。逐角色逐批表与元数据清单保留。


## 准入复演补充验证（2026-12-06）

将块访问逻辑抽出并用手算序列验证：首次访问旁路、第二次访问准入、第三次
命中；有限历史淘汰；驻留命中更新 LRU；零容量拒绝。三项测试通过。
重跑代数归档后，汇总与原结果逐字节一致，LRU 仍逐批匹配原生回执。

固定 8 GiB 的 second-reference 离线估计读取量相对 LRU：代数减少
3.30%，安全减少 3.32%，代码增加 7.93%。方向不一致，不能据前两条选择性
宣称统一收益。结果见 `out/moe-admission-summary-20261206/paired_effects.csv`。
当前没有足够证据将此准入直接升级为原生性能优化；实际旁路暂存、元数据
成本与物理时序仍需独立实现和公平预算。


## 新任务三种子复核（2026-12-06）

新增任务沿用 16 层、128 步、8 GiB、1 MiB 块，补 Shuffled 种子 2/3，
与原种子 1 一起成对审计。四个新增运行均完成，两个任务 Real 与三个
Shuffled 的输入、配置、路由集合多重集、依赖、容量及 LRU 复演全部通过。

| 请求 | Real HBF fill GiB | Shuffled 三种子 GiB | Real 专家命中率 | Shuffled 专家命中率 |
| --- | ---: | ---: | ---: | ---: |
| 安全 1471 | 146.002 | 198.671–202.663 | 49.63% | 29.96%–31.35% |
| 代码 0 | 124.116 | 189.711–191.646 | 57.29% | 33.86%–34.53% |

当前两个新增请求中，原始顺序收益在三个种子上均出现。种子范围不是请求
总体置信区间；每个新增任务仍仅一条请求进入该规模 HBF 对照。
最终 CSV、种子统计和审计位于 `out/moe-task{0,1}-multiseed-20261206/`。
旧默认路径已统一迁移至任务目录的 abstract_algebra/0.json；26 项选定
回归通过。报告本地链接已检查存在。
