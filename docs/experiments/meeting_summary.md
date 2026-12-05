# HBF × MoE 组会总结

> 范围：当前 Qwen 单请求实验。详细证据见
> [实验报告](experiment_moe_patterns_hbf.md)，复现见
> [基线指南](moe/qwen_baseline_guide.md)。

## 本轮回答了什么

**访问确实有局部性；它能减少 HBF 读取，但资源等待不等于可优化的延迟。**

1. **真实 Qwen 专家有哪些规律？**
   `Derived from trace`：94 层中 Top 10% 专家平均贡献约 51.6% 激活，
   相邻 Decode 的重叠召回率约 36.8%。存在高频专家对，但未用保持边际热度
   的随机基线验证额外亲和性。样本内规律不能推广到其他请求或任务。
2. **哪些规律与 HBF 有关？**
   时间顺序与缓存驻留直接相关；专家对象经页映射跨多个物理资源，不能将
   热专家等同热 Plane。共激活在实际 miss 后可能形成同资源竞争。
3. **有可测性能问题或优化机会吗？**
   `Measured in simulator`：4/8/16 GiB 下专家命中率为 0%/51.64%/82.25%。
   8 GiB Real 的 HBF fill 为 140.20 GiB，五个 Shuffled 为 166.09–168.62 GiB。
   有容量和时序敏感性，尚没有同容量新缓存策略或布局优化收益。
4. **哪些只是特征，哪些经过 HBF 验证？**
   P1/P2/P3 是纯路由统计；容量、顺序、物理字节和发射依赖对照经过模拟。
   服务区间重叠是事件推导，不是专家造成某段 GPU Stall 的因果证明。
5. **现有机制解决了多少？**
   LRU 在足够容量下能利用复用；默认物理条带化后的累计 Plane 读取比较均匀，
   最大/平均约 1.012。预取关闭，Ready-Plane 未实现对照，不能量化其贡献。
6. **剩下什么值得研究？**
   `Hypothesis`：有限容量下更好的专家准入可能降低读取；需先扩充数据并在
   相同容量/布局下比较 LRU。当前排队诊断没有证明布局或新调度能加速。

## 三组组会核心图

- [专家热度](../../out/moe-patterns-20261205/fig_p1_expert_popularity.png)、
  [Token 距离与复用](../../out/moe-patterns-20261205/fig_p2_token_distance_overlap.png)、
  [共激活](../../out/moe-patterns-20261205/fig_p3_coactivation_heatmap.png)：
  展示模型样本特征。
- [容量对照](../../out/moe-patterns-128-20261205/analysis/fig_h2_cache_capacity.png)、
  [角色拆分](../../out/moe-patterns-128-20261205/analysis/fig_h2_role_breakdown.png)、
  [路由对照](../../out/moe-patterns-128-20261205/analysis/fig_h3_controlled_routes.png)：
  展示 HBF 流量与模拟批次时间。
- [物理读取分布](../../out/moe-h1-default-20261205/plane-analysis/fig_h1_plane_bytes.png)、
  [专家等待重叠](../../out/moe-contention-probes-20261205/fig_expert_wait_overlap.png)：
  累计负载均匀不排除瞬时等待；不能把图中 ms 工作量当作 ms 批次延迟。

## 发射诊断给出的反例

两层第 4 步，默认耗时 0.356 ms。保守串行 0.402 ms，miss-only 串行
0.389 ms，窗口 2/4 均 0.356 ms。窗口 2 的 HBF 排队工作量下降约 71.6%，
却无完成时间收益。第 16 步只有一个专家 miss，新 miss-only 策略与默认
事务、输出完全相同，证明缓存命中消费串联的混杂已在新组移除。

这些都是受控依赖干预；不是同布局性能优化算法，也不是完整模型 TPOT。
目前应停止以“减少等待工作量”为单一目标的调参。

## 数据与时序边界

仅 `0.json`：一个 abstract_algebra 请求、25 Prefill Token、128 Decode 步。
路由画像 94 层，缓存实验 16 层，事件探针 1–2 层；都不是多 GPU 部署。
计算使用 Roofline 假设，路由没有真实到达或消费时刻。完整模型约 220.25 GiB，
128 GiB HBM 放不下，不能将完整 HBM-only 当作现实部署。

统一指标在 [metrics.csv](../../out/moe-final-metrics-20261205/metrics.csv)：
父请求平均延迟按请求数加权，带宽明确两种时间分母；P95 因旧回执缺失
分布而留空。没有伪造 P95、Plane 利用率或 Timely Recall。

## 与已有工作的区别

[Patterns behind Chaos](https://arxiv.org/html/2510.05497v5) 的分析维度是
本项目工作负载画像的参考；本轮跨层/跨 Token 为单请求留出评估，未复现多模型大样本结论；跨阶段仅补热度相关性。

[HBFWeave](https://arxiv.org/html/2611.39751v1) 的核心容量对象为稀疏 KV，
其 Ready-Plane 依物理 Plane 可用性选读；本项目目前装入专家权重，固定
并发窗口不等同该机制。两者尚未进行同平台同工作负载的实测对照。

## 交付与下一阶段

本轮有统计/绘图/仿真/审计脚本、CSV/JSON、配置及日志，结果路径集中于
[实验报告](experiment_moe_patterns_hbf.md)。事件接口按需采集，默认关闭，
相邻 ServeLoop 必须与 HBFSim 同步使用。代码提交不自动包含 `out/` 档案。

优先级：

1. 在现有 Qwen 模型内增加请求和任务，先重复 P1/P2/P3 与 8 GiB Real/Shuffled。
2. 数据支持后，在固定容量下做 LRU 与明确准入基线比较，不同时改变布局。
3. 根据数据完整性补 Prefill–Decode 或跨层 P4，只先报告覆盖率。
4. 布局/Ready-Plane 机制对照保持候选项；没有关键路径收益证据不先做复杂算法。

没有完成的项目继续明确保留：物理布局优化、同容量策略优化、P4 跨请求推广、预取收益、
跨请求有效性与硬件校准。最终报告不将这些项目标记完成。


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
旧的 data/moe/raw/0.json 已移动，后续单请求运行需显式传入新路径。
本轮尚未对新增请求运行 HBF 对照；磁盘剩余空间有限，未启动大规模重放。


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
