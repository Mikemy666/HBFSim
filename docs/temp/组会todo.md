# HBF × MoE 阶段研究执行清单

## 当前整体目标与停止条件（2026-12-07，纠正阶段范围）

完成用户最初的 HBF × MoE 整体实验目标，纳入后续完善；复现和统计核验只是其中一部分。
本轮北京时间13:10:41开始，15:10:41后完成当前最小可核验任务并停止；整体逐项通过可提前结束，需要用户数据或决定时暂停。
Layer C 新算法不是原始强制要求，但不能因此略过 Layer B 的热度/共激活物理影响实验。
临时文档仅放docs/temp；正式结果更新既有[实验报告](../experiments/experiment_moe_patterns_hbf.md)和[组会摘要](../experiments/meeting_summary.md)。

## 本轮原始整体目标验收

- [x] H1默认/交错/共激活训练地址对照9条件1161批；逐批DAG、缓存身份和计数、非专家地址、专家extent集合不变。
- [x] P1→H1静态权重、逻辑需求、实际物理字节及Channel/Die/Plane服务忙碌分列；第16步7704父请求逐事务/Plane读页事件精确匹配。
- [x] P3→H1同Token同层pair与双方miss、共享1024Plane、实际Subarray等待/服务重叠、描述性相关、专家消费终点与批完成时间；不将并行等待当关键路径。
- [x] P4 90请求×3容量×3候选数810条件，字节/整槽占用、补读和逐出完整核算；独立复用距离基线逐行一致，无可信deadline不报TimelyRecall。
- [x] P1窗口热点变化，356完整请求保留，352可定义32Token窗口关系；3置乱种子保持参与比较的完整前缀，余尾不混入。
- [x] 正式报告/摘要/复现指南已改回原始整体范围，新增分组柱形图和热点差值热图，不以阶段复现替代整体目标。
- [x] 原始清单24行逐项证据索引；9条件独立路由/字节/缓存复演，独立指标归约一致，29项相关CTest和84个CLI通过。
- [x] 当前源码完整129批/516文件、资源事件和热图逐字节一致；重复锚点已去重1.64GiB。
- [x] 原始整体目标逐项验收通过，报告/组会/复现入口和证据封存齐全；已验证改动提交，不push。

本轮主证据：`out/moe-layout-affinity-{controls,audit,plane,contention}-20261207/`、
`out/moe-layout-pair-impact-20261207/`、`out/moe-prefetch-feasibility-verified-20261207/`、
`out/moe-hotspot-window-drift-20261207/`、`out/moe-hbf-impact-final-figures-20261207/`。

## 已有证据，不重复跑作新增样本

- [x] 四模型固定356完整请求，4条预声明缺层排除，9条短Decode保留；配置和路由哈希有审计。
- [x] P1热度与任务热点两折迁移；P2距离/热度保持对照；P3完整pair组合与有限链；P4条件矩阵/阶段频率/热点集合分开。
- [x] Qwen90条精确逻辑容量/复用距离、3置乱种子；固定30请求8GiB原生Real/Shuffled对照。
- [x] 已有分区、4GiB同请求复制和32层深度机制诊断，仅作受控实验，不称新优化算法。
- [x] 上轮145唯一原生条件/18,705批及来源例外已归档；7.03GiB无效尝试已清理，有效回执和原始数据保留。

## 本轮必须收尾

- [x] 对照论文Ob1–5，明确描述性CDF、跨请求信息、时间顺序和HBF性能不是同一命题。
- [x] 条件排名在独立请求上与同候选数目标热度比较：356请求、41,660层/关系行；144项原始Counter独立核验。
- [x] pair非线性敏感性：27预声明层、798条精确删一请求影响；另一半请求训练pair排名，27层留出差均保留正值，不当作校准区间。
- [x] 固定数据池子集敏感性：2000次不放回抽样与升序前缀比较，逐指标报告，不宣称30条充分或总体收敛。
- [x] 阶段支持集：83,320行主相关/支持逐项重现；并集/交集事后筛选不替代主指标，Llama部分支持数差异保留。
- [x] 阶段热点并列：63,024行原规则精确重现，Top5/10/20可达上下界/随机并列解析期望经100组穷举核验，明确零计数名额。
- [x] 保持实际阶段pair数量的随机标签诊断：356请求、3代表层/层对、20次重分配，24组23组观察ρ低于混合参考；不保证可交换性，不报p值。
- [x] 精简历史重复段落和过时状态，保留物理/离线负结果与原生来源例外；重复临时契约合并后删除，清理本轮旧派生输出1.68MiB并归档哈希。
- [x] 精简组会摘要，按六问题和实验发现组织，不再列新策略开发为必做。
- [x] 356请求基础画像/顺序/条件/池化统计干净复跑，12份数值CSV逐字节一致。
- [x] 既有30请求Real/Shuffled60条件重新运行，7740批/30960批次文件逐字节相同，协调器全部请求审计通过；不是新样本或策略。
- [x] pair500→5000次重采样：点估计/9计数档完全一致，端点变化有限但仍32/81百分位区间不含原估计；不声称覆盖校准。
- [x] 新脚本/数值/本地链接检查通过，31项相关CTest、77个CLI通过；重复临时契约删除、本轮旧派生1.68MiB清理，60条已证一致的原生批次副本去重18.34GiB，原始有效证据保留。
- [x] 已提交核验过的统计收尾和报告精简，未push；最终验收见本轮session_completion_audit.json。
- [x] 上轮停止回执属于历史阶段，不能作为用户整体目标完成的验收。

## 已知限制，不默认升级为无限工作

- 没有同语义跨语言数据；本阶段语言规律无法判断，不能用不同任务代替。
- 论文正文模型标签与公开实验包输入变体不完全一致；Fig.4–9统计实现/聚合约定未锁定，不凭模型标签解释差异。
- pair排名bootstrap未证明覆盖校准，有限随机链敏感性未证明均匀混合；报告为描述性与敏感性证据。
- 固定ID经验区间、有限池稳定性均不能证明任务总体充分性；稀疏条件支持与内容漂移未完全分离。
- 原生时延限Qwen深度消融/Roofline假设；未归档父请求P95不能补造，未做完整实测GPU TPOT。
- Ready-Plane/及时预取控制器没有实现；原始目标要求先完成布局/物理影响对照和离线成本分析，本轮正在补齐。
- 全局文档门禁在docs/README_CN.md的中文元数据标签处失败（检查器要求英文Status/Last reviewed）；该中文导航并非无用文档，保留。相关研究检查单独报告，不冒称全局通过。

## 历史阶段与整体完成的区别

此前统计复现和整理可独立交付，不能单独作为整体完成；本轮已补齐上方原始HBF物理影响实验，逐项验收见`out/moe-overall-goal-audit-20261207/original_goal_coverage.csv`。
作者精确实现、语义语言匹配、区间覆盖等未获得新证据的项目仍为未知；不伪造结果。

## 本轮证据目录

- `out/moe-conditional-crossfit-20261207/`：源/目标排名与目标热度的独立请求对照。
- `out/moe-pair-rank-validation-20261207/`：pair删一请求与独立训练排名评估。
- `out/moe-request-subset-stability-20261207/`：固定池样本数量敏感性。
- `out/moe-phase-support-sensitivity-20261207/`、`out/moe-phase-hotset-ties-20261207/`：阶段支持与并列诊断。
- `out/moe-phase-label-sensitivity-20261207/`：实际长度下的混合标签诊断。
- `out/moe-stage3-final-figures-20261207/`：统计核验柱形/点图。
- `out/moe-session3-provenance-20261207/`：文档整理前快照、session_completion_audit.json、全部来源/不变量/复现/清理回执。
- `out/moe-clean-reproduction-20261207/`：12份基础CSV逐字节重现。
- `out/moe-pair-bootstrap-precision-20261207/`：5000次重采样与端点/偏差诊断。
- `out/moe-native-reproduction-20261207/`、`out/moe-native-population-reproduction-20261207/`：60既有原生条件的当前运行workflow/result；批次目录仅在字节一致后链接至原始有效归档。

---

## 用户最初方案原文（追溯材料）

> **用途：** 本文档用于指导工程 Codex 在现有 HBFSim + 真实
> Qwen3-235B-A22B Routing Trace 工程上开展实验。
>
> **研究目标：** 先复现 MoE
> 专家访问的时间与空间规律，再判断哪些规律会影响 HBF
> 的数据放置、缓存、预取和物理资源调度，最后通过有针对性的对照实验验证优化机会。
>
> **重要原则：不是每项实验都要比较 HBF 与非 HBF。**
> 模型固有的专家选择规律应先独立
> Profiling；只有研究存储系统影响或优化收益时，才引入相应的 HBF
> 系统对照。所有对照必须服务于明确的因果问题。

------------------------------------------------------------------------

## 1. 当前工程基础与任务边界

Codex
首先审计当前工程，确认以下工作是否已经真实完成、代码位置和可复现方式：

-   HBFSim 基础实验：Read Latency、读取带宽上限；
-   HBFSim Custom Trace 学习与运行；
-   Toy MoE Trace 生成和 HBFSim 重放；
-   真实 Qwen3-235B-A22B 专家路由数据解析；
-   Routing Trace 到逻辑 Memory Operations / HBFSim Trace 的转换；
-   Expert 权重、Attention 权重、KV 对象及操作依赖的表示；
-   现有 HBFSim 配置、缓存语义、地址映射和物理资源统计能力。

必须复用已有工程，不得另起平行实现，不得破坏已完成的实验。

### 1.1 参考论文

**Patterns behind Chaos: Forecasting Data Movement for Efficient
Large-Scale MoE LLM Inference**, ISCA 2026.

论文将 MoE 专家选择规律分为：

-   Temporal
    Relations：Layer-level、Token-level、Prefill--Decode-level；
-   Spatial Relations：Single Expert Activation Imbalance、Expert Pair
    Co-activation Affinity。

论文使用多个 MoE 模型和大量请求进行系统无关的
Profiling。当前项目优先使用已有 Qwen3-235B-A22B Routing
Trace。若数据覆盖范围有限，只能称为当前模型/任务样本上的复现与扩展，不得声称完整复现论文全部结论。

------------------------------------------------------------------------

## 2. 总体研究逻辑

整个实验分成三个层次，不能混为一谈。

### Layer A：MoE 专家访问规律 Profiling

**不需要 HBF。**

目的：确认真实 Qwen MoE
的专家选择是否存在热度偏斜、时间相关性、共激活等规律。

这些是模型工作负载本身的属性。HBF 不会改变原始 Routing Trace
中的专家选择结果。

### Layer B：规律对 HBF 存储系统的影响

**需要 HBFSim，并根据具体问题选择对照。**

目的：把相同的专家访问序列转化为存储请求，研究它们是否导致： - HBF
读取流量增加； - HBM 缓存命中变化； - Channel/Die/Plane 请求分布不均； -
资源排队和读取延迟； - 预取机会或预取浪费。

### Layer C：利用规律优化 HBF

**需要优化前后对照。**

目的：验证某种基于专家热度、复用、共激活或预测性的机制，是否优于现有 HBF
基线。

本轮不要求实现完整新算法。先通过 Layer A、B 证明问题存在，再决定是否开展
Layer C。

------------------------------------------------------------------------

## 3. 存储系统基线：先定义清楚，不能机械比较

对于 HBF 相关实验，优先考虑以下系统配置。Codex 必须先核实 HBFSim
是否真实支持对应语义。

-----------------------------------------------------------------------------------------------------

  配置                    定义                                 角色

----------------------- ------------------------------------ ----------------------------------------

  HBM-only Oracle         假设所有目标数据都能从 HBM 读取      理想低延迟上界，不是容量可行的部署基线

  HBM+HBF                 HBM 作为近端层/缓存，HBF             主要研究对象
                          提供容量扩展                         

  HBF-only                目标数据直接从 HBF 读取，不依赖 HBM  诊断参考，可选
                          缓存                                 

  HBM+其他容量层          例如 HBM+Host                        可选的实际系统对照

                          DRAM，前提是模拟器支持且参数有依据   
  -----------------------------------------------------------------------------------------------------

### 3.1 HBM-only Oracle 的解释边界

Qwen3-235B-A22B 的全部目标权重未必能装入实际 HBM。因此 HBM-only Oracle
只能表示"数据始终位于快速 HBM
时的理想访问参考"，不能作为实际可部署系统，也不能单独用来宣称 HBF
性能损失。

必须同时报告： - HBM 容量是否能容纳目标数据； - 该配置是可部署还是
Oracle； - 比较的是访问延迟、流量、吞吐还是容量； -
相关结果是模拟值还是理想假设。

如果模拟器不支持某种配置，不要伪造该配置。明确说明缺少的能力，并采用最小、可解释的替代方案。

### 3.2 对照设计原则

每个实验只改变与研究问题有关的因素。

-   比较存储层级时：固定逻辑工作负载、地址需求、请求粒度和系统其他参数。
-   比较地址布局时：固定工作负载、存储层级、容量和调度策略，只改变布局。
-   比较缓存策略时：固定工作负载、容量和物理映射，只改变替换/准入策略。
-   比较预取时：固定工作负载、容量和映射，只改变预取策略。
-   比较工作负载模式时：固定存储系统配置，只改变明确指定的路由模式。

不要把多个因素同时改变后，将结果归因于其中某一个因素。

------------------------------------------------------------------------

## 4. 实验矩阵与优先级

-------------------------------------------------------------------------------------------------------------

  编号              实验              是否接入 HBF                           目的

----------------- ----------------- -------------------------------------- ----------------------------------

  P1                Expert Popularity Profiling 不接入；物理影响分析接入     识别专家热度偏斜与热点稳定性
                    / 热点分布                                               

  P2                Cross-Token       Profiling 不接入；缓存影响分析接入     判断专家复用是否能转化为缓存收益
                    Temporal Locality                                        

  P3                Expert Pair       Profiling 不接入；物理竞争分析接入     判断共激活是否造成资源竞争
                    Co-activation                                            

  P4                Cross-Layer /     Profiling 不接入；预测读取分析可接入   判断是否存在跨层/跨阶段预测机会
                    Prefill--Decode                                          
                    Correlation                                              

  H1                Expert Placement  必须接入 HBF                           验证专家热度/共激活与 HBF
                    / Physical Load                                          资源负载的关系

  H2                HBM Residency /   必须接入 HBM+HBF                       验证时间局部性是否减少 HBF 读取
                    Cache Behavior                                           

  H3                Real / Fixed /    工作负载画像先独立；存储影响阶段接入   隔离路由时间顺序等因素对 HBF

                    Shuffled Trace    HBF                                    的影响
  -------------------------------------------------------------------------------------------------------------

**执行优先级：先完成 P1、P2、P3；再从 H1、H2 中至少完成一个扎实的 HBF
扩展；之后做 H3；P4 为补充。**

------------------------------------------------------------------------

## 5. P1：Expert Popularity / Hotspot Distribution

### 5.1 研究问题

每个 MoE Layer 内专家激活是否存在明显偏斜？热点专家是否稳定，还是随
Token 窗口、Request 或 Task 改变？

### 5.2 Profiling（不接入 HBF）

按 Layer、Expert 统计：

-   activation_count；
-   activation_frequency；
-   max/mean activation ratio；
-   Top 10% / 20% 热专家贡献的激活比例；
-   Gini 或其他不均衡指标（可选，需给出定义）；
-   不同 Decode Token 窗口的热点变化。

不同 Layer 的专家 ID 必须分开统计。

输出： - `p1_expert_popularity.csv`； -
`fig_p1_expert_popularity.png`； -
`fig_p1_hotspot_drift.png`（样本足够时）。

### 5.3 HBF 扩展：热点是否变成物理资源热点？

把专家权重映射到真实 HBF 地址和物理资源，统计： - 每个 Channel / Die /
Plane 的专家权重分布； - 每个资源承载的逻辑请求数与字节数； -
若模拟器提供真实事件时间戳，再统计资源忙碌时间和利用率； -
最大/平均资源负载比。

有针对性的对照： - 当前默认 Expert Placement； - 一种明确实现的均匀/交错
Placement。

固定 HBF 配置、缓存策略、Trace 和请求粒度，只改变物理映射。

要回答：专家热度偏斜是否会通过当前地址映射造成 HBF
资源负载不均？改变布局能否改善？是否引入额外代价？

**注意：** 不能将专家热度直接等同于 Plane 热度。专家权重可能跨多个
Plane，一个 Plane 也可能承载多个专家的数据。若没有真实 Plane
事件，只能报告地址映射后的请求分布，不得称为忙碌率。

------------------------------------------------------------------------

## 6. P2：Cross-Token Temporal Locality

### 6.1 研究问题

同一 Layer 中，相邻或间隔若干 Decode Token
是否会重复选择相同专家？这些统计复用能否转化为 HBM 缓存收益？

### 6.2 Profiling（不接入 HBF）

令 `E(r,l,t)` 表示 Request `r` 中 Decode Token `t` 在 Layer `l`
选择的专家集合。

Jaccard：

`J(r,l,t,Δ) = |E(r,l,t) ∩ E(r,l,t+Δ)| / |E(r,l,t) ∪ E(r,l,t+Δ)|`

目标 Token 专家重叠率：

`OverlapRecall(r,l,t,Δ) = |E(r,l,t) ∩ E(r,l,t+Δ)| / |E(r,l,t+Δ)|`

至少统计 `Δ = 1, 2, 4, 8, 16`。只能在同一 Request、同一 Layer 的有效
Decode 序列中计算。

输出： - `p2_cross_token_locality.csv`； -
`fig_p2_token_distance_overlap.png`； -
`fig_p2_layer_locality_heatmap.png`。

### 6.3 HBF 扩展：复用是否带来真实缓存收益？

使用相同真实 Routing Trace、相同专家权重地址和相同 HBM 容量，运行
HBM+HBF：

-   当前缓存策略；
-   LRU（若当前实现不是 LRU）；
-   可选：静态专家热度缓存；
-   可选：完整未来 Trace 的 Oracle 上界，必须标明不可在线实现。

比较： - HBM Hit Rate； - HBF Read Bytes / Read Count； -
重复专家访问对应的实际 HBF 读取量； - Avg/P95 Read Latency； -
有效带宽和队列等待（若可观测）。

HBM-only Oracle 可作为快速访问上界，但不能替代 HBM+HBF
内部缓存策略对照。

要回答：统计上有复用，是否在实际容量与访问间隔约束下产生了缓存命中？哪些
Layer 的复用最有价值？

------------------------------------------------------------------------

## 7. P3：Expert Pair Co-activation

### 7.1 研究问题

同一 Token、同一 MoE Layer
中是否存在高频共同激活的专家对？这些专家对是否会映射到相同 HBF
资源并造成竞争？

### 7.2 Profiling（不接入 HBF）

`C_l(i,j) = Σ_t 1[i ∈ E(l,t) and j ∈ E(l,t)]`, `i != j`

统计： - 原始共激活次数； - 按有效 Token 数归一化的共激活概率； - Top-K
专家对； - 可选：保持专家边际频率的随机基线。

输出： - `p3_coactivation_pairs.csv`； -
`fig_p3_coactivation_heatmap.png`； - `fig_p3_top_pairs.png`。

若模型/路由为 Top-1，无法形成同 Token 专家对，应跳过并说明。

### 7.3 HBF 扩展：共激活是否导致 Plane 竞争？

使用真实地址映射和 HBFSim 事件，分析同一 Token 的共激活专家请求： -
是否映射到相同 Channel / Die / Plane； - 是否能够跨 Plane 并行； -
是否产生队列等待或资源冲突； - 共激活强度与物理资源竞争之间是否相关。

有针对性的布局对照： 1. 当前默认布局； 2.
共激活感知分散布局（仅在可实现时）。

可增加人为集中布局作为压力测试，但必须标记为人工构造，不代表合理默认设计。

固定其他参数，只改变专家布局。与 HBM-only 的比较不是本实验核心，因为
HBM-only 没有 HBF Plane 竞争；这里真正的对照是 HBF 默认布局 vs HBF
改进布局。

要回答：共激活是否真的形成 HBF 物理冲突？已有 Plane
并行是否足以吸收并发请求？布局优化是否改善关键指标？

------------------------------------------------------------------------

## 8. P4：Cross-Layer / Prefill--Decode Correlation

### 8.1 Profiling（不接入 HBF）

复现论文的时间关系分析：

-   同一 Request、同一 Token 相邻 MoE Layer 的专家条件概率；
-   同一 Layer 相邻 Decode Token 的条件概率；
-   Prefill 与 Decode 的专家热度分布/排名相关性。

对于 Top-k 集合，必须明确条件概率的定义。不同 Layer 的专家 ID
不能直接视为同一专家。

Prefill--Decode 分析可输出： - Spearman rank correlation； - Prefill
Top-K 对 Decode 热门专家的覆盖率； - 不同 Request / Task 的变化。

### 8.2 HBF 扩展（先做离线可行性分析，不急于实现预测器）

分析： - 预测候选专家对应的权重字节数； - 候选覆盖率 Recall@N； -
若有可信消费时间模型，进一步计算 Timely Recall； -
预测带来的额外读取流量与潜在缓存占用。

如果没有真实计算/消费
Deadline，只能报告预测覆盖率，不能声称预测读取能够按时完成。

本轮不要求实现新的预测器或预取控制器。

------------------------------------------------------------------------

## 9. H3：Real / Fixed / Shuffled 受控 Trace

### 9.1 目的

区分真实专家访问时间顺序的作用，以及固定专家集合与真实动态路由的差异。

### 9.2 三种工作负载

**Real-route** - 原始真实 Routing Trace，保持 Token 顺序与专家集合。

**Fixed-route** - 对每个 Layer 选择固定专家集合，在该 Layer 所有 Token
中重复使用； - 保持每 Token 专家数量和权重大小； -
明确标记为人工构造的固定路由，不代表真实模型推理。

**Shuffled-route** - 在同一 Request、同一 Layer 内打乱 Token
专家集合的顺序； - 保留原有 Token 专家集合的多重集，只改变时间顺序； -
保留专家总激活频率和同 Token 共激活关系，破坏原始时间顺序相关性。

### 9.3 实验分两阶段

**阶段 A：工作负载特征验证（不接入 HBF）** - 验证三种 Trace 的 Token
数、Layer 数、Top-k 和专家集合； - 验证 Fixed-route 与 Real-route
的差异； - 验证 Shuffled-route
保持专家集合多重集、总热度和共激活分布； - 验证 Shuffled-route
确实改变了时间顺序相关性。

**阶段 B：存储影响（接入 HBF）** - 使用同一 HBM+HBF 配置分别重放
Real、Fixed、Shuffled； - 比较 HBF Read Bytes、HBM Hit Rate、Avg/P95
Latency、Effective Bandwidth、Queue Wait； - 若要比较存储层级，再增加
HBM-only Oracle 作为理想访问参考。

不必机械地对所有 Trace 都运行 HBF-only。只有当 HBF-only
能回答明确问题时才加入。

### 9.4 公平性和解释边界

保持相同 Request 数、Decode Token 数、Layer
数、Top-k、专家权重大小、请求粒度和 HBF 参数。

必须区分： - 逻辑专家权重需求字节数； - 缓存过滤后的实际 HBF
读取字节数。

Fixed-route 可能因重复访问而提高缓存命中、降低 HBF Read
Bytes。这是实验结果，不应为了让三组物理读取字节数相等而篡改缓存行为。

解释： - Real vs Fixed：真实动态路由与固定专家集合的综合差异； - Real vs
Shuffled：原始时间顺序相关性的影响； - 不能把这两组比较直接称为 Dense vs
MoE，也不能单独证明"不可预测性"是唯一原因。

------------------------------------------------------------------------

## 10. 必须遵守的 HBF 仿真指标与真实性审计

Codex 先检查 HBFSim 实际支持的指标，不得臆造接口。

-----------------------------------------------------------------------

  指标                    含义                    数据来源

----------------------- ----------------------- -----------------------

  Logical Expert Read     逻辑专家权重需求        Routing/Memory Trace
  Bytes                                           

  HBF Read Bytes          实际 HBF 读取流量       HBFSim 输出

  HBF Read Count          实际 HBF 请求数         HBFSim 输出

  Effective Bandwidth     完成字节数 /            HBFSim 时间与完成量
                          明确观察时间            

  Bandwidth Utilization   Effective BW / 指定峰值 明确峰值来源

  Avg/P95 Read Latency    请求发射至完成的延迟    HBFSim 事件

  Queue Waiting Time      等待资源可用的时间      仅限真实事件统计

  Channel/Die/Plane Busy  物理资源忙碌时间        仅限真实资源事件
  Time                                            

  HBM Hit Rate            近端缓存命中率          缓存事件/计数器

  Timely Recall /         数据是否在消费 Deadline 需要可信计算时序模型

  Critical-path Stall     前到达                  
  -----------------------------------------------------------------------

必须回答： 1. Trace 时间戳是输入给模拟器，还是由模拟器按顺序生成？ 2.
HBFSim 是否建模 Channel/Die/Plane 并行与冲突？ 3.
地址到物理资源的映射函数在哪里？ 4. HBM 命中和 HBF miss 的语义是什么？

5. 预取是否计入 HBF Read Bytes？ 6. 请求延迟是否包含排队？ 7.
   是否有请求合并/重复读取去重？ 8. 是否具备 GPU 计算时间和专家消费
   Deadline？

没有真实到达时间，不得声称重现真实并发访问时序；没有计算/消费时间模型，不得将
Memory Completion Time 称为真实 GPU Stall 或端到端 TPOT。

所有结论标记为： - `Measured in simulator`； - `Derived from trace`； -
`Assumed`； - `Hypothesis`； - `Unsupported`。

------------------------------------------------------------------------

## 11. 实验输出与代码要求

先检查现有目录，沿用工程已有结构。建议逻辑模块如下，实际路径由 Codex
根据工程现状决定：

``` text
profiling/
  expert_popularity
  cross_token_locality
  expert_coactivation
  cross_layer_prediction
  phase_similarity

workload/
  route_transform
  controlled_trace_generator

hbf_analysis/
  physical_load_analysis
  cache_analysis
  simulation_metrics
  paired_comparison

configs/
results/
plots/
docs/experiments/
```

要求： 1. 统计逻辑、Trace 转换、HBF 仿真和绘图分离； 2. 参数集中配置；

3. 每个统计模块有测试； 4. 固定随机种子； 5. 输出 CSV/JSON
   原始统计，不只保存图片； 6. 每个结果记录样本数、过滤规则、Trace
   标识和配置； 7. 不覆盖旧结果； 8. 不增加不必要依赖； 9. 不修改 HBFSim
   核心代码，除非确认必要观测接口缺失并提出最小改动； 10.
   对已有实验做回归验证。

------------------------------------------------------------------------

## 12. Codex 执行顺序

不要按日期或固定工期安排，按依赖关系执行。

### Step 1：审计

-   检查工程结构、真实 Trace、字段语义和样本量；
-   检查 HBFSim Scenario、缓存、地址映射和可观测指标；
-   输出现有功能、可复用代码、缺失接口和最小开发计划；
-   暂不大规模修改代码。

### Step 2：完成纯 Profiling

依次完成 P1、P2、P3： - 专家热度； - 跨 Token 复用； - 专家共激活。

先验证统计定义与数据边界，再输出图表。

### Step 3：完成有针对性的 HBF 扩展

优先完成： - P1 → H1：专家热度与物理资源负载； - P2 → H2：跨 Token
复用与 HBM 缓存收益； - P3 → H1：共激活与 Plane 竞争。

每个实验选择能回答问题的对照，不要求每个都重复所有存储配置。

### Step 4：完成 Real / Fixed / Shuffled

先验证 Trace 的控制变量，再在同一 HBM+HBF
系统配置下重放，分析路由时间相关性对存储行为的影响。

### Step 5：可选完成 P4

根据现有数据完整性，完成跨 Layer 或 Prefill--Decode
相关性分析。先做预测覆盖率，不急于实现预测器。

### Step 6：综合研究分析

结合： - Patterns behind Chaos 的专家规律； - HBFWeave 的 DRAM/HBF
协同和 Ready-Plane Scheduling； - 当前 HBFSim 实际建模能力。

总结已有工作解决了什么、当前实验观察到了什么、哪些问题尚未验证。

### Step 7：测试与交付

每个阶段实际运行并报告： - 修改文件； - 执行命令； -
输入数据与样本量； - 输出文件； - 测试结果； - 观察到的现象； -
解释边界与未解决问题。

------------------------------------------------------------------------

## 13. 最终图表建议

优先形成以下图表：

  图       内容                                          实验层次

-------- --------------------------------------------- ---------------

  Fig. 1   Expert Popularity Distribution                纯 Profiling
  Fig. 2   Cross-Token Locality vs Distance              纯 Profiling
  Fig. 3   Expert Co-activation Heatmap                  纯 Profiling
  Fig. 4   Expert Placement → HBF Resource Load          HBF 影响分析
  Fig. 5   Cache Policy → HBM Hit / HBF Read Bytes       HBF 影响分析
  Fig. 6   Real / Fixed / Shuffled 在 HBM+HBF 下的差异   受控 HBF 实验

图表数量不作为目标。若某项实验数据不足或 HBFSim
无法观测，宁可不画，也不得用示意数据代替真实结果。

------------------------------------------------------------------------

## 14. 验收标准

### 必须完成

-   [ ] 真实 Routing Trace 数据审计；
-   [ ] P1 专家热度统计；
-   [ ] P2 跨 Token 复用统计；
-   [ ] P3 专家共激活统计；
-   [ ] 至少一项由 Profiling 规律驱动的 HBF 扩展实验；
-   [ ] 所有 HBF 扩展实验具有明确的对照和变量控制；
-   [ ] 结果可由脚本和配置复现；
-   [ ] 明确区分测量、推导、假设和不支持的结论。

### 尽量完成

-   [ ] 热度/共激活感知物理布局对照；
-   [ ] 跨 Token 复用与缓存策略对照；
-   [ ] Real / Fixed / Shuffled HBF 重放；
-   [ ] Cross-Layer / Prefill--Decode 预测性分析；
-   [ ] 与 HBFWeave Ready-Plane 机制对照讨论。

### 本阶段不要求

-   新的专家预测器；
-   新的 HBF 调度算法；
-   完整 GPU 端到端 TPOT；
-   跨多个 MoE 模型的全面复现；
-   将每一项 Profiling 都复制成 HBM-only/HBM+HBF/HBF-only 三套实验。

------------------------------------------------------------------------

## 15. 从实验结果形成研究假设

Codex 不得预设以下现象一定存在，应根据数据判断。

### 假设 A：专家热点是否造成 HBF 物理资源热点？

若成立，可继续研究 Hotspot-aware Expert
Placement、热专家分散或动态重映射。必须证明布局改变能改善 HBF
资源负载与关键指标，而不是只改变地址分布。

### 假设 B：跨 Token 复用是否能转化为缓存收益？

若成立，可继续研究 Reuse-distance-aware Expert
Residency、专家准入/替换。必须与
LRU、静态热度缓存等基线比较，并考虑真实复用距离与容量约束。

### 假设 C：共激活专家是否造成 Plane 竞争？

若成立，可继续研究 Co-activation-aware Placement 或与 Ready-Plane
状态协同的请求调度。必须确认 HBFWeave 等已有机制尚未解决该问题。

### 假设 D：跨层预测是否能转化为及时预取？

若成立，可继续研究 Deadline-aware / Confidence-aware Prefetch。必须区分
Recall 与 Timely Recall；没有可信消费 Deadline 时不得宣称及时预取收益。

------------------------------------------------------------------------

## 16. 禁止事项

-   不得虚构实验数据、图表或模拟器指标；
-   不得把示意数据当成实验结果；
-   不得静默过滤异常样本；
-   不得跨 Request 计算 Token 时间相关性；
-   不得混合不同 Layer 的专家 ID；
-   不得将逻辑请求分布称为物理 Plane 利用率；
-   不得将 Memory Trace 仿真时间称为真实端到端 TPOT；
-   不得在没有证据时宣称 HBF 带宽利用不足由 MoE 动态路由造成；
-   不得为了得到预期趋势而调整数据或参数；
-   不得把 HBM-only Oracle 说成容量可行的真实部署；
-   不得为所有实验机械增加 HBF/非 HBF 对照；
-   不得在没有证明瓶颈存在之前实现复杂优化算法。

------------------------------------------------------------------------

## 17. 最终交付

Codex 最终交付：

1.  可复现的 P1/P2/P3 Profiling 脚本；
2.  对应 CSV/JSON 原始统计和图表；
3.  至少一项 Profiling 驱动的 HBF 扩展实验；
4.  HBF 地址映射/资源分析，或可观测性审计报告；
5.  缓存/布局/路由对照实验结果（实际完成的部分）；
6.  所有实验配置、命令和日志；
7.  `docs/experiments/experiment_moe_patterns_hbf.md`；
8.  `docs/experiments/meeting_summary.md`，包括：
    -   数据来源和样本范围；
    -   MoE 专家时空规律；
    -   哪些规律被映射到 HBF 研究；
    -   HBF 对照和优化前后结果；
    -   与 Patterns behind Chaos / HBFWeave 的关系；
    -   当前证据支持的发现；
    -   尚未验证的研究假设；
    -   下一阶段实验计划。

**最终必须回答：**

1.  真实 Qwen MoE 专家访问具有哪些时间和空间规律？
2.  哪些规律与 HBF 的缓存、地址布局或物理资源调度有关？
3.  这些规律映射到 HBF 后，是否真的造成可测量的性能问题或优化机会？
4.  哪些结果只是工作负载特征，哪些已经得到 HBF 仿真验证？
5.  现有 HBF 机制（缓存、预取、Ready-Plane 调度）解决了多少？
6.  还剩下什么有实验依据、值得深入研究的 HBF × MoE 问题？

本方案的目标是建立严谨的因果证据链：**MoE 访问规律 → HBF 影响机制 →
可验证的优化机会。** 不预设 HBF 一定更差，也不预设某个优化方向一定有效。