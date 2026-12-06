# MoE 专家访问规律与 HBF 影响实验

## 复用距离、留出热点与同容量驻留代价（第二轮扩展）

本节沿“规律→自己的解释→原生HBF干预”继续推进，不把论文复现当成终点。
已完成的逻辑分析覆盖Qwen全部90请求，热点迁移覆盖四模型356请求；本节原生分区结论暂限同一预定三请求。
每任务前10请求的原生顺序与分区扩展、4GiB留出复制仍在按锁定配置执行；8GiB留出三臂诊断已完成，见第4节。
本轮仍是16层深度消融；真实Token ID缺失时Embedding采用已声明的确定性代理行，不能把该部分当作真实Token行轨迹。
4/8/16GiB指权重缓存的数据配额，不是整个HBM物理容量；KV/其他区域按同一既有配置保留。较小配额用于受控容量敏感性，不声称对应已测部署的最优显存划分。

### 1. 用真实权重块访问距离解释容量门槛

复用距离定义：两次触及同一不可变权重块之间，不同块身份的数量；冷访问为无前次触及。
采用实际QwenCompiler产生的逻辑访问顺序，完整Prefill建立状态，1MiB槽位；`0≤distance<容量槽位数`时LRU命中。
把实际请求字节、未命中时整块装入字节及尾块占用槽位分开；不把相邻Token距离当成块复用距离。
该精确算法与18组既有原生运行、2,322批的hit/miss/fill计数逐项一致，但不计算DMA、pin fence、队列或时延。

在当前16层消融中，重复专家块的最小命中门槛约4.519GiB，Attention/输出头约4.630GiB。
三个任务专家重复访问的字节加权中位门槛约6.635/7.063/7.489GiB（代数/安全/代码）。
这解释了4GiB零命中与8GiB部分命中；尾块也占满槽，容量门槛不等于逻辑字节总量。

| 任务 | 容量 | Real相对seed1置乱的装入减少，逐请求均值[95%经验区间] | 负收益请求 |
| --- | ---: | ---: | ---: |
| 代数 | 4GiB | 0.00% [0.00, 0.00] | 0/30 |
| 代数 | 8GiB | 27.51% [25.49, 29.46] | 0/30 |
| 代数 | 16GiB | 31.10% [27.87, 34.12] | 0/30 |
| 安全 | 4GiB | 0.00% [0.00, 0.00] | 0/30 |
| 安全 | 8GiB | 26.04% [23.47, 28.74] | 0/30 |
| 安全 | 16GiB | 23.81% [18.98, 28.30] | 2/30 |
| 代码 | 4GiB | 0.00% [0.00, 0.00] | 0/30 |
| 代码 | 8GiB | 28.60% [27.15, 30.15] | 0/30 |
| 代码 | 16GiB | 25.07% [22.83, 27.58] | 0/30 |

这是全部90请求的精确逻辑LRU分析，不是90请求全部原生时延验证。
16GiB并不普遍比8GiB的顺序额外收益更小；安全任务16GiB有2条负收益，修正了三请求先导可能带来的过度概括。
区间按配对请求效应重采样，固定前30个ID不等于任务随机总体；单个置乱种子不提供种子不确定性。
复现入口：`reports/moe/qwen_reuse_distance.py`及`reports/moe/qwen_reuse_results.py`；完整命令见[基线指南](moe/qwen_baseline_guide.md)。
图：[精确容量曲线](../../out/moe-qwen-reuse-results-90request-20261206/fig_exact_lru_capacity_curves.png)、
[全部请求效应分布](../../out/moe-qwen-reuse-results-90request-20261206/fig_order_fill_reduction_distribution.png)、
[块级复用距离CDF](../../out/moe-qwen-reuse-results-90request-20261206/fig_weight_reuse_distance_cdf.png)。

置乱种子敏感性已扩展全部90请求：额外计算seed2/3共180条精确轨迹，按请求先平均三个置乱流量，再与Real取比值。
8GiB三种子对照均值下，代数/安全/代码装入减少27.56%/26.20%/28.64%；16GiB为31.19%/23.75%/24.88%。
4GiB仍全为零，8GiB没有任一种子的请求级负效应，安全16GiB的2条负例保留。新增6组既有原生seed2/3、774批计数完全吻合。
随机种子不当作额外请求，仍按90个配对请求重采样；这些扩展种子是逻辑流量核验，不冒充新增180组原生时延。
数据：`out/moe-order-logical-three-seed-20261206/`，入口`reports/moe/order_seed_sensitivity.py`。

补充容量边际价值：对全部90条真实顺序，在4→5GiB区间，每增加1GiB缓存，128步Decode平均减少约391.79GiB装入，
主要是跨过每步扫描的Attention/输出头与专家复用门槛；5→6GiB约8.16GiB/GiB，6→7GiB又升至23.72GiB/GiB。
这不是单调递减的光滑收益曲线。7→8GiB约17.18GiB/GiB，8→10GiB平均约12.95GiB/GiB，后续大部分边际价值来自专家。
单位是整个观测生成窗口的累计装入字节/额外数据容量字节，不是带宽、性能或同预算策略收益；增加预算本身有成本。
这说明固定保护空间的机会成本随容量门槛变化，不能用一个全局热度或分区比例代表驻留价值。
图：[分角色容量边际价值柱形图](../../out/moe-cache-marginal-value-20261206/fig_logical_capacity_marginal_value.png)。

### 2. 热度迁移必须在独立请求上检验

四模型每任务按固定升序ID分两折，互换训练/测试。训练频率先按各请求激活总量归一化，再请求等权平均，
比较同任务、跨任务平均、跨任务池化和目标自身Prefill的Top5/10/16/20绝对专家集合。目标Decode只用于评估与明确标注的离线Oracle。
同一任务的测试请求不进入任何训练池；72项折身份检查、144项精确有理数频率/独立Counter排序核验通过。
入口：`reports/moe/hotset_transfer.py --out out/新目录`，绘图独立由`hotset_transfer_plot.py`读取产物。

| 实际模型 | 任务 | @16同任务−跨任务覆盖差 | @16同任务−目标Prefill覆盖差 |
| --- | --- | ---: | ---: |
| Qwen3-235B-A22B-FP8 | 代数 | 23.36百分点 | 5.00百分点 |
| Qwen3-235B-A22B-FP8 | 安全 | 15.94百分点 | -2.54百分点 |
| Qwen3-235B-A22B-FP8 | 代码 | 22.59百分点 | 14.62百分点 |
| DeepSeek-R1-AWQ | 代数 | 7.21百分点 | 1.10百分点 |
| DeepSeek-R1-AWQ | 安全 | 7.19百分点 | 0.63百分点 |
| DeepSeek-R1-AWQ | 代码 | 12.59百分点 | 7.32百分点 |
| Llama-4-Maverick-17B-128E-Instruct | 代数 | 35.47百分点 | 15.79百分点 |
| Llama-4-Maverick-17B-128E-Instruct | 安全 | 26.03百分点 | 8.09百分点 |
| Llama-4-Maverick-17B-128E-Instruct | 代码 | 34.31百分点 | 8.13百分点 |
| Kimi-K2-Thinking | 代数 | 14.68百分点 | 1.45百分点 |
| Kimi-K2-Thinking | 安全 | 14.15百分点 | -2.81百分点 |
| Kimi-K2-Thinking | 代码 | 16.88百分点 | 5.87百分点 |

同任务历史热点通常比其他任务更有用，但不能一概胜过目标自身Prefill，安全任务在Qwen/Kimi上平均略差。
这些是离线候选覆盖，不是原生驻留命中、及时预取或性能；跨模型相同专家个数不等于相同字节预算。
训练池大小不相同、任务标签假定可得；bootstrap条件于已拟合的两折排名，未在每次bootstrap重训，不宣称无条件学习算法区间。
图：[留出请求覆盖柱形图](../../out/moe-four-model-hotset-crossfit-20261206/fig_hotset_heldout_grouped_bars.png)、
[任务迁移正负效应](../../out/moe-four-model-hotset-crossfit-20261206/fig_hotset_task_transfer_effects.png)。

### 3. 同容量原生干预：固定角色分区有收益也有明显退化

自己的假设：小容量下反复扫描的非专家权重会与专家竞争驻留；隔离固定权重可能防止扫描污染，但会牺牲动态共享。
实现两个冷启动LRU池，总数据容量不变，专家/非专家归属仅取已有模型对象kind；无未来路由、预加载、旁路或历史表。
沿用ServeLoop的HBF读取→D2D→HBM安装→消费及槽位读者fence，未改ServeLoop checkout或HBFSim物理核心。
粗分区固定非专家3GiB，由16层每步必读权重的槽位约2.254GiB向上取整得出，不依结果调比例。
三条既定offset2请求×4/8/16GiB共9组新原生运行已完成；同源、同总容量、同静态布局、同canonical操作/DAG全部核验。
独立双LRU复演与每池计数通过，另与精确按池复用距离的1,161批计数完全一致。

| 任务 | 容量 | 装入减少（负值为增加） | 模拟批次时间减少（负值为变慢） |
| --- | ---: | ---: | ---: |
| 代数 | 4GiB | 49.84% | 42.02% |
| 代数 | 8GiB | -13.66% | -9.12% |
| 代数 | 16GiB | -7.39% | -2.93% |
| 安全 | 4GiB | 49.84% | 42.07% |
| 安全 | 8GiB | -8.02% | -5.58% |
| 安全 | 16GiB | -12.28% | -4.52% |
| 代码 | 4GiB | 49.84% | 42.06% |
| 代码 | 8GiB | -9.58% | -6.56% |
| 代码 | 16GiB | -6.83% | -2.18% |

正结果：4GiB能以相同数据预算避免固定权重反复装入。负结果：8/16GiB损害原本可利用的专家驻留，不能称普遍优化。
全90请求相同粗分区的逻辑流量分析也显示4GiB减少约49.8%，8/16GiB则所有请求增加装入；原生时延不能由此外推。
代价包括不能跨池借用的空闲槽、留给低复用Embedding块的空间与缩小的专家池；总占用与分池占用单列，不把占用当作利用率。
额外控制只有第二个LRU头及已有kind分派，没有增加历史数据容量；控制CPU和元数据硬件开销未校准，不能据此声称能效优势。
分区会改变HBM槽分配地址/替换路径，这是干预后果；HBF backing布局和所有逻辑需求保持不变。
图：[原生容量×策略柱形图](../../out/moe-cache-partition-comparison-20261206/fig_native_partition_tradeoff.png)、
[正负收益](../../out/moe-cache-partition-comparison-20261206/fig_native_partition_relative_effects.png)、
[闲置槽位代价](../../out/moe-cache-partition-comparison-20261206/fig_partition_unused_slots.png)。

### 4. 留出机制诊断：缩小预留空间后，收益仅来自第一个Decode批次

这是看到粗分区负结果后提出的第二阶段诊断，不冒称最初预注册。固定每任务下一组offset10/11/12共9条，
对同请求运行统一LRU、粗3GiB分区、描述符分区三臂；原生27组完成，18对同容量比较全部通过独立缓存与逻辑需求/DAG审计。
描述符直接取2308个每步非专家权重槽位，加最坏对齐的单个Embedding行1槽，共2309MiB；不搜索分区比例。
三臂数据预算均8GiB，完整Prefill、128步Decode、16层、1MiB块。

| 任务（各3请求） | 粗3GiB装入减少 | 粗3GiB批次时间减少 | 描述符装入减少 | 描述符批次时间减少 |
| --- | ---: | ---: | ---: | ---: |
| 代数 | -9.50% | -6.10% | 0.616% | 0.375% |
| 安全 | -8.22% | -5.53% | 0.448% | 0.283% |
| 代码 | -11.01% | -7.58% | 0.691% | 0.443% |

表为逐请求配对比例的等权均值，未将不同请求的三臂均值直接相除。每任务3条仅作机制诊断，不提供有说服力的总体区间。
安全1481流量无收益，批次时间约退化0.00035%；未因很小或负向而隐藏。

逐批次、逐角色审计进一步发现：**8条请求只在Decode第1批减少Attention/Router装入，另1条全程装入相同；9条的专家装入在全部128批都相同。**
总计节省Attention约6.644GiB、Router0.0977GiB；Embedding、输出头、最终归一化和专家权重均没有节省。
第二批起描述符分区与统一LRU的权重装入完全相同，后段模拟时间仅有极小正负差，不能宣称持续专家驻留收益。
粗分区在后续批次持续增加专家装入；跨9条等权比较后112批，装入平均增加10.62%、批次时间增加7.07%。
前16/后112仅为事后机制分段，逐批次全量结果同时保留，不将后段称为已证明的稳态，也不外推更长生成。

推广范围额外核验：保持同一描述符2309MiB预算，在全部90请求作精确逻辑分析；与留出9请求的1,161批原生计数完全一致。
8GiB下，87条仅在首Decode批减少装入，另3条128批均相同，全部90条专家装入均不变；代数/安全/代码流量收益均值仅0.559%/0.477%/0.679%。
因此“启动阶段收益”不只是原生9条的偶然现象；但这90条扩展不提供新增原生时延。
16GiB逻辑结果中确有极小专家装入改善（任务均值约0.026%–0.124%），不能把8GiB的无专家收益推广到任意容量；
代数8与代码21总装入仍分别多2MiB/1MiB，逐角色核对仅来自Embedding：1槽描述符保护空间丢失了统一缓存原可保留的旧行块。
这些很小的负例也保留；尚无相应描述符16GiB原生性能验证。
数据：`out/moe-descriptor-partition-projection-90request-20261206/`，命令在`qwen_partition_projection.py`加
`--config configs/experiments/qwen_descriptor_partition_holdout.json`，容量和预留规则全部归档，不进行目标请求调参。

这支持“隔离可减少Prefill之后首次Decode的固定权重污染”，同时否定“固定隔离已改善8GiB专家驻留”的更强说法。
下一步应先比较可借用的保护空间与统一缓存的边际驻留价值；历史热点候选覆盖本身不能证明值得占用更多HBM。
入口：`reports/moe/cache_policy_population.py`、`cache_warmup.py`；
图：[三臂留出正负效应](../../out/moe-cache-policy-heldout-population-20261206/fig_native_policy_request_effects.png)、
[启动与后续批次柱形对照](../../out/moe-cache-policy-batch-figures-20261206/fig_policy_startup_later_bars.png)。
逐批次证据：`out/moe-descriptor-partition-batch-effects-20261206/lifetime.csv`及`batch_roles.csv`。

### 5. 进一步核验统计可信度

阶段长度：每请求取n=min(Prefill长度,floor(Decode长度/2))，等长比较Prefill前缀、Decode早段、Decode晚段。
两个Decode窗口不重叠，Token关系保留真实相邻对，不跨请求；主全长统计未改。
跨阶段及同阶段早晚窗口的矩阵相关都可能偏低，任务间方向不同，长度差异不能单独解释此前不一致。
短窗稀疏与内容漂移仍混合存在，本诊断不证明阶段效应或论文错误。
图：[等长阶段/阶段内对照](../../out/moe-phase-equal-length-20261206/fig_equal_length_phase_bars.png)。

额外有限窗口诊断：四模型356请求、预声明首/中/末代表层，保持同样窗口大小，把真实Decode相邻Token边或相邻层Token对的索引随机分成不重叠两组，5个固定种子。
不置乱后制造新的相邻Token边，不跨请求；种子不是额外独立样本。全部21,360行的时间窗指标与前一等长分析逐项重现，包含无定义值。
12组Token关系中，随机混合窗口比按时间前后切分的条件矩阵ρ平均高约0.020–0.143，说明时间切分方式与内容/支持集变化也影响阶段稳定性判断；
即使随机混合窗口，各组均值仍仅约0.182–0.448，有限观察与稀疏仍然重要。
Llama安全任务有4条时间窗条件相关全无定义，随机窗可定义30条，配对差只用26条；不以不匹配支持集合的两个均值相减。
这不是独立重复测量、可靠性上限或同语义内容控制，也不证明阶段平稳；首/中/末3层不能当作全部层结论。
数据：`out/moe-phase-window-reliability-20261206/`；入口`reports/moe/phase_window_reliability.py`。

专家对：在预声明首/中/末路由层，以完整请求为单位500次重采样，重新池化后计算Top10%对份额；真实/有限链对照使用相同请求权重。
观测到非线性bootstrap偏差，81个统计行中30行的百分位区间不含原始估计；因此只作敏感性诊断，不称已校准95%区间。
同时输出bootstrap均值/偏差、百分位与基本区间；真实−保持边际对照的27层效应在两种区间下均为正，
但固定有限链、500次端点精度、固定ID抽样和非正则排名的限制仍在，不能用区间替代链收敛或总体推断。
图中黑色真实区间端点独立绘制，未为了包围柱顶裁剪不利端点。
图：[非线性重采样偏差诊断](../../out/moe-pair-request-bootstrap-bias-audited-20261206/fig_pair_request_bootstrap_bars.png)。

随机链额外核验：固定同27层，种子1/2/3，耦合轨迹5T/20T/100T；全部266条Top8请求保留实际长度。
798项请求×层的seed1/20T原始对计数与既有归档完全一致，行/列边际和Token Top-k逐轨迹检查通过。
所有243个层×种子×长度条件的真实−对照份额均为正；同层9种设置的对照最大范围为0.112–0.253个百分点，
20T到100T三种子均值移动绝对值小于0.097个百分点。这削弱“仅因20T不足而产生当前效应”的解释，
但有限几条轨迹与Top10%统计稳定不证明整个状态空间均匀混合；不能据此升级前述非线性bootstrap区间的校准结论。
图：[随机链种子/长度柱形对照](../../out/moe-pair-chain-sensitivity-20261206/fig_pair_chain_seed_length_bars.png)。
入口：`reports/moe/pair_chain_sensitivity.py`，完成回执记录798项逐请求计数重现。

本节后续原生样本扩展与留出机制验证仍见[执行todo](../temp/组会todo.md)。不因完成统计核验而取消HBF研究。

---


## 前一轮研究结果：规律 → 自己的发现 → HBF验证（2026-12-06）

论文核验用于保证口径与实现准确，多模型/任务用于验证适用范围；本项目最终仍要回答规律如何影响HBF。
本轮已实际完成四模型356条结构完整请求分析，以及三个新增Qwen请求的27组原生HBF仿真。
未提出已验证的新缓存或布局算法；完成的是时间顺序作用及其容量边界的因果对照。

### 1. 样本与核验

固定数据集revision：`27febb7b2d24169560a9f6f83d38eb53f94916cf`。
范围：代数0–29、安全1471–1500、代码0–29；Qwen/Llama/Kimi各90条，R1-AWQ86条。
4条预声明DeepSeek缺层记录继续排除，未补齐、截断或按结果替换。
R1-AWQ、K2-Thinking保留实际变体名称，不冒称论文完全相同权重。
Llama官方config revision `73d14711bcc77c16df3470856949c3764056b617`已核验：text_config为48层、128专家、Top1，
路由物理层1/3/…/47；相邻MoE层配对保留物理编号。Top1同Token专家对无定义，明确跳过。
356条中347条Decode128步，另9条14–103步；Prefill与Decode均按实际长度保留。
14步请求在距离16无有效配对，记为无定义；不记零，不将它排除出其他有效距离统计。
四模型基础画像和配置来源哈希在 `out/moe-four-model-expanded-20261206/`；
统计结构完整不证明导出器没有提前停止，短请求原因仍属数据来源边界。

### 2. 时间顺序确实带来额外短距复用

每请求每物理层：`Recall(d)=平均 |E(t)∩E(t+d)|/k`。
在同一请求/层置乱完整专家集合，保持边际热度和同Token共激活；精确无放回随机期望为
`Σ_e f_e(f_e−1)/(T(T−1)k)`，排除Token自身配对。另报告种子1/2/3的实际置乱。
先对请求内层等权平均，再在同模型×任务内对请求等权平均；2000次请求级bootstrap，种子20261206，
以下为逐点95%区间，不将层/Token或置乱种子当独立请求，不宣称同时覆盖所有比较。
固定ID范围不是随机抽样；区间描述所选请求的经验重采样，不保证覆盖整个任务分布。

| 实际模型 | 任务 | 请求数 | 相邻Recall | 超出热度保持随机期望（百分点，95%区间） | 池化阶段条件矩阵ρ（Token关系） |
| --- | --- | ---: | ---: | ---: | ---: |
| Qwen3-235B-A22B-FP8 | 代数 | 30 | 39.22% | 16.68 [15.63, 17.73] | 0.579 |
| Qwen3-235B-A22B-FP8 | 安全 | 30 | 42.16% | 18.14 [16.92, 19.41] | 0.518 |
| Qwen3-235B-A22B-FP8 | 代码 | 30 | 38.62% | 17.32 [16.75, 17.92] | 0.489 |
| DeepSeek-R1-AWQ | 代数 | 29 | 21.69% | 12.93 [11.61, 14.16] | 0.195 |
| DeepSeek-R1-AWQ | 安全 | 28 | 26.44% | 14.89 [13.70, 16.07] | 0.243 |
| DeepSeek-R1-AWQ | 代码 | 29 | 22.76% | 15.11 [14.79, 15.40] | 0.177 |
| Llama-4-Maverick-17B-128E-Instruct | 代数 | 30 | 32.88% | 13.98 [13.17, 14.86] | 0.389 |
| Llama-4-Maverick-17B-128E-Instruct | 安全 | 30 | 33.14% | 13.99 [13.09, 14.99] | 0.289 |
| Llama-4-Maverick-17B-128E-Instruct | 代码 | 30 | 27.12% | 13.06 [12.15, 13.99] | 0.387 |
| Kimi-K2-Thinking | 代数 | 30 | 25.06% | 13.73 [12.77, 14.67] | 0.283 |
| Kimi-K2-Thinking | 安全 | 30 | 32.62% | 15.04 [13.67, 16.30] | 0.241 |
| Kimi-K2-Thinking | 代码 | 30 | 24.48% | 14.07 [13.38, 14.68] | 0.275 |

所有12组相邻顺序效应均为正；距离16明显缩小，部分组区间跨零，并有逐请求负效应。
不是所有距离都存在一致收益。固定ID前缀2/5/10/20/全部的学习曲线、逐层和逐请求记录均保留。
21,008条逐层lag1结果与基础画像完全一致；按每组首请求、首/中/末路由层直接集合枚举的180项独立检查通过。

自己的发现：**深层原始重叠增大，不等于深层额外顺序复用更强。**
探索性比较首/末各ceil(路由层数/4)层，Llama后段原始Recall增加约5.24–18.76个百分点，
但扣除各层热度基线后的顺序效应减少约1.35–2.53个百分点。它提示按对角线亮度选择缓存层可能混入热度效应。
该分层比较不是论文指定层的完全同设置复现，区间仍以配对请求为单位。

图：[模型/任务分组柱形图](../../out/moe-four-model-temporal-order-20261206/fig_order_grouped_bars.png)、
[距离效应](../../out/moe-four-model-temporal-order-20261206/fig_order_excess_by_distance.png)、
[原始重叠与顺序效应的层深比较](../../out/moe-four-model-temporal-order-20261206/fig_depth_raw_vs_order_bars.png)。

### 3. 条件矩阵、共激活与论文核验

[原文v5 §III、Fig.4–9](https://arxiv.org/html/2510.05497v5)采用条件CDF、阶段矩阵相关和专家对集中度。
本轮明确区分：条件激活概率行和为目标Top-k；CDF再除以行质量使末点为1；Top1源专家取当前Decode边际最热者，
并列按ID；这是样本内描述，不能叫held-out预测Recall。
阶段主口径在Prefill和Decode都观察到的源专家行上计算条件矩阵Spearman，包含所有目标零频单元；
首请求×首/中/末关系层的72项独立嵌套计数、CDF排序和另一套平均并列秩核验通过。
另报原始联合计数矩阵和未见源行填零的敏感性版本，不用单专家频率ρ替代矩阵ρ。
请求等权统计与任务池化计数分开：池化计数按实际Token对加权，层分布不作为独立请求区间。

| 观察 | 本轮判断 | 证据和限制 |
| --- | --- | --- |
| Ob1 跨层条件集中 | 部分一致 | 四模型均呈条件质量集中，但源Top1/聚合与原文实现未完全确定；CDF含边际热度，不能独证额外跨层依赖 |
| Ob2 相邻Token关系 | 定性一致，层深趋势部分一致 | 12组均有超出热度的相邻复用；深层原始对角线与扣基线效应并非同一规律；CDF也有有限样本效应 |
| Ob3 阶段普遍强相关 | 当前设置不一致，原因未完全排除 | 请求层均值与池化两种口径均未显示普遍ρ≥0.7；已核验定义、零行、长度和聚合；短Prefill/Decode、有限请求及模型变体仍限制比较，不能推断论文错误 |
| Ob4 热度偏斜/任务变化 | 偏斜一致；任务部分完成；语言无法判断 | 四模型有偏斜，任务差异可见；尚需扩展热点集合迁移核验，没有同内容跨语言控制 |
| Ob5 专家对集中 | 定性部分一致 | Qwen/R1的集中存在，数值不统一落在论文范围；Kimi作为扩展；Llama Top1跳过；保持边际的有限链对照仍有局限 |

专家对按任务×物理层聚合、包含全部零频槽位。Top10%份额：Qwen66.8%–76.4%、R1 47.1%–57.0%、Kimi68.2%–76.4%。
匹配长度的均匀Top-k对照也有有限样本集中；不能把理论10%份额当作有限数据的实测基线。
保持每请求/层专家频次和每Token Top-k的Curveball随机对照后，真实Top10%份额仍高约7.1–11.8个百分点。
5T和20T随机交换长度的汇总接近，但这不证明随机链收敛或均匀抽样；三种子仅作敏感性，不是请求级置信区间。
聚合pair学习曲线、完整计数压缩档、零频率与逐层分布在 `out/moe-pooled-pairs-20261206/`。
尚未对非线性池化pair指标完成请求重采样区间，不把这些数值当作总体精确估计。

图：[专家对分组柱形图](../../out/moe-pooled-pairs-20261206/fig_pair_grouped_bars.png)、
[专家对CDF](../../out/moe-pooled-pairs-20261206/fig_pair_pooled_cdf.png)、
[预声明层热图](../../out/moe-pooled-pairs-20261206/fig_pair_representative_heatmaps.png)、
[阶段矩阵聚合敏感性](../../out/moe-four-model-conditional-figures-20261206/fig_phase_matrix_aggregation_bars.png)。
阶段长度分箱诊断在条件图目录的phase_length_diagnostic.csv：这是协变量描述，尚非同内容匹配长度的因果解释。

### 4. 自己的HBF假设与27组新增原生验证

假设：控制热度和同Token共激活后，时间顺序提供额外复用；但只有缓存驻留跨越完整访问间隔时，才能减少HBF搬运。
请求在结果产生前固定为代数2、安全1473、代码2，均不同于旧主先导；不因画像强弱选取。
16层、完整Prefill+128步Decode、1MiB块、现有address-only LRU、同布局/系统/计算与并发发射规则。
8GiB比较Real与三个置乱种子；4/16GiB端点比较Real与种子1；另3组Fixed只作人工固定集合诊断。
Fixed改变热度/工作集，与Real的差异不能单独归因于时间顺序；也不叫Dense vs MoE。
27组均完成；每请求的路由/依赖/容量/逐批LRU和HBF→D2D→HBM字节守恒审计通过。
跨容量再检查输入、模型、计算配置、原生二进制、系统与布局仅容量改变，同种子变换路由完全相同。

| 新请求 | 缓存 | Real HBF fill GiB | Shuffled HBF fill GiB | 搬运减少 | Real批次ms | Shuffled批次ms | 批次时间减少 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 代数 | 4GiB | 574.696 | 574.696 | 0.00% | 4.9633 | 4.9633 | 0.00% |
| 代数 | 8GiB | 130.737 | 178.717 | 26.85% | 1.5673 | 1.9597 | 20.02% |
| 代数 | 16GiB | 55.900 | 69.864 | 19.99% | 0.9924 | 1.0972 | 9.56% |
| 安全 | 4GiB | 574.696 | 574.696 | 0.00% | 4.9569 | 4.9569 | 0.00% |
| 安全 | 8GiB | 135.110 | 166.026 | 18.62% | 1.5962 | 1.8505 | 13.74% |
| 安全 | 16GiB | 50.771 | 53.955 | 5.90% | 0.9586 | 0.9809 | 2.27% |
| 代码 | 4GiB | 574.696 | 574.696 | 0.00% | 4.9575 | 4.9575 | -0.00% |
| 代码 | 8GiB | 132.733 | 172.436 | 23.02% | 1.5783 | 1.9049 | 17.15% |
| 代码 | 16GiB | 46.580 | 61.195 | 23.88% | 0.9320 | 1.0321 | 9.70% |

8GiB的Shuffled为三种子均值；4/16GiB仅种子1。跨容量效应图另使用种子1配对，避免将种子集合变化混入容量效应。
4GiB三请求的所有权重与专家命中率均为0，HBF装入字节完全相同；批次差异小于0.001%，微小负差异保留在CSV。
8GiB节省的HBF装入全部来自专家角色，其他权重装入不变；三请求分别减少约47.98/30.92/39.70GiB。
16GiB总体搬运更低，但原始顺序相对置乱的额外收益有任务差异，安全任务仅约5.9%。
这证明当前系统中“局部性存在”与“局部性可被缓存兑现”不同，不证明LRU最优或新策略已经加速。

Fixed三组HBF装入仅约2.42/2.89/2.93GiB、专家命中约99.3%–99.5%；它是人工稳定工作集诊断，不是真实模型收益。
HBF fill是逻辑容量层权重搬运，不是NAND放大后的物理字节；模拟批次是16层消融的关键路径，不是完整模型实测TPOT。
平均父请求延迟按原生请求数加权，P95未记录则留空；排队工作量仍不等于关键路径。
无新增算法、功耗测量或Ready-Plane复现，也不将Qwen原生结果外推到其他模型。

图：[容量×顺序分组柱形图](../../out/moe-order-final-20261206/fig_hbf_order_capacity_bars.png)、
[相同种子容量效应](../../out/moe-order-final-20261206/fig_hbf_matched_seed_effects.png)。
新证据链的下一步是：用更广请求范围验证容量门槛与复用距离，再针对有价值的miss设计同容量驻留/准入对照；
只有证明布局/物理资源仍处于关键路径，才推进共激活感知布局，不为降低累计等待量继续盲目调参。

### 5. 复现入口与剩余工作

```bash
python3 reports/moe/three_model_observations.py --expanded --include-llama --out out/新目录-basic
python3 reports/moe/temporal_order.py --baseline out/新目录-basic --out out/新目录-temporal
OPENBLAS_NUM_THREADS=1 python3 reports/moe/conditional_observations.py --temporal-results out/新目录-temporal --out out/新目录-conditional
OPENBLAS_NUM_THREADS=1 python3 reports/moe/pooled_conditionals.py --temporal-results out/新目录-temporal --out out/新目录-pooled-conditional
python3 reports/moe/pooled_expert_pairs.py --temporal-results out/新目录-temporal --out out/新目录-pairs
python3 workloads/moe/qwen/order_validation.py --include-fixed --out out/新目录-8g
python3 workloads/moe/qwen/order_validation.py --cache-bytes 4294967296 --shuffle-seeds 1 --workers 2 --out out/新目录-4g
python3 workloads/moe/qwen/order_validation.py --cache-bytes 17179869184 --shuffle-seeds 1 --workers 2 --out out/新目录-16g
python3 reports/moe/qwen_order_results.py out/新目录-4g out/新目录-8g out/新目录-16g --temporal-results out/新目录-temporal --out out/新目录-summary
```

pair流程对四模型输入明确记录Llama Top1跳过，三种Top8模型进入统计；本轮pair输出使用同一固定范围的三模型锁定清单，
其266条源身份/哈希与四模型清单的Top8子集逐项相同，另有top1_exclusion_audit.json核验90条Top1跳过。
本轮Fixed实际以独立plan运行，配置/原生程序及控制审计与主对照相同；--include-fixed提供整合复现入口。
绘图与统计分离；分组比较用柱形图，距离/样本量才用折线，空间结构用热图/CDF。
原生结果目录保留matrix/plan、输入和程序哈希、逐批canonical/remap/completion与比较审计；
统计目录保留CSV、NPZ完整计数、选择清单及脚本哈希。原始数据与out不提交Git。
全部剩余执行任务和暂存统计契约集中在[docs/temp/组会todo](../temp/组会todo.md)，开发完成后清理。
仍待：非线性pair请求级区间、语言匹配、阶段长度更严格控制、更大HBF请求样本、同容量策略/布局反事实和完整硬件校准。
不能以本轮论文观察核验或27组仿真代表整个研究已经完成。

---

> 以下为历史先导记录：原画像六请求、主存储对照三请求。其范围不随新增数据自动扩大；当前结果以上文为准。

## 历史先导的阅读入口

本报告保留按阶段累积的实验细节：最初为代数单请求，之后扩展至三任务六请求。
各节结果只适用于其声明的数据范围；后续扩展不改变历史实验的样本量。
组会叙事见 [meeting_summary.md](meeting_summary.md)。离线汇报页面由
`python3 reports/moe/qwen_meeting_deck.py --out out/新目录` 生成。

| 研究问题 | 历史覆盖状态 | 证据边界 |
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
