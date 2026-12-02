# Experiment 3B：Toy MoE 专家权重访问

> Status: Experimental
> Last reviewed: 2026-12-02

## 1. Experiment Goal

用一个可手工核对的合成 MoE 路由序列，把“选中哪些专家”转换成内存读取，比较相同输入在 HBM、逻辑 HBF 和静态直读 HBF 上的模型结果。本实验回答专家访问与 Dense 顺序访问的区别、跨 token 复用机会、现有策略的能力边界，以及分析通道/Plane 冲突还缺少什么证据。

本记录中的延时和带宽是 HBFSim 在声明配置下的仿真观测，不是硬件测量，也不是完整 MoE 推理的 token 延时。路由和模型大小均为人工设定。

## 2. Workload Configuration

| 项目 | 设定 |
| --- | --- |
| 网络层数 | 2 |
| 每层专家数 | 4 |
| 每 token、每层激活专家数 | Top-2 |
| token 数 | 3 |
| 每个专家权重 | 1 MiB |
| 每条请求 | 4096 B、只读、`model_weights` |
| 地址基址 | `0x10000000` |

固定路由如下，专家编号在各层内独立：

| token | 网络层 0 | 网络层 1 |
| --- | --- | --- |
| 0 | 专家 0、2 | 专家 1、3 |
| 1 | 专家 1、2 | 专家 0、3 |
| 2 | 专家 0、3 | 专家 1、2 |

一个专家有 `1 MiB / 4096 B = 256` 页。总读取为 `3 × 2 × 2 × 256 = 3072` 条、12 MiB；实际覆盖 8 个专家的 2048 个唯一页、8 MiB。12 MiB 是累计流量，8 MiB 是唯一权重工作集，二者不能互换。

## 3. Trace Generation

[生成器](../../../workloads/moe/toy/generate_toy_moe_trace.py)按 token、网络层、所选专家、专家内页偏移依次输出：

```text
expert_base = 0x10000000 + (network_layer * 4 + expert_id) * 1 MiB
address = expert_base + page_offset
execution = token * 2 + network_layer
```

因此同一网络层的同一专家在不同 token 中保持相同地址；不同 `(层, 专家)` 占用互不重叠的区间。示例请求为：

```text
0x10000000 R 4096 model_weights layer=0
```

`layer=0..5` 表示 3 个 token 的 6 次层执行，不是 6 层网络。本 trace 不含 `phase=`、`compute_ns=` 或显式到达时间；`layer` 标签不能代替 token/算子之间的计算依赖。

首次生成默认输入：

```sh
python3 workloads/moe/toy/generate_toy_moe_trace.py --output out/moe_toy.trace
```

生成器同时写入 `out/moe_toy.manifest.json`，记录路由、参数、专家地址区间、流量校验、trace 和生成器摘要。trace 或 manifest 已存在时拒绝覆盖；保留已有文件，另选新输出路径，或只校验它们。

## 4. Validation

```sh
python3 workloads/moe/toy/generate_toy_moe_trace.py \
  --output out/moe_toy.trace --validate-only
```

校验器从每条地址反解网络层、专家和页内偏移，检查全部 3072 条读取的顺序、大小、语义和执行编号，并核对 manifest 的 SHA-256。缺页、多页、误写、未激活专家访问、专家地址重映射和执行顺序变化都会失败。重复请求使用相同页地址是预期复用，不是重复生成错误。

本次输入 SHA-256 为：

```text
65b006eb70b2048c254c8361ead317a9bb3f827b8374db66f26321bf52458798
```

[运行脚本](../../../workloads/moe/toy/toy_moe_experiment.py)在重放前后核对归档输入与模拟器消费的摘要，并要求每个场景都有 3072 次读、0 次写和 12 MiB 用户流量。

验证命令为 `ctest --test-dir build -R '^toy_moe_' --output-on-failure`。三个 CTest 项覆盖 17 个 Python 测试，包括独立核对完整的 12 次专家选择、错误输入拒绝和原生三场景重放，实际均通过。项目结构检查也通过。全局 `documentation_contract` 在本次修改前已有的 `docs/README_CN.md` 上失败：文件使用中文状态元数据，检查器仅接受英文 `Status`。本次涉及文档的元数据（原有中文目录除外）、本地链接、文档索引和文件目录条目另行检查通过。

已有 Experiment 3A 的本地记录 `out/experiment_3a/replay/summary.json` 已核对为 `sanity: PASS`：3084 条访问，其中 3076 次读、8 次写。它与本实验的层数、KV 流量和输入不同，不能直接当作匹配的 Dense 性能对照。

## 5. Simulation Setup

从工程根目录执行：

```sh
python3 workloads/moe/toy/toy_moe_experiment.py --trace out/moe_toy.trace
```

运行脚本创建新的 `out/experiment-3b-<时间戳>/`，归档 trace、manifest、`workflow.json`、重放命令、`resolved.cfg`、`summary.json` 和 `comparison.csv`。指定 `--out` 时要求目标目录不存在或为空，不覆盖已有实验。

| 项目 | 本次实际配置 |
| --- | --- |
| system | `server-hbm128-hbf512`：4 HBM stack、4 HBF stack，128 GiB HBM、512 GiB HBF |
| 请求时序 | open-loop，每条间隔 1 ns；名义到达时间为 0..3071 ns |
| 前端 outstanding 限制 | `max-outstanding-requests=0`：无额外数量上限，设备仍有资源争用和排队 |
| NAND / ECC | 页读取 4000 ns、ECC decode 响应 500 ns；属于配置假设 |
| HBF 几何 | 每 stack 16 通道、每通道 1 die、每 die 16 Plane |
| 地址映射 | `all-hbf` 采用 host page FTL，映射完全驻留；`direct-read` 采用静态直读 |
| 初始数据 | 无独立初始镜像 trace；重放建立被读取的既有权重镜像，输入不含准备权重的写入 |
| 计算、热模型 | 无计算时间，HBF thermal disabled |

三组都读取同一份 trace。`all-hbm` 把用户访问放在 HBM；`all-hbf` 使用逻辑 HBF；`direct-read` 设置 `static-direct-hbm-bytes=0`，所有 `model_weights` 请求都走静态 HBF，不表示有专家缓存到 HBM。

实际执行路径为：[生成器](../../../workloads/moe/toy/generate_toy_moe_trace.py)输出文本 → [Python 入口 `hbfsim.run()`](../../../hbfsim/runner.py)启动 `build/hbfsim-reference` → [Trace Parser 和场景分派](../../../src/app/reference_runner.cpp) → [Direct 放置策略](../../../src/policies/reference/direct_policy.cpp) → [HBM 设备](../../../src/physical/hbm/hbm_device.cpp)或 [HBF 控制器](../../../src/host/hbf_controller.cpp)调度读取 → 原生 Summary → [CSV 汇总](../../../reports/moe/toy_moe_summary.py)。本次没有修改上述核心 C++ 文件。

构建记录为 HBFSim `0.1.0-dev`、Release、GNU 13.3.0；构建时源码提交 `d2ca221130f87fe3f50476bc6a1d60496900cc0d`，`git_dirty=true`。可执行文件 SHA-256 为 `d7793f7c8ab6cae53bcc7b502ca3201418dee6053170d01f9e68c21ffb4e1a1c`。源提交不能独自标识此二进制，结果同时保存 build-time source digest，复现时应一起保留。

## 6. Results

本次本地输出在 `out/experiment-3b-20261129-110151/`，三个场景均为 `sanity: PASS`；验证等级为 `exploratory_unattached`，没有附带硬件验证证书。

| 场景 | 读请求数 | 读取字节 | 平均延时 ns | P95 延时 ns | 有效带宽 GB/s |
| --- | ---: | ---: | ---: | ---: | ---: |
| all-hbm | 3072 | 12582912 | 59.008 | 64.000 | 4020.100 |
| all-hbf | 3072 | 12582912 | 8331.160 | 12256.184 | 711.682 |
| direct-read | 3072 | 12582912 | 7880.678 | 11308.145 | 885.176 |

[报告脚本](../../../reports/moe/toy_moe_summary.py)直接读取原生结果并验证字节/时间守恒：

- 平均和 P95：`.scenarios[].time_breakdown.latency_work.average_ns / p95_ns`，从 offered arrival 到用户完成，含前端准入等待。
- 有效带宽：`.user_completion_throughput_GBps`，即 `read_bytes / user_completion_span_ns`；B/ns 数值等于十进制 GB/s。
- 另列 `service_*` 延时与 `makespan_bw_GBps`，后者含结束 drain。本次没有前端准入等待或 drain tail，所以两组延时及两种带宽分别相等；其他实验不应默认如此。

运行脚本会自动导出 CSV。要从已有 summary 另建一份报告，使用新的目标文件：

```sh
python3 reports/moe/toy_moe_summary.py \
  out/experiment-3b-20261129-110151/replay/summary.json \
  --output out/experiment-3b-comparison-export.csv
```

报告拒绝覆盖已有 CSV。绘图为可选步骤，本记录没有将未生成的图或分析结果当作证据。

## 7. Observations

1. **Toy MoE 与 Dense 顺序权重访问有什么区别？** 本生成器只遍历被路由选中的专家，而同一 token/层未选中的专家不产生访问；不同 token 会跳到不同专家区间。每个专家内部仍连续读页。若建立“每次访问全部 4 个专家”的同尺寸假想对照，它需要 24 MiB，而本输入是 12 MiB；这只是按配置计算的流量差异，并非已运行的 Dense 对照或真实 Dense 模型加速比。
2. **哪里存在同一专家复用？** 层 0 的专家 0 在 token 0、2 出现，专家 2 在 token 0、1 出现；层 1 的专家 1 在 token 0、2 出现，专家 3 在 token 0、1 出现。4 MiB 累计读取来自重复页，地址稳定为缓存研究提供机会。不过两个 HBF 场景实际都是 `read_buffer_hits=0`、`read_buffer_misses=3072`、`page_reads=3072`：这次没有观察到读缓冲复用收益。重复地址不保证访问时数据已经完成填充且仍保留。
3. **哪些现有 Memory Policies 可以研究复用？** 当前三个场景没有自适应的 HBM 专家驻留策略。原生 HBF Bank 读缓冲只能在自身容量和时间条件下命中。工程另有行为对照策略 `demand-fill`（首次访问提升到有限 HBM，LRU 淘汰）和 `reuse-filtered`（先旁路，达到复用阈值才提升），见[场景参考](../../reference/scenarios.md)。它们可研究页级准入和复用，仍是 behavior-only 策略，不等同真实 MoE 专家缓存产品；本次未执行它们，不能报告缓存收益。
4. **能否分析 HBF Channel/Plane 冲突？** summary 显示两个 HBF 场景均使用 64 个通道、1024 个 Plane。`all-hbf` 的 channel busy skew、Plane op skew 约 1.333，`direct-read` 约 1.000，说明工作分布有差异。聚合 busy、skew 和 queue-work 可提示争用，不能指出哪两个专家何时争用哪个资源，也不能把 direct-read 的全部收益归因于某个冲突。它还同时改变地址路径和 FTL 工作；两场景的 `mapping_lookup_ops` 分别为 3072、0。

## 8. Limitations

第五个研究问题是“简化了什么”：这是两层、三 token、固定 Top-2 路由的纯专家权重读流。它省略 router 打分、Q/K/V、Attention、KV cache、共享专家、激活、计算核、专家输出合并和多设备通信；每个激活专家均完整读取 1 MiB，也没有建模 GPU cache 的权重常驻或 batch 内合并。`layer=0..5` 只有执行窗口标签，没有 `phase` 依赖或计算间隔，后续 token 的请求无需等待前一 token 推理完成。

全部权重只有 8 MiB，远小于 HBM 容量；all-HBM 结果不是大模型容量可行性证明。微秒级 NAND 和 ECC 参数是研究假设；本实验没有硬件校准，也没有对统计置信区间、真实路由分布或长期稳定性作验证。

## 9. Next Steps

第六个研究问题是“接入真实 MoE routing trace 要改哪些模块”：

1. 在生成器旁增加真实路由导入路径，读取 token/request、网络层、专家 ID、Top-K、batch 和到达时间；保留来源及摘要。根据真实模型形状、精度和专家权重大小派生地址，不把实测路由写成合成路由。
2. 扩展地址/路由校验和 manifest，检查完整覆盖、重复专家、范围、跨 token 地址稳定性及选择对应的字节数。保持默认 toy 输入不变，另外生成新 trace；为导入错误增加拒绝测试。
3. 在运行层明确选择“固定流量重放”还是“闭环推理”。若研究严格层/算子依赖，增加有依据的 `phase`、时间戳和计算描述；若要连续批处理、KV 生命周期和完成时间反馈，使用[ServeLoop 前端](../../guides/serveloop.md)，并扩展对应模型/路由适配层。
4. 为冲突归因收集单请求时间线、逻辑到物理映射、stack/channel/die/Plane 标识、资源排队区间，并把请求关联回 token/层/专家。当前聚合 summary 缺少这些关联；先拿到这些观测，再做 channel/Plane 冲突结论。
5. 另跑匹配的全专家对照，以及有限 HBM 的 `demand-fill` / `reuse-filtered`，固定输入、映射和时序，只变化一个机制。报告命中、提升/淘汰、迁移字节和完成时间；用新的输出目录保留原始三场景证据。
