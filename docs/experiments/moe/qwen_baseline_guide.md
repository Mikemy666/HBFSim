# Qwen MoE 基线使用说明

> 更新日期：2026-12-02。目标是验证真实专家路由已接入 HBFSim；当前结果不是完整模型的实测推理性能。

## 输入与运行范围

- 路由：`data/moe/raw/0.json`。一条请求，25 个 Prefill Token、128 个 Decode 步、94 层、每层 128 个专家、每次选 8 个。路由文件不含 Token ID、到达时间和 GPU 算子时间。
- 模型元数据：`data/moe/raw/qwen3_235b_fp8_metadata/`。只下载了配置、张量索引和一个分片头；专家字节数按已核对形状、FP8 权重、F32 scale 和 4 KiB 打包假设生成。
- 系统：`configs/systems/server-hbm128-hbf512.cfg`；默认 HBF 场景使用 4 GiB HBM 权重缓冲和 1 MiB 块。

## 先检查完整模型能否放置

```bash
python3 reports/moe/qwen_full_capacity.py \
  --out out/你自己命名的-full-capacity.json
```

当前静态检查结果见 `out/experiment-3c-qwen-20261202-full-capacity-final.json`：94 层产生 14,382 条路由决策，模型对象占 236,488,818,688 字节（约 220.25 GiB）。原 128 GiB HBM 的 `all-hbm` 放置失败；HBF 权重加 4 GiB HBM 缓冲的静态放置通过。该文件只证明输入与放置检查；完整 94 层的最小运行结果见下一节。

## 完整 94 层的最小运行验收

已运行 25 个 Prefill Token 加 1 个 Decode 步，仅选择可放置的 HBF 权重场景：

```bash
python3 workloads/moe/qwen/closed_loop.py --layers 94 --decode-steps 1 \
  --scenarios weights-hbf-staged --out out/你自己命名的-full94-1d
python3 reports/moe/qwen_scale_audit.py out/你自己命名的-full94-1d \
  --out out/你自己命名的-full94-1d/scale_audit.json
```

已有结果在 `out/experiment-3c-qwen-20261202-full94-1d/`。两批次均完成，
94 层 × 2 批次的路由、权重字节数、KV 增长、层间依赖及 HBF→D2D→HBM
搬运字节守恒检查全部通过；最终 KV 已释放，容量不变量通过。Prefill 批次
95.545 ms，首个 Decode 批次 23.205 ms，均为当前假设下的仿真关键路径。
此次关闭了模型推导的激活流量；完整模型尚无 HBM 常驻对照。

## 复现已运行的基线

下面是 16 层、32 个 Decode 步的深度截取实验；Prefill 仍完整执行 25 个 Token。每次使用新的 `--out` 目录，命令会拒绝覆盖旧结果。

```bash
python3 workloads/moe/qwen/closed_loop.py --layers 16 --decode-steps 32 \
  --out out/你自己命名的-16l32d
python3 reports/moe/qwen_scale_audit.py out/你自己命名的-16l32d \
  --out out/你自己命名的-16l32d/scale_audit.json
python3 reports/moe/qwen_cache_audit.py out/你自己命名的-16l32d \
  --out out/你自己命名的-16l32d/cache_audit.csv
```

已运行结果在 `out/experiment-3c-qwen-20261202-scale-16l32d/`。看 `workflow.json` 核对输入、配置、命令和源码哈希；看 `comparison.csv` 读取各批次延迟、KV/专家读取、HBF 装入与缓存命中；看 `scale_audit.json` 确认路由和依赖检查；看 `cache_audit.csv` 查看逐批缓存复演。第一个 Decode 批次在 `comparison.csv` 中是 `batch=1`，`batch=0` 为 Prefill。

## 目前能得出的结论

真实路由已决定每个 Token、每层访问哪些专家。权重对象、旧 KV 读取、新 KV 写入及层间依赖均进入仿真；2、8、16 层样本已运行，16 层/32 步两种场景各 528 个“层 × 批次”检查通过。当前 4 GiB 缓冲下，16 层样本出现零权重缓存命中，按归档访问顺序独立复演的计数与模拟器一致。

这些是**接入正确性和当前配置下的仿真结果**。计算时间仍采用假定 GPU 吞吐率；默认实验没有实测 HBM 中间张量访问、真实 Token ID、跨 GPU 通信或预取。截取层数以外的层没有进入计时，结果不能作为完整 Qwen 的 TPOT。要研究真实性能，需另行测量并校准这些输入。
