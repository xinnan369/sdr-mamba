# LM-001 | GPU 运行记录

PR #15 记录的 GPU 队列采用冻结方案的资源上限。上限为单 RTX 3090、十次运行、72,000 次成功更新、每组最多 3,600 秒、累计最多 21,600 秒、GPU 预检最多 600 秒、零新增下载。正式训练显存启动条件为至少 8 GiB 可用，PyTorch allocator reserved 上限 6 GiB。训练和评估使用 SHB 360/40。官方测试和外部验证均为 NOT_RUN。[当前状态](STATUS.md) · [回顾性 A0–A6](RETROSPECTIVE.md) · [冻结设计](PROTOCOL.md) · [预注册矩阵](experiment_matrix.json)

## 上机预检

RTX 3090 的 WSL 环境继续使用现有 Torch 2.2.2 / CUDA 12.1。五组各测真实 batch 2 × 512 的 BF16 合成前后向和滞后检查，以及四张合成原尺寸图的 live、EMA 双读出。未执行优化更新。以 warmup 后前后向 P90 扩展训练耗时，再参考 LC-007B 同类阶段实测 P95、双读出与保存开销取保守值。Mamba 两组仍使用冻结的自定义短 SSD oracle，官方实现未用于这些测量。

| 组 | 每种子预计秒 | 显存峰值加预算余量 GiB |
|---|---:|---:|
| CNN-only | 1,241.6 | .905 |
| Shared-2 Transformer | 2,046.2 | 1.280 |
| Unshared-2 Transformer | 2,327.4 | 1.201 |
| Shared Mamba-style axial SSD reference K=2 | 2,493.4 | 1.405 |
| Unshared Mamba-style axial SSD reference K=2 | 2,612.0 | 1.417 |

预检计费 19.51 秒。预计 21,460.58 秒同时低于总上限和所有单组上限，峰值加余量低于显存上限。公式包含 1.5 倍合成时间、历史阶段下界、AdamW 状态估计和额外 512 MiB 显存余量。预检只用来决定能否启动，正式结束以资源账本和实测队列为准。[预检原始数据](gpu/gpu_preflight.json)

## 执行接线与故障

用临时导入的冻结 LC-007G 训练循环，替换进程内模型工厂和权重溯源，保留上游 crop、优化、EMA、分组计数和 pooled Local nAP。每组启动比对 CPU 预注册初始化哈希，每个 epoch 比对 LC-007B 的 crop 与 LR 哈希。正式训练按实际成功更新和同步阶段时间检查，出现资源或有限性问题即停止。

第一次正式启动在共享 Windows 工作树的 WSL Git 洁净检查处结束，早于队列创建及优化更新。抽查三份历史文件的字节差仅来自 CRLF/LF。用同一提交经过本地 Git bundle 建立 WSL 原生工作树，通过洁净检查后进入正式队列。配置、权重、数据和预检结果保持原封存版本。[首次启动日志](gpu/launch_blocked_log.txt)

## 负责人调整范围

负责人指定直接运行 A4–A6，并提供 A0–A6 的完整含义。原五组队列完成 seed 42 的 A0（CNN-only）和 A2（Shared-2 Transformer）。收到调整后在 A3（Unshared-2 Transformer）第 34 个完整 checkpoint 停止，未把其部分训练当作 40 轮结果。所有已完成数据保留。该段累计 20,520 次成功更新，归档复核 114 个 epoch、15,040 条每图指标。[停机与资源账本](gpu/gpu_decision.json) · [原队列证据](gpu/)

新范围按两种子执行六次。A4 采用同一 Mamba 参考 mixer 的单次调用，只做 final 监督，第一块初始化与同 seed 的 A5/A6 一致。A5/A6 仍分别为共享与独立两次调用，保留 early 辅助监督。A4 新做 CPU 与零更新 BF16 预检，A5/A6 复用同配置已完成预检。原段所有时间和更新计入原 6 小时、72,000 更新上限，预注册新段为 43,200 更新，合计已用加计划 63,720 更新。合计保守耗时估计约 15,676.7 秒。[A4–A6 冻结配置](../../configs/lm001_a456.json)

## A4–A6 实测结果

六组均完成 40 个 epoch、每组 7,200 次成功更新。以下为 SHB 内部验证集 40 张图上第 36–40 轮的 EMA 平均。MAE、RMSE 和计数偏差按每轮统计后再取均值，Local nAP 沿用冻结的 pooled 评价，每个种子等权。负计数偏差表示平均低估。

| 组 | 种子 | MAE ↓ | RMSE ↓ | Local nAP ↑ | 计数偏差 |
|---|---:|---:|---:|---:|---:|
| A4 Mamba-style axial SSD reference K=1 | 42 | 20.070 | 27.339 | 0.291599 | −9.710 |
| A4 Mamba-style axial SSD reference K=1 | 123 | 21.315 | 28.797 | 0.291150 | −9.865 |
| A5 Shared Mamba-style axial SSD reference K=2 | 42 | 19.995 | 27.126 | 0.294286 | −8.775 |
| A5 Shared Mamba-style axial SSD reference K=2 | 123 | 20.605 | 27.820 | 0.297394 | −6.885 |
| A6 Unshared Mamba-style axial SSD reference K=2 | 42 | 21.205 | 29.102 | 0.293784 | −9.965 |
| A6 Unshared Mamba-style axial SSD reference K=2 | 123 | 19.785 | 27.027 | 0.302436 | −10.315 |

| 配对差 | 种子 42 ΔMAE | 种子 123 ΔMAE | 等权 ΔMAE | 种子 42 ΔnAP | 种子 123 ΔnAP | 等权 ΔnAP |
|---|---:|---:|---:|---:|---:|---:|
| A5 − A4 | −0.075 | −0.710 | −0.3925 | +0.002687 | +0.006244 | +0.004466 |
| A6 − A4 | +1.135 | −1.530 | −0.1975 | +0.002185 | +0.011286 | +0.006736 |
| A5 − A6 | −1.210 | +0.820 | −0.1950 | +0.000502 | −0.005042 | −0.002270 |

- A5 相对 A4 在两个种子上均降低 MAE 和 RMSE、提高 nAP。两组同时存在循环次数和 early 监督差异，因此观测增益属于整个配置差异。
- A6 相对 A4 的 nAP 两个种子均提高，但 seed 42 的 MAE 增加 1.135、RMSE 增加 1.763。A5 和 A6 的 MAE、RMSE 与 nAP 优势均随种子反转。在两个种子的内部验证上，权重共享的优势缺乏一致方向。
- 原队列仅提供 seed 42 的完整 CNN-only 和 Shared-2 Transformer 结果，对应 MAE 为 31.405 和 24.075、nAP 为 0.273322 和 0.294797。它们仅支持该种子的描述性比较。官方测试未运行。[原队列 EMA 与 live 汇总](gpu/late_summary.csv) · [A4–A6 EMA 与 live 汇总](gpu_a456/late_summary.csv) · [A4–A6 配对对照](gpu_a456/paired_contrasts.csv)

## 资源与证据

A4、A5、A6 在 seed 42 的实际计费耗时为 564.84、809.63、832.81 秒，在 seed 123 为 562.92、836.06、838.69 秒。原队列与本段合计 63,720 次更新，计费耗时 6,095.96 秒（约 1 小时 42 分钟），账本中最高的 PyTorch allocator reserved 显存为 0.908 GiB。A4 新预检为 6.03 秒，新增下载量为 0 字节。队列 PASS 表示完整执行并满足资源限额。[资源账本与最终 checkpoint SHA-256](gpu_a456/gpu_decision.json) · [阶段记录](gpu_a456/gpu_phases.jsonl) · [训练日志](gpu_a456/train_log.txt)

归档校验覆盖本段 240 个 epoch、3,200 条分组指标及 32,000 条逐图记录。逐图数据用于复算 MAE、RMSE、计数偏差及 TP/FP/FN。Local nAP 保留冻结评价器的 pooled 输出。训练记录保留每轮实际更新数及 LR 和 crop 哈希，CPU 审计与预检保留权重来源和初始化检查。A4–A6 使用自定义 SSD 参考算子，官方 Mamba 算子未参与训练和评价。[训练记录](gpu_a456/gpu_training.csv) · [分组指标](gpu_a456/gpu_metrics.csv) · [逐图指标](gpu_a456/gpu_per_image.csv) · [CPU 审计](gpu_a456/cpu_focus_audit.json) · [GPU 预检](gpu_a456/gpu_preflight.json) · [归档校验脚本](../../scripts/archive_lm001_gpu.py)
