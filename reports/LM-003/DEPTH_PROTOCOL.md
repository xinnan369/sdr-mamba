# LM-003 | 冻结深度诊断草案

**CHECKPOINT_METADATA_PASS / DIAGNOSTIC_NOT_RUN。** 目的为检验同一共享块的冻结迭代能否持续纠错。A2 使用 LC-007B Shared Transformer，A5 使用 LM-001 的 `WindowSSDMixer`。两组各用 seed 42、123 的 E40 EMA 权重和当时的 live BN 缓冲。此轮仅读取 checkpoint、索引和已有聚合指标。

## 权重与扩深可行性

路径以 WSL 用户目录为基准。四份 checkpoint 均以 `weights_only=True, map_location="cpu"` 安全加载。SHA-256 吻合各自 E40 索引，其中 A5 另外与已发布 GPU 账本核对，A2 的 SHA 以本地 checkpoint 索引为出处。配置和参数确认各一份共享块、EMA 0.99/7200 步、40 轮历史、相同 SHB 清单指纹。EMA 参数均为有限 FP32 且与 live tensor 同形。

| 臂 | 种子 | 路径 | 字节 | SHA-256 |
|---|---:|---|---:|---|
| A2 | 42 | `~/loopcrowd-lc007b/train/42/shared_2_aux_025/last.pt` | 25978837 | `4ec82fd8ac32afdc471c9ce0b3a0766fe76024b13c1889c7c7caa8997676088e` |
| A2 | 123 | `~/loopcrowd-lc007b/train/123/shared_2_aux_025/last.pt` | 25978773 | `3883c9ecec336a09b7c01a016cb50f452e07d98e67ff66bff7058d59fc1c1292` |
| A5 | 42 | `~/lm001-gpu-a456/runs/42/shared_2_mamba/last.pt` | 25926922 | `f18bf74e0259960a323dfa7419c8c849c602d60dacf152afe5051cf81605eff5` |
| A5 | 123 | `~/lm001-gpu-a456/runs/123/shared_2_mamba/last.pt` | 25926922 | `e8ed8db2ccef983c8b8d643bb36daccbe6c527ba6730368ea76c31fe4efe7a8e` |

原 `forward(loop_count=...)` 上限为配置深度 2。后续单独实现诊断调用，按原源码执行 P2/P3、投影、同一个 `blocks[0]`、原点预测头，读取 K=1/2/4/8（可同时读各中间轮）。只携带 token 特征，每次 mixer 从原有初态重算。固定窗口、无 shift、无 loop embedding、无阶段 gate。两臂先恢复各自的原训练实现和配置。严格加载模型状态、用原 EMA 读出上下文交换参数、保持 live BN、执行 eval 和 inference_mode。在扩深边界、参数键或档案不一致时标 BLOCKED。本轮未运行扩深模型。

## K2 门与读取规则

正式读取需单独授权 SHB 内部验证 40 图。顺序、原始分辨率、512 tile、重叠 128、padding、ownership、点解码、BF16 和 BN/EMA 与原 E40 路径一致。每个 checkpoint 在同批输入上先以原两阶段路径和诊断 K2 比较固定顺序的原尺寸候选点、score、ownership 与匹配 ID。要求原始输出一致，再对现存 E40 每图计数、汇总 FP/FN、MAE/RMSE 与 pooled Local nAP，整数完全一致，浮点绝对误差 ≤ 1e−8。历史公开表只保留指标与逐图计数，原点级候选的比较由受控复现时的双路径完成。任一 checkpoint K2 失败即停本轮，保留失败行和差异。下表为已有 E40 汇总，用于锚定该门。[LC-007B E40](https://github.com/xinnan369/looped-transform/blob/0aeaea0562f075fd28ecaa48c6400193a7cf22f4/reports/LC-007B/paired_live_ema.csv) · [LM-001 E40](../LM-001/gpu_a456/gpu_metrics.csv)

| 臂 | 种子 | MAE | RMSE | pooled Local nAP | FP | FN |
|---|---:|---:|---:|---:|---:|---:|
| A2 | 42 | 22.875 | 31.2637969543 | 0.298255993980 | 1355 | 1780 |
| A2 | 123 | 19.050 | 25.3298243184 | 0.297208139193 | 1459 | 1741 |
| A5 | 42 | 20.050 | 27.1459020848 | 0.294438330626 | 1397 | 1787 |
| A5 | 123 | 19.950 | 27.0675081971 | 0.297562618738 | 1424 | 1722 |

计数及 FP/FN 固定用 ownership 后的 score > 0.30 和历史 δ=0.50 的局部一对一匹配。Local nAP 使用原生坐标、独立 score floor 0.05 的全候选池，从 δ=0.05 到 0.50，间隔 0.05，图内生成匹配后按全验证集 pooled scorer 排序。保留冻结 evaluator 对分数相等、局部尺度及候选对的原规则。GT ID 为清单图 ID + 清洗后原顺序。相对 K2 统计新匹配和丢失匹配的 GT ID、净变化，对两深度均匹配到的 GT 配对计算像素定位误差及局部尺度归一化误差。逐轮记录 (h_k) 和 (h_k-h_{k-1}) 在有效 token 上的 RMS。计时另跑各 K 独立路径，首图 warmup 丢弃，前后同步，分别报告原图推理 P50/P95 和吞吐涉及的 tile 数。

## 主比较、继续门和预算

预注册主比较为 **A5 K4−K2 的同图配对 MAE**，seed 分开报告；同时报告同 GT 恢复减丢失的净值。A5 K2−K1、K8−K4 和 A2 的同深度差作预注册辅助对照。各 seed 在 40 张图上用固定 RNG 17004 做 10,000 次同索引的配对 bootstrap，报告 MAE 差 95% 百分位区间。重复图实例若用于重新计算 pooled nAP，则以重复实例分配独立临时 ID，继续使用原 pooled scorer。这些区间反映图像采样不确定性。两种子均保留个体结果。

提交 ChatGPT 讨论继续的预案门为两个 A5 种子的 K4−K2 MAE 均 ≤ −0.5、新恢复 GT 均多于丢失 GT、nAP 均未降低超过 0.001。未达到则停止扩深方向的正式推进，保留 K8 及其他计划观测。任一非有限输出、K2 不复现、协议或资源超限均即时停。固定窗口两次覆盖仅是窗内几何，A5 结果仍属于原自定义轴向 SSD 参考算子。此门是待审草案，后续科学决策由 ChatGPT 负责。

拟独立申请 RTX 3090 单卡、30 分钟、至少 8 GiB 可用、6 GiB reserved 上限、零优化器更新、零下载。主表 4 个 checkpoint × 40 图 × 4 深度 = 640 图次，另有原路径 K2 160 图次。若采用一次扩深与独立计时各跑一遍，总计不超过 1,440 等效图次；仅限同一内部划分、默认单卡串行、输出本地落盘。先获取明确数据读取和 GPU 授权。官方测试、外部集、K4/K8 训练均不在本申请内。
