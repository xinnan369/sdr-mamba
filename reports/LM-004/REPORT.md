# LM-004 | 冻结权重逐轮纠错实测

**工程 PASS，科学 STOP。** 四份 E40 权重均通过 K2 等价和历史复现。A5 从 K1 到 K2 在两个种子均减少 MAE、净恢复 GT。继续迭代至 K4 时，两个种子的 MAE 均增加、已有匹配净丢失。K8 继续恶化。结果限于这四份冻结权重、同一内部验证集和冻结阈值。[预注册](PREREGISTRATION.md) · [最终账本](gate.json)

## 首门和实测

同次原两阶段路径与诊断 K2 的候选坐标、分数、来源 tile、ownership 和匹配 ID 完全一致，覆盖四个 checkpoint 的 160 个逐图核对。另与历史 E40 逐图归档对齐计数、TP、FP、FN，复核汇总 MAE、RMSE、FP/FN 和 pooled Local nAP。历史候选坐标未归档，候选等价证据来自同次双路径。[checkpoint 清单](checkpoint_manifest.json) · [K2 首门](k2_gate.json) · [匿名逐图首门](k2_images.csv)

| 模型 | 种子 | K1 MAE | K2 MAE | K4 MAE | K8 MAE |
|---|---:|---:|---:|---:|---:|
| A2 Shared Transformer | 42 | 25.650 | 22.875 | 33.325 | 76.000 |
| A2 Shared Transformer | 123 | 21.200 | 19.050 | 42.575 | 84.925 |
| A5 Mamba-style axial SSD reference | 42 | 23.300 | 20.050 | 37.725 | 66.800 |
| A5 Mamba-style axial SSD reference | 123 | 23.000 | 19.950 | 33.375 | 54.175 |

K4−K2 的预注册比较采用同图配对。下表的区间反映 40 张图的采样不确定性。

| 模型 | 种子 | ΔMAE（图像 bootstrap 95%） | ΔnAP | ΔFP | ΔFN | 恢复 / 丢失 |
|---|---:|---:|---:|---:|---:|---:|
| A2 | 42 | +10.450 [−0.350, +22.251] | −0.036868 | +78 | +314 | 354 / 668 |
| A2 | 123 | +23.525 [+10.175, +39.026] | −0.027352 | −685 | +670 | 195 / 865 |
| A5 | 42 | +17.675 [+9.100, +27.175] | +0.003385 | −667 | +434 | 43 / 477 |
| A5 | 123 | +13.425 [+4.750, +22.850] | +0.001713 | −605 | +398 | 64 / 462 |

A5 两个种子在 K4 均通过 ΔnAP 单项，却同时未通过 MAE 和净恢复门。降低 FP 伴随着更多 FN，平均计数偏差分别从 −9.750、−7.450 移至 −37.275、−32.525。固定计数阈值下，仅看 pooled nAP 会遗漏匹配丢失。对 K2 和 K4 都命中的 GT，A5 平均像素误差略降（42 为 3.386→3.344 px，123 为 3.337→3.310 px），归一化均值略升（0.11541→0.11580、0.11638→0.11779）。这些定位对照仅覆盖持续命中的 GT。

A5 K2−K1 的 MAE 分别降低 3.250、3.050，净恢复 120、99。K8−K4 又分别增加 MAE 29.075、20.800，净丢失 727、513。A2 也在 K2 优于 K1，K4 和 K8 随后恶化。K4−K2 的同种子差中差（A5 减 A2）在 seed 42 为 ΔMAE +7.225、ΔnAP +0.040253、ΔFP −745、ΔFN +120，在 seed 123 分别为 −10.100、+0.029065、+80、−272。MAE 与 FP/FN 的差中差随种子变号，无一致的架构特异性纠错证据。

从 K2 到 K8，A5 有效 token 特征 RMS 的逐图均值分别由 0.681 升至 2.103、由 0.688 升至 1.879，末轮更新 RMS 仍为 0.268、0.239。K4/K8 沿用固定窗口。上述观测支持在当前门下停止外推，不建立特征增长与误差之间的因果关系。[逐图指标](per_image.csv) · [同 GT 转移](gt_transitions.csv) · [分密度组汇总](stage_summary.csv) · [配对 bootstrap](paired_bootstrap.csv) · [逐轮 RMS](round_rms.csv)

## 执行与资源

在一张 RTX 3090 上串行，1,440 计费图次全部完成，含 160 原 K2、640 诊断、640 独立计时（各深度首图为 warmup）。实测同步阶段累计 132.239 秒，最大 allocator reserved 为 253,755,392 字节（约 0.236 GiB），启动可用约 22.76 GiB。A5 K2 独立图级 P50 为 84.2、75.0 ms（seed 42、123），K8 为 127.0、129.8 ms。用此批实测计时描述当前执行，未做吞吐或跨模型效率判定。零优化器更新、零下载。[资源日志](resource_log.csv) · [计时](timing.csv) · [执行记录](execution_log.txt)

首次后台提交只完成离线 Git bundle 和冻结工作树，WSL 进程在创建日志前退出，未启动诊断。使用独立的宿主 WSL 进程重新交付相同冻结代码，正式执行退出码为 0，正式任务未重跑。验证了 640 条匿名逐图计数、480 条转移、160 条 K2 检查、1,280 条 RMS 和 1,440 条资源记录。逐图 TP/FP/FN、GT 转移恒等式及汇总计数误差已独立复算，Local nAP 为原 pooled 评价器输出。[测试记录](test_log.txt)

## 复现入口

使用已有 WSL Python、冻结提交、经过验证的本地 checkpoint 与 manifest。以后若要重跑，需另行取得同等授权。正式执行使用独立后台进程，日志与退出码写盘。

```bash
export CUDA_VISIBLE_DEVICES=0 PYTHONPATH=src OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
export PYTHONDONTWRITEBYTECODE=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
timeout --signal=TERM --kill-after=5s 1800s "$LM004_PYTHON" -u -m scripts.run_lm004 \
  --reference "$LM004_REFERENCE" --lc007b "$LM004_LC007B" --lm001 "$LM004_LM001" \
  --manifest "$LM004_MANIFEST" --output "$LM004_NEW_OUTPUT" \
  --gpu-authorization "$LM004_AUTHORIZATION_URL"
```
