# LM-004 | 冻结迭代诊断

GPU 诊断和历史 SHB 内部 40 张图读取由负责人单独批准。父提交为 `6283780aceb13589274adb24c7b3758f6ff21c25`。本轮不训练，正式外部测试和官方 Mamba-2 对照均为 NOT_RUN。[任务](https://github.com/xinnan369/sdr-mamba/issues/19) · [负责人授权](https://github.com/xinnan369/sdr-mamba/issues/19#issuecomment-7555062547) · [冻结配置](../../configs/lm004.json) · [LM-003 草案](../LM-003/DEPTH_PROTOCOL.md)

四份固定 E40 EMA 权重分别为 LC-007B A2 与 LM-001 A5，各 seed 42 和 123。A5 使用原自定义 Mamba-style axial SSD reference。保留 live BN 缓冲，eval、inference_mode、BF16、512 tile、128 重叠与原 ownership。每一轮复用同一块和解码头，只有 token 特征跨轮传递。RMS 使用每个 tile 的有效 P3 网格（按 stride 8 取上整）聚合特征和增量平方和，覆盖 1–8 轮。单独计时每深度 40 张，首张作为 warmup。

首门为四个 checkpoint 的 K2。匹配同次原路径与诊断路径候选、分数、ownership 和匹配 ID，另与历史 E40 逐图计数和聚合指标核对。整数完全相等，MAE、RMSE 与 pooled Local nAP 的绝对误差不超过 1e−8。历史档案只提供计数与汇总，候选点的逐值验证仅来自同次双路径。任一个 K2 失败即终止整个队列，保留差异。

主比较 A5 K4−K2，两个种子各自按 40 图配对，seed 17004 有放回采样 10,000 次，报告 ΔMAE 百分位 95% 区间。计数阈值严格大于 0.30，AP 候选严格大于 0.05，count-side 严格局部 δ=0.50 匹配。配对报告同 GT 的恢复、丢失、持续命中/漏检及持续命中的定位误差。K2−K1、K8−K4、A2 对照与 K4−K2 的同 seed 差中差为辅助。

两 seed 的 A5 同时达到 ΔMAE ≤ −0.5、恢复多于丢失、ΔnAP ≥ −0.001 时，提交机制审查。否则停止当前外推假设。核心指标应结合 FP/FN、同 GT 转移和 A2 对照解读。K4 的窗内可达范围与 K2 相同。两 seed 分开报告，配对 bootstrap 只反映图像采样。

单张 RTX 3090，启动 ≥8 GiB free，allocator reserved 峰值 ≤6 GiB，累计 GPU 同步阶段 ≤1,800 秒，外层总限时 1,800 秒，最多 1,440 计费图次，零更新和下载。先检查后台 GPU 进程，禁止停止无关任务。产物只包含匿名图像键、汇总和资源日志。
