# LM-001 | 当前状态

截至 2026-12-09，A4–A6 的六次内部验证训练已完成。A0–A3 用冻结的 LC-007B 两种子结果补全回顾性表。原 LM-001 队列保留 seed 42 的 A0、A2 及停止于第 34 轮的 A3。官方测试与外部验证为 NOT_RUN。官方 Mamba-2 后端的数值和梯度一致性为 NOT_RUN。[A0–A6 回顾性对照](RETROSPECTIVE.md) · [GPU 运行报告](GPU.md) · [原队列证据](gpu/)

2026-11-27 的 CPU 阶段使用 `CPU_ONLY_GPU_NOT_AUTHORIZED`。冻结配置与矩阵中的队列状态均是当时的预注册元数据，保留原字节以维持配置哈希和训练溯源。原冻结协议和 CPU 报告的内容按对应阶段阅读。[CPU 报告](REPORT.md) · [冻结协议](PROTOCOL.md) · [冻结配置](../../configs/lm001.json) · [冻结矩阵](experiment_matrix.json)

旧报告中的授权声明已移除。PR 和归档中未找到可独立追溯的授权记录。资源账本保留实测记录，范围记录保留已执行、中止和未执行的组合。Issue #16 的当前范围为 CPU 审计，GPU 训练未获授权。[Issue #16](https://github.com/xinnan369/sdr-mamba/issues/16) · [LM-002 状态](../LM-002/STATUS.md)
