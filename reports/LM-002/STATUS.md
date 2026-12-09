# LM-002 | CPU 审计状态

截至 2026-12-09，**CPU_REFERENCE_PASS**，**BLOCKED_NO_LOCAL_OFFICIAL_DEPENDENCY**。正式后端数值及梯度一致性、GPU 测试、训练、官方测试和外部验证均为 NOT_RUN。新增下载 0 字节。[Issue #16](https://github.com/xinnan369/sdr-mamba/issues/16)

LM-001 已用冻结 LC-007B 的两种子结果补齐 A0–A3，并与现存 A4–A6 计算逐种子差值。A5 相对 A2 的平均 MAE 较低，种子内方向反转。现有结果仅支持探索性描述。[LM-001 当前状态](../LM-001/STATUS.md) · [回顾性对照](../LM-001/RETROSPECTIVE.md)

LM-002 从本地 2.2.4 源码发行包核查组件公式。独立 CPU 实验类只处理合成特征。新测试 14 项通过，含 FP64 输出和梯度、FP32/BF16 前后向、因果卷积、分组、掩码、四方向及共享梯度。连同原窗口参考模型的无资料 CPU 回归为 19 项通过、4 项依赖历史资产的测试跳过。官方后端所需环境见保真度报告。[保真度](FIDELITY.md) · [几何](GEOMETRY.md) · [机器可读验收](cpu_gate.json) · [测试记录](test_log.txt)

在仓库根目录使用现有 Python/PyTorch 环境复现。历史回顾读取两个本地 Git 对象中的聚合 CSV。若要重跑纯合成测试，保持 CUDA 隐藏。

```bash
export CUDA_VISIBLE_DEVICES="" PYTHONPATH=src OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
unset LM001_REFERENCE LM001_ASSETS
python -m pytest -q -rs tests/test_lm002.py tests/test_lm001.py
python -m scripts.summarize_lm001_retrospective --reference "$LM001_LOCAL_LOOPED_TRANSFORM" \
  --output reports/LM-001/RETROSPECTIVE.md
```

请 ChatGPT 审查逐种子对照的解读、全 SSM CPU 适配范围及几何测试，并确认官方后端一致性验证的后续条件。
