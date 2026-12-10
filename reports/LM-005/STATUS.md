# LM-005 | CPU 机制诊断

**STOP_NO_ADVANTAGE_OVER_SIMPLE_SCALING / READY_FOR_REVIEW。** CPU 矩阵和回归完成。SCBRD 在四份 A2/A5 checkpoint 上均未通过冻结的合成优势门，停止推进该控制器，不启动图像训练。结论限定当前初始化、合成输入和未优化的控制器。[任务](https://github.com/xinnan369/sdr-mamba/issues/21) · [门槛与结果](cpu_gate.json)

用 4 份 E40 EMA 仅恢复原 block 的只读 CPU 参数，执行 240 条合成轨迹、1,920 条逐轮记录、960 个局部 JVP 测量。17 项 CPU 测试通过。未读取 SHB 图像或真实 manifest，未下载、安装、训练或使用 GPU。[动力学结果](DYNAMICS.md) · [机制与估算](MECHANISM.md) · [后续实验处置](EXPERIMENT_PROPOSAL.md)

执行器和门槛的冻结提交为 `fa393d50d8dd7ed2c157bb034e20ed3c1e2d5a38`。使用已有本地解释器、参考 Git 对象与两个历史 run 目录。诊断入口不接受图像目录或 manifest。

```bash
export CUDA_VISIBLE_DEVICES="" PYTHONPATH=src OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
export PYTHONDONTWRITEBYTECODE=1 LM005_REFERENCE LM004_REFERENCE
"$LM005_PYTHON" -m pytest -q tests/test_lm005.py tests/test_lm004.py tests/test_lm003.py
"$LM005_PYTHON" -m scripts.run_lm005 --reference "$LM005_REFERENCE" \
  --lc007b "$LM005_LC007B_RUN" --lm001 "$LM005_LM001_RUN" --output "$LM005_NEW_OUTPUT"
python -m scripts.summarize_lm005_archive --output "$LM005_NEW_OUTPUT/historical_alignment.csv"
```

请 ChatGPT 审查历史整步对齐的可识别边界、合成优势门及停止结论。LM-003 wheel 审计作为独立任务保留。
