# LM-003 | CPU 工程交付

**CPU_HARNESS_PASS / BLOCKED_NO_LOCAL_OFFICIAL_DEPENDENCY / DEPTH_DIAGNOSTIC_NOT_RUN。** 本轮仅核对已有环境、运行合成 CPU 测试和验证四份冻结 checkpoint 的索引与加载可行性。9 项 LM-003 测试与 14 项 LM-002 回归全部通过。未读取真实图像，未下载、安装、使用 GPU 或训练。[Issue #17](https://github.com/xinnan369/sdr-mamba/issues/17) · [测试日志](test_log.txt) · [机器可读状态](cpu_gate.json)

- 隔离环境候选固定为 Python 3.10、Torch 2.3.1+cu118、Triton 2.3.1、causal-conv1d 1.4.0 和原生 Mamba 2.2.4。尚缺已核验的 Triton 2.3.1 和原生 Mamba 2.2.4 wheel。已登记原生 ABI、候选下载位置与审批阻塞。[环境与缺件](ENVIRONMENT.md)
- 官方单向完整块的 256 个候选组合、映射、梯度误差和停止门已预注册。CPU 验证了映射、错误检测及部分窗四向裁切、共享与梯度。正式候选只在后续单独 GPU 授权后执行。[一致性协议](PARITY_PROTOCOL.md)
- A2 和 A5 的四份 E40 checkpoint 及其 EMA 已通过 CPU 文件核验。历史 K2 输出复现是后续实验首门，K1/2/4/8 的冻结深度诊断仍待审批。[深度诊断草案](DEPTH_PROTOCOL.md)

在现有 WSL Python 环境复现 CPU 检查。环境变量只指向现有解释器和运行目录。

```bash
export CUDA_VISIBLE_DEVICES="" PYTHONPATH=src PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
"$LM003_PYTHON" -m pytest -q tests/test_lm003.py tests/test_lm002.py
"$LM003_PYTHON" -m scripts.audit_lm003_checkpoints \
  --lc007b "$LM003_LC007B_RUN" --lm001 "$LM003_LM001_RUN"
```

请 ChatGPT 审查容差、支持范围、K2 复现门及深度诊断主比较。官方一致性和数据读取各需后续授权。
