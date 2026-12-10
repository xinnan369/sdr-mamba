# LM-003 | 两个指定 wheel 的下载审计

**DOWNLOAD_VERIFIED / READY_FOR_REVIEW。** 两个 wheel 已保存到 WSL `~/lm003-wheelhouse/`，合计 510,829,811 字节，均通过大小、ZIP CRC 和静态包检查。未安装或执行 wheel。

2026-12-10，负责人先批准下载两个指定 wheel，随后专项允许用现有代理以及 Mamba 官方 GitHub Release 和资产 CDN 境外重定向。其他依赖、安装和官方 GPU parity 均为 NOT_RUN。[下载范围](https://github.com/xinnan369/sdr-mamba/issues/17#issuecomment-7555071254) · [专项授权](https://github.com/xinnan369/sdr-mamba/issues/17#issuecomment-7574850686)

本地起初无目标原生 wheel。Triton 经物理 Intel Wi-Fi 6 AX101（WLAN / 接口 5）直连完成。Mamba 直连中断后，按专项授权使用现有系统环境的 loopback HTTPS 代理续传。TLS 校验始终开启，未改动系统代理、路由或 VPN。[首次审计快照](https://github.com/xinnan369/sdr-mamba/blob/d9510e162ec6d96aa81400fac3c53f5eadc16829/reports/LM-003/DOWNLOAD_AUDIT.md)

| 文件 | 来源与最终域名 | 核验基准 |
|---|---|---|
| `mamba_ssm-2.2.4+cu11torch2.3cxx11abiFALSE-cp310-cp310-linux_x86_64.whl` | [GitHub 官方发布](https://github.com/state-spaces/mamba/releases/download/v2.2.4/mamba_ssm-2.2.4%2Bcu11torch2.3cxx11abiFALSE-cp310-cp310-linux_x86_64.whl)，最终 `release-assets.githubusercontent.com`。官方资产 ID 211646765。 | 342,774,562 字节。官方摘要为 null。 |
| `triton-2.3.1-cp310-cp310-manylinux_2_17_x86_64.manylinux2014_x86_64.whl` | [清华 TUNA 直接文件](https://pypi.tuna.tsinghua.edu.cn/packages/d7/69/8a9fde07d2d27a90e16488cdfe9878e985a247b2496a4b5b1a2126042528/triton-2.3.1-cp310-cp310-manylinux_2_17_x86_64.manylinux2014_x86_64.whl)，HTTP 200，无重定向。 | 168,055,249 字节。PyPI SHA-256 `3c84595cbe5e546b1b290d2a58b1494df5a2ef066dd890655e5b8a8a92205c33`。[发布文件元数据](https://pypi.org/pypi/triton/2.3.1/json) |

Triton 从 TUNA 直接地址 `101.6.15.130` 完成，实测 168,055,249 字节，SHA-256 匹配 PyPI 发布值，ZIP CRC 通过。静态读取 METADATA 为 `triton 2.3.1`，WHEEL 标记为 CPython 3.10 / manylinux_2_17 / manylinux2014 Linux x86-64，`libtriton.so` 为 ELF64 x86-64。与 Torch 2.3.1 的发行依赖版本一致，运行时兼容性留待后续授权验证。文件位于 WSL `~/lm003-wheelhouse/`。

Mamba 早期直连先后因持续低吞吐和发布页 HEAD 超时留下断点。按要求正常续传后，远端提前结束响应，curl 退出码 18，实际保留 83,886,080 字节。该前缀 SHA-256 为 `d86cf22dd56a024ff1dfee92db7165ba2156b1c218d87bc9a156ca25d85896e0`，随后从此偏移使用获准代理续传同一官方资产。未公开签名 URL 参数。[静态审计器](../../scripts/audit_lm003_wheels.py)

代理续传于 2026-12-10 12:25:54（北京时间）开始，12:27:32 结束。连接对端为现有 loopback 代理，资产 CDN 返回 HTTP 206，新增 258,888,482 字节。完整文件实测 SHA-256 为 `59259026687cef242c381d8eea7441e10a470cd6812501ad11bf345a7826b9ac`，官方未提供可比对的发布方摘要。METADATA 为 `mamba-ssm 2.2.4`；wheel 标签为 `cp310-cp310-linux_x86_64`，`selective_scan_cuda.cpython-310-x86_64-linux-gnu.so` 的 ELF 头为 x86-64。三个固定 Mamba-2 源码成员的 SHA-256 均匹配 LM-002 记录。CUDA 11、Torch 2.3、C++11 ABI FALSE 依据官方文件名，运行时 ABI 尚未测试。[机器可读账本](download_manifest.json)

## 后续独立预算

- **离线安装提案**。预留 8 GiB，预计 20 分钟 CPU 时间。将现有 Python 3.10 / Torch 2.3.1+cu118 / causal-conv1d 1.4.0 克隆到隔离目录，复核依赖和哈希，再用离线、禁索引模式安装固定 wheel。Mamba 元数据要求 setuptools ≥61，现有 Python 3.10 环境记录为 58.0.0，需先核实可用的合规本地包，缺件则停止。验收包含 `pip check`、版本和导入，原环境保留。
- **官方 GPU parity 提案**。安装验收后单独申请单张 RTX 3090、至多 30 分钟、启动至少 8 GiB 可用、reserved 显存上限 6 GiB。仅用冻结的合成用例，零训练、零真实数据、零下载。执行前按验收意见补齐单卡核验、所有 case 的结束限额检查及退出账本。两项提案均等待另行授权。[环境](ENVIRONMENT.md) · [一致性协议](PARITY_PROTOCOL.md) · [验收意见](https://github.com/xinnan369/sdr-mamba/issues/17#issuecomment-7554991504)
