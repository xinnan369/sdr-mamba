# LM-003 | 两个指定 wheel 的下载审计

**BLOCKED_DIRECT_ROUTE_NOT_VERIFIED。** 两个精确的原生 wheel 均未在已查本地缓存或断点中找到。已获两个指定文件的下载批准，批准同时保留独立境外来源和直连规则。[下载范围](https://github.com/xinnan369/sdr-mamba/issues/17#issuecomment-7555071254) · [跟进](https://github.com/xinnan369/sdr-mamba/issues/17#issuecomment-7571477416)

已查配置的 WSL 用户目录、`/opt`、下载目录、wheelhouse，以及 Windows 下载、项目与 pip 缓存的命名文件。已有 mamba-ssm 2.2.4 纯 Python wheel 和源码缓存不能提供目标原生扩展。此前已记录的 WSL 2.2.2 原生轮子版本不同。本轮未复用这些文件。[已有环境](ENVIRONMENT.md)

在允许的小范围核验中，只解析了拟用于 Triton 的清华 TUNA 国内 PyPI 镜像域名。目标解析地址的系统路由指向物理 Intel WLAN，WinHTTP 配置为直连。同时 Windows WinINet 代理启用，当前进程 HTTP_PROXY、HTTPS_PROXY 均指向 loopback。默认路由不能证明经现有代理配置的实际下载连接物理直连。按项目网络规则在 HTTP 请求前停止。未更改代理、VPN 或路由。未请求两个官方境外端点、未追踪重定向、未启动下载。

| 文件 | 负责人核对的官方元数据 | 本轮状态 |
|---|---|---|
| `mamba_ssm-2.2.4+cu11torch2.3cxx11abiFALSE-cp310-cp310-linux_x86_64.whl` | 发布字节 342,774,562，发布方 digest 为 null。[候选官方发布](https://github.com/state-spaces/mamba/releases/download/v2.2.4/mamba_ssm-2.2.4%2Bcu11torch2.3cxx11abiFALSE-cp310-cp310-linux_x86_64.whl) | 尚无已确认的国内发布镜像。若使用官方 GitHub 发布及其境外重定向，须单独确认例外。 |
| `triton-2.3.1-cp310-cp310-manylinux_2_17_x86_64.manylinux2014_x86_64.whl` | 约 168.1 MB，发布方 SHA-256 为 `3c84595cbe5e546b1b290d2a58b1494df5a2ef066dd890655e5b8a8a92205c33`。[官方文件索引](https://pypi.org/project/triton/2.3.1/#files) | TUNA 镜像文件、精确字节和重定向未核验，实际下载路由未证实。 |

拟保存目录为 WSL `~/lm003-wheelhouse/`。当前实测字节、SHA-256、ZIP CRC、METADATA、原生 ELF/ABI 和下载时间均未取得。取得文件后再核对名称、版本、CPython 3.10、Linux x86-64，以及 Mamba 的 CUDA 11/Torch 2.3/C++11 ABI FALSE 标签，与冻结目标环境交叉检查。Mamba 的实测 SHA-256 只用于本地完整性台账。Triton 必须与发布方 SHA-256 比对。只静态查看文件，避免解出或运行 wheel 代码。

下一步需提供已核验的本地 wheel，或在项目允许的实际物理直连网络上继续。若无法用可靠国内镜像取得 Mamba，需负责人明确批准官方 GitHub 及最终境外重定向的专项例外。取得两个完整 wheel 后，沿用既有 8 GiB 隔离环境预留与单 RTX 3090、30 分钟的官方 parity 草案。安装与正式 parity 均依赖另外的明确授权。[预算与一致性协议](PARITY_PROTOCOL.md) · [机器可读账本](download_manifest.json)
