# LM-003 | 本地环境和缺件审批清单

**BLOCKED_NO_LOCAL_OFFICIAL_DEPENDENCY。** LM-002 的 2.2.4 源码已由 Issue #17 记录完成校验。当前清单仅检查已有文件和安装元数据。未加载官方扩展、未调用 GPU 查询工具、未安装或下载。

| 项目 | WSL 已有 CPU 测试环境 | WSL 既有 mamba-ssm 环境 |
|---|---|---|
| Python / 平台 | 3.11.11，Linux x86-64 | 3.10.16，Linux x86-64 |
| Torch / CUDA 构建版本 / C++ ABI | 2.2.2+cu121 / 12.1 / FALSE | 2.3.1+cu118 / 11.8 / FALSE |
| Triton | 2.2.0 | 3.5.0；Torch wheel 要求 2.3.1 |
| mamba-ssm / causal-conv1d | 缺 / 缺 | 2.2.2 / 1.4.0，检测到 CPython 3.10 原生扩展文件 |
| 基础工具 | Ninja 1.11.1.3、setuptools 75.8.2、wheel 0.45.1 | Ninja 1.11.1.3、setuptools 58.0.0、wheel 0.45.1、einops 0.8.1、transformers 4.43.3、huggingface-hub 0.29.3 |

宿主 Windows 设备元数据为 RTX 3090，驱动版本 32.0.16.1088。WSL 驱动与目标 wheel 的实际运行兼容性留待授权后验证。WSL glibc 2.35，GCC/G++ 11.4.0。PATH 的 `nvcc` 为 11.5.119，显式路径另有 11.6.55 和 12.6.85。2.2.4 源码最低门槛为 CUDA 11.6。为与 Torch cu118 保持一致，本方案的源码备用路径需要完整且已验证的 Toolkit 11.8、对应头文件和工具链。现有版本的存在不足以确认该备用路径可用。WSL 根目录约有 31 GiB 空闲。预编译隔离方案拟预留 8 GiB，备用源码方案拟预留 15 GiB，含环境和 Triton 缓存。

## 单一候选目标

新建独立 WSL 目录，固定 Python 3.10.16、Torch 2.3.1+cu118、Triton 2.3.1、causal-conv1d 1.4.0、Mamba 2.2.4，C++ ABI FALSE。优先复制已有环境到新目录，再以完整离线、哈希锁定清单修复 Triton 和 Mamba。复制前核对包清单，安装时禁用索引和依赖自动解析，目标使用独立的 Torch/Triton 缓存，随后执行 `pip check`、元数据和原生依赖检查。现有 Conda 环境保持原样。若预编译路径阻塞，源码构建须另行评审，构建和安装均保持无网络。

现有未重新安装的缓存文件：

| 文件 | 字节 | SHA-256 |
|---|---:|---|
| `torch-2.3.1+cu118-cp310-cp310-linux_x86_64.whl` | 839653043 | `fb4c9249b29f58e066ef1d259410de49a2c23c8727883f69065f61244bb780b9` |
| `causal_conv1d-1.4.0+cu118torch2.3cxx11abiFALSE-cp310-cp310-linux_x86_64.whl` | 103832060 | `a2433764743bfe4eac6630671ce7dfc7c18c006ff8c1e16359edf6df0a585c8e` |

两者在 WSL 用户目录，标签与候选 ABI 匹配。以上是本次实测文件哈希，可信清单审核与实际导入尚未执行。2.2.4 本地源码发行包和纯 Python wheel 的证据沿用 LM-002。2.2.2 CUDA wheel 与扩展仅作本地线索。[LM-002 源码核对](../LM-002/FIDELITY.md)

## 缺件与请求

| 缺件和用途 | 候选官方发布定位 | 国内镜像 / 最终重定向 / 预计字节 / SHA-256 | 本地缓存与拟保存位置 |
|---|---|---|---|
| 原生 `mamba_ssm-2.2.4+cu11torch2.3cxx11abiFALSE-cp310-cp310-linux_x86_64.whl`，官方完整块和融合算子。文件名来自本地 2.2.4 打包逻辑，发布资产存在性未查。 | [v2.2.4 候选 wheel](https://github.com/state-spaces/mamba/releases/download/v2.2.4/mamba_ssm-2.2.4%2Bcu11torch2.3cxx11abiFALSE-cp310-cp310-linux_x86_64.whl) | 未指定 / 未核实 / 未知 / 未知 | 未找到可验证的本地原生 wheel，拟放 `~/lm003-wheelhouse/` |
| `triton-2.3.1-cp310-cp310-manylinux_2_17_x86_64.manylinux2014_x86_64.whl`，与 Torch 元数据一致的候选 Linux x86-64 wheel。 | [Triton 2.3.1 发布文件索引](https://pypi.org/project/triton/2.3.1/#files) | 未指定 / 未核实 / 未知 / 未知 | 未找到已核验的匹配 wheel，拟放同一离线 wheelhouse |
| CUDA Toolkit 11.8 完整编译链，仅源码备用。 | [CUDA 11.8 发布归档](https://developer.nvidia.com/cuda-11-8-0-download-archive) | 未指定 / 未核实 / 未知 / 未知 | 未找到可用的 11.8 Toolkit，备用拟使用隔离前缀 `~/lm003-toolkit/` |

请项目负责人优先提供两个预编译缺件的已核验本地路径、原始来源和可信 SHA-256，并批准在隔离环境离线安装。若只能下载，需先取得端点核验授权，再提交指定国内镜像、最终重定向、逐项与累计字节数、可信哈希、缓存及落盘路径的审批资料。境外来源需要单独授权。预计下载量未知，本轮未探测端点。下载获批后还需实测路由为物理网卡直连，并核对文件大小、SHA-256 与包 CRC。官方 GPU 核对单独申请。
