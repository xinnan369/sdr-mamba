# LM-003A-R1｜最小离线环境：最终静态裁决

**不放行安装：`BLOCKED_DEPENDENCY`、`BLOCKED_STORAGE`、`BLOCKED_EVIDENCE`。** 这不是因为缺 Python wheel：原科研机上已定位 **41/41 份所选 wheel**，包括此前未识别的 safetensors 和 tokenizers。实际缺口在 **Triton 冷启动所需的系统 Python 开发头文件**，以及保守并存时的 ext4 空间。运行时兼容性、LM-003 parity 均为 **`NOT_RUN`**。没有执行下载、安装、解包落盘、编译或 GPU 查询。

| 静态门 | 结果 | 依据 |
|---|---|---|
| 目标 Python 包声明、版本、平台标签 | 通过 | 40 个运行分发 + pip；54 条生效依赖边均满足；不是 41 个新包缺失 |
| 17 个旧 Z 的完整性和本地可恢复性 | 通过 | 17 个完整文件、1,903,908,344 B；1,396 个载荷逐项匹配 RECORD 中的 SHA-256 和大小；非发布者数字签名 |
| Ubuntu 运行文件 / 开发材料 | 部分通过 | 已装 5 包共 605 个 dpkg 记录文件匹配；缓存 5 个 .deb 均为另一个修订；冷启动缺少当前解释器的 Python.h/pyconfig.h |
| 原生库及隔离 | 路径模型通过，最终证据不足 | 计划中的私有库目录下 598/598 条依赖有允许的提供者、无已读版本节点缺失；仍有依赖工作目录的搜索项、未冻结的启动环境和 JIT 材料 |
| 空间 | 保守情形不通过 | 单看 wheel 安装峰值保住 5 GiB；同时保留 2 GiB 时差 989,192,192 B；计入有据可查的开发包方案时差 1,011,726,336 B |

## 输入与边界

[负责人 R1 指令](https://github.com/xinnan369/sdr-mamba/issues/26#issuecomment-8017030382)；[LM-003A 固定报告](https://github.com/xinnan369/sdr-mamba/blob/eb32b0039b161ac3be78c3f9fa6a3b98da0bdfa8/reports/LM-003A/REPORT.md)（21,207 B，SHA-256 `15c22b96c3988c81dda2e5a84b34d6194b028ea464eb3e9ab4232dc495c4eabb`）；[起始 41 项清单](https://github.com/xinnan369/sdr-mamba/blob/eb32b0039b161ac3be78c3f9fa6a3b98da0bdfa8/reports/LM-003A/dependencies.csv)（7,440 B，`f17b196eee28cc28ff7ea5b1df7d312248ba0397b66fbc2b000579a208378509`）。

证据采自同一台 Windows 主机的 Ubuntu-22.04/WSL2，2026-12-24 10:38–10:48（北京时间）。目标为 CPython 3.10.12、glibc 2.35、x86-64。仅在内存中解码已有文件并写报告；没有创建环境、更改母环境、运行科学入口、清理或迁移文件。A 只复用 [#25 固定报告](https://github.com/xinnan369/sdr-mamba/blob/8358ad7b11b933ee8cf95724a81d8e82181ba83d/reports/WB-TA-003/REPORT.md)。[#18 协议](https://github.com/xinnan369/sdr-mamba/blob/6283780aceb13589274adb24c7b3758f6ff21c25/reports/LM-003/PARITY_PROTOCOL.md)和原 256 个组合、容差、根包约束均未变。没有运行 A、替代性 smoke、LM-004 或 LM-005。

## 1. 两个 Rust 包：现在有完整本地文件

| 选中版本 | wheel 声明的解释器/ABI | 整包 B | 整包 SHA-256 |
|---|---|---:|---|
| safetensors 0.5.3 | cp38-abi3，CPython 3.10 接受 CPython 3.8 起的稳定 ABI | 471,642 | `cead1fa41fc54b1e61089fa57452e8834f798cb1dc7a09ba3524f1eb08e0317a` |
| tokenizers 0.19.1 | cp310-cp310，正好为目标 ABI | 3,607,049 | `8b01afb7193d47439f091cd8f070a1ced347ad0f9144952a30a41836902fe09e` |

按三个标签字段各自点分取笛卡尔积，而不是把 `manylinux_2_17_x86_64.manylinux2014_x86_64` 当作独立平台名。两个包各有两个可接受的平台声明；更高最低 glibc、错误架构、非目标 cpXY-cpXY、cp311-abi3、Windows 均不被错收。7 个正反例见原始输出。safetensors 0.5.3 的两个 HTTP-v2 独立缓存位置和一个老 HTTP 缓存含相同 wheel；老文件有 **472,416 B**，wheel 在字节区间 **[26, 471668)**，HTTP 封装摘要不是 wheel 摘要。tokenizers 0.19.1 为单个完整 .body。所选两个 wheel 分别校验 12、27 个 RECORD 载荷，并匹配留存 PyPI 索引摘要。0.8.0/0.4.3 safetensors 不属于本轮选定快照；0.4.3 候选还是 cp311-cp311。两个 tokenizers 0.21.1 候选不满足 transformers 的 <0.20 约束。未扫描全盘私人文件。各候选、兼容标签和定位符在 [归档证据](evidence/archive-receipts.json)。

## 2. Z 档案与来源：区分整包、字节段、传输封装

检查 872 份 HTTP-v2 body、101 份老 HTTP、15 份 wheel 缓存、12 份用户顶层 wheel、2 份项目 wheel、2 份 ensurepip 绑定文件。按已点明的原机制品目录和下载目录另做定名查找。对 HTTP-v2 取独立 .body；对老 HTTP 先按 CacheControl 的 MessagePack 字段获得 body 边界；归档须满足首个本地文件头相对偏移 0、中心目录位置自洽、含注释的 EOCD 结尾与 body 长度相同。读取归档条目同时校验 CRC 和 RECORD 中列明的 SHA-256 与长度。没有将缓存响应头、前缀、尾部或另一个项目的文件当作制品。

**旧 Z 中 6 个摘要需要改写**：charset-normalizer 少算 114 B、MarkupSafe 98 B、ninja 182 B、NumPy 129 B、PyYAML 166 B、regex 92 B，均是 ZIP 开头以前误略的目录项。其余 11 个 cu11 wheel 原摘要与这次从首字节至 EOF 的值相同；本轮补足了“整包而非偶合字节段”的证据。[逐项 17 行](z-archive-boundaries.csv)给出旧/新字节、两个摘要、中心目录、EOCD 和经核对的载荷数；[完整依赖表](dependencies.csv)给出对应原机缓存键、恢复边界与标签。

17/17 的整包 SHA 与本机留存的索引记录相同，相对链接解析后与阿里云镜像的下载 URL 缓存键相符；其中 6 份还匹配本机留存的 PyPI 官方索引，11 个 NVIDIA 包本机这一轮只找到镜像索引佐证。没有外网请求、在线认证、发布者签名证明。原 I 类 17 项的整包摘要与固定清单一致；其中 typing-extensions 能与留存的 PyPI 内容摘要对应，但具体取包传输 URL 未被当前缓存键反推出，不把它写成已证实的传输来源。核心 4 个 F 包沿用固定 #23/#25 的整包证据；本轮只增读元数据、文件边界和 ELF，不重复其原先的全包审计。Mamba 的既有本地 SHA 不冒充发布方 SHA。[索引收据](evidence/index-receipts.json)含索引正文 SHA、域名、文件名及缓存键是否匹配。

## 3. setuptools、离线 pip 与递归闭包

- Conda 解包缓存真正的外层为 `site-packages/setuptools-75.8.2-py3.9.egg-info/PKG-INFO`，不是 .dist-info；外层 Name=setuptools、Version=75.8.2、Requires-Python ≥3.9。内部 `setuptools/_vendor/packaging-24.2.dist-info/METADATA` 不属于外层分发。Conda 503/503 个有效载荷通过本机清单；noarch=python，Conda 声明 python ≥3.9。
- **不必从 Conda 重拼 setuptools。** 另找到两份相同的 setuptools-75.8.2-py3-none-any.whl，1,229,385 B、SHA-256 `558e47c15f1811c1fa7adbd0096669bf76c1d3f433f58324df69f3f5ecac4e8f`，502 个 RECORD 载荷匹配。wheel 的外层 METADATA 和上述 PKG-INFO **逐字节相同**：`428dad4cd3fd19bf348a93f43bffdc7bf60bc2442761bfcbdac636fd074840ab`。故用该 wheel 做 B 的已核预算；缓存中另一个 65.5.0 不是本轮替代方案。
- 以 Torch 2.3.1+cu118、mamba-ssm 2.2.4、causal-conv1d 1.4.0、Triton 2.3.1、setuptools 75.8.2 为根，按目标解释器、Linux/x86-64、空 extra 递归；causal 已由原协议显式设为根。**40 个科学运行分发 + 1 个部署 pip、54 条生效边、731 条 marker 不生效、0 个未解声明约束、0 个版本冲突**。CUDA 的 11 个 cu11 wheel 和 Triton 分支生效，Windows MKL、开发/测试 extras 等不生效。setuptools 的 53 个外层 Requires-Dist 都带未启用的 extra；不能把 bundled packaging 当成缺失外部依赖。[54 条生效边](active-requirements.csv)可逐行复核。声明闭包通过不等于 C 头文件、冷启动工具或运行时数值通过。
- 现有系统有 venv 模块但无 ensurepip、无 python3.10-venv 包、无系统 pip 启动程序。可用的离线输入是 pip 25.0.1（1,841,526 B，`c46efd13b6aa8279f33f2864459c8ce587ea6a1a59ee20de055868d8f7688f7f`），pip/__main__.py、__pip-runner__.py、CLI main 和 entry_points 均已静态定位和取摘要。将来若另获授权，应由可信的私有引导器把已核 wheel 放入显式 sys.path，以私有 site-packages/目标前缀为唯一落点、离线逐包部署；禁隐式解析、联网、源码包及后备编译，不调用母环境 pip。尤其 **Python 3.10 中仅指定 -I -S 不等于其 sys.prefix 已自动切到新 venv**；私有安装位置、sys.path、TMPDIR 和缓存都需明确固定。本轮没有试运行引导器或 pip。

## 4. CPython、原生系统锚点与真正缺件

系统是 Ubuntu 的 **3.10.12-1~22.04.19 / amd64**。python3.10/minimal、libpython3.10/minimal/stdlib 五个已装包的 dpkg 文件清单分别核对 14、7、2、271、311 项，0 个不一致；以独立 SHA-256 汇总每包文件树。stdlib 清点 1,350 个常规文件、84 个子目录、3 个软链接；树摘要 `67634928ede7d37fd6594c3d8ee164ddc28c7a725813af43ce62e415d0fdf525`。解释器、os.py 和 libpython 的固定 SHA、各包表和候选 .deb 的 SHA 见[系统原始输出](evidence/static-stdout.jsonl)。**五份缓存 .deb 包内版本全是 .13，不能当 .19 的原包。** 已装文件与本机 dpkg 数据库一致并不等于缓存中有 .19 归档，也不等于上游签名。五份 .19 归档在本机 APT 索引中标注大小合计 7,395,924 B；若批准绑定已核的同机系统运行文件，不能据此判定这五份必须下载。

**无法用现有证据构建干净的 Triton 启动器。** 固定 Triton wheel 的 triton/compiler/make_launcher.py:111 和 triton/runtime/backends/cuda.c:5 明确 `#include <Python.h>`；triton/common/build.py:93 从 sysconfig 的 include 取头文件，随后走本机 C 编译器。该系统解释器返回 `/usr/include/python3.10`：Python.h、pyconfig.h 与多架构 pyconfig.h 均不存在；未安装 libpython3.10-dev。指定 APT 缓存、项目 wheelhouse 和下载目录中亦未见匹配开发包。现有 GCC、ld、libc 头、WSL libcuda.so/1，以及 Triton 自带 ptxas、CUDA 头、libdevice 都不能替代 Python.h。两个 Conda 缓存含 3.10.16 的 Python.h，而不是已固定的 Ubuntu 3.10.12/.19 开发材料；不借母环境、不静默更换解释器、不假设历史 JIT 缓存适用于干净环境。这里只读了源码、头/库文件和包元数据，未运行编译过程。

| 有据的候选路径，不是执行指令 | 压缩 B | 表示什么 |
|---|---:|---|
| 仅 libpython3.10-dev .19 | 4,766,074 | 提供目标头文件的官方包；本机 APT 索引 SHA `c8a6adf63a1089cd29f206f7c083367a78c1a6cacb18eb87d057a3d210061aa5`，非已取得字节 |
| 按该 .deb 的完整已声明依赖补齐 | **5,087,398** | 上包 + 未装且标准缓存中无包的 libexpat1-dev 157,264 B、zlib1g-dev 164,060 B；两条底层运行库的精确版本和 libc6-dev 已装。三包索引 Installed-Size 合计 22,534,144 B，仅是预算 |
| 所有可能合规方案的最小必要联网量 | **UNKNOWN** | 41 份 wheel 可在现有范围恢复，无需重下；尚不能排除已有匹配的独立开发头文件/归档或其他合规来源。上面两笔不是“已经下载”，也不是已证明的全局下界 |

真实性是分层的：本机冻结的 SHA 验本机内容；本机留存索引验匹配；.deb 的索引大小/摘要不能反向证明归档已在磁盘。不以 .13 启动或更换协议绕过缺件。

## 5. 静态隔离和 ELF 解析

stdlib 一个软链接留在树内，另两个指向系统 libpython 和 /etc/python3.10/sitecustomize.py；后者（SHA `43d81125d92376b1a69d53a71126a041cc9a18d8080e92dea0a2ae23be138b1e`）会尝试安装 apport 异常钩子。母环境有两个可执行 .pth，包括 editable；系统 dist-packages 也有一处。新解释器不能继承这些目录/钩子。所选 setuptools wheel 自身的 distutils-precedence.pth 与 Conda 候选一致（SHA `2638ce9e2500e572a5e0de7faed6661eb569d1b696fcba07b0dd223da5f5d224`），其 import 并非无代码文本；只在私有路径内显式决定启用或禁用。应固定只读系统锚点、私有前缀、无用户 site、无母环境 PATH/PYTHONPATH/PYTHONHOME/LD_PRELOAD，禁止母环境 shebang、editable 与硬链。新 shebang 指向新解释器。上述是设计，非声称已建立环境。

按 wheel 内安装位置映射 /B，以 ELF 文件为数据直接解析 DT_NEEDED、RPATH/RUNPATH、版本需求/定义，与本机只读系统加载器缓存、允许的系统路径及 WSL 驱动比对，未调用 ldd 或装载 .so。**165 个 ELF**（81 个 wheel 对象、48 个系统 Python 解释器/扩展、36 个系统/驱动提供者），**598 条 NEEDED**。不假定已加载全局 Torch、也不指定私有搜索路径时，Mamba 和 causal 的两个扩展各有四项无可认证解析：libc10.so、libtorch_cpu.so、libtorch_python.so、libc10_cuda.so。显式把新前缀 torch/lib 和 11 个 NVIDIA 子目录作为唯一附加搜索目录，598/598 有候选，已解析的 VERNEED 均有对应 VERDEF 节点；这是版本节点查找，不是逐符号重定位或真正导入。[逐对象映射](native-map.csv)与[摘要](evidence/native-summary.json)。

静态外部路径仍有 6 项：5 个目录当前不存在，第 6 个虽存在，但没有这一对象所需的同名文件；两个 NVIDIA 库的 RUNPATH 含指向当前工作目录的空项。未来应固定可信私有工作目录，隔离搜索目录，将系统 libcuda.so 与私有 libcudart.so.11.0 区分。没有冻结并证明实际启动器/工作目录、后续 dlopen/JIT 路径和原生开发材料的全套静态方案前，不能把这张映射表解释为母环境隔离已经实现。动态加载、内核和数值均不在本轮权限中，也没有用动态未运行替代上述可指出的静态缺口。

## 6. 空间按阶段计算，不重复计算 2 GiB

原 WSL ext4 快照 **15,668,711,424 B（14.593 GiB）可用**，4096 B 分配粒度，/tmp 与 / 同设备。没有借用 Windows 盘或把宿主 VHD 可用量相加。安全线 H=5,368,709,120 B，未来 parity 预算 Q=2,147,483,648 B。[完整表含 A 对照/必要扩容](stage-budgets.csv)。以下增量均相对该快照；差额为模型值，不是实测安装结果。

| 阶段（wheel 方案） | 新增 B | 峰值/阶段后余量 B | 与 5 GiB 的关系 |
|---|---:|---:|---|
| 私有解释器、stdlib、libpython + 41 wheel 常驻载荷 | 6,326,665,216 | 9,342,046,208 | 尚未加通用开销 |
| 安装后常驻预算（含 256 MiB 开销；临时文件已退出的条件情形） | 6,595,100,672 | 9,073,610,752 | 余 3,704,901,632 |
| 安装峰值（常驻 + 最大展开 + 最大压缩暂存） | 9,141,710,848 | 6,527,000,576 | 余 1,158,291,456；若同时封存 Q 则**缺 989,192,192** |
| 未来 parity 峰值：有据确认两个安装临时项已退出才用 | 8,742,584,320 | 6,926,127,104 | 余 1,557,417,984 |
| 未来 parity 峰值：没有退出证据，保守仍并存 | 11,289,194,496 | 4,379,516,928 | **缺 989,192,192（0.921 GiB）** |

私有 Python 基础 I=37,089,280 B；41 wheel 合计 3,384,723,835 压缩 B（已经存在，不能重复计入新常驻），逐普通文件按 4 KiB 取整得 R=6,289,575,936 B；通用文件系统/目录/记录开销 O=268,435,456 B。最大单包展开 X=1,706,954,752 B，最大新压缩暂存 T=839,655,424 B（Torch 原文件 839,653,043 B，向上取整）。主假设：逐包暂存和处理，不镜像整个 wheelhouse、不并行解压、不在母环境中就地替换、不建新的持久 pip 缓存；建空前缀失败丢弃私有结果，不为母环境做旧包回滚。未执行或授权清理。**I+R+O+X+T** 是覆盖两个临时项可能并存的估计，不是测得的实际峰值或任意安装器的上界。Q 在一个阶段只算一次；未取得临时目录退出的读回凭据，本轮不承诺较低的 parity 结果。

如选完整 .deb 开发材料的候选路径，按索引常驻预算加 22,534,144 B，仍假设新制品逐个使用，单包最大暂存/展开由 Torch 主导。此时安装峰值 **9,164,244,992 B**，完成后常驻含 O **6,617,634,816 B**；未来 parity 的有条件/保守峰值分别 **8,765,118,464 / 11,311,728,640 B**。保守方案相对 5 GiB 安全线需额外 **1,011,726,336 B（0.942 GiB）**。当前已缓存的 .deb 不等于新开发包已下载。若新制品另存永久镜像、重复解压、备份或包体实际落盘高于索引估计，则还须加回相应占用。A 复用的安装峰值 12,771,146,938 B，在同一 F 仅剩 2,897,564,486 B；连 5 GiB 都差 2,471,144,634 B。上述不是批准扩容；无条件最低扩容量仍未知。

## 交付和停止

- `BLOCKED_DEPENDENCY`：41 份 Python wheel 已覆盖，但 Triton 的干净冷启动缺匹配的 Python 开发头文件；不能把已装 Wheel 元数据等同原生构建前提齐备。
- `BLOCKED_STORAGE`：保守并存/安装时守住双预留不满足；只看安装+5 GiB 或假定所有安装临时项已退出都会掩盖这一条件。
- `BLOCKED_EVIDENCE`：缺目标开发材料的可恢复来源；系统 .19 运行载荷与五份 .13 缓存归档必须区分；外部/工作目录搜索与部署退出证据仍是静态隔离与空间结论的条件。不能颁发 `READY_FOR_INSTALL_REVIEW`。

[脱敏只读命令和审计 stdin](audit-commands.txt)；[原机 stdout](evidence/static-stdout.jsonl) 各行为 Ubuntu/Conda、闭包、JIT 静态前提、开发头文件、setuptools 归档、外部路径、阶段预算。归档输出另列所需字段（非目标损坏候选名隐去），原生完整路径表以 CSV 保存；环境私有路径用别名，未公开凭据。各交付文件的固定摘要见 [SHA256SUMS](SHA256SUMS)。本轮到此停止，等待独立验收；不安装、不换环境、不复跑实验、不合并 PR。
