# LM-003A｜原 WSL 上的最小官方 Mamba-2 环境：安装准备静态审查

**结论：`BLOCKED`。** 最小环境 B 把估计峰值从 A 的 **11.89 GiB** 降至 **8.51 GiB**；按同一时点计算，B 安装峰值后约有 **6.11 GiB**，较 5 GiB 安全线多 **1.11 GiB**。这说明 B 有空间优势，**不能证明现在能零下载安装**。若另给未来 parity 留 2 GiB，B 仍差约 **0.895 GiB**。完整制品与来源、隔离路径尚未通过，原机于补核前离线。**运行时兼容性 `NOT_RUN`；LM-003 parity `NOT_RUN`。**

## 1. 授权、复用、时间与停止点

依据 [#26](https://github.com/xinnan369/sdr-mamba/issues/26)，对原科研机做一次只读静态审查。复用 [#25 固定报告](https://github.com/xinnan369/sdr-mamba/blob/8358ad7b11b933ee8cf95724a81d8e82181ba83d/reports/WB-TA-003/REPORT.md) 和 [#23 固定账本](https://github.com/xinnan369/sdr-mamba/blob/5783db861244e0fdf5ecc4cf8b235fea2a045f48/reports/LM-003/download_manifest.json)，不重复原工作树历史审计、四个已核定大 wheel 的整包哈希或实验。新增结果来自 WSL2 Ubuntu 22.04 x86-64，**2026-12-23 北京时间 14:08:26–14:10:28**（UTC 06:08:26–06:10:28）。初检正常退出。复核归档边界时原 Windows 客户端已离线，指定原机重连返回 `offline`；未以云端替代。以下把回读不完整的项标未知，而非推算成通过。

未下载、安装/升级、建立/克隆环境、执行 wheel 或验证入口、调用 GPU、清理或迁移数据、修改母环境/原稿/历史 checkpoint，未重启 LM-004/005。仅编写审查材料，无安装或验收许可。

## 2. 入口、配置、导入链与排除依据

在原 WSL 挂载的既有仓库里直接 `git cat-file blob <SHA>:<path>` 读 [#18](https://github.com/xinnan369/sdr-mamba/pull/18) 的 **`6283780aceb13589274adb24c7b3758f6ff21c25`**；未 checkout，不运行脚本。配置写在 `lm003.py`、入口及协议里，不另造 YAML。各路径与摘要如下。

| 冻结文件 | B | Git blob | SHA-256 |
|---|---:|---|---|
| `scripts/run_lm003_parity.py` | 5660 | `912f974047303cb6dd1edcec5c5b86ca533cbf37` | `d7d09d7acd7873468197ed9686787769544c1a6e8a8cfeda7c4375b0c6ac00bd` |
| `src/sdr_mamba/lm002.py` | 5885 | `d07d6802526f378a3dd9e6453cd6bfb2937d0e3b` | `4f28bf67813ae9ab47f705ada3b9b0032a879602cb8ffee48f7789c97df2704a` |
| `src/sdr_mamba/lm003.py` | 5823 | `520968ec0eb6aee2def509c93266dfcea5122709` | `0723e039830734f48e1ed49bfb885af3ad3f6df5e31129d509b14fe7aca0a9f6` |
| `src/sdr_mamba/__init__.py` | 55 | `83ec7f9771285d25f1564a5f6874ac9a58b3947b` | `06eeda3ec9008bbc6be1b95eba7e58007aa650fd8e91243753267834bebd6d35` |
| `reports/LM-003/PARITY_PROTOCOL.md` | 4279 | `d06488bcf223ddd70bf262fd5f16e92ffc977547` | `78434a43a7e881b6fe8735a1ff4a0634c6585d1105cb721842d1ddbf82851d7e` |

- `scripts/run_lm003_parity.py` 直接用 `argparse`、`importlib.metadata`、`json`、`pathlib`、`sys`、`time`、Torch、`sdr_mamba.lm002 / lm003`，经授权门后加载官方 `Mamba2` 与 `causal_conv1d_fn`。私有两个模块只直接依赖 `math`、`itertools` 和 Torch；本地包 `__init__` 没有导入。程序检查 Python **3.10 major/minor**（不是必须 3.10.16）、Torch 2.3.1+cu118 / CUDA 11.8 / C++ ABI=0、Mamba 2.2.4、Triton 2.3.1、causal 1.4.0。#26 另要求 setuptools ≥61。
- 协议不动：batch=2、width/inner=32/64、4 heads、d_state=16、卷积 4、chunk=32；FP32/BF16 × fused/non-fused × 42/123 × 长度 1/3/8/11 × groups 1/2 × 两种 norm/gate 顺序 × 两种 D，**256** 个组合。仍比较输出、输入与参数 VJP；原容差、8 GiB 启动门、6 GiB reserved 上限、1,800 秒、TF32 关闭保持原样。零训练、零数据、无优化器。此处是读取协议，不是运行成绩。
- 只读 AST 沿内部 import 扫到 Mamba 30 个、causal 2 个源模块。官方 `mamba_ssm/__init__.py` 还导入 `selective_scan_interface`、`mamba_simple`、`mamba2`、`mixer_seq_simple`。`mamba2.py` 加载 Torch、einops、Hugging Face Hub、gated layer norm、分布式辅助和 `ssd_combined`；`ssd_combined` 引入 Triton、packaging；`utils/hf.py` 加载 Transformers。故不能仅凭外部入口只有 Torch 就删除 Transformers、Hub 及其声明依赖。causal 在上游是可选 extra/保护导入，在本协议是**必需**；两条路径均不得以 fallback 代替。
- `flash_attn` 位于保护导入；训练/模型下载、AdamW、图像数据、torchvision/torchaudio、Ultralytics editable、pytest/文档/开发 extras、原 2.2.2 的 smoke 与 LM-004/005 不属于这份验证。Torch 的 Windows MKL marker 不生效。B 不从母环境复制这些包，也不移除正式测试或修改其 import。AST 是可达路径线索；不保证捕获运行期所有动态 import。

## 3. Python 来源、平台与 2 个 mutex

- 母环境 A 仍是 `mamba-ssm` / Python 3.10.16；22 条精确 Conda 记录中 20 个有解包目录，两个常规缓存中未定位 `_libgcc_mutex-0.1-main` 和 `_openmp_mutex-5.1-1_gnu` 的精确记录/归档。即使元包无大载荷，也不能把它们作为精确 Conda clone 中可随意删除的项。缺件位置受搜索范围限制，非全机不存在。
- B 的不同点是从**同一 WSL 自己的 Ubuntu CPython 3.10.12**设计独立前缀，不从 Conda 克隆，也不沿用其求解器记录，故这两个 Conda 选择元包不是 B 的 Python 包依赖。这并未豁免实际 `libgcc_s`、OpenMP、glibc 等 ABI/SONAME 的来源和解析。系统 Python 可执行文件 SHA-256 `badbe6a9bedb0a7c3ac0effa50119a7b55c20437fb921c67f871052f5d6467b9`；stdlib `os.py` 为 `70e420e105d021d5ba2ec4d8a9b2131561db6d93e800e8580ddeb86cbd6959c3`。解释器直接需要 `libm.so.6, libexpat.so.1, libz.so.1, libc.so.6`。
- `dpkg-query` 显示 `python3.10`、`python3.10-minimal`、`libpython3.10-minimal`、`libpython3.10-stdlib`、`libpython3.10` 均为 **3.10.12-1~22.04.19 / amd64**。APT 缓存按包名各见一个 `.deb`；尚未确认文件内部精确版本和归档 SHA，不把这五份记为已认证制品。系统有 `venv` 模块，但无 `ensurepip`、未装 `python3.10-venv` / 系统 pip，无 `/usr/share/python-wheels` 候选。B 只考虑经审查的离线 pip wheel（25.0.1）进行独立启动，不依赖母环境 pip。
- `/usr/lib/python3.10` 有两个外指软链接：`/etc/python3.10/sitecustomize.py` 和系统 `libpython3.10.so.1.0`。新位置必须显式审查/绑定系统来源，不能假设复制解释器就可重定位。上游 wheel 的 Python、glibc 与 C++ ABI 口径见 #25（glibc 2.35、cp310、旧 ABI）。

## 4. 离线闭包、来源与可恢复性：逐项清单

用隔离系统 Python 的标准库读 ZIP/METADATA、`*.dist-info`、标记和约束；无 extras 被激活（causal 已作为单独根）。Torch、Mamba、Triton、causal、setuptools 五根沿本次元数据列出 **至少 40 个运行分发**，另有部署用 pip。Torch 的 Linux x86-64 且 Python<3.12 分支固定 Triton 2.3.1 和下表 11 个 cu11 用户态包；Transformers 4.43.3 需要 `safetensors>=0.4.1`、`tokenizers>=0.19,<0.20` 等，Hub 再引入 requests/tqdm/fsspec 等。没有把所有母环境包当硬要求。

**审计自身的限制：** 初检读取 setuptools 解包目录时命中内嵌的 `packaging 24.2` 元数据，产生“setuptools=24.2”的伪冲突。该行不作为结论：#25 已核实外层为 **setuptools 75.8.2、Python ≥3.9、503/503 payload**，本地 `info/index.json` SHA 为 `f98192f17eb1b4a590c1acef348e6cced51f6386be20dd93f843a0460acdfbf5`。仍须定址读取外层自己的 `setuptools-75.8.2.dist-info/METADATA` 后重算完整传递闭包；不得用错误元数据称其已闭合。`ensurepip` 中的 65.5.0 备选也是 ≥61，但未完成来源复核。

**证据类型及未来恢复方式：** `F`=#23/#25 已核正式整包；仅 Triton 有 PyPI 发布摘要，Mamba 为本地哈希，不能当发布方认证。`I`=本机 pip HTTP 缓存所读字节与本机留存索引中指向 `files.pythonhosted.org` 的对应 SHA 一致，可按摘要取回，非实时查询/签名。`Z`=本机缓存里看见相符的 wheel 元数据和载荷，但现存摘要只覆盖扫描器界定的 ZIP **字节段**；若有前导目录项，不能当整包哈希。`C`=核过的 Conda 解包目录，列 `paths.json` 哈希，非原归档。`M`=只有已装 METADATA 的 SHA 与占用估算，非 wheel SHA。`Z` 行的压缩字节也仅指段而非可信整包。41 行为 F 4 行、I 17 行、Z 17 行、C 1 行、M 2 行；其中 pip 是部署工具。所有行按本机具体版本，不表示科学协议强制每个传递依赖精确钉死。

| 分发（固定版本） | 证据 | 原包或段 B | B 落盘估值 B | SHA-256（对象见证据类型） |
|---|---|---:|---:|---|
| causal-conv1d 1.4.0 | F | 103832060 | 178860032 | `a2433764743bfe4eac6630671ce7dfc7c18c006ff8c1e16359edf6df0a585c8e` |
| certifi 2025.1.31 | I | 166393 | 335872 | `ca78db4565a652026a4db2bcdf68f2fb589ea80d0be70e03929ed730746b84fe` |
| charset-normalizer 3.4.1 | Z | 146009 | 516096 | `d107b63da594796d7c5dbcf861580489b706f581fa617d92541eb4f2de34a261` |
| einops 0.8.1 | I | 64359 | 290816 | `919387eb55330f5757c6bea9165c5ff5cfe63a642682ea788a6d472576d81737` |
| filelock 3.18.0 | I | 16215 | 77824 | `c401f4f8377c4464e6db25fff06205fd89bdd83b65eb0488ed1b160f780e21de` |
| fsspec 2025.3.0 | I | 193615 | 835584 | `efb87af3efa9103f94ca91a7f8cb7a4df91af9f74fc106c9c7ea0efd7277c1b3` |
| huggingface-hub 0.29.3 | I | 468997 | 2187264 | `0b25710932ac649c08cdbefa6c6ccb8e88eef82927cacdb048efb726429453aa` |
| idna 3.10 | I | 70442 | 385024 | `946d195a0d259cbba61165e88e65941f16e9b36ea6ddb97f00452bae8b1287d3` |
| jinja2 3.1.6 | I | 134899 | 565248 | `85ece4451f492d0c13c5dd7c13a64681a86afae63a5f347908daf103ce6d2f67` |
| mamba-ssm 2.2.4 | F | 342774562 | 470216704 | `59259026687cef242c381d8eea7441e10a470cd6812501ad11bf345a7826b9ac` |
| markupsafe 3.0.2 | Z | 20768 | 90112 | `112d1e412089b3ab50e09e03c2e3780b3e659a8d20e2b1fc16f8f4dc94a71412` |
| mpmath 1.3.0 | I | 536198 | 2142208 | `a0b2b9fe80bbcd81a6647ff13108738cfb482d481d826cc0e02f5b35e5c88d2c` |
| networkx 3.4.2 | I | 1723263 | 7655424 | `df5d4365b724cf81b8c6a7312509d0c22386097011ad1abe274afd5e9d3bbc5f` |
| ninja 1.11.1.3 | Z | 422702 | 1150976 | `2385e3efb8740029e7c62c60c4f67d90ff7f5a87f569da663b6a1e61f13ceab1` |
| numpy 2.2.4 | Z | 16416911 | 58744832 | `e811389c18da52298758ac33449dfcb3c95bb66b2b5084cc744b45066eff1f7f` |
| nvidia-cublas-cu11 11.11.3.6 | Z | 417870460 | 670547968 | `60252822adea5d0b10cd990a7dc7bedf7435f30ae40083c7a624a85a43225abc` |
| nvidia-cuda-cupti-cu11 11.8.87 | Z | 13093662 | 41750528 | `4191a17913a706b5098681280cd089cd7d8d3df209a6f5cb79384974a96d24f2` |
| nvidia-cuda-nvrtc-cu11 11.8.89 | Z | 23173745 | 62365696 | `a8d02f3cba345be56b1ffc3e74d8f61f02bb758dd31b0f20e12277a5a244f756` |
| nvidia-cuda-runtime-cu11 11.8.89 | Z | 875592 | 4767744 | `92d04069a987e1fbc9213f8376d265df0f7bb42617d44f5eda1f496acea7f2d1` |
| nvidia-cudnn-cu11 8.7.0.84 | Z | 728455279 | 1189425152 | `b3e062498fbbb1c1930435a6a454c1b41c903e1e65b7063bd2b4021e8285408e` |
| nvidia-cufft-cu11 10.9.0.58 | Z | 168405419 | 280920064 | `e21037259995243cc370dd63c430d77ae9280bedb68d5b5a18226bfc92e5d748` |
| nvidia-curand-cu11 10.3.0.86 | Z | 58124497 | 103542784 | `cd4cffbf78bb06580206b4814d5dc696d1161c902aae37b2bba00056832379e6` |
| nvidia-cusolver-cu11 11.4.1.48 | Z | 128246438 | 491126784 | `ea9fb1ad8c644ca9ed55af13cc39af3b7ba4c3eb5aef18471fe1fe77d94383cb` |
| nvidia-cusparse-cu11 11.7.5.86 | Z | 204126227 | 280317952 | `8d7cf1628fd8d462b5d2ba6678fae34733a48ecb80495b9c68672ec6a6dde5ef` |
| nvidia-nccl-cu11 2.20.5 | Z | 142898041 | 186142720 | `3619e25dfb0c8f4c554561c3459ee7dfe1250eed05e9aa4d147a75c45cc6ae0d` |
| nvidia-nvtx-cu11 11.8.86 | Z | 99130 | 483328 | `979f5b2aef5da164c5c53c64c85c3dfa61b8b4704f4f963bb568bf98fa8472e8` |
| packaging 24.2 | I | 65451 | 286720 | `09abb1bccd265c01f4a3aa3f7a7db064b36514d2cba19a2f694fe6150451a759` |
| pip 25.0.1（仅部署） | I | 1841526 | 6725632 | `c46efd13b6aa8279f33f2864459c8ce587ea6a1a59ee20de055868d8f7688f7f` |
| pyyaml 6.0.2 | Z | 751073 | 2662400 | `fccd93c93660785b87f0d155b2c8a94c4e1b5585d3ac8936165412273e192b83` |
| regex 2024.11.6 | Z | 781610 | 3022848 | `70d1372dd5aff2a1e1b19ab06e40d370fb2e81173621952902d093499db402f0` |
| requests 2.32.3 | I | 64928 | 266240 | `70761cfe03c773ceb22aa2f671b4757976145175cdfca038c02654d061d6dcc6` |
| safetensors 0.5.3 | M | 未知 | 1261568 | `fe7d581363ed20b204701623da8f90dd8a3b9995e9a9290b616788d80356adbf` |
| setuptools 75.8.2 | C | 未知 | 5963776 | `6f8e0c4d5e1f8206cd6a293184c9a54f12e97456521cad7b922cdae2d57a6522` |
| sympy 1.13.3 | I | 6189483 | 29609984 | `54612cf55a62755ee71824ce692986f23c88ffa77207b30c1368eda4a7060f73` |
| tokenizers 0.19.1 | M | 未知 | 12181504 | `ac202083d0c0fd9b044f11f387f773d213de44a4efa23f66f6450d65ed78bf17` |
| torch 2.3.1+cu118 | F | 839653043 | 1706954752 | `fb4c9249b29f58e066ef1d259410de49a2c23c8727883f69065f61244bb780b9` |
| tqdm 4.67.1 | I | 78540 | 331776 | `26445eca388f82e72884e0d580d5464cd801a3ea01e63e5601bdff9ba6a48de2` |
| transformers 4.43.3 | I | 9412385 | 45703168 | `6552beada5d826c25ff9b79139d237ab9050c6ea96b73d7fd2f8a8ba23ee76a4` |
| triton 2.3.1 | F | 168055249 | 439156736 | `3c84595cbe5e546b1b290d2a58b1494df5a2ef066dd890655e5b8a8a92205c33` |
| typing-extensions 4.12.2 | I | 37438 | 163840 | `04e5ca0351e0f3f85c6853954072df659d0d13fac324d0072316b67d7794700d` |
| urllib3 2.3.0 | I | 128369 | 516096 | `1cee9ad369867bfdbbb48b7dd50374c0967a0bb7710050facf0dd6911440e3df` |

对 `safetensors 0.5.3`、`tokenizers 0.19.1`，候选搜索没有给出通过的、可复原的 cp310/Linux wheel。但标签判别未完整展开 wheel 的点分复合平台标签（如 `manylinux_2_17_x86_64.manylinux2014_x86_64`），所以**不是断言二者不在缓存里**。两份已装载荷估值 1,261,568/12,181,504 B 也不是下载量。扫过的范围：项目 wheelhouse 2、用户顶层 12、母环境 ensurepip 2、pip wheels 15、HTTP-v2 body 872、老 HTTP 101 个候选路径；读取本地索引识别 502 条目标版本相关摘要。未外查索引，未将查无证据视为不存在。

**最小缺件/下载量：** 缺两类 Rust wheel 的目标标签与可恢复制品证明、若干 `Z` 行的整包范围/来源、外层 setuptools 的闭包与离线投放方法、系统 `.deb` 精确恢复材料/路径证明。它们是**证据缺口，不是已证必须联网的包清单**。已核本地制品无需重下；全方案最少需下载的字节数**未知，不填 0**。在原机恢复前不建议下任何包。

## 5. 同快照 A/B/C 空间预算（字节；1 GiB = 2³⁰ B）

使用结束快照 ext4 `F=15,697,965,056 B`（14.620 GiB），`$HOME` 与 `/tmp` 共盘；开始为 15,697,960,960 B。`/mnt/d` 为 261,814,390,784 B、`/mnt/e` 为 250,460,241,920 B，均为 9p/DrvFs，不能把它们或 VHD 宿主容量加到 ext4。A、B 使用完全相同的 F、安全线 H=5,368,709,120 B、未来独立 parity 储备 P=2,147,483,648 B。

| 峰值项 | A（全克隆） | B（小前缀，估值） |
|---|---:|---:|
| 私有母环境副本 / 私有 Python+stdlib+libpython 预算 | 10,018,738,176 | 37,089,280 = 5,943,296 + 25,305,088 + 5,840,896 |
| 安装展开、落盘或逐包代理值 | 915,132,008 | 6,290,251,776（上表含 pip；ZIP 逐文件向上按 4 KiB 取整，两个 M 行用已装 RECORD、C 行用已核解包占用） |
| 顺序解压最多一项 | 470,142,546 | 1,706,954,752（Torch） |
| 顺序重命名/暂存最多一个压缩制品 | 0（A 沿用 #25 明示假设） | 839,653,043（冻结 Torch 整包） |
| 失败回滚暂存 | 1,098,698,752（旧三包） | 0（从空私有前缀装，失败丢弃新副本，不替换母环境；不是不需回滚方案） |
| 文件系统 / 安装记录开销预留 | 268,435,456 | 268,435,456 |
| **峰值新增** | **12,771,146,938（11.894 GiB）** | **9,142,384,307（8.515 GiB）** |
| **F−峰值** | **2,926,818,118（2.726 GiB）** | **6,555,580,749（6.105 GiB）** |
| 安装后相对 5 GiB 安全线 | **缺 2,441,891,002（2.274 GiB）** | **估计余 1,186,871,629（1.105 GiB）** |
| 另留 2 GiB parity，再对 5 GiB 线 | 缺 4,589,374,650（4.274 GiB） | 估计缺 960,612,019（0.895 GiB） |

`峰值 = 私有前缀基础 + 新包落盘 + 最大解压 + 最大制品暂存 + 回滚 + 开销`。B 不复用母环境 hardlink，不启用源码构建、不并发解压、不计预支删除，计划禁用额外持久 pip 缓存和批量 pyc。共同目录的重复路径可保守重复计入。初检把 Torch ZIP 文件前导目录项漏掉，压缩暂存原报 839,652,975 B；本表用 #25 已核**整包** 839,653,043 B 校正 +68 B。未知的新增包/实际安装器额外暂存不可当 0，以上是有条件估算，不是安装测量或上限证明。

**C 的边界：** 若把新前缀和全部临时目录放在同一专用 Linux 文件系统，源制品仍从原机只读位置提供，则 A 安装至少需 **18,139,856,058 B（16.894 GiB）** 可用，另留 parity 时 **20,287,339,706 B（18.894 GiB）**。B 在现有清单下分别估计 **14,511,093,427 B（13.515 GiB）** / **16,658,577,075 B（15.515 GiB）**。按当前快照，仅安装未见 B 容量短缺（不是保证无需扩容）；若另留 parity，差 960,612,019 B。B 的**无条件最低扩容量未知**，必须在闭包和实际搭建手段确定后重算。没有扩容、迁移或把 DrvFs 当合格目标。

## 6. 隔离、回滚、风险及验收线

1. 将来只在明确授权下建立新的 Linux/ext4 前缀和专用 `TMPDIR`、pip/Triton/JIT 缓存。固定来自系统 CPython 的版本、stdlib、共享库及来源；先核 `.deb`、外指 symlink 和实际 `sitecustomize.py`。所有入口使用新解释器和固定源码 SHA；不在母环境中安装/卸载/修复，不复制 editable。
2. 使用可恢复的只读 wheelhouse/缓存；先核完整字节和目标标签，再逐个暂存。无在线索引、隐式依赖下载、sdist 或回退编译。原机恢复时先核 setuptools 外层元数据、两个复合标签、`Z` 档案的完整 SHA/来源，列全新前缀文件和 ABI 清单；任何未知先止步。
3. 清理部署进程继承的 `PYTHONPATH`、`PYTHONHOME`、母环境 `PATH`、`LD_LIBRARY_PATH`、`LD_PRELOAD`，禁用户 site；repo 源码仅使用 #18 固定对象。`.pth`、editable、shebang、软链接允许列表以新前缀/核准的系统锚点为界。母环境原有 Ultralytics editable 和 `distutils-precedence.pth` 各含可执行 import，不能照抄；`torchrun` 等旧脚本的绝对 shebang 不能直接复制。官方 setuptools 的 `.pth` 只能在确认引用新前缀后纳入。
4. #25 的三份 ELF（Mamba selective_scan、causal_conv1d_cuda、Triton libtriton）为 ELF64 x86-64；Mamba/causal 的 RUNPATH 含构建机路径，不能借母环境补库。应把表中 11 个 cu11 wheel 的用户态库和新前缀 Torch `libc10`、`libtorch*`、`libcudart.so.11.0` 与 OS 动态加载器、glibc、Windows→WSL 提供的 `libcuda` 驱动分开。B **尚未**证明每个原生对象的传递 SONAME/RUNPATH 最终落在允许路径上。产物可见/静态标签匹配与真正运行成功不同。
5. 失败停止并保留只读输入摘要和审查输出；可撤销的仅是新前缀和私有临时目录，须先核规范路径与所有权，再按单独授权处理。禁止清原缓存/旧环境/历史 checkpoint。动态导入、JIT、fused/non-fused、BF16、VJP、GPU 内存/时间和数值误差都留到未来单独授权；本次没有 GPU 查询或替代性 smoke。

## 7. 脱敏命令与原始输出摘录

原机只读命令/接口：`git -C $REPO cat-file blob <#18-SHA>:<path>`；`wsl -d Ubuntu-22.04 --exec /usr/bin/python3 -I -B -S -`；`dpkg-query -W`、`readelf -d /usr/bin/python3.10`、`findmnt -T`、`du -sx --count-links -B1`、`statvfs`。隔离系统解释器只解析源文本 AST、ZIP central directory、METADATA/RECORD、PEP 508 的实际 marker 子集和本地缓存的索引响应；不执行目标包。私有盘符/用户路径未公开。以下逐行摘自首轮 stdout；预算和 setuptools 错误行的保留/校正如上。

```text
utc undefined
wsl ["Ubuntu-22.04","x86_64","3.10.12","True"]
fs0 [15697960960,4096]
repo ["scripts/run_lm003_parity.py",5660,"912f974047303cb6dd1edcec5c5b86ca533cbf37","d7d09d7acd7873468197ed9686787769544c1a6e8a8cfeda7c4375b0c6ac00bd",["argparse","importlib.metadata","json","mamba_ssm.modules.mamba2","pathlib","sdr_mamba.lm002","sdr_mamba.lm003","sys","time","torch"]]
coverage {"missing":["safetensors","tokenizers"],"unknown":[],"metadata_diff":[],"total_alloc":6290251776,"max_expand":1706954752,"max_raw":839652975,"pip_added_for_bootstrap":true,"other":[]}
end "2026-12-23T06:10:28.444374+00:00"
```

**判定矩阵：** A 容量失败且两个 mutex 精确来源未获证；B 安装容量估计通过、另留 parity 不足，完整离线闭包 / 来源 / 原生隔离未获证；C 仅有条件容量规格，无实施。故不放行。等待独立验收；报告建议路径 `reports/LM-003A/REPORT.md`。
