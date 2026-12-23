# WB-TA-003｜官方 Mamba-2 隔离安装准备：原机静态审查

**判定：`BLOCKED`。** 两个指定 wheel 与 #23 账本一致，但原机 WSL 的 ext4 在保守安装峰值只剩 **2.74 GiB**，比既有 **5 GiB** 安全线少 **2.26 GiB**。而且，尚未证明能仅用本地材料完整重建、迁移并隔离母环境。**运行时兼容性 `NOT_RUN`；LM-003 parity `NOT_RUN`。** 本报告提交后停止，不是安装许可。

## 1. 范围、授权和证据链

- 任务：[Issue #24](https://github.com/xinnan369/sdr-mamba/issues/24)，承接 [#17](https://github.com/xinnan369/sdr-mamba/issues/17) 与 [#23](https://github.com/xinnan369/sdr-mamba/pull/23)。目标：Linux x86-64 / Python 3.10 / Torch 2.3.1+cu118 / Mamba 2.2.4 / Triton 2.3.1 / causal-conv1d 1.4.0 / setuptools ≥61。用户随后授权将**审查结果**上传本仓库供独立验收；仅提交此报告，不表示已验收。
- 复核在原科研主机 WSL2 Ubuntu 22.04 完成；2026-12-23 **13:19:42–13:20:02（北京时间）**，UTC 05:19:42–05:20:02。Windows 托管工作树由同一 WSL 挂载可见，并与原 WorkBuddy 稿件位置交叉核对。没有用云端环境代替原机。
- 审查没有下载、安装/升级、创建/克隆环境、清理缓存/磁盘、修改母环境或历史 checkpoint；没有导入/执行 wheel、调用 GPU 或运行实验。没有复跑 LM-003、重启 LM-004/005。新授权仅用于将本次报告提交至独立分支/草稿 PR，不触碰原工作树、原稿与 #23 分支。
- 冻结输入：[#23 机器账本](https://github.com/xinnan369/sdr-mamba/blob/5783db861244e0fdf5ecc4cf8b235fea2a045f48/reports/LM-003/download_manifest.json) 和[下载审计](https://github.com/xinnan369/sdr-mamba/blob/5783db861244e0fdf5ecc4cf8b235fea2a045f48/reports/LM-003/DOWNLOAD_AUDIT.md)。账本所在提交 `5783db861244e0fdf5ecc4cf8b235fea2a045f48`；文件 Git blob `844e3db5969f9612a5c3bbfebb196004a57d0301`，SHA-256 `4a2d4d350e54a68696a8b5797575f80fb3cf26360797ecced1b2b0c7daa0b7c7`。

### 先找已有成果（新报告提交前的快照）

| 已核对范围 | 结果 |
|---|---|
| 原仓库工作树 | `codex/lm-005`，本地 HEAD 与远端跟踪 ref 均为 `88733122c88de16ffec224cd07a26d0fa6035b9c`；干净。 |
| 原下载审计工作树 | `codex/lm-003-download-audit`，本地 / 远端跟踪 / GitHub #23 head 均为 `5783db861244e0fdf5ecc4cf8b235fea2a045f48`；干净。#23 base `codex/lm-003` 为 `6283780aceb13589274adb24c7b3758f6ff21c25`；原 PR 未合并。 |
| 未推送/未提交成果 | 已登记两棵工作树均无该报告；本地分支相对现有远端跟踪 refs 没有仅在本地的提交；所有已知 refs 中没有 `reports/WB-TA-003/` 历史。转交前按任务编号检索也未见专属 PR。以上不等于搜过整机每个目录。 |
| 原始草稿 | 在独立的 `$WORKBUDDY_HANDOFF/reports/WB-TA-003/` 找到 12 月 20 日原稿及六个附件。未覆盖、移动、原样上传这些文件。历史烟测针对 **2.2.2**，不是 2.2.4 运行验证或 LM-003 parity。 |

历史原件的 SHA-256（凭据可供原机验收；别名不含用户目录或机器标识）：

| `$WORKBUDDY_HANDOFF/reports/WB-TA-003/` 内文件 | SHA-256 |
|---|---|
| `REPORT.md`（16,473 B） | `bd3d4c16d499fab6edcd4385ca15b83806aef4c6cca8c08a46b460771bc3e209` |
| `dependency_inventory.csv` | `fe1e4856db367b4b3190e13761f2eef20ed4030bc9c4dcacddaa26b3590acf96` |
| `compatibility_matrix.csv` | `aeb5c08d1635a82923eea0073b53949502160b6f63183907f821dc9c1de58bd5` |
| `storage_budget.md` | `4d11c8b7ccc4e375b7bbd4cd3183b5b1782ad1751ba8241eade802d04e47ce3a` |
| `installation_plan.md` | `d5c94354dd3863759566bece8c9f8b4824a573e79a16e3953c4b188e98bdbcbc` |
| `rollback_plan.md` | `20f22393b464add0c99a522131466151aea30daf82913c13a58f45dc85d88576` |
| `preflight_checklist.json` | `0afe2e70c86fd3651751a7f17f33f9a7404c95644f999747f2e0c0d8040fe2a4` |

## 2. 离线制品、摘要性质与依赖

两个必核 wheel 已从同一 WSL 的 `$HOME/lm003-wheelhouse/` 重读，按字节流做 SHA-256，读取 ZIP `WHEEL` / `METADATA` 并检验 CRC；没有释放文件到磁盘、导入包或加载 `.so`。压缩大小合计 **510,829,811 B**。

| 制品与来源 | 本地字节 / ZIP 项展开总字节 | SHA-256 与证明边界 |
|---|---:|---|
| `mamba_ssm-2.2.4+cu11torch2.3cxx11abiFALSE-cp310-cp310-linux_x86_64.whl`；#23 记录的官方 GitHub release asset `211646765` | 342,774,562 / 470,142,546 | `59259026687cef242c381d8eea7441e10a470cd6812501ad11bf345a7826b9ac`。与账本中的**本地**摘要一致；发布方未提供摘要，不宣称签名或上游哈希认证。 |
| `triton-2.3.1-cp310-cp310-manylinux_2_17_x86_64.manylinux2014_x86_64.whl`；#23 记录的本地 TUNA 镜像缓存 | 168,055,249 / 439,025,686 | `3c84595cbe5e546b1b290d2a58b1494df5a2ef066dd890655e5b8a8a92205c33`。与 #23 所记 **PyPI 发布摘要**一致；未重新下载。 |
| 本地 Torch 2.3.1+cu118 cp310 wheel | 839,653,043 / 1,678,608,505 | `fb4c9249b29f58e066ef1d259410de49a2c23c8727883f69065f61244bb780b9`，本地复核。 |
| 本地 causal-conv1d 1.4.0+cu118torch2.3cxx11abiFALSE cp310 wheel | 103,832,060 / 178,827,761 | `a2433764743bfe4eac6630671ce7dfc7c18c006ff8c1e16359edf6df0a585c8e`，本地复核，与原稿记录的已装包来源摘要一致。 |

官方 Mamba wheel 内三处冻结源码的 SHA-256 与 #23 一致：

```text
mamba_ssm/modules/mamba2.py             605e4439ff0baec8d8acaf4a191d9f0570eea9900065a065909124c472b08707
mamba_ssm/ops/triton/ssd_combined.py    3717ba118605d9a5c9271d9195e2168c55b82242adcd46b143d3d9918f7c72ba
mamba_ssm/ops/triton/layernorm_gated.py eb6252e247b90f1c8a75946efbc1a221e0c4da701b6757ddae49f3495cf7a42f
```

| 必要性 | 母环境及可用本地材料 | 结论 |
|---|---|---|
| Python / Torch | 3.10.16；Torch `2.3.1+cu118`，CMake 标志 `-D_GLIBCXX_USE_CXX11_ABI=0` | 目标小版本/ABI 静态相符；不可借用母环境的执行路径。 |
| Mamba / Triton | 已装 2.2.2 / 3.5.0，目标 2.2.4 / 2.3.1；上述两个目标包均存在 | 现存 Triton 违反 Torch 在 Linux x86-64 / Python <3.12 的 `triton==2.3.1` 钉死约束。只允许在将来独立前缀内按目标替换，不是现在已修好。 |
| Mamba 的其他直接项 | Torch、ninja 1.11.1.3、einops 0.8.1、transformers 4.43.3、packaging 24.2、setuptools ≥61 | 前五项的母环境元数据存在。setuptools 当前 **58.0.0 不满足**。 |
| setuptools 离线候选 | conda-forge noarch `setuptools-75.8.2-pyhff2d567_0`，要求 Python ≥3.9；已解包缓存的 **503/503** 个 payload 与本地 `info/paths.json` 一致，无漏项 | 元数据 `index.json` SHA-256 `f98192f17eb1b4a590c1acef348e6cced51f6386be20dd93f843a0460acdfbf5`、`paths.json` `6f8e0c4d5e1f8206cd6a293184c9a54f12e97456521cad7b922cdae2d57a6522`。这不是对缺失的原始 `.conda` 压缩包的独立核验。母环境 `ensurepip/_bundled` 另有 `65.5.0` wheel；未单独哈希认证，不用它把闭包标为通过。 |
| Triton / causal-conv1d | Triton 需要 `filelock`（母环境 3.18.0）。causal 对 Mamba 为可选 extra（≥1.2.0），对本任务 **必选 1.4.0**；causal 本身需 Torch、packaging、ninja | 有匹配 wheel；接口静态存在不等于前向/梯度可用。测试/开发 extras 不列入必装。 |
| Torch 的传递项 | filelock、typing-extensions ≥4.8.0、sympy、networkx、jinja2、fsspec。Linux x86-64 还固定 cu11：nvrtc/runtime 11.8.89、cupti 11.8.87、cudnn 8.7.0.84、cublas 11.11.3.6、cufft 10.9.0.58、curand 10.3.0.86、cusolver 11.4.1.48、cusparse 11.7.5.86、nccl 2.20.5、nvtx 11.8.86。Windows-only MKL marker 在本机不生效。 | 母环境有包不等于完整隔离前缀能从已核验缓存恢复；尚未完成逐 marker 递归闭包和每项来源核验。 |

**可重建性缺口。** 母环境 22 条 conda 精确记录，在本次核对的两个常规缓存根目录中找到 20 个精确解包目录，未找到 `_libgcc_mutex-0.1-main`、`_openmp_mutex-5.1-1_gnu` 的精确目录/归档；这些位置未找到 22 条记录对应的原压缩包。两项虽是 mutex 元包，缺精确来源仍不能宣称离线 clone 已获证。不据此断言全机无副本。递归 marker 扫描因**隔离的系统审计解释器**不能导入 `packaging` 而未完成；目标母环境元数据中 `packaging=24.2`，不可误报成目标缺此包。未联网/改环境来补审计。

## 3. ABI、CUDA 与原生扩展：能说明什么

原机 `x86_64`、glibc 2.35；Python `cp310`，Torch **cu118、旧 C++ ABI (0)**。Mamba 与 causal wheel 的标签和 ABI 标记与该组合一致；Triton `manylinux_2_17_x86_64`/`manylinux2014_x86_64` 满足主机 glibc 下限。已直接读 ELF64 小端 `e_machine=62`、动态段和所需库名，对照母环境/系统的库候选文件，未使用 `ldd`、`dlopen` 或扩展导入。

| 原生对象 | 字节 | 直接依赖和风险 |
|---|---:|---|
| Mamba `selective_scan_cuda…so` | 469,660,224 | 需要 `libc10.so`、`libtorch_cpu.so`、`libtorch_python.so`、`libcudart.so.11.0`、`libc10_cuda.so`、`libstdc++.so.6`、`libgcc_s.so.1`、`libc.so.6`。RUNPATH 含构建机 Python 3.10.15 路径。 |
| causal `causal_conv1d_cuda…so` | 178,811,448 | 同上；RUNPATH 含构建机 Python 3.10.14 路径。 |
| Triton `triton/_C/libtriton.so` | 356,418,800 | z、rt、dl、pthread、stdc++、m、gcc_s、c、ELF loader；无上述 RUNPATH。wheel 含 `triton/third_party/cuda/bin/ptxas`。 |

这三个对象的直接 `DT_NEEDED` **按文件名**均有候选；不证明新前缀的载入顺序、传递符号/版本解析、JIT、GPU 前后向或 parity。Mamba 发行名的 `cu11` 也不能单独证明 cu118 可运行。构建机路径不是允许从母环境借库的理由。没有将历史 2.2.2 的 smoke 或原稿的设备查询作为本次运行证据。

## 4. 空间：同一文件系统上的峰值，而非安装净增量

WSL `ext4` 总计 269,427,478,528 B。`$HOME`、母环境、wheelhouse、`/tmp` 共用该盘。开始可用 **15,721,975,808 B**，结束 **15,713,595,392 B**（14.63 GiB，以保守的结束值做预算）。母环境按实际分配、重复硬链接也计入副本的口径为 **10,018,738,176 B**（9.33 GiB）；对应 apparent size **9,910,523,276 B**。1 GiB = 2³⁰ B。

| 峰值预算分项（B） | 数值 | 假设 |
|---|---:|---|
| C：独立母环境副本 | 10,018,738,176 | 不借共享 hardlink 节省空间；不删母环境。 |
| U：三项新包展开/落地 | 915,132,008 | 470,142,546 + 439,025,686 + 5,963,776；不把旧包卸载释放的空间预支。 |
| T：顺序替换时最大一项临时解压 | 470,142,546 | 顺序、无并发解压，无 wheel 再复制；若实施不同，重算预算。 |
| R：三项旧包回滚/暂存 | 1,098,698,752 | 按母环境三个 `RECORD` 对应文件逐项取 apparent 与分配字节的较大值：473,366,528 + 620,511,232 + 4,820,992，保守留存。 |
| F：文件系统与记录开销预留 | 268,435,456 | 256 MiB 额外储备，不假定缓存清理或压缩。 |
| **峰值新增 C+U+T+R+F** | **12,771,146,938** | **11.89 GiB**；按全量独立副本、以上顺序、无源码构建的预算估值，非安装实测。 |
| **峰值剩余 / 最低安全线** | **2,942,448,454 / 5,368,709,120** | 余 2.74 GiB，差 **2,426,260,666 B（2.26 GiB）**。 |

只评估安装时同一 ext4 至少需有 **18,139,856,058 B（16.89 GiB）** 可用；若另给未来 parity 保留 2 GiB，则至少 **20,287,339,706 B（18.89 GiB）**，距本次快照差 **4,573,744,314 B（4.26 GiB）**。parity 工作量不混入安装，也未获准执行。12 月 20 日原稿自身模型为 15,011 MiB 可用、含实验预留需 17,546 MiB，差 2,535 MiB；本次重算显式保留旧包备份、峰值临时项和开销，两种口径不混用，均未通过。

VHD 宿主盘虽有约 **269.49 GiB**，不等于 WSL 内可用空间。`/mnt/d`、`/mnt/e` 分别可用 **262,315,503,616 B（244.30 GiB）**、**250,460,241,920 B（233.26 GiB）**；均为 9p/DrvFs，未启用 Linux metadata。未经验证的权限、软链接、可执行位、文件大小写、共享库路径与回滚语义使它们**不能直接替代合格 ext4**。未迁移、扩容、清理或试写。

## 5. 安装前检查、隔离与回滚方案（均未执行）

1. **核准目标**：若后续重新审查，只接受专用、空的 Linux ext4 新前缀（如 `$HOME/lm003-isolated/<run-id>`）和独立临时/缓存目录；分别核对 canonical path、挂载点、容量与 5 GiB 安全线。优先提出专用 Linux 文件系统或增容，不把清理现有缓存、切换 DrvFs 当作既定动作。先补齐两个 conda 精确包记录/可审计的等效离线恢复方案、全依赖闭包与来源凭据。
2. **冻结输入和拒绝联网**：单独记录母环境显式 manifest、包元数据和文件基线，wheelhouse 仅读；核对所列 SHA/CRC 与受信账本。只允许已核验本地制品，不走索引、镜像、在线 resolver、sdist/源码编译；禁止隐式下载。只在实际逐项满足依赖后才可考虑跳过依赖自动解析。没有专门的安装授权则停止。
3. **隔离母环境**：未来若获准，只在新前缀用独立副本/明确的离线重定位途径，不在母环境安装、卸载或回填缓存；不使用跨前缀共享的可写 hardlink。检查软链接、shebang、conda 前缀占位和 `.pth`/editable 配置，禁止引用母环境/用户 site-packages。母环境确见 `__editable__.ultralytics-8.2.29.pth` 与 `distutils-precedence.pth` 各有一条可执行 import 行，不能仅凭静态行数宣称无泄漏。
4. **隔离解释器和动态库**：固定新解释器绝对路径与干净工作目录；禁用用户 site、外部 `PYTHONPATH`/`PYTHONHOME`、`LD_PRELOAD` 和母环境 `PATH`/`LD_LIBRARY_PATH`；临时文件、pip/Conda/Triton/PyTorch 缓存与 JIT 目录均归专用目录。区分允许的系统/WSL 驱动库和新前缀中的 Torch/CUDA 用户态库，检查 `.so` 的 RPATH/RUNPATH、软链接实指、所有包的 origin；不要通过导入顺序碰巧捡到旧库。源前缀残留或未授权写入即停。
5. **回滚**：保留只读母环境、原稿和历史 checkpoint；变更清单只允许本轮新前缀及专用缓存/临时目录。若任何验证失败，停止并记录证据；经单独批准，核对目录归属及规范绝对路径后才处理本轮私有副本，禁止递归碰原前缀/共享缓存。核对母环境基线未动、可独立进入，必要证据/日志单独保留。不把“删掉新目录”替代空间和干净来源的前置验证。
6. **分阶段授权**：重新满足证据清单后也最多给 `READY_FOR_INSTALL_REVIEW`，不是许可。安装、随后 import/smoke 和 LM-003 官方 parity 分开授权和记账；本轮均未做。不得以本任务重启其他研发线或合并 PR。

## 6. 原始见证（脱敏摘选）与六项判定

命令/访问面：原工作树使用只读 `git --no-optional-locks status --porcelain`、`git rev-parse HEAD` / 远端跟踪 ref、`git worktree list`、`git log --branches --not --remotes`、`git log --all -- reports/WB-TA-003/`；HTTP 仅查询授权的仓库记录。WSL 通过 `wsl -d Ubuntu-22.04 --exec /usr/bin/python3 -I -B -S -`，只用系统解释器的标准库读取 ZIP/ELF、`conda-meta`、`*.dist-info`、`info/paths.json` 和已知隔离路径，并调用 `findmnt -T`、`du -s -x -B1`、`statvfs`。没有调用目标 Python 的启动逻辑；下列为原 stdout 逐行摘选，其余检查按前文归表。路径别名只涉及本任务，无私人用户名、代理配置或凭据。

```text
utc "2026-12-23T05:19:42.443637+00:00"
original_env_sizes {"allocated_B": 10018738176, "apparent_with_all_hardlinks_B": 9910523276, "allocated_with_all_hardlinks_B": 10018738176}
clone_records {"count": 22, "extracted_exact": 20, "archive_exact": 0, "missing": ["_libgcc_mutex-0.1-main", "_openmp_mutex-5.1-1_gnu"], "python": "3.10.16"}
setuptools_paths {"total": 503, "verified": 503, "unhashed": 0, "bad": []}
closure_not_verified "ModuleNotFoundError(\"No module named 'packaging'\")"
space_bound {"C": 10018738176, "U": 915132008, "T": 470142546, "old_backup_R": 1098698752, "overhead": 268435456, "peak_additional_B": 12771146938, "free_before": 15713595392, "peak_margin_B": 2942448454, "floor_B": 5368709120, "later_separate_parity_reserve": 2147483648, "margin_above_floor": -2426260666, "margin_above_legacy_parity_plus_floor": -4573744314}
finished_utc "2026-12-23T05:20:02.296837+00:00"
```

| # | 放行所需证据 | 本次状态 |
|---|---|---|
| 1 | 原机身份、已有交付、分支/提交、冻结账本 | 已找到原稿，旧证据与 #23 SHA 已对照。 |
| 2 | 指定制品完整性与来源 | 通过本地一致性；Triton 有发布摘要，Mamba 无发布摘要的界限已声明。 |
| 3 | 所有必要依赖可离线满足，现存冲突有完全可追溯的解决路径 | **未通过**：目标 Mamba/Triton 与 setuptools 候选存在；22 条基础记录有 2 条未在审查的常规缓存中找到，递归闭包未验证。 |
| 4 | 标签/CUDA/C++ ABI/原生依赖及来源隔离 | 主要标签和直接库名静态匹配；构建机 RUNPATH、`.pth` 与未来新前缀的解析仍需控制，未把运行通过列入证据。 |
| 5 | 正确文件系统上的独立副本、临时峰值和安全余量 | **未通过**：2.74 GiB < 5 GiB；宿主盘余量或未经验证的 DrvFs 不能抵扣。 |
| 6 | 隔离、安装前清单、失败回滚与授权边界 | 有明确计划；因空间和离线重建未获证，无法据此声称方案已经可落地。 |

**交付：`BLOCKED`。** 若以后独立解决容量、精确离线来源、依赖闭包及前缀隔离，再重新静态评估；此报告只供验收，不改变 [#23](https://github.com/xinnan369/sdr-mamba/pull/23) 的历史结论。不提交任何 wheel、环境、缓存、权重或私人原稿。
