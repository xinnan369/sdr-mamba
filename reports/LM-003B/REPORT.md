# LM-003B｜限定获取 Ubuntu 开发制品及隔离安装方案

**本轮限定获取与静态复核完成；最终裁决 `BLOCKED_STORAGE`，不颁发 `READY_FOR_INSTALL_REVIEW`。** 三个精确 .deb 全部取得、核实；已找到 Triton 冷启动所需的目标 Python 头文件及多架构配置。未安装、未部署 payload、未创建/克隆环境、未编译、未调用 GPU。运行时兼容性、LM-003 parity 均为 **`NOT_RUN`**。

| 门 | 结果 |
|---|---|
| 限定下载 | 3/3；接收 **5,087,398 B**，≤6,291,456 B；剩 1,204,058 B；失败/重试 0 |
| 固定摘要/包内元数据 | 3/3 整包 SHA-256、精确版本、amd64、声明依赖通过；独立磁盘回读 |
| R1 缺失的 Python 原生开发材料 | 已补齐目标 Python.h、pyconfig.h、多架构配置；现有系统运行依赖版本匹配 |
| 静态隔离方案 | 已定址私有 include、sysroot、编译器包装器、加载器及启动边界；仅是待审查方案，未实施 |
| ext4 安全线 + parity 预留 | **不通过**：保守同时保持两项预留还需 **1,017,499,648 B（0.948 GiB）** |
| 安装/实验授权 | 不在本轮授权内，须独立验收后另行批准 |

## 1. 约束、固定输入和执行边界

依据 [#28](https://github.com/xinnan369/sdr-mamba/issues/28)；原科研机 Windows + WSL Ubuntu-22.04/x86-64，2026-12-24 北京时间 11:05–11:10（UTC 03:05–03:10）。先按 #28 指定范围查找现成制品，只有三个授权包缺失；未扫描无关研究目录。限定保存于原 ext4 的 `$HOME/lm003b-artifacts/`，未覆盖旧文件，保留了 `transfer_receipts.jsonl`。已重新确认其与 / 同设备。本轮生成的 GitHub 文件仅为审查材料，不包含 .deb 二进制或解包产物。

沿用 R1 固定 head `f7f2884b2e581fbda6644d8c8e57257a59b2e4ea`：
- [R1 REPORT.md](https://github.com/xinnan369/sdr-mamba/blob/f7f2884b2e581fbda6644d8c8e57257a59b2e4ea/reports/LM-003A-R1/REPORT.md)：SHA-256 `9bba6fa2513aac5b37a0e12649e94790f4ce80401d0a9ef01bc9fccb0fd130ea`；
- [冻结 APT 索引记录](https://github.com/xinnan369/sdr-mamba/blob/f7f2884b2e581fbda6644d8c8e57257a59b2e4ea/reports/LM-003A-R1/evidence/static-stdout.jsonl)：`c6807b26d6267ab8afb7ee7023a953c905f1ad4833433752080ce706c5cb56fd`。

直接复用 R1 的 41 份 wheel、54 条生效依赖闭包、165 个 ELF /598 条 NEEDED 模型和 A 历史对照。没有再下载 wheel、重跑完整审计、刷新索引、启动依赖 resolver，也未改变 #18 的 256 组合、目标版本、容差或历史实验。不把本轮静态结果当作科学实验成绩。

## 2. 下载授权与实收账

原机 APT 已有的索引记录 Package、Version、Architecture、Filename、Size、SHA256、Depends 与 #28 钉死值相符。现有 APT 缓存、项目 wheelhouse、原机下载位置和独立目标路径中没有找到三项合规副本。采用可信 Ubuntu 阿里云镜像（`mirrors.aliyun.com/ubuntu`），以本机已留存索引及负责人审批的精确 SHA 双重固定内容，不使用动态版本替代。

- Windows 物理 WLAN，Intel Wi-Fi 6 AX101，接口索引 4。读取网卡/路由，不改变网络配置。IPv4 socket 明确绑定物理接口 IP_UNICAST_IF=4 及其源地址，直连 HTTPS、TLS 1.3、校验证书与主机名，不经过 HTTP/SOCKS 代理；无跳转。HEAD 确认三项长度并保持元数据请求数据包体 0 B，随后单次精确 Range GET。此证据证明连接配置和物理接口绑定；未进行独立数据链路抓包，不把应用层字节数冒称网络计费/底层帧字节数。
- 每次发请求前检查剩余授权预算，GET 响应须为 200/206、准确 Content-Length、无编码/分块；实际三次均为 206 且 Content-Range 精确吻合。读取上限为剩余包体、剩余总授权和每块 65,536 B 中的最小值。收到字节立即累计，失败即停止、保留部分文件和记录；没有自动重试或后续资源请求。目标目录独占创建，若已存在则拒绝重启。没有失败响应包体或重复传输。三项完成后不消耗剩余。
- 流式 SHA-256 和精确文件大小匹配才转为正式文件名；原 WSL 再从磁盘逐包读 SHA 和包内字段。此为**完整包的固定摘要、TLS 可信镜像和本地索引一致性**，不是声称本轮重新取得 Ubuntu Release 签名、验证发布签名链或认证每个网络帧。

| 包 | 版本 | 实收/文件 B | 累计 B | SHA-256 |
|---|---|---:|---:|---|
| libpython3.10-dev | 3.10.12-1~22.04.19 | 4,766,074 | 4,766,074 | `c8a6adf63a1089cd29f206f7c083367a78c1a6cacb18eb87d057a3d210061aa5` |
| libexpat1-dev | 2.4.7-1ubuntu0.13 | 157,264 | 4,923,338 | `723ef6c4314fa1f2623ed09549319d16325b4be60c8fd5dbca10f4bd29ebb7b9` |
| zlib1g-dev | 1:1.2.11.dfsg-2ubuntu9.2 | 164,060 | **5,087,398** | `679f94589586a433c31fa9f705a6fd2e3bfa2407542ba06227ce14f821647764` |

[逐包凭据](package-receipts.csv)含 URI、响应状态、范围、累计、原 ext4 allocated size、SHA、包内依赖；[网络与持久接收账](evidence/network-receipts.json)留存每笔请求与结果。传输自 UTC 03:07:44 开始，到 03:08:09 完成，0 次失败/重试。三份 .deb 保持原样，未使用余量。

## 3. 包内头文件、依赖与 ABI

仅运行 `dpkg-deb -f` 读取控制字段，`dpkg-deb --fsys-tarfile` 通过 stdout 管道在内存解析归档，不使用 `dpkg -i` 或 `dpkg-deb -x`；未执行维护脚本。完整 288 个 tar 条目（209/40/39），无危险绝对成员名、上跳成员名、设备节点等。九个软链接单独记录，包括指向系统 /lib 的链接；未创建链接，不能从归档成员名的相对性推断所有链接可直接部署。逐个成员见 [archive-members.csv](evidence/archive-members.csv)。

| 归档中真实路径 | 字节 | 内容与固定摘要 |
|---|---:|---|
| usr/include/python3.10/Python.h | 3,224 | 包含 patchlevel.h、pyconfig.h 等；`70b04c40833bdfcdd72b0d3771afe67c74340ff2683b7d26b0dc8e95289263a7` |
| usr/include/python3.10/patchlevel.h | 未单独记录 | 宏为 3.10.12 / FINAL，与目标 Ubuntu 解释器一致；`555c37abbc3bd59e24341617511274b05f8387d1bfd4480da417f8ba6b90152a` |
| usr/include/python3.10/pyconfig.h | 4,159 | x86_64 + LP64 明确包含 <x86_64-linux-gnu/python3.10/pyconfig.h>；`57dbb3cf21b668da6c0e534ddaea6bf48861e8cbd3b18a3e8a531c78dd8ea729` |
| usr/include/x86_64-linux-gnu/python3.10/pyconfig.h | 48,702 | SIZEOF_LONG=8、SIZEOF_VOID_P=8、WITH_PYMALLOC=1；`4392c022d8ad3bff42e3b8558b7273befc41d77cb5a20a016074ab912409dbff` |
| usr/include/expat.h、expat_external.h | 44,193 / 6,029 | 两份均存在，expat.h 引入 expat_external.h |
| usr/include/zlib.h、zconf.h | 96,261 / 16,262 | 两份均存在，zlib.h 引入 zconf.h |

三份包共 169 个常规 include 路径。静态遍历 Python.h 的条件未裁剪包含图有 99 个归档内节点；全开发包中有一项文本级缺口 pydtrace.h 对 pydtrace_probes.h 的引用，multiarch pyconfig 的 WITH_DTRACE=1，但 pydtrace.h 不可由 Python.h 上述保守包含图到达，固定 Triton wheel 的 C/H/CPP/Python 文本（每文件 ≤10 MB）亦没有引用它。因此对于本次指定 Triton launcher/driver 的 Python.h 入口未发现该私有内核头是必需前提；不能据此保证任意 CPython 内部扩展编译均可用，也不随意安装额外包或修改宏。

包内 Depends 与原系统的现有外部锚点逐项匹配：libpython3.10 / libpython3.10-stdlib 均为 .19、libexpat1=2.4.7-1ubuntu0.13、zlib1g=1:1.2.11.dfsg-2ubuntu9.2、libc6-dev 已装。三份开发包仍未在 dpkg 中安装。Ubuntu 既有 system libpython、libexpat、libz、GCC-11、ld、WSL libcuda.so/1 均存在且已取整文件 SHA。R1 五份 .13 系统缓存不用于替代已核本机 .19 运行文件；本轮只新增匹配的开发制品。不借用 Conda 3.10.16 头文件。任一未来更换系统锚点的方案必须重新审查。

## 4. 私有 include/launcher/原生库方案（尚未执行）

固定 Triton 2.3.1 的源文读取：`triton/common/build.py` SHA `4c09f7f0702d06b4f8ca43d437cefdf348d46cd1fe023821a3ca05ae95eddbd6`。76 行从环境取 **CC**（可固定专用包装器路径），85–93 行读取 sysconfig scheme，Debian posix_local 被整理为 posix_prefix；101–106 行把 `-I{cu_include_dir}`、`-I{py_include_dir}`、`-I{srcdir}`、`-shared -fPIC -lcuda -o {so}` 及 CUDA 目录 `-L` 拼给 subprocess。原机 posix_prefix 读为 `/usr/include/python3.10`；EXT_SUFFIX = `.cpython-310-x86_64-linux-gnu.so`。make_launcher.py:37 走 _build、111 行引 Python.h；runtime/backends/cuda.c:5 也引 Python.h。21–23 行允许 TRITON_LIBCUDA_PATH 显式固定路径。无须改 Triton 源码、ABI 或 #18 验证协议。

**将来只在单独安装授权下实施下述封闭设计。** 以一个新建、owner-owned、可验证的 Linux ext4 私有前缀 B 为唯一改动区：

1. 私有解释器来自已核的 Ubuntu .19 Python 3.10.12 系统可执行文件与 stdlib/libpython、固定系统运行锚点。新文件独立复制，不硬链接母环境；明确审查 stdlib 的外指软链接；不保留 editable、用户/系统第三方 site、母环境脚本或外部 .pth。私有 Python 用隔离、禁 site 启动（-I -S -B），核验私有解释器、sys.prefix 和初始 sys.path 后只添加已核新前缀 site-packages 与固定 #18 源路径；不调用 site.addsitedir 触发任意 .pth。禁止把 -S 当作 Python3.10 自动设置 venv 前缀的证据。按 R1 已核 pip wheel 与显式目标目录方案离线逐包部署，直到获准也不执行 bootstrap。entrypoint 必须固定 #18 commit。
2. 开发载荷保持原归档的目录关系，只在新 B/devroot 中部署审查允许的常规头文件/必要文件；初次验证保留完整预算但不需要盲目解包所有文档/静态库。拒绝所有逃逸路径、设备、未审核链接和维护脚本。两条原归档绝对 /lib 链接不直接复制；既有系统库由独立允许列表绑定；不在 /usr/include、/usr/lib 或系统 dpkg 数据库写入。保留两份真实 include 目录：
   - B/devroot/usr/include/python3.10 —— Python.h 与普通 pyconfig.h；
   - B/devroot/usr/include —— 编译包含根，允许上述 multiarch wrapper 解析 B/devroot/usr/include/x86_64-linux-gnu/python3.10/pyconfig.h。
3. 在独立启动器中固定 sysconfig 的实际归一化 scheme 与 Python include 目录，校验 Triton 获取的是第一个私有路径。CC 指向 B 中经审核的专用包装器，包装器只认可固定 GCC-11 可执行文件及允许的 Triton 参数，将 Python include 项拒绝/映射到 B 私有路径，并显式加入第二个 include 根，不依赖可继承 CPATH。若出现原 /usr/include/python3.10、母环境、外部 CWD 或非允许 prefix/临时输出的 -I/-L/-o，则拒绝执行；不接受任意 CC 命令字符串或 shell 拼接。未来形态为“固定 GCC-11 + Triton 经审查的 src/参数 + 两份绝对私有 -I + 固定系统 CUDA 驱动 -L + 私有 .so 输出”。本轮只证明固定源码中的接口与包内头文件匹配，没有生成或调用此包装器。
4. 用显式空环境及私有工作目录 B/work、私有 HOME、TMPDIR、TRITON_CACHE_DIR、TORCH_EXTENSIONS_DIR 等排除上一进程；PATH 仅经核的系统工具与私有入口，PYTHONPATH/PYTHONHOME、用户 site、LD_PRELOAD、CPATH/C_INCLUDE_PATH/CPLUS_INCLUDE_PATH/LIBRARY_PATH 等清空/白名单设置。LD_LIBRARY_PATH 只允许 R1 查证的新前缀 torch/lib 和 11 个 NVIDIA wheel lib 目录；系统 libcuda 驱动显式设 TRITON_LIBCUDA_PATH=/usr/lib/wsl/lib（libcuda.so 和 libcuda.so.1 现同一冻结 SHA，既有 ldconfig 列有另一系统路径，避免选入它）。不将系统驱动和 wheel 用户态库 libcudart.so.11.0 混同。不借母环境、不给未核外部构建路径或 CWD 加载 .so 的机会，避免 R1 两个空 RUNPATH 项及六个 foreign 路径产生污染；未来须封闭 CWD 并锁定每次实际解析，仅允许新前缀和核准系统锚点。
5. 安装前冻结绝对路径、白名单和现有制品 SHA 检查；安装后检查 ELF/软链接/shebang、实际私有解释器、sys.path、.pth、编译器实参和 import/JIT 实际路径。先静态检查，再另行动态授权，不以 torch/GPU smoke 代替完整 parity。实施失败只允许撤销新前缀和其私有临时目录（路径/所有权另审），不能清原缓存、已下载三份 .deb、母环境或历史实验。本轮未建 B、启动器或任何环境，也无编译和动态验证。

## 5. 更新 ext4 空间（实际新制品只计一次）

获取前 F0=15,668,576,256 B；获取后多个读回一致 **F1=15,663,472,640 B（14.588 GiB）**。消耗 5,103,616 B，恰等于三文件的实际 allocated bytes（4,767,744 + 159,744 + 167,936）加新目录及持久账各 4,096；真实包体 5,087,398 B。源制品保持在 ext4，其占用已从 F1 扣除，计算后续增量不再重复加它。

复用 R1：I=37,089,280 B；R=6,289,575,936 B；O=268,435,456 B；X=1,706,954,752 B；T=839,655,424 B。此轮把开发载荷索引 estimate 22,534,144 B 替换为归档逐常规文件 4 KiB 取整、逐目录/链接各 4 KiB 的**保守预算 D=23,068,672 B**（21,360,640 + 1,060,864 + 647,168；三个归档重复目录也计，非实测部署上界）。开发包最大独立解包和压缩尺寸均小于 Torch 的 X/T，若串行、退出前一批临时项，则仍由 Torch 主导；不额外把同一开发压缩制品留存或 staging 双加。若真实安装器并行解包、持久 wheelhouse 二份、构建缓存超限或目录开销突破 O，必须加回并停止。

H=5 GiB=5,368,709,120 B；Q=2 GiB=2,147,483,648 B。以下以下载后的 F1 为基准，只算新增。

| 阶段 | 后续增量 B | 余量 B / GiB | 相对规定安全线 |
|---|---:|---:|---|
| 解释器 + wheel + 开发载荷常驻，不含 O | 6,349,733,888 | 9,313,738,752 / 8.674 | 通过 H |
| 安装完成常驻含 O | 6,618,169,344 | 9,045,303,296 / 8.424 | 有条件通过 H（须证临时退出） |
| 安装 S=I+R+D+O+X+T | 9,164,779,520 | 6,498,693,120 / 6.052 | H 余 1,129,984,000；H+Q **缺 1,017,499,648** |
| 未来 parity，安装临时已证退出，常驻 + Q | 8,765,652,992 | 6,897,819,648 / 6.424 | 有条件通过 H |
| 未来 parity，临时退出未证仍并存 S+Q | 11,312,263,168 | 4,351,209,472 / 4.052 | H **缺 1,017,499,648 B** |

[完整分阶段预算](stage-budgets.csv)、[原始输入](evidence/budget-inputs.json)含下载前口径，加回已留存的 5,103,616 B 恰一次。A 只复用既有 12,771,146,938 B 峰值，在 F1 同快照亦不能满足 H；H+Q 缺 4,623,867,066 B。

**空间裁决与最小缺口：** 保守情况下为 B 增加至少 **1,017,499,648 B（0.94762 GiB）** 才达到 H+Q / parity 峰值 H。在已核相同串行预算内，可选择另经审批并验证的可控临时生命周期设计，或提供满足额外容量、安全线的专用 Linux/ext4 存储方案。不得把 DrvFs、VHD 宿主盘余量与 ext4 可用量相加。由于本轮禁止安装，实际临时目录退出没有凭据，不能利用条件较低的峰值提前放行。未来应冻结单包阶段的输出/临时文件 manifest、检查没有临时文件/开放句柄、记录实际块数与 statvfs、独立回读常驻量，再允许扣减已确认不共存的 X/T；未证则继续按保守预算。任何实际扩容、迁移、清理都不在本轮，不已假设成功。本次三份授权制品下载后无需追加经证必要下载；上游或系统锚点改变所需下载量未知，不能把 1,204,058 B 余量当新授权。

## 6. 停止点和下一步审批清单

- **解决**：R1 的具体 `Python.h / pyconfig.h` 获取阻断，三包全部持有且完整摘要/包内版本/目标头证据通过。旧 wheel 与系统运行材料按 R1 固定引用，未改变。DTrace 非入口缺件已说明；不声称整套动态运行可用。
- **仍阻断**：`BLOCKED_STORAGE`；在当前原机，要求 5 GiB 安全加 2 GiB parity 预留，而保守并存缺至少 1,017,499,648 B。这是基于给定的明确模型，不是所有可能安装布局的无条件物理下界。没有批准实施、恢复或清除临时项的凭据。R1 的原生路径与实际部署证据仍须在后续阶段按上文静态隔离方案独立检查，不能把本次“方案已定址”当运行验证 pass。
- **下次审批 1**：独立审核本报告、三个 SHA 及空间模型；决定是否允许另行准备可证的私有临时生命周期/合格存储容量。涉及扩容、迁移、清理要独立授权，不自动进行。
- **下次审批 2**：只有获得充足空间及审查通过后才请求新前缀、私有 launcher/编译器包装器、指定本地 artifacts 的隔离安装授权，明确不改母环境与历史；开始前重新验证 F、H、Q 及文件版本。失败只按单独同意的回滚边界处理。
- **下次审批 3**：安装验证合格后另请动态 import/JIT，随后另请原 #18 全协议 parity（运行时兼容性和 parity 本轮皆 NOT_RUN）；不重启其他研发线。

[脱敏命令和 stdin](audit-commands.txt)，[原机原始 JSONL 输出](evidence/static-stdout.jsonl)，[固定文件摘要](SHA256SUMS)。本轮到此停止，等独立验收。没有执行目标包、GPU、编译、训练、安装、升级、环境创建/克隆、扩容、迁移、清理或合并 PR。
