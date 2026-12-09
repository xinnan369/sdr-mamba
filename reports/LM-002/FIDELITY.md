# LM-002 | Mamba-2 组件保真度

以本地 pip HTTP 缓存的 `mamba_ssm-2.2.4` 源码发行包审核固定版本的 `mamba2.py`、`ssd_combined.py` 和 `layernorm_gated.py`。包内元数据标明 2.2.4 和 state-spaces/mamba。其 gzip 校验通过，三个源码成员与本地 2.2.4 wheel 一致。另一本地缓存标为 2.3.1，其 `ssd_combined.py` 哈希不同，未用于实现。固定 Git 提交对象未在本地 Git 库找到，源码溯源依据为本地 2.2.4 发行包。wheel 无原生扩展且未安装，现有 WSL mamba 环境包为 2.2.2。审计未导入官方后端。[v2.2.4 模块定位](https://github.com/state-spaces/mamba/blob/v2.2.4/mamba_ssm/modules/mamba2.py) · [v2.2.4 算子定位](https://github.com/state-spaces/mamba/blob/v2.2.4/mamba_ssm/ops/triton/ssd_combined.py) · [本地校验记录](test_log.txt)

| 组件 | 官方 v2.2.4 单设备全 SSM 路径 | LM-001 `WindowSSDMixer` | LM-002 `AxialMamba2Reference` |
|---|---|---|---|
| 输入投影 | `[z, x, B, C, dt]`，默认无偏置。若仅部分通道进 SSM，可另有门控 MLP。 | 带偏置的同类分段，B/C 单组。 | 同布局、无偏置，覆盖全 SSM，按配置分 B/C 组。 |
| 因果深度卷积 | `x/B/C` 打包，深度 Conv1d 左侧补零、截去右侧溢出，SiLU。默认核宽 4，卷积有偏置。 | 无卷积。 | 每条定向序列独立执行同一卷积与 SiLU。逆向先翻转再卷积。 |
| Δ / A / B / C / D | 按头 `softplus(dt + dt_bias)` 和 `−exp(A_log)`，支持步长限幅、B/C 按组及 D 按头或通道。每位置写入 `Δ·x·B`，用 C 读出并加 D·x。 | 短矩阵求和、单 B/C 组、每头 D。固定初始化 Δ=.1、A=−1。 | 短矩阵求和，多 B/C 组，每头或每通道 D。Δ 初值对数均匀 [.001,.1]，A 衰减幅值均匀 [1,16]，采用默认不限幅设定。 |
| 门控 RMSNorm | 分组 RMSNorm，默认 `RMSNorm(y·SiLU(z))`，也支持门控在归一化后或禁用归一化。 | 四方向输出平均后做 SiLU 门控，无 RMSNorm。 | 对每个方向先做分组门控 RMSNorm，覆盖前后两种门控顺序与默认 epsilon 1e−5。 |
| 输出投影 | 内部维度投影回模型宽度，默认无偏置。 | 带偏置投影。 | 无偏置投影，随后对四方向取算术平均。 |
| 重置与方向 | 单方向因果序列。无缓存的独立序列从零初始状态开始，底层接口另支持初态、分段和变长。 | 固定窗四方向，行列按线重置，一份权重。 | 固定窗四方向，行列按线重置，一份权重。掩码、打包与平均属于二维适配。 |
| CUDA/Triton 与数值 | 融合卷积、scan、归一化和输出，另有卷积后单独 chunk scan 的路径。精度受核路径和数据类型影响。 | Torch 短轴矩阵求和，低精度核心升 FP32。 | Torch 短轴矩阵求和，半精度核心和归一化升 FP32，FP64 用于独立递推对照。官方 kernel 数值及梯度对照为 NOT_RUN。 |

设头状态为 `s[t,h,p,n]`，头映射到 B/C 组 `g(h)`。对有效位置，`s[t] = exp(Δ[t,h]·A[h])·s[t−1] + Δ[t,h]·x[t,h,p]·B[t,g(h),n]`，`y[t,h,p] = Σ_n C[t,g(h),n]·s[t,h,p,n] + D[h,p]·x[t,h,p]`。每条线从零开始。CPU 实现用累计衰减和下三角矩阵计算同一求和，测试以逐位置状态推进和显式卷积核系数独立实现对照。适配范围为无并行切分、全 SSM、无推理缓存、带 RMSNorm 的单设备路径。[实验类](../../src/sdr_mamba/lm002.py) · [独立递推与梯度测试](../../tests/test_lm002.py)

**BLOCKED_NO_LOCAL_OFFICIAL_DEPENDENCY。** 正式官方一致性验证需要可在目标环境导入的固定 `mamba-ssm 2.2.4`，以及 ABI 匹配的 Python、Torch、CUDA、Triton 和 causal-conv1d。可提供已校验的本地 wheelhouse 或现成环境路径，并另行授权执行官方后端测试。若须补齐文件，则先提交下载审批资料。若要求 Git blob 级等同性，还需本地固定提交 `95d8aba8a8c75aedcaa6143713b11e745e7cd0d9` 的 checkout 或 bundle。
