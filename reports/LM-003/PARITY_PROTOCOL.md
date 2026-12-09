# LM-003 | 官方块一致性协议

**CPU_HARNESS_PASS，官方 GPU 一致性 NOT_RUN。** 将 `AxialMamba2Reference.forward_lines` 与固定 2.2.4 官方 `Mamba2` 的单向全 SSM 路径比较。预注册代码只在未来单独 GPU 授权后运行。FP64 CPU 分段递推作为公式 oracle，已由 LM-002 合成测试覆盖。[环境](ENVIRONMENT.md) · [参数和指标适配](../../src/sdr_mamba/lm003.py) · [预注册入口](../../scripts/run_lm003_parity.py)

## 固定矩阵

| 维度 | 锁定取值 |
|---|---|
| 形状 | batch 2，width 32，inner 64，expand 2，headdim 16，4 个头，state 16，d_conv 4，chunk_size 32 |
| 模式 | 单设备、无缓存、全 SSM，带门控 RMSNorm、卷积带偏置、输入和输出投影无偏置 |
| 轴 | FP32/BF16 × fused/non-fused × seed 42/123 × length 1/3/8/11 × groups 1/2 × gate before/after norm × D 按头/按通道，共 256 个候选 |
| 输入 | 全部有效，CPU Generator seed + 17003 同一流产生标准正态输入和 probe。probe 除以 √(2·L·32)，用于直接 VJP |

先在 reference 生成权重，再严格复制。对应关系为 `in_proj.weight`、`conv1d.weight/bias`、`dt_bias` 和 `out_proj.weight` 同名，`a_log → A_log`，`norm_weight → norm.weight`，`d → D`。每头 D 由 [H,1] 变 [H]，每通道 D 由 [H,P] 按 head-major 变 [H·P]。梯度同样重排。两端显式为同一 dtype，TF32 关闭。使用相同输入和探针，记录完整八类参数与输入梯度、输出、有限性、误差、同步前后向耗时、显存 allocated/reserved 峰值及版本。

设参考为 r、候选为 y。非近零时同时要求 max|y−r| ≤ atol 和 ||y−r||₂/||r||₂ ≤ rel。参考 RMS ≤ ε 时只检验绝对差和候选 RMS ≤ 2ε，并记录 `PASS_NEAR_ZERO`。下列为试前容差，结果出来后禁止回改。

| dtype | 输出 atol / rel / ε | 梯度 atol / rel / ε |
|---|---|---|
| FP32 | 0.0005 / 0.002 / 0.000001 | 0.001 / 0.005 / 0.000001 |
| BF16 | 0.06 / 0.07 / 0.0001 | 0.12 / 0.12 / 0.0001 |

单独记录 fused 和 non-fused。后者仍调用官方 chunk scan，并要求原生 causal-conv1d 可用，禁止默默降级。设备明确不支持 BF16 或后端返回明确的 `NotImplementedError` 时记录 `NOT_SUPPORTED` 和原因。其他异常、非有限值、梯度缺失、形状差异或越阈均记录 FAIL 并停止，未跑组合保持 NOT_RUN。后台退出状态、JSONL 和错误日志写盘。只有实际通过的具体路径和组合可以标 PASS。未覆盖的支持情形保留空缺。

## 二维打包与后续低层检查

先通过全有效单线核对，再单独申请边界窗口验证。固定 8×8 窗，每条部分线裁成实际连续有效区间后按长度分桶，再按定向顺序放入同一官方块。将结果散回原坐标并等权平均，方向、窗口、行列都不延续状态。CPU 用同一个 LM-002 参数对象验证未补边分桶与 padded reference 的非方形前向、反向及梯度一致性。mask 有内部空洞时只允许显式低层对照。按物理槽填零并算 causal Conv1d，使无效输出归零。scan 入口用已经变换的 Δ，在无效位置强制 Δ=0，关闭 softplus、bias 和任何正下限，对应 freeze 且输出零。独立验证中间状态和后续有效点输出、输入和参数梯度。普通官方块接收零输入仍可能有 bias 或状态衰减，不能用于这一对照。该低层路径当前为协议，官方执行 NOT_RUN。

## 优化器和预算

正式核对只有 VJP，不创建优化器。若将来训练完整模型，先冻结分组表并按参数对象去重。明确把官方标记的 `dt_bias`、`A_log`、`D` 放入 weight_decay=0 的组，其他参数依未来批准策略分组，列出名称和对象数，分别核对共享和非共享。LM-001 历史 AdamW 对 `model.parameters()` 使用统一 0.01，原实现和记录均保留。

建议独立预算为一块 RTX 3090、预留 8 GiB 可用、allocator reserved 峰值 6 GiB、最多 30 分钟、零更新、零数据访问和零下载。预算含首次 Triton 编译。先用合成首组计时；累计阶段超限、显存超限、版本不符或非支持性失败时停止。正式运行需单独审批，后台执行并落盘。尚未实测性能。
