# LM-005 | 共享有界残差门

## 固定历史计算

A2/A5 的原 WindowBlock 均为两条 Pre-LN 残差。先对 token 作逐位置通道 LayerNorm，再分入固定 8×8 窗。A2 用全窗 attention，A5 用原 Mamba-style axial SSD reference，沿行列正反四扫描后融合，线与调用各自从零状态开始。逆分窗后加到输入，再做第二次 LayerNorm 和逐位置 GELU FFN，加到中间状态。模型只复用一个 block。原 decoder 将 P3 token 最近邻上采样，与 P2 拼接后经 fuse 和原点头。decoder、不同时期的权重及正式结果均未更改。CPU 合成只评估 block。[A2 源码](https://github.com/xinnan369/looped-transform/blob/6471f222dbe1480ff7fca1ef0291215f2498d32f/src/loopcrowd/model/__init__.py) · [A5 上游 block](https://github.com/xinnan369/looped-transform/blob/4a0f7b023e314af8ac6fe3c8ea0390d3428dee63/src/loopcrowd/model/__init__.py) · [A5 mixer](../../src/sdr_mamba/lm001.py)

## 实验性控制

对 mixer 分支用 `h` 与原更新 `d_m`，对 FFN 分支用第一次加法后的 `h1` 与 `d_f`。每个窗口独立算 `[log RMS(state), log RMS(branch), cosine(state, branch)]`，仅统计有效 token 和通道。用带偏置三输入线性映射及 sigmoid 产生窗口标量，广播乘以更新。两个分支各有独立四参数门，同一个门对象跨轮复用。固定初始化为 `[+0.5, −0.5, −1.0]`、偏置 0，无深度输入。零能量由 1e−12 稳定，cosine 限幅，空窗输出置零。常规结构 padding 和人为 mask 均排除，整窗无效时只为 attention 提供安全零键，随后丢弃输出。[源码](../../src/sdr_mamba/lm005.py) · [测试](../../tests/test_lm005.py)

原始对照为 α=1。固定对照 α=0.25/0.50/0.75。LayerScale 为两组通道级可学习系数，均初始化 0.5，本轮零更新，故轨迹与固定 0.5 完全一致。SCBRD 的输入依赖使其增益变化，需要单独证明其优势。两分支 gain≤1 只能限制当步裸分支幅度，迭代会改变后续分支输入，也不能据此证明收缩或有效纠错。

| 条件 | 两分支新增参数 | 单个满窗每轮估算 |
|---|---:|---|
| 原始 | 0 | 0 |
| 固定缩放 | 0 | 24,576 次增量乘法 |
| LayerScale | 384 | 24,576 次增量乘法 |
| SCBRD | 8 | 约 172,000 个浮点加乘，另加每窗标量 log/sqrt/sigmoid 等 |

SCBRD 以每条分支每元素两次平方、一次乘积、三路求和及一次增量乘法估算。上表宽度 192、64 token，忽略掩码、视图与访存、布局变换、原 block 和非线性成本。A2 满窗主要投影/FFN/attention 矩阵乘约 59.77 MFLOPs（乘加算两次）。SCBRD 的加乘估算约为该比较基数的 0.29%，实际延迟未测。合成 CPU 检查只验证数值、共享、梯度和掩码语义。
