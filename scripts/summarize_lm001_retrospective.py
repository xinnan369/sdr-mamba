"""Create the A0–A6 retrospective from the two frozen metric archives."""

import argparse
import csv
import io
import os
from pathlib import Path
import subprocess


SEEDS = (42, 123)
LC_COMMIT = "0aeaea0562f075fd28ecaa48c6400193a7cf22f4"
LM_COMMIT = "c2303659b829db9fa1f3a85524d3795770c402b2"
LC_CSV = "reports/LC-007B/paired_live_ema.csv"
LM_CSV = "reports/LM-001/gpu_a456/late_summary.csv"
MODELS = (
    ("CNN-only", "cnn_only"),
    ("Transformer K=1", "shared_1"),
    ("Shared Transformer K=2", "shared_2_aux_025"),
    ("Unshared Transformer K=2", "unshared_2_aux_025"),
    ("Mamba-style axial SSD reference K=1", "single_mamba"),
    ("Shared Mamba-style axial SSD reference K=2", "shared_2_mamba"),
    ("Unshared Mamba-style axial SSD reference K=2", "unshared_2_mamba"),
)


def read_commit_csv(repository, commit, csv_path):
    text = subprocess.check_output(
        ["git", "-C", str(repository), "show", f"{commit}:{csv_path}"],
        env=os.environ | {"GIT_NO_LAZY_FETCH": "1"},
        encoding="utf-8",
    )
    return csv.DictReader(io.StringIO(text))


def collect(reference, repository):
    lc = [r for r in read_commit_csv(reference, LC_COMMIT, LC_CSV)
          if r["window"] == "late" and r["stage"] == "final" and r["density_group"] == "all"]
    lm = [r for r in read_commit_csv(repository, LM_COMMIT, LM_CSV) if r["policy"] == "ema"]
    values = {}
    for index, (_, key) in enumerate(MODELS):
        rows = lc if index < 4 else lm
        columns = ("ema_mae", "ema_local_nap") if index < 4 else ("mae", "nap")
        for seed in SEEDS:
            row, = [r for r in rows if r["seed"] == str(seed) and r["arm"] == key]
            values[index, seed] = tuple(float(row[column]) for column in columns)
    return values


def render(values):
    lines = [
        "# LM-001 | A0–A6 回顾性对照",
        "",
        "均为 SHB 360/40 内部验证全集、最终读出、第 36–40 轮 EMA 平均。"
        "种子 42、123 等权。A0–A3 来自冻结 LC-007B 历史结果，A4–A6 来自 LM-001；跨来源差值仅作描述。"
        "LM-001 初始队列中已完成的两个运行和 A3 中止前数据单独留存。",
        "",
        "| 组 | 模型 | 来源 | MAE 42 | MAE 123 | MAE 均值 ↓ | nAP 42 | nAP 123 | nAP 均值 ↑ |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for index, (model, _) in enumerate(MODELS):
        (mae_a, nap_a), (mae_b, nap_b) = (values[index, seed] for seed in SEEDS)
        origin = "[LC-007B][lc]" if index < 4 else "[LM-001][lm]"
        lines.append(
            f"| A{index} | {model} | {origin} | {mae_a:.4f} | {mae_b:.4f} | {(mae_a + mae_b)/2:.4f} "
            f"| {nap_a:.6f} | {nap_b:.6f} | {(nap_a + nap_b)/2:.6f} |"
        )
    lines.extend([
        "",
        "每项差值均为 Mamba-style axial SSD reference 减对应 Transformer。ΔMAE 为负、ΔnAP 为正时有利于 SSD。",
        "",
        "| 对照 | ΔMAE 42 | ΔMAE 123 | ΔMAE 等权 | ΔnAP 42 | ΔnAP 123 | ΔnAP 等权 |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ])
    for left, right in ((4, 1), (5, 2), (6, 3)):
        (mae_a, nap_a), (mae_b, nap_b) = [
            tuple(treatment - control for treatment, control in zip(values[left, seed], values[right, seed]))
            for seed in SEEDS
        ]
        lines.append(
            f"| A{left} − A{right} | {mae_a:+.4f} | {mae_b:+.4f} | {(mae_a + mae_b)/2:+.4f} "
            f"| {nap_a:+.6f} | {nap_b:+.6f} | {(nap_a + nap_b)/2:+.6f} |"
        )
    lines.extend([
        "",
        "- A4 相对 A1 在两个种子降低 MAE，nAP 差值变号。",
        "- A5 相对 A2 的 MAE 和 nAP 差值均随种子变号。A5 的平均 MAE 较低，nAP 平均差值约 +0.00052。",
        "- A6 相对 A3 在两个种子降低 MAE，nAP 差值变号，等权 nAP 差值为负。",
        "- A5 对 A6 的两项指标也随种子反转。两种子同一内部切分仅支持探索性描述。官方测试和外部验证均为 NOT_RUN。",
        "- 满 8×8 窗口内，四方向轴向 SSD 一次调用可连通同行或同列的 15/64 个 token，两次可连通 64/64。"
        "全窗口注意力一次即可连通 64/64。同调用次数的实验包含不同通信几何。[几何审计](../LM-002/GEOMETRY.md)",
        "",
        f"[lc]: https://github.com/xinnan369/looped-transform/blob/{LC_COMMIT}/{LC_CSV}",
        f"[lm]: https://github.com/xinnan369/sdr-mamba/blob/{LM_COMMIT}/{LM_CSV}",
        "",
    ])
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    args.output.write_text(render(collect(args.reference, Path.cwd())), encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
