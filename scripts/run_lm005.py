"""Run the LM-005 frozen-block CPU synthetic matrix. No image inputs."""

import argparse
import csv
import gzip
import hashlib
import io
import json
from pathlib import Path

import numpy as np
import torch

from scripts.prepare_lm001 import source
from scripts.run_lm004 import CONFIG as CHECKPOINT_CONFIG, FILES, read_json, sha, write_json
from sdr_mamba.lm001 import WindowSSDMixer
from sdr_mamba.lm005 import ControlledStep


PLAN = Path("configs/lm005.json")


def write_rows(path, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, rows[0])
        writer.writeheader()
        writer.writerows(rows)


def archived_stats(output):
    root = Path("reports/LM-004")

    def read(name):
        with (root / name).open(encoding="utf-8", newline="") as stream:
            return list(csv.DictReader(stream))

    images, transitions, rms = (read(name) for name in ("per_image.csv", "gt_transitions.csv", "round_rms.csv"))
    indexed = {(r["arm"], r["seed"], r["depth"], r["id"]): r for r in images}
    for row in transitions:
        base, end = (indexed[row["arm"], row["seed"], row[k], row["id"]] for k in ("before", "after"))
        net = int(row["recovered"]) - int(row["lost"])
        if net != int(end["local_tp"]) - int(base["local_tp"]):
            raise ValueError("Historical GT transition mismatch")
    flattened = []
    for row in read("stage_summary.csv"):
        sub = [i for i in images if (i["arm"], i["seed"], i["depth"]) == (row["arm"], row["seed"], row["depth"])
               and row["group"] in ("all", i["density_group"])]
        errors = np.array([int(i["count_error"]) for i in sub])
        observed = (len(sub), np.abs(errors).mean(), np.square(errors).mean() ** .5, errors.mean(),
                    *(sum(int(i[f"local_{k}"]) for i in sub) for k in ("tp", "fp", "fn")))
        expected = [float(row[k]) for k in ("images", "mae", "rmse", "bias", "tp", "fp", "fn")]
        np.testing.assert_allclose(observed, expected, atol=1e-12, rtol=0)
        pairs = [t for t in transitions if (t["arm"], t["seed"], t["after"]) == (row["arm"], row["seed"], row["depth"])
                 and row["group"] in ("all", t["density_group"])]
        flattened.append(row | {k: sum(int(t[k]) for t in pairs) if pairs else None for k in ("recovered", "lost")})
    write_rows(output / "historical_metrics.csv", flattened)
    groups = {(r["arm"], r["seed"], r["id"]): r["density_group"] for r in images}
    collected = {}
    for row in rms:
        group = groups[row["arm"], row["seed"], row["id"]]
        for key in ("all", group):
            collected.setdefault((row["arm"], row["seed"], row["round"], key), []).append(row)
    summary = []
    for (arm, seed, step, group), rows in sorted(collected.items()):
        item = {k: float(np.mean([float(r[k]) for r in rows])) for k in ("state_rms", "update_rms")}
        summary.append({"arm": arm, "seed": seed, "round": step, "density_group": group, "images": len(rows),
                        **item, "aggregate_update_to_state": item["update_rms"] / item["state_rms"]})
    write_rows(output / "historical_rms.csv", summary)
    return {"images": len(images), "grouped_metrics": len(flattened), "transitions": len(transitions), "rms": len(rms)}


def fixture(name, seed, dtype):
    base = torch.randn(1, 5, 9, 192, generator=torch.Generator().manual_seed(seed), dtype=torch.float64)
    valid = torch.ones(base.shape[:-1], dtype=torch.bool)
    factors = {"zero": 0., "unit": 1., "scale_down": .25, "scale_up": 4., "mask_boundary": 1.}
    if name == "mask_boundary":
        valid[:, :, -1] = False  # A whole invalid boundary window.
        valid[:, 2, 2:5] = False
    return (base * factors[name]).to(dtype).masked_fill(~valid[..., None], 0), valid


def load_block(args, entry, manifest, dtype):
    from loopcrowd.model import WindowBlock

    arm, seed = entry["arm"], entry["seed"]
    folder, name = FILES[arm]
    root = args.lc007b if arm == "A2" else args.lm001
    checkpoint = root / folder / str(seed) / name / "last.pt"
    if checkpoint.stat().st_size != entry["bytes"] or sha(checkpoint) != entry["sha256"]:
        raise ValueError("Frozen block source SHA or size differs")
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if state["ema"]["step"] != 7200 or state["git_commit"] != manifest["train_sha"][arm]:
        raise ValueError("Unexpected EMA or training commit")
    block = WindowBlock()
    if arm == "A5":
        block.attn = WindowSSDMixer(192, 8, 224, 16, 32)
    block.load_state_dict({name.removeprefix("blocks.0."): value for name, value in state["ema"]["shadow"].items()
                           if name.startswith("blocks.0.")}, strict=True)
    return block.to(dtype).eval().requires_grad_(False)


def rms(tensor):
    return tensor.square().mean().sqrt()


def scalar(tensor):
    return float(tensor.detach())


def slope(step, state, valid, direction):
    # Use math SDPA for the CPU double-backward needed by reverse-mode JVP.
    with torch.backends.cuda.sdp_kernel(enable_flash=False, enable_math=True, enable_mem_efficient=False):
        _, jv = torch.autograd.functional.jvp(lambda x: step(x, valid), state, direction)
    return scalar(rms(jv[valid]) / rms(direction[valid]))


def run_sequence(step, state, valid, config, ids, channels):
    initial = state
    direction = torch.randn(state.shape, generator=torch.Generator().manual_seed(config["direction_seed"]),
                            dtype=torch.float64).to(state.dtype).masked_fill(~valid[..., None], 0)
    rows = []
    for iteration in range(1, config["rounds"] + 1):
        with torch.no_grad():
            parts = step.components(state, valid)
            x, y, update = state[valid], parts.state[valid], parts.state[valid] - state[valid]
            row = ids | {"round": iteration, "state_rms": scalar(rms(y)), "update_rms": scalar(rms(update)),
                         "max_abs": scalar(y.abs().max()), "mixer_rms": scalar(rms(parts.mixer[valid])),
                         "ffn_rms": scalar(rms(parts.ffn[valid])), "update_to_state": scalar(rms(update) / rms(x).clamp_min(1e-12)),
                         "cosine": scalar(torch.nn.functional.cosine_similarity(x.flatten(), update.flatten(), dim=0)),
                         "drift_rms": scalar(rms(y - initial[valid]))}
            row.update({name: scalar(gain.mean()) if gain is not None else 1. for name, gain in
                        (("mixer_alpha", parts.mixer_gain), ("ffn_alpha", parts.ffn_gain))})
            record = ids | {"round": iteration, "channel_mean": y.mean(dim=0).tolist(),
                            "channel_variance": y.var(dim=0, unbiased=False).tolist()}
            channels.write(json.dumps(record, allow_nan=False, separators=(",", ":")) + "\n")
        row["jvp_norm_ratio"] = slope(step, state, valid, direction) if iteration in config["jvp_rounds"] else None
        if not all(np.isfinite(value) for value in row.values() if isinstance(value, float)):
            raise ValueError(f"Nonfinite synthetic dynamics: {ids}, round {iteration}")
        rows.append(row)
        state = parts.state
    return rows


def decide(rows, config):
    gate = config["gate"]
    values = {(r["arm"], r["checkpoint_seed"], r["fixture"], r["condition"], r["round"]): r
              for r in rows if r["dtype"] == gate["dtype"]}
    outcomes = []
    for arm in ("A2", "A5"):
        for seed in (42, 123):
            grouped = []
            for fixture_name in gate["stress_cases"]:
                get = lambda condition: values[arm, seed, fixture_name, condition, 8]
                candidate = get("scbrd")
                controls = [get(condition) for condition in ("fixed050", "layerscale")]
                drift = candidate["drift_rms"] / min(c["drift_rms"] for c in controls)
                jvp = candidate["jvp_norm_ratio"] / min(c["jvp_norm_ratio"] for c in controls)
                grouped.append({"fixture": fixture_name, "drift_ratio": drift, "jvp_ratio": jvp,
                                "pass": drift <= gate["relative_drift_max_vs_nominal_controls"] and
                                        jvp <= gate["jvp_max_vs_nominal_controls"]})
            retained = values[arm, seed, "unit", "scbrd", 1]["update_rms"] / values[arm, seed, "unit", "original", 1]["update_rms"]
            outcomes.append({"arm": arm, "seed": seed, "stress": grouped, "unit_update_retention": retained,
                             "pass": all(r["pass"] for r in grouped) and retained >= gate["unit_first_update_min_vs_original"]})
    return {"status": "CPU_MECHANISM_PASS_READY_FOR_REVIEW" if all(row["pass"] for row in outcomes) else
            "STOP_NO_ADVANTAGE_OVER_SIMPLE_SCALING", "gate": gate, "checkpoints": outcomes}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("reference", "lc007b", "lm001", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    if torch.cuda.is_available():
        parser.error("Hide CUDA for the CPU experiment")
    config, manifest = read_json(PLAN), read_json(CHECKPOINT_CONFIG)
    args.output.mkdir(parents=True, exist_ok=False)
    historical = archived_stats(args.output)
    rows = []
    with (args.output / "channel_stats.jsonl.gz").open("wb") as raw, gzip.GzipFile(
        filename="", fileobj=raw, mode="wb", mtime=0
    ) as zipped, io.TextIOWrapper(zipped, encoding="utf-8") as channels:
        for item in manifest["checkpoints"]:
            with source(args.reference, manifest["sources"][item["arm"]]):
                from loopcrowd.model import window_partition, window_reverse
                for precision in config["dtype"]:
                    dtype = getattr(torch, precision)
                    block = load_block(args, item, manifest, dtype)
                    for condition in config["conditions"]:
                        mode = "fixed" if condition.startswith("fixed") else condition
                        gain = int(condition[5:]) / 100 if mode == "fixed" else .5
                        step = ControlledStep(block, window_partition, window_reverse, mode=mode, width=192, fixed=gain).to(dtype)
                        for name in config["fixtures"]:
                            initial, mask = fixture(name, config["input_seed"], dtype)
                            ids = {"arm": item["arm"], "checkpoint_seed": item["seed"], "dtype": precision, "condition": condition,
                                   "fixture": name}
                            rows.extend(run_sequence(step, initial, mask, config, ids, channels))
                    print(f"{item['arm']}/{item['seed']} {precision}: synthetic matrix complete", flush=True)
    write_rows(args.output / "synthetic_dynamics.csv", rows)
    gate = decide(rows, config) | {"historical": historical, "trajectory_rows": len(rows), "checkpoint_load_cpu_only": 4,
                                  "gpu": "NOT_RUN", "real_data": "NOT_RUN", "optimizer_updates": 0,
                                  "downloads": 0, "config_sha256": hashlib.sha256(PLAN.read_bytes()).hexdigest()}
    write_json(args.output / "cpu_gate.json", gate)
    print(gate["status"])


if __name__ == "__main__":
    main()
