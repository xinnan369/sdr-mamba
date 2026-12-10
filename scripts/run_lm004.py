"""Authorized frozen depth diagnostic. Writes only anonymous evidence."""

import argparse
from contextlib import contextmanager
import csv
import hashlib
import io
import json
from pathlib import Path
import subprocess

import numpy as np
import torch

from scripts.audit_lm003_checkpoints import audit
from scripts.prepare_lm001 import git_read, historical, source
from sdr_mamba.lm001 import WindowSSDMixer
from sdr_mamba.lm004 import Budget, FrozenDepth, bootstrap_mae, compare_predictions, matched_points, transitions


CONFIG = Path("configs/lm004.json")
FILES = {"A2": ("train", "shared_2_aux_025"), "A5": ("runs", "shared_2_mamba")}
KEYS = ("gt", "predicted", "count_error", "abs_count_error", "local_tp", "local_fp", "local_fn")


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path, value):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def append(path, row):
    new = not path.exists()
    with path.open("a", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, row)
        if new:
            writer.writeheader()
        writer.writerow(row)


def selected(rows):
    return [row for row in rows if row["epoch"] == "40" and row["policy"] == "ema" and row["stage"] == "final"]


def archives(reference, config, case):
    arm, seed = case["arm"], case["seed"]
    if arm == "A2":
        root = f"reports/LC-007B/epochs/{seed}/{FILES[arm][1]}"

        def read(file):
            return csv.DictReader(io.StringIO(historical(reference, config["lc_archive"], f"{root}/{file}.csv").decode()))

        matrix = csv.DictReader(io.StringIO(historical(reference, config["lc_archive"], "reports/LC-007B/experiment_matrix.csv").decode()))
        entry, = [row for row in matrix if row["seed"] == str(seed) and row["arm"] == FILES[arm][1]]
        indexed = json.loads(entry["last_checkpoint"])
        if (indexed["bytes"], indexed["sha256"]) != (case["bytes"], case["sha256"]):
            raise ValueError("Published A2 checkpoint ledger differs")
        images = {row["image_id"]: row for row in selected(read("images"))}
        summary, = [row for row in selected(read("metrics")) if row["density_group"] == "all"]
        return images, summary | {"nap": summary["local_nap"]}

    root = Path("reports/LM-001/gpu_a456")
    def records(file):
        with (root / file).open(encoding="utf-8", newline="") as stream:
            return selected(row for row in csv.DictReader(stream) if row["seed"] == str(seed) and row["arm"] == FILES[arm][1])

    index = read_json(root / "gpu_decision.json")
    entry, = [row for row in index["completed"] if row["seed"] == seed and row["arm"] == FILES[arm][1]]
    if entry["checkpoint_sha256"] != case["sha256"]:
        raise ValueError("Published A5 checkpoint ledger differs")
    summary, = [row for row in records("gpu_metrics.csv") if row["group"] == "all"]
    return {row["id"]: row for row in records("gpu_per_image.csv")}, summary


@contextmanager
def restore(args, config, case):
    arm, seed = case["arm"], case["seed"]
    root = args.lc007b if arm == "A2" else args.lm001
    folder, name = FILES[arm]
    with source(args.reference, config["sources"][arm]):
        from loopcrowd.ema import ParameterEMA
        from loopcrowd.experiment import seed_all
        from loopcrowd.model import LoopCrowd

        checkpoint = torch.load(root / folder / str(seed) / name / "last.pt", map_location="cpu", weights_only=True)
        config_checkpoint = checkpoint["config"]
        for field in ("precision", "tile_size", "tile_overlap", "count_threshold", "localization_min_score"):
            if config_checkpoint[field] != config[field]:
                raise ValueError(f"Checkpoint settings differ at {field}")
        seed_all(seed)
        model = LoopCrowd("shared_2", slots=config_checkpoint["slots"], pretrained=False)
        if arm == "A5":
            model.blocks[0].attn = WindowSSDMixer(192, 8, 224, 16, 32)
        model.load_state_dict(checkpoint["model"], strict=True)
        ema = ParameterEMA(model, .99)
        ema.load_state_dict(checkpoint["ema"], expected_step=7200)
        with torch.no_grad():
            for key, parameter in model.named_parameters():
                parameter.copy_(ema.shadow[key])
        yield model.to("cuda").eval()


def records_for(manifest, config):
    from loopcrowd.manifest import read_manifest

    if sha(manifest) != config["manifest_sha256"]:
        raise ValueError("Manifest SHA differs")
    rows = list(read_manifest(manifest, splits=("val",)))
    if len(rows) != 40 or any(row.split != "val" for row in rows) or sum(len(r.points) for r in rows) != 4295:
        raise ValueError("Validation membership differs")
    return rows


def anonymous(image_id):
    return hashlib.sha256(f"lm004:{image_id}".encode()).hexdigest()[:16]


def check_images(manifest, config):
    rows = records_for(manifest, config)
    fingerprints = [(hashlib.sha256(row.image_id.encode()).hexdigest(), sha(manifest.parent / row.image_path))
                    for row in rows]
    observed = hashlib.sha256(json.dumps(fingerprints, separators=(",", ":")).encode()).hexdigest()
    expected = read_json(Path("reports/LM-001/cpu_audit.json"))["assets"]["membership_and_image_hashes"]["val"]
    if observed != expected:
        raise ValueError("Validation image hashes differ")


def evaluate(record, prediction):
    from loopcrowd.accuracy_diagnosis import density, density_bin
    from loopcrowd.calibration import rank_metrics
    from loopcrowd.metrics import image_matches, point_spacing

    points = np.asarray(record.points, dtype=float).reshape(-1, 2)
    count, matched = matched_points(points, prediction, image_matches, point_spacing)
    gt, tp = len(points), len(matched)
    metrics = {"id": anonymous(record.image_id), "density_group": density_bin(density(record), [82.65177408854167, 180.98619249131943]),
               "gt": gt, "predicted": count, "count_error": count - gt, "abs_count_error": abs(count - gt),
               "local_tp": tp, "local_fp": count - tp, "local_fn": gt - tp}
    if not (tp + metrics["local_fn"] == gt and tp + metrics["local_fp"] == count):
        raise ValueError("Count ledger mismatch")
    return metrics, matched, rank_metrics(points, prediction)


def summarize(results):
    from loopcrowd.metrics import pooled_point_nap

    rows, _, ranks = zip(*results)
    scores, assignments = zip(*ranks)
    errors = np.asarray([row["count_error"] for row in rows], dtype=float)
    n_ap = pooled_point_nap(scores, assignments, sum(row["gt"] for row in rows))["nap"]
    summary = {"images": len(rows), "mae": float(np.abs(errors).mean()), "rmse": float(np.sqrt(np.square(errors).mean())),
               "bias": float(errors.mean()), "nap": n_ap}
    summary.update({key: sum(row[f"local_{key}"] for row in rows) for key in ("tp", "fp", "fn")})
    if not all(np.isfinite(value) for value in summary.values()):
        raise ValueError("Nonfinite count/AP summary")
    return summary


def run_depth(model, image, config, depth, trace):
    from loopcrowd.inference import predict_image, tile_axis
    sizes = ((min(config["tile_size"], image.width - left), min(config["tile_size"], image.height - top))
             for top, _, _ in tile_axis(image.height, config["tile_size"], config["tile_overlap"])
             for left, _, _ in tile_axis(image.width, config["tile_size"], config["tile_overlap"]))
    wrapper = FrozenDepth(model, depth, sizes if trace else ())
    prediction = predict_image(wrapper, image, config, torch.device("cuda"), require_finite=True)
    norms = None
    if wrapper.stats:
        sums = torch.stack(wrapper.stats).reshape(-1, depth, 3).sum(0)
        norms = (sums[:, :2] / sums[:, 2:]).sqrt().cpu().numpy()
        if not np.isfinite(norms).all():
            raise ValueError("Nonfinite feature RMS")
    return prediction, norms


def do_k2(model, args, config, case, budget, images, reference):
    from loopcrowd.data import load_rgb
    from loopcrowd.inference import predict_image_stages

    rows, outcomes = records_for(args.manifest, config), []
    for record in rows:
        identifying = {"arm": case["arm"], "seed": case["seed"], "id": anonymous(record.image_id), "depth": 2}
        with load_rgb(record, args.manifest.parent) as image:
            with budget.image(phase="original", **identifying):
                original = predict_image_stages(model, image, config, torch.device("cuda"), require_finite=True)["final"]
            with budget.image(phase="diagnostic", **identifying):
                candidate, _ = run_depth(model, image, config, 2, False)
        observed = evaluate(record, candidate)
        original_matches = evaluate(record, original)[1]
        diffs = compare_predictions(original, candidate)
        same_ids = original_matches == observed[1]
        archived_id = record.image_id if case["arm"] == "A2" else hashlib.sha256(f"lm001:{record.image_id}".encode()).hexdigest()[:16]
        expected = images[archived_id]
        differences = {key: {"expected": int(expected[key]), "observed": observed[0][key]}
                       for key in KEYS if int(expected[key]) != observed[0][key]}
        append(args.output / "k2_images.csv", identifying | {"candidate_mismatches": "|".join(diffs),
               "matched_ids_equal": same_ids, "historical_differences": json.dumps(differences)})
        if diffs or not same_ids or differences:
            raise ValueError(f"K2 image gate failed for {identifying}")
        outcomes.append(observed)
    actual = summarize(outcomes)
    if any(actual[k] != int(reference[k]) for k in ("fp", "fn")) or any(
        abs(actual[k] - float(reference[k])) > config["historical_atol"] for k in ("mae", "rmse", "nap")
    ):
        raise ValueError(f"K2 summary gate failed: actual={actual}, expected "
                         f"{ {key: reference[key] for key in ('mae', 'rmse', 'nap', 'fp', 'fn')} }")
    return outcomes, actual


def collect_depth(model, args, config, case, budget, depth, *, timing=False):
    from loopcrowd.data import load_rgb

    results, times = [], []
    for index, record in enumerate(records_for(args.manifest, config)):
        ids = {"arm": case["arm"], "seed": case["seed"], "id": anonymous(record.image_id), "depth": depth}
        with load_rgb(record, args.manifest.parent) as image:
            with budget.image(phase="timing" if timing else "diagnostic", **ids):
                start = budget.clock()
                prediction, norms = run_depth(model, image, config, depth, trace=not timing)
                budget.sync()
                seconds = budget.clock() - start
        if timing:
            if index > 0:
                times.append(seconds)
        else:
            results.append(evaluate(record, prediction))
            if norms is not None:
                for step, (state_rms, update_rms) in enumerate(norms, 1):
                    append(args.output / "round_rms.csv", ids | {"round": step, "state_rms": float(state_rms),
                           "update_rms": float(update_rms)})
    if timing:
        return {"p50_seconds": float(np.percentile(times, 50)), "p95_seconds": float(np.percentile(times, 95)),
                "timed_images": len(times), "warmup_images": 1}
    return results


def analyze_case(args, config, case, results):
    ids = {"arm": case["arm"], "seed": case["seed"]}
    summaries, contrasts = {}, {}
    for depth, rows in results.items():
        for values, _, _ in rows:
            append(args.output / "per_image.csv", ids | {"depth": depth} | values)
        for group in ("all", "low", "mid", "high"):
            group_rows = rows if group == "all" else [row for row in rows if row[0]["density_group"] == group]
            summary = summarize(group_rows)
            append(args.output / "stage_summary.csv", ids | {"depth": depth, "group": group} | summary)
            if group == "all":
                summaries[depth] = summary
    for before, after in ((1, 2), (2, 4), (4, 8)):
        pair = ids | {"before": before, "after": after}
        changes = []
        for (base, old, _), (target, new, _) in zip(results[before], results[after], strict=True):
            if (base["id"], base["gt"]) != (target["id"], target["gt"]):
                raise ValueError("Paired image identity mismatch")
            delta = transitions(old, new, base["gt"])
            net = delta["recovered"] - delta["lost"]
            if net != target["local_tp"] - base["local_tp"] or net != base["local_fn"] - target["local_fn"]:
                raise ValueError("Paired GT accounting failed")
            append(args.output / "gt_transitions.csv", pair | {"id": base["id"], "density_group": base["density_group"]} | delta)
            changes.append(delta)
        mean, low, high = bootstrap_mae([r[0]["abs_count_error"] for r in results[before]],
                                         [r[0]["abs_count_error"] for r in results[after]],
                                         seed=config["bootstrap_seed"], repeats=config["bootstrap_repeats"])
        append(args.output / "paired_bootstrap.csv", pair | {"delta_mae": mean, "ci_low": low, "ci_high": high})
        contrasts[before, after] = {key: summaries[after][key] - summaries[before][key] for key in ("mae", "nap", "fp", "fn")}
        contrasts[before, after].update({key: sum(change[key] for change in changes) for key in ("recovered", "lost")})
    return contrasts


def verify_checkpoints(args, config):
    manifest = []
    for case in config["checkpoints"]:
        arm, seed = case["arm"], case["seed"]
        root = args.lc007b if arm == "A2" else args.lm001
        folder, name = FILES[arm]
        images, reference = archives(args.reference, config, case)
        if len(images) != 40 or int(reference["images"]) != 40:
            raise ValueError("Historical image count differs")
        row = audit(root, folder, name, seed, case["sha256"])
        if row["bytes"] != case["bytes"] or row["reference_train_commit"] != config["train_sha"][arm]:
            raise ValueError("Checkpoint size or training commit differs")
        manifest.append(row | {"arm": arm, "source_commit": config["sources"][arm], "path": f"{folder}/{seed}/{name}/last.pt"})
    return manifest


def gpu_start(limits):
    if torch.cuda.device_count() != 1 or "RTX 3090" not in torch.cuda.get_device_name():
        raise RuntimeError("Expected exactly one visible RTX 3090")
    running = subprocess.check_output(
        ["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader,nounits"], text=True).splitlines()
    import os
    if any(line.strip().isdigit() and int(line) != os.getpid() for line in running):
        raise RuntimeError("Unrelated CUDA processes are active")
    free, total = torch.cuda.mem_get_info()
    if free < limits["minimum_free_gib"] * 2**30:
        raise RuntimeError("Insufficient GPU memory at launch")
    return {"name": torch.cuda.get_device_name(), "initial_free_bytes": free, "total_bytes": total,
            "torch": torch.__version__, "cuda_runtime": torch.version.cuda}


def run(args, config, provenance):
    limits = config["limits"]
    budget = Budget(torch.cuda.synchronize, torch.cuda.max_memory_reserved,
                    lambda row: append(args.output / "resource_log.csv", row),
                    seconds=limits["seconds"], gib=limits["reserved_gib"], images=limits["image_units"])
    evaluations, contrasts, gates = {}, {}, []
    phase = "checkpoint"
    try:
        write_json(args.output / "checkpoint_manifest.json", verify_checkpoints(args, config))
        phase = "gpu_start"
        provenance["device"] = gpu_start(limits)
        phase = "image_integrity"
        with source(args.reference, config["sources"]["A2"]):
            check_images(args.manifest, config)
        phase = "k2_gate"
        for case in config["checkpoints"]:
            key = case["arm"], case["seed"]
            write_json(args.output / "k2_gate.json", {"status": "RUNNING", "completed": gates, "current": case})
            images, expected = archives(args.reference, config, case)
            with restore(args, config, case) as model:
                evaluations[key], actual = do_k2(model, args, config, case, budget, images, expected)
            del model
            gates.append({"arm": key[0], "seed": key[1], "historical_summary": actual, "same_run_dual_path": "EXACT"})
        write_json(args.output / "k2_gate.json", {"status": "PASS", "completed": gates})
        phase = "depth"
        for case in config["checkpoints"]:
            key = case["arm"], case["seed"]
            results = {2: evaluations.pop(key)}
            with restore(args, config, case) as model:
                for depth in (1, 4, 8):
                    results[depth] = collect_depth(model, args, config, case, budget, depth)
                contrasts[key] = analyze_case(args, config, case, results)
                for depth in config["depths"]:
                    times = collect_depth(model, args, config, case, budget, depth, timing=True)
                    append(args.output / "timing.csv", {"arm": key[0], "seed": key[1], "depth": depth} | times)
            del model
        budget.check()
        rows, difference_in_differences, continue_flags = [], [], []
        for (arm, seed), entries in contrasts.items():
            rows.extend({"arm": arm, "seed": seed, "before": a, "after": b} | delta for (a, b), delta in entries.items())
        for seed in (42, 123):
            a5, a2 = (contrasts[arm, seed][2, 4] for arm in ("A5", "A2"))
            science = config["science_gate"]
            passed = (a5["mae"] <= science["delta_mae_max"] and a5["recovered"] > a5["lost"]
                      and a5["nap"] >= science["delta_nap_min"])
            continue_flags.append(passed)
            difference_in_differences.append({"seed": seed, **{k: a5[k] - a2[k] for k in ("mae", "nap", "fp", "fn")}})
        provenance.update(status="PASS", scientific_status="CONTINUE_FOR_REVIEW" if all(continue_flags) else "STOP",
                          science_seed_pass=dict(zip((42, 123), continue_flags)), contrasts=rows,
                          difference_in_differences=difference_in_differences)
    except Exception as error:
        provenance.update(status="BLOCKED" if budget.used == 0 else "FAIL", failed_phase=phase,
                          error=f"{type(error).__name__}: {error}")
        if phase == "k2_gate":
            write_json(args.output / "k2_gate.json", {"status": "FAIL", "completed": gates, "error": str(error)})
    finally:
        provenance.update(image_units=budget.used, synchronized_seconds=budget.elapsed, peak_reserved_bytes=budget.peak)
        write_json(args.output / "gate.json", provenance)
    return 0 if provenance["status"] == "PASS" else 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--lc007b", type=Path, required=True)
    parser.add_argument("--lm001", type=Path, required=True)
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--gpu-authorization")
    parser.add_argument("--checkpoint-audit-only", action="store_true")
    args = parser.parse_args()
    config = read_json(CONFIG)
    if args.checkpoint_audit_only:
        if args.manifest is not None or args.gpu_authorization:
            parser.error("CPU checkpoint audit accepts neither data nor GPU authorization")
        args.output.mkdir(parents=True, exist_ok=False)
        write_json(args.output / "checkpoint_manifest.json", verify_checkpoints(args, config))
        return 0
    if args.manifest is None or args.gpu_authorization != config["authorization"]:
        parser.error("GPU and data access require the recorded project-owner authorization")
    if git_read(Path.cwd(), "status", "--porcelain", "--untracked-files=no").strip():
        parser.error("Run from the clean frozen worktree")
    args.output.mkdir(parents=True, exist_ok=False)
    provenance = {"code_commit": git_read(Path.cwd(), "rev-parse", "HEAD").decode().strip(),
                  "config_sha256": sha(CONFIG), "authorization": args.gpu_authorization,
                  "optimizer_updates": 0, "downloads": 0, "official_test": "NOT_RUN"}
    return run(args, config, provenance)


if __name__ == "__main__":
    raise SystemExit(main())
