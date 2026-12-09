"""Read frozen checkpoint metadata on CPU without opening validation images."""

import argparse
import hashlib
import json
from pathlib import Path

import torch


def audit(root, subdir, arm, seed, expected_hash=None):
    folder = root / subdir / str(seed) / arm
    path = folder / "last.pt"
    with path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    index = json.loads((folder / "checkpoint_index.json").read_text())[-1]
    if index != {"epoch": 40, "step": 7200, "sha256": digest}:
        raise ValueError(f"Checkpoint differs from E40 index for {arm}/{seed}")
    if expected_hash is not None and digest != expected_hash:
        raise ValueError(f"Checkpoint differs from the published ledger for {arm}/{seed}")
    state = torch.load(path, map_location="cpu", weights_only=True)
    settings, ema = state["config"], state["ema"]
    if (settings["variant"], settings["seed"], state["global_step"], ema["step"], ema["decay"]) != (
        "shared_2", seed, 7200, 7200, .99,
    ):
        raise ValueError(f"Unexpected architecture, seed or EMA step for {arm}/{seed}")
    if len(state["history"]) != 40 or state["data_sha256"] != "de60892266c08bce96a3ea07e884c86eec8d05e0a9d31c0949bcff9e925fe482":
        raise ValueError(f"History or development split fingerprint differs for {arm}/{seed}")
    parameters = ema["shadow"]
    if {name.split(".")[1] for name in parameters if name.startswith("blocks.")} != {"0"}:
        raise ValueError(f"Expected exactly one shared block for {arm}/{seed}")
    for name, shadow in parameters.items():
        if state["model"][name].shape != shadow.shape or shadow.dtype != torch.float32 or not shadow.isfinite().all():
            raise ValueError(f"Invalid EMA tensor {name} for {arm}/{seed}")
    return {"arm": arm, "seed": seed, "bytes": path.stat().st_size, "sha256": digest,
            "epoch": 40, "ema_step": ema["step"], "ema_parameter_tensors": len(parameters),
            "reference_train_commit": state["git_commit"], "published_ledger_verified": expected_hash is not None}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lc007b", type=Path, required=True)
    parser.add_argument("--lm001", type=Path, required=True)
    args = parser.parse_args()
    ledger = json.loads(Path("reports/LM-001/gpu_a456/gpu_decision.json").read_text())
    hashes = {row["seed"]: row["checkpoint_sha256"] for row in ledger["completed"] if row["arm"] == "shared_2_mamba"}
    for seed in (42, 123):
        print(json.dumps(audit(args.lc007b, "train", "shared_2_aux_025", seed)))
        print(json.dumps(audit(args.lm001, "runs", "shared_2_mamba", seed, hashes[seed])))


if __name__ == "__main__":
    main()
