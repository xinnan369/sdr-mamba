"""Opt-in official backend test runner. LM-003 only authorizes CPU preparation."""

import argparse
import importlib.metadata
import json
from pathlib import Path
import sys
from time import perf_counter

import torch

from sdr_mamba.lm002 import AxialMamba2Reference
from sdr_mamba.lm003 import (
    CONV_WIDTH, HEAD_WIDTH, INNER, STATE, WIDTH, cases, compare, load_official,
)


def measure_case(backend_type, case):
    dtype, path, seed, length, groups, norm_before_gate, d_per_channel = case
    numeric = torch.float32 if dtype == "fp32" else torch.bfloat16
    torch.manual_seed(seed)
    reference = AxialMamba2Reference(
        WIDTH, inner=INNER, head_width=HEAD_WIDTH, state=STATE, groups=groups,
        conv_width=CONV_WIDTH, norm_before_gate=norm_before_gate, d_per_channel=d_per_channel,
    ).to(device="cuda", dtype=numeric)
    official = backend_type(
        WIDTH, expand=INNER // WIDTH, headdim=HEAD_WIDTH, d_state=STATE, ngroups=groups,
        d_conv=CONV_WIDTH, rmsnorm=True, norm_before_gate=norm_before_gate,
        D_has_hdim=d_per_channel, use_mem_eff_path=path == "fused",
        chunk_size=32, device="cuda", dtype=numeric,
    ).to(dtype=numeric)
    load_official(official, reference, d_per_channel)
    gen = torch.Generator(device="cpu").manual_seed(seed + 17003)
    values = torch.randn((2, length, WIDTH), generator=gen).to("cuda", numeric)
    probe = torch.randn((2, length, WIDTH), generator=gen).to("cuda", numeric) / (2 * length * WIDTH) ** .5
    valid = torch.ones((2, length), dtype=torch.bool, device="cuda")
    result, gradients, stats = [], [], []
    for block, run in ((reference, lambda x: reference.forward_lines(x, valid)), (official, official)):
        data = values.detach().clone().requires_grad_()
        params = dict(block.named_parameters())
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        start = perf_counter()
        output = run(data)
        grads = torch.autograd.grad(output, (data, *params.values()), probe, allow_unused=True)
        torch.cuda.synchronize()
        stats.append({"seconds": perf_counter() - start, "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
                      "peak_reserved_bytes": torch.cuda.max_memory_reserved()})
        result.append(output.detach())
        gradients.append(dict(zip(("input", *params), (g.detach() if g is not None else None for g in grads))))
    errors = compare(*result, *gradients, dtype, d_per_channel)
    return {"status": "FAIL" if any(row["status"] == "FAIL" for row in errors.values()) else "PASS",
            "comparison": errors, "reference_profile": stats[0], "official_profile": stats[1]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu-approved", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if not args.gpu_approved:
        parser.error("Separate GPU authorization is required")
    wanted = {"torch": "2.3.1+cu118", "mamba-ssm": "2.2.4", "triton": "2.3.1", "causal-conv1d": "1.4.0"}
    versions = {name: importlib.metadata.version(name) for name in wanted}
    if (versions != wanted or torch.version.cuda != "11.8" or torch._C._GLIBCXX_USE_CXX11_ABI
            or sys.version_info[:2] != (3, 10)):
        parser.error(f"ABI or version differs from the frozen environment: {versions}")
    from mamba_ssm.modules.mamba2 import Mamba2, causal_conv1d_fn

    if causal_conv1d_fn is None or not torch.cuda.is_available():
        parser.error("Official parity requires CUDA and the compiled causal-conv1d extension")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    deadline = perf_counter() + 1800
    with args.output.open("x", encoding="utf-8") as stream:
        def record(fields):
            stream.write(json.dumps(fields, allow_nan=False) + "\n")
            stream.flush()

        record({"versions": versions, "cuda_runtime": torch.version.cuda, "device": torch.cuda.get_device_name(),
                "cxx11_abi": torch._C._GLIBCXX_USE_CXX11_ABI})
        free, _ = torch.cuda.mem_get_info()
        if free < 8 * 2**30:
            record({"status": "BLOCKED_MEMORY", "free_bytes": free})
            return 1
        unsupported = 0
        for case in cases():
            if perf_counter() >= deadline:
                record({"status": "STOPPED_BUDGET"})
                return 1
            if case[0] == "bf16" and not torch.cuda.is_bf16_supported():
                record({"case": case, "status": "NOT_SUPPORTED", "reason": "CUDA device lacks BF16"})
                unsupported += 1
                continue
            try:
                outcome = measure_case(Mamba2, case)
            except NotImplementedError as error:
                record({"case": case, "status": "NOT_SUPPORTED", "reason": str(error)})
                unsupported += 1
                continue
            except Exception as error:
                record({"case": case, "status": "FAIL", "reason": f"{type(error).__name__}: {error}"})
                return 1
            record({"case": case, **outcome})
            if outcome["status"] == "FAIL":
                return 1
            if max(outcome[key]["peak_reserved_bytes"] for key in ("reference_profile", "official_profile")) > 6 * 2**30:
                record({"case": case, "status": "STOPPED_MEMORY"})
                return 1
        record({"status": "MATRIX_FINISHED", "unsupported_cases": unsupported})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
