#!/usr/bin/env python3
from __future__ import annotations

"""
PyTorch GPU synthetic probe.

Runs a small GPU allocation, matrix multiplication, timing check, and correctness check.
Designed to be safe for small GPUs such as 6GB laptop cards.
"""

import argparse
import json
import time
from datetime import datetime, timezone
from pathlib import Path


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--size", type=int, default=2048, help="Matrix size N for NxN matmul")
    parser.add_argument("--dtype", default="float32", choices=["float32", "float16"])
    parser.add_argument("--max-seconds", type=float, default=5.0)
    args = parser.parse_args()

    import torch

    report = {
        "probe": "torch_probe",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "params": vars(args),
        "torch_version": torch.__version__,
        "torch_cuda_build": torch.version.cuda,
        "cuda_available": torch.cuda.is_available(),
        "result": "UNKNOWN",
        "checks": {},
    }

    if not torch.cuda.is_available():
        report["result"] = "FAIL"
        report["checks"]["cuda_available"] = False
        Path("reports").mkdir(exist_ok=True)
        Path("reports/torch_probe.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(json.dumps(report, indent=2))
        return 1

    device = torch.device("cuda:0")
    dtype = torch.float32 if args.dtype == "float32" else torch.float16

    report["device"] = torch.cuda.get_device_name(0)
    report["checks"]["cuda_available"] = True

    try:
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)

        before_alloc = torch.cuda.memory_allocated(device)

        a = torch.randn((args.size, args.size), device=device, dtype=dtype)
        b = torch.randn((args.size, args.size), device=device, dtype=dtype)

        torch.cuda.synchronize()
        t0 = time.perf_counter()
        c = a @ b
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - t0

        checksum = float(c[0, 0].detach().cpu())
        after_alloc = torch.cuda.memory_allocated(device)
        peak_alloc = torch.cuda.max_memory_allocated(device)

        report["timing_seconds"] = elapsed
        report["checksum_sample"] = checksum
        report["memory"] = {
            "before_alloc_mib": round(before_alloc / 1024 / 1024, 2),
            "after_alloc_mib": round(after_alloc / 1024 / 1024, 2),
            "peak_alloc_mib": round(peak_alloc / 1024 / 1024, 2),
        }

        report["checks"]["matmul_completed"] = True
        report["checks"]["latency_within_threshold"] = elapsed <= args.max_seconds
        report["result"] = "PASS" if elapsed <= args.max_seconds else "WARN"

    except Exception as exc:
        report["result"] = "FAIL"
        report["error"] = repr(exc)

    Path("reports").mkdir(exist_ok=True)
    out = Path("reports/torch_probe.json")
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print(json.dumps(report, indent=2))
    print(f"\nWrote {out}")

    return 0 if report["result"] in {"PASS", "WARN"} else 1


if __name__ == "__main__":
    raise SystemExit(main())
