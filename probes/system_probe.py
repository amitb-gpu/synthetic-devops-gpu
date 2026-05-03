#!/usr/bin/env python3
from __future__ import annotations

"""
System probe for synthetic-devops-gpu.

Collects basic OS, Python, NVIDIA driver, nvidia-smi, nvcc, and PyTorch CUDA facts.
This is intentionally read-only.
"""

import json
import platform
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path


def run_cmd(cmd: list[str]) -> dict:
    exe = shutil.which(cmd[0])
    if exe is None:
        return {
            "command": " ".join(cmd),
            "available": False,
            "returncode": None,
            "stdout": "",
            "stderr": f"{cmd[0]} not found",
        }

    try:
        proc = subprocess.run(
            cmd,
            text=True,
            capture_output=True,
            timeout=20,
            check=False,
        )
        return {
            "command": " ".join(cmd),
            "available": True,
            "returncode": proc.returncode,
            "stdout": proc.stdout.strip(),
            "stderr": proc.stderr.strip(),
        }
    except Exception as exc:
        return {
            "command": " ".join(cmd),
            "available": True,
            "returncode": None,
            "stdout": "",
            "stderr": repr(exc),
        }


def torch_info() -> dict:
    try:
        import torch

        info = {
            "import_ok": True,
            "version": torch.__version__,
            "cuda_available": torch.cuda.is_available(),
            "torch_cuda_build": torch.version.cuda,
            "device_count": torch.cuda.device_count() if torch.cuda.is_available() else 0,
            "devices": [],
        }

        if torch.cuda.is_available():
            for idx in range(torch.cuda.device_count()):
                props = torch.cuda.get_device_properties(idx)
                info["devices"].append(
                    {
                        "index": idx,
                        "name": torch.cuda.get_device_name(idx),
                        "total_memory_mib": round(props.total_memory / 1024 / 1024, 2),
                        "major": props.major,
                        "minor": props.minor,
                        "multi_processor_count": props.multi_processor_count,
                    }
                )

        return info
    except Exception as exc:
        return {
            "import_ok": False,
            "error": repr(exc),
        }


def main() -> int:
    report = {
        "probe": "system_probe",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "platform": {
            "system": platform.system(),
            "release": platform.release(),
            "version": platform.version(),
            "machine": platform.machine(),
            "python": sys.version,
            "executable": sys.executable,
        },
        "commands": {
            "nvidia_smi": run_cmd(
                [
                    "nvidia-smi",
                    "--query-gpu=name,driver_version,memory.total,memory.used,temperature.gpu,power.draw,power.limit",
                    "--format=csv,noheader,nounits",
                ]
            ),
            "nvcc": run_cmd(["nvcc", "--version"]),
        },
        "torch": torch_info(),
    }

    Path("reports").mkdir(exist_ok=True)
    out = Path("reports/system_probe.json")
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print(json.dumps(report, indent=2))
    print(f"\nWrote {out}")

    torch_ok = report["torch"].get("cuda_available") is True
    nvidia_ok = report["commands"]["nvidia_smi"]["returncode"] == 0

    if torch_ok and nvidia_ok:
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
