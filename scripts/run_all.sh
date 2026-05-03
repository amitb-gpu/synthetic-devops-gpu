#!/usr/bin/env bash
set -euo pipefail

mkdir -p reports

echo "=== synthetic-devops-gpu: system probe ==="
python probes/system_probe.py

echo ""
echo "=== synthetic-devops-gpu: torch probe ==="
python probes/torch_probe.py --size 2048 --dtype float32

echo ""
echo "All probes completed."
