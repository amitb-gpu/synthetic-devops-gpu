# synthetic-devops-gpu

Synthetic DevOps probes for GPU-enabled developer, AI, and infrastructure environments.

synthetic-devops-gpu is a lightweight open-source probe suite for actively testing whether a GPU-enabled system can execute real accelerated workflows. Instead of only asking whether a GPU is visible, the project checks whether the CUDA/PyTorch stack, NVIDIA driver, GPU memory allocation, and basic compute path are actually usable.

Traditional synthetic monitoring asks:

    Can a user complete the workflow?

For GPU and AI infrastructure, the equivalent question is:

    Can this machine still execute the accelerated workflow correctly, within expected latency and resource bounds?

This project brings that synthetic-monitoring mindset to CUDA, PyTorch, GPU DevOps, AI infrastructure, and eventually NCCL/MPI/OpenMP/HPC workflows.

## Why this exists

GPU systems often appear healthy while still being operationally fragile.

Examples:

- nvidia-smi works, but PyTorch cannot use CUDA.
- PyTorch sees the GPU, but memory allocation fails.
- The driver supports one CUDA version, while nvcc reports another toolkit version.
- A machine is up, but accelerated workloads are slow, broken, or misconfigured.
- Developer environments differ from production environments in subtle ways.
- WSL2, laptop GPUs, native Linux, and data-center GPUs expose different levels of telemetry.

This repo is designed to expose those realities clearly.

It does not try to replace observability stacks such as Prometheus, OpenTelemetry, or NVIDIA DCGM. Instead, it provides small active probes that can be run locally, in CI, during environment setup, or before launching expensive workloads.

## Current v0.1 capabilities

The first version includes:

- NVIDIA driver visibility check through nvidia-smi
- CUDA compiler visibility check through nvcc --version
- PyTorch import and CUDA availability check
- GPU device inventory
- GPU memory allocation probe
- PyTorch GPU matrix multiplication probe
- Latency threshold check
- JSON report generation under reports/

The current probe set is intentionally small. The goal of v0.1 is to prove the basic pattern:

    Run a synthetic infrastructure check, classify the result, and emit a structured report.

## Tested initial environment

Initial development was tested under WSL2 using:

    OS/kernel:          Linux under WSL2
    GPU:                NVIDIA RTX A1000 6GB Laptop GPU
    NVIDIA driver:      595.71
    Driver CUDA level:  13.2 reported by nvidia-smi
    PyTorch:            2.11.0+cu130
    Torch CUDA build:   13.0
    nvcc toolkit:       11.8
    Python:             3.11

This mixed stack is intentional and realistic. Many developer machines have different NVIDIA driver, CUDA toolkit, and framework CUDA versions. The probes report those differences instead of hiding them.

## Quick start

Create and activate the Conda environment:

    conda env create -f environment.yml
    conda activate synthetic-devops-gpu

Or, if you already created the environment manually:

    conda activate synthetic-devops-gpu

Run all current probes:

    ./scripts/run_all.sh

## Example output

A successful run looks like this:

    === synthetic-devops-gpu: system probe ===
    Wrote reports/system_probe.json

    === synthetic-devops-gpu: torch probe ===
    Wrote reports/torch_probe.json

    All probes completed.

Example PyTorch GPU probe result:

    GPU:                    NVIDIA RTX A1000 6GB Laptop GPU
    Torch CUDA available:   true
    Torch CUDA build:       13.0
    Matrix size:            2048 x 2048
    Dtype:                  float32
    Result:                 PASS
    Timing:                 ~0.07 sec
    Peak GPU allocation:    ~56 MiB

## Repository layout

    synthetic-devops-gpu/
    ├── README.md
    ├── LICENSE
    ├── environment.yml
    ├── pyproject.toml
    ├── probes/
    │   ├── system_probe.py
    │   ├── torch_probe.py
    │   └── api_probe.py
    ├── scripts/
    │   ├── run_all.sh
    │   └── doctor.sh
    ├── configs/
    │   └── wsl_local.yaml
    ├── reports/
    ├── examples/
    └── docs/

## Current probes

### probes/system_probe.py

Collects basic system facts:

- OS and kernel
- Python version and executable path
- nvidia-smi availability
- NVIDIA GPU name, driver version, memory usage, temperature, and power draw
- nvcc --version
- PyTorch version
- PyTorch CUDA availability
- CUDA build version used by PyTorch
- GPU device properties

Output:

    reports/system_probe.json

### probes/torch_probe.py

Runs a small GPU workload using PyTorch:

- Allocates two GPU matrices
- Runs matrix multiplication
- Synchronizes CUDA timing
- Records elapsed time
- Records sample checksum
- Records current and peak GPU memory allocation
- Classifies the result as PASS, WARN, or FAIL

Output:

    reports/torch_probe.json

## Design philosophy

This project follows a few simple rules:

1. Prefer active probes over passive assumptions.
2. Treat environment mismatches as reportable facts, not immediate failures.
3. Emit structured reports that can be read by humans and automation.
4. Keep default probes safe for laptop GPUs.
5. Make failures explainable.
6. Build toward CI/CD, MLOps, HPC, and production-readiness workflows.

The long-term goal is to make GPU infrastructure validation feel as normal as running unit tests.

## Roadmap

Planned additions:

- CUDA C++ compile-and-run probe
- OpenMP CPU parallelism probe
- MPI launch and rank probe
- NCCL communication probe
- API synthetic check
- Full transaction/journey checks
- Markdown report generation
- Prometheus/OpenTelemetry export
- GitHub Actions CPU-only validation
- Native Linux GPU profile
- WSL2-specific compatibility profile
- Data-center GPU profile

## WSL2 note

WSL2 is useful for local CUDA and PyTorch development, and this repo supports WSL2 as a first-class local development environment.

However, WSL2 may expose different behavior than native Linux for some GPU management, telemetry, networking, MPI, NCCL, RDMA, and data-center monitoring features.

Recommended interpretation:

    WSL2:          Good for local CUDA/PyTorch synthetic probes.
    Native Linux:  Recommended for NCCL, MPI, RDMA, DCGM, and production-style GPU observability.

## Safety

The current probes are intentionally small and should be safe on laptop GPUs.

They are read-only except for writing local report files under:

    reports/

The default PyTorch probe uses a small matrix multiplication workload and does not attempt to saturate the GPU.

## Status

Current status:

    Version: 0.1 prototype
    State:   Working local proof of concept
    Scope:   Single-node GPU synthetic DevOps checks

This repo is early but functional.

## License

MIT
