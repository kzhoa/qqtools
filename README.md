<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="static/colorways/logo-cobalt-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="static/colorways/logo-cobalt-light.svg">
    <img alt="qqtools" src="static/logo-light.svg" width="300">
  </picture>
</p>

<p align="center">
  <strong>A lightweight PyTorch toolkit for deep learning.</strong>
</p>

<p align="center">
  <a href="https://pypi.org/project/qqtools/"><img alt="PyPI" src="https://img.shields.io/pypi/v/qqtools?color=blue"></a>
  <a href="https://www.python.org/"><img alt="Python" src="https://img.shields.io/badge/python-3.12%2B-blue"></a>
  <a href="LICENSE"><img alt="License: MIT" src="https://img.shields.io/badge/license-MIT-green"></a>
  <a href="https://pepy.tech/projects/qqtools"><img alt="PyPI Downloads" src="https://static.pepy.tech/personalized-badge/qqtools?period=total&units=ABBREVIATION&left_color=GREY&right_color=BRIGHTGREEN&left_text=PyPI+Downloads"></a>
</p>

## Overview

`qqtools` provides self-contained, pip-installable building blocks for deep learning and scientific ML workflows without fragile native extension chains. Major components are decoupled via optional extras so each can be adopted independently.

| Component | Description | Guide |
| --- | --- | --- |
| **`qexp`** | Shared-filesystem experiment queue and GPU/CPU scheduler for single- and multi-host Linux clusters (no central database or Slurm required) | [qexp Guide](docs/guides/qexp.md) |
| **`qneighbor`** | Batched 3D OBC/PBC neighbor-list search with pluggable CUDA (Warp, Triton) and CPU (SciPy) backends | [qneighbor Guide](docs/guides/qneighbor.md) |
| **`qpipeline`** | Minimal config-driven PyTorch training scaffold with automatic `qexp` live-progress integration | [qpipeline Guide](docs/guides/qpipeline.md) |
| **Core Utilities** | Containers, scoped context, config/serialization helpers, and auxiliary plugins | [qConfig Reference](docs/qConfig_en.md) |

## Installation

Python 3.12+ is the tested baseline (`torch>=2.4` recommended; package metadata still permits installation on Python 3.11, though CI no longer verifies 3.11).

```bash
# Core utilities (includes CPU SciPy backend for qneighbor)
pip install qqtools

# Multi-host Linux experiment queue (qexp CLI)
pip install "qqtools[exp]"

# 3D neighbor search Warp GPU backend (independent of [full])
pip install "qqtools[qneighbor]"

# General-purpose full installation (data, std, plugins, exp, dev)
pip install "qqtools[full]"
```

## Quick Start

### 1. Multi-Host Experiment Queue (`qexp`)

Initialize a shared Project directory on Linux, queue runs, and monitor progress across one or multiple GPU hosts:

```bash
cd /mnt/share/myproject
qexp up --init                 # create .qexp, register this machine, and start the global agent
qexp run --name demo1 -- python train.py -c config1.yaml
qexp run --name demo2 --depends-on @last -- python train.py -c config2.yaml

qexp ps                        # bounded queue summary (or: qexp ps --watch)
qexp show @last --watch        # live status and progress
qexp logs @last --follow       # raw stdout/stderr stream
qexp gpus 0,2,3                # live GPU allowlist update (no agent restart required)
```

Key capabilities:
- **Zero-server coordination**: Multiple Linux machines share one `.qexp` Project root on a shared filesystem with lease-based claims, spillover, and crash recovery.
- **One global agent per host**: A single `qexp agent` manages a host's GPU/CPU resource pool across all enrolled Projects.
- **Structured & scriptable**: Supports YAML manifests (`qexp run -f runs.yaml`), `--format json`, idle-job policies, and optional Feishu terminal notifications.

See the [qexp User Guide](docs/guides/qexp.md) (including architecture diagram, Schema 6 operation, and Python API).

### 2. Batched 3D Neighbor Search (`qneighbor`)

Compute open-boundary (OBC) or periodic-boundary (PBC) neighbor lists on CUDA (Warp or Triton) or CPU (SciPy) with a unified tensor contract:

```python
from qqtools.plugins.qneighbor import neighbor_list

# Open boundary conditions (pbc=False by default)
edge_index, cell_offsets = neighbor_list(positions, cutoff=5.0, batch=batch)

# Periodic boundary conditions
edge_index, cell_offsets = neighbor_list(
    positions, cutoff=6.0, batch=batch, cell=cell, pbc=pbc
)
```

Key capabilities:
- **Explicit backend selection by import path**: `qqtools.plugins.qneighbor` (default CUDA: Warp with Triton fallback), `.cuda.warp`, `.cuda.triton`, and `.cpu` (SciPy) all export the same search API.
- **Dedicated boundary entry points**: `neighbor_list_obc` (`radius_graph`) and `neighbor_list_pbc` skip generic boundary checks to avoid CUDA synchronization.
- **Pure-pip workflow**: No custom PyG CUDA extension compilation required.

See the [qneighbor User Guide](docs/guides/qneighbor.md) for backend contracts, CPU/GPU behavior, and limits.

## Development & Verification

Install [uv](https://docs.astral.sh/uv/getting-started/installation/); the repository manages Python and test dependencies automatically with no manual environment activation:

```bash
# Prepare the shared Python 3.13 environment once for the IDE and local checks
./scripts/dev env

# Run unit tests (accepts standard pytest arguments)
./scripts/dev test
./scripts/dev test tests/unit/qexp -q

# Full feature preflight gate (Linux)
./scripts/dev preflight
```

Engineering and governance guides:
- [Development Workflow](docs/development/development-workflow.md) · [Code Style](docs/development/code-style.md) · [Developer Tooling](docs/development/developer-tooling.md)
- [Documentation Guide](docs/development/documentation-guide.md) · [Test Governance](docs/development/test-governance.md)
- [Repository Governance](docs/development/repository-governance.md) · [Compatibility Governance](docs/development/compatibility-governance.md)

## Citation

If you use `qqtools` (or its `qexp` / `qneighbor` modules) in your research, please cite the software repository:

```bibtex
@software{qqtools,
  title  = {qqtools: A Lightweight PyTorch Toolkit for Deep Learning},
  author = {qq},
  url    = {https://github.com/kzhoa/qqtools},
  license = {MIT}
}
```

## License

Released under the [MIT License](LICENSE).
