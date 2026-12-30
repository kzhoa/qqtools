# Developer tooling

Public CLI: `./scripts/dev test`, `./scripts/dev preflight`, `./scripts/dev env` (fallback when shebang `env -S` unavailable: `uv run --script scripts/dev ...`). Requires `uv` on `PATH`; no global tox/venv activation needed. Configure `UV_DEFAULT_INDEX` on restricted networks (tox-uv ignores pip config; CI bootstrap still uses pip config).

## Environment ownership

- `scripts/dev` (PEP 723) obtains Python 3.13 + pinned `tox`/`tox-uv`/`uv`. Keep those exact versions synced across `scripts/dev`, `[tox] requires`, and `dev`/`ci-preflight` extras (enforced by regression test).
- Primary dev constraints live in [dev-profiles.toml](../../dev-profiles.toml) (`pyproject.toml` stays unpinned for consumers).
- **Shared interpreter root:** `${QQTOOLS_TOX_WORK_DIR:-${XDG_DATA_HOME:-$HOME/.local/share}/qqtools/tox}` on persistent local storage (never `/dev/shm`; keep `TMPDIR` and `QEXP_GATE_REPORT_DIR` separate). Existing repo `.venv` is untouched.
- **Worktree reuse policy:** Compatible worktrees MUST reuse the default `<tox_work_dir>/unit` interpreter. Do not set per-worktree `QQTOOLS_TOX_WORK_DIR` unless testing incompatible constraints under the same profile name, uncommitted dep edits, or clean provisioning/rollback.
  - Optional profile: `QQTOOLS_DEV_PROFILE=<name>` -> `<tox_work_dir>/profiles/<name>` (`default` or active `default_profile` maps to `unit`). Profiles in `dev-profiles.toml` are verified starter recipes for `./scripts/dev env`; `./scripts/dev test` and `./scripts/dev preflight` accept any selected `dev` profile on Python 3.13 + Linux.
- **Provisioning (`./scripts/dev env`):** Only `env` installs packages. Acquires exclusive `flock` (`unit.lock` / `profiles/<name>.lock`; `--no-wait` fails fast), validates venv + CUDA native stack via `python -I -B`, installs **dependencies only** (no editable `qqtools` `.pth`; removes legacy editable `qqtools` after validation), and on Linux default profile also provisions `<tox_work_dir>/qexp-minimal` (`qexp-minimal.lock`). Fails closed on incompatible CUDA family (never additive in-place CUDA upgrade).
- **Execution (`test` / `preflight`):** Acquire shared `LOCK_SH`, never install packages, pass current checkout's `src` via `PYTHONPATH`. Nested `env` under an ancestor lock fails fast. Every checkout resolves its own `src` via `scripts/dev`, `pytest.ini`/`tests/conftest.py`, or IDE config (`.vscode/settings.json` / PyCharm Sources Root); unconfigured direct runs fail fast with `ModuleNotFoundError`.
- **Defaults & flags:** `test` defaults to `tests/unit` (explicit paths/node IDs/options override; leading `--` stripped). Both `test` and `preflight` warn rather than block when an already-working environment drifts from a starter profile's version pins or CUDA family; `preflight` enforces `pyproject.toml` + `extra_deps` and `uv pip check --offline`. Stage 2 (`--full` / `--profile release`) runs `qexp-minimal/bin/python` after asserting no forbidden packages (`qqtools`, `rich`, `torch`, `triton`, `nvidia-*`, `cuda-*`) and writes reports under `QEXP_GATE_REPORT_DIR` (default `qexp-gate-reports/`).
- **Direct `tox`:** Runs in repo-local `.tox/` (never point tox provisioning at the shared interpreter). Bare `tox` runs `preflight`. Cross-FS cache reuse requires `UV_LINK_MODE=copy` or `UV_CACHE_DIR` on the same FS.

## Tmpfs acceleration (`/dev/shm`)

On Linux with `TMPDIR` unset, `tests/conftest.py` auto-selects `/dev/shm` if `>=2 GiB` free and writable with Unix sockets (else `/tmp` or repo `tmp/`). Override explicitly:

```bash
mkdir -p /dev/shm/qqtools-pytest
TMPDIR=/dev/shm/qqtools-pytest ./scripts/dev preflight
```

## Clock health for qexp lifecycle tests

- `LI-03` natural lease-expiry requires measured clock error bound `<= 100 ms` (chrony or Linux `adjtimex`). Never widen `LI-03`'s threshold or skip cases.
- If kernel clock info is missing or exceeds 100 ms: install `chrony` (`sudo apt-get install chrony`). In containers without `CAP_SYS_TIME`, run `chronyd -x` (measures NTP without stepping host clock) and wait for `chronyc tracking -n` convergence (`Leap status: Normal` alone is insufficient—qexp sums offset, half root delay, dispersion, age, drift, and safety margin).
- Verify:

```bash
./scripts/dev test tests/integration/qexp/test_agent_lifecycle_independence.py::test_li03_real_peer_observes_natural_lease_expiry -q
```

## Validation runner & Action runtimes

- Local `./scripts/dev preflight` (which invokes the shared `unit` Python directly with `--lane all`), `tox -e preflight`, and GitHub Actions parallel lanes (`preflight-static`, `preflight-qexp-unit`, `preflight-qexp-rep`, `preflight-core` via `--lane`) share [run_preflight.py](../../scripts/ci/run_preflight.py) (enforces Python 3.13 + Linux; public `./scripts/dev preflight` keeps `--lane` internal). Ruff checks extensionless `scripts/dev` too.
- Python minor bump requires updating `scripts/dev`, runner guard, IDE validation, and CI together (workflow edits need owner approval).
- GitHub Actions run on Ubuntu with Node 24 JS actions (`checkout@v7`, `setup-python@v7`, `upload-artifact@v7`, `github-script@v9`, `softprops/action-gh-release@v3`; requires runner `>=2.327.1`) and PyPI `release/v1`. Preserve owner credential boundary and read-only PR inspection on upgrades.
