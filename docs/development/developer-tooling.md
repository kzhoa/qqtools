# Developer tooling maintenance

The public interface is `./scripts/dev test`, `./scripts/dev preflight`, and
`./scripts/dev env`. Install uv on PATH; no global tox, Python selection, shell
configuration changes, or environment activation are required. Initial setup
requires network access to Python distributions and package indexes. uv settings
that disable Python downloads must be adjusted when no compatible Python exists.
For restricted networks, configure `UV_DEFAULT_INDEX` for uv installations.
The tox-uv backend does not use pip configuration files. Tox forwards the UV
index, cache, link-mode, and certificate settings listed in `tox.ini` to both
test and packaging environments. No mirror is hardcoded in the repository.
CI's initial pip bootstrap still uses pip's own configuration.

## Platforms and prerequisites

The executable entry point uses `env -S` on Linux/macOS. Where shebang execution
is unavailable, use `uv run --script scripts/dev test` (and likewise for other
commands). Full preflight requires Linux, checked before tox installs project
dependencies. Other platforms may use `test` and `env` subject to the
dependencies and selected tests supporting their platform.

### Clock health for qexp lifecycle tests

LI-03's natural lease-expiry cases require a measured clock error bound of at
most 100 ms. qexp supports both chrony and Linux `adjtimex` observations. A large
kernel error bound does not necessarily mean the clock is actually that far off.
If kernel clock information is unavailable, unsynchronized, or exceeds the test
limit, install and configure chrony to obtain an independent measurement. On
Debian/Ubuntu, install the system package with `sudo apt-get install chrony`;
installing qqtools does not install this service. Chrony is unnecessary when the
kernel provider already satisfies the required bound.

In Docker or another container without `CAP_SYS_TIME`, configure the chrony
daemon to run with `-x`. This mode measures against reachable NTP sources without
adjusting the host's system clock. Configure the existing service or container
startup command rather than launching competing daemons. In containers without
an init system, arrange startup explicitly and retain the configuration in the
container image or provisioning setup so recreation does not lose it. See the
[chronyd options](https://chrony-project.org/doc/4.9/chronyd.html).

Check `chronyc tracking -n` and allow the initial measurements to converge before
running clock-sensitive tests. qexp includes system offset, half the root delay,
root dispersion, observation age, drift, and a safety margin in its bound;
`Leap status: Normal` alone does not establish qualification. Keep chrony running
between tests: startup convergence is an environment preparation cost, not a
per-test requirement.

Installation alone cannot guarantee a qualifying measurement. If NTP is
unreachable or the measured bound remains above 100 ms, resolve the time-source
or host-clock issue; do not widen LI-03's threshold or skip its cases. After
preparing the environment, verify with:

```bash
./scripts/dev test tests/integration/qexp/test_agent_lifecycle_independence.py::test_li03_real_peer_observes_natural_lease_expiry -q
```

## Environment ownership

uv reads PEP 723 metadata in `scripts/dev`, obtains or reuses Python 3.13, and
caches an isolated script environment containing pinned tox, tox-uv, and uv. Compatible
system Python installations are allowed. The Python range does not automatically
upgrade an existing interpreter to the newest patch release; maintainers update
uv/Python periodically. No `.python-version` or global default Python is needed.

Primary development constraints live in [`dev-profiles.toml`](../../dev-profiles.toml)
while `pyproject.toml` stays unpinned for published package consumers.
`default_profile` selects the active default development profile (for example
`cu128`); optional named profiles (such as `cu132` or older research stacks)
record maintainer-verified primary combinations without locking dozens of minor
transitive packages.

Run `./scripts/dev env` once on a new machine (or whenever a shared environment
is missing dependencies). Select the printed interpreter in the IDE. The default
is `~/.local/share/qqtools/tox/unit/bin/python` (`unit/Scripts/python.exe` on
Windows). The parent directory can be set with `QQTOOLS_TOX_WORK_DIR`, otherwise
it follows `XDG_DATA_HOME/qqtools/tox` when `XDG_DATA_HOME` is set. Keep this
directory on persistent local storage (never `/dev/shm`); keep `TMPDIR` and
`QEXP_GATE_REPORT_DIR` independent. Existing repository `.venv` directories are
untouched.

**Worktree reuse policy:** New compatible worktrees must reuse the shared
default `~/.local/share/qqtools/tox/unit` environment. Do not create a separate
`QQTOOLS_TOX_WORK_DIR` per branch or agent for ordinary feature work.

- Select a reviewed optional profile via `QQTOOLS_DEV_PROFILE=<name>` (stored
  under `<tox_work_dir>/profiles/<name>`, isolated from `unit` and shared across
  worktrees selecting `<name>`). Setting `QQTOOLS_DEV_PROFILE` to `default` or
  the active `default_profile` name maps to `<tox_work_dir>/unit`. Optional
  profiles support `./scripts/dev env` and `./scripts/dev test`; `./scripts/dev
  preflight` always requires the active `default_profile` on Python 3.13 + Linux.
- Use an explicit `QQTOOLS_TOX_WORK_DIR` override only when two branches define
  incompatible constraints under the same profile name, when testing uncommitted
  dependency changes, or when verifying clean provisioning/rollback in isolation.

Only `env` provisions shared interpreters. It acquires a cooperative POSIX
`flock` exclusive lock on a sibling `.lock` file (`unit.lock` or
`profiles/<name>.lock`; pass `--no-wait` to fail immediately when busy),
validates virtual environment integrity and primary/native CUDA stack
compatibility with isolated `python -I -B`, constrains existing compatible
packages together with the profile's primary constraints, dry-run checks for
unexpected removals, and installs **dependencies only** (`-r pyproject.toml`
plus profile extras and `extra_deps`, without installing editable `qqtools`).
Any legacy editable `qqtools` distribution in the shared interpreter is removed
only after post-install validation succeeds. If an existing environment has
incompatible primary constraints or an incompatible CUDA native family, `env`
fails closed before modifying disk and prints recovery options (never performing
an additive in-place CUDA upgrade). On Linux when provisioning the default
profile, `env` sequentially provisions `<tox_work_dir>/qexp-minimal` under its
own sibling lock (`qexp-minimal.lock`).

`test` and `preflight` acquire a shared `LOCK_SH` read lock (allowing parallel
read-only worktrees) and invoke the managed interpreter directly with the
current checkout's `src` on `PYTHONPATH`, bounded numerical threads, and
sanitized pytest environment variables. They never install packages. Nested
`./scripts/dev env` calls against an ancestor-locked environment fail fast
instead of deadlocking. Cooperative locks coordinate participating `./scripts/dev`
invocations; unmanaged IDE runs and long-lived detached `qexp` daemons rely on
immutable/stable environments.

Focused `test` runs need only their actual dependencies plus `pytest` and
`pytest-xdist`, warning on stderr if an installed package violates the selected
profile's constraints without blocking unrelated tests. `preflight` enforces
full `pyproject.toml` requirements, exact/range primary constraints, and
`uv pip check --offline`. For `--full` and `--profile release`, Stage 2 executes
`<tox_work_dir>/qexp-minimal/bin/python` directly under `LOCK_SH` after
verifying installed packages (`-I -B`) contain no forbidden distributions
(`qqtools`, `rich`, `torch`, `triton`, `nvidia-*`, `cuda-*`), running
`--check-minimal-env` first and writing gate reports to a unique per-invocation
subdirectory under `QEXP_GATE_REPORT_DIR` (default `qexp-gate-reports/`).

Because the shared interpreter installs dependencies only (no shared editable
`.pth`), every checkout selects its own `src` explicitly: `./scripts/dev` sets
`PYTHONPATH`, `pytest.ini` + `tests/conftest.py` propagate `src` for direct
`pytest` runs and child processes, and IDEs configure both static analysis and
runtime `PYTHONPATH` (mark `<worktree>/src` as Sources Root in PyCharm;
`.vscode/settings.json` configures `python.analysis.extraPaths` and Linux
integrated terminal `PYTHONPATH`). Unconfigured direct invocations fail fast
with `ModuleNotFoundError` instead of silently importing another worktree.

`test` defaults to `tests/unit`. Explicit pytest paths, node IDs and options
override the defaults. An optional leading `--` is removed. Direct `tox`
commands remain available in repository-local `.tox/` (direct `tox -e unit` is
unconstrained unless `UV_CONSTRAINT` is set; CI shards continue to use
`tox -e qexp-shard`). Avoid pointing tox's unit provisioning at the shared
interpreter because tox may recreate it.

## Shared validation and versions

Local `preflight` and CI `preflight-ci` run `scripts/ci/run_preflight.py`, the sole
gate manifest. The runner rejects non-3.13 Python and non-Linux hosts before
running checks. The local entry point also checks prerequisites before launching validation.
No filtering or skip arguments are accepted by `preflight`.

### Automatic tmpfs acceleration (`/dev/shm`)

On Linux hosts when `TMPDIR` is unset, `tests/conftest.py` automatically
prefers `/dev/shm` whenever it has at least 2 GiB free and passes a
create/write/Unix-socket probe (falling back to `/tmp` or repository `tmp/`
otherwise). This avoids `fsync`/overlayfs contention and speeds up local
`preflight` and `qexp` integration runs.

You can still override the base directory explicitly via `TMPDIR`:

```bash
mkdir -p /dev/shm/qqtools-pytest
TMPDIR=/dev/shm/qqtools-pytest ./scripts/dev preflight
```

The local interpreter inherits `TMPDIR` and tox forwards it through `passenv`, so explicit overrides work for
both `./scripts/dev test` and `./scripts/dev preflight`.

CI continues to obtain Python 3.13 from setup-python, install CPU-only PyTorch
and `.[ci-preflight]`, then invoke `python -m tox run -e preflight-ci`. That tox
environment exposes the prepared interpreter's site-packages. Local full extras
may install GPU-capable PyTorch. A shared gate manifest guarantees the same
commands, not identical dependencies or hardware.

Keep the exact tox, tox-uv, and uv versions synchronized in inline script metadata,
`[tox] requires`, and the `dev`/`ci-preflight` extras. A regression test checks
consistency. Tox can provision these tools when invoked from a bare installation.
The preflight CI bootstrap installs the pinned tools directly in the setup-python
interpreter; preserve this so its system-site-packages environment sees CPU PyTorch.
Python minor
changes require updating the script range, runner guard, IDE validation, and CI
configuration together; workflow changes require explicit owner approval.
Project dependency versions are not fully locked. Reusing caches does not
promise offline operation or byte-for-byte reproducibility.

Ruff explicitly includes the extensionless `scripts/dev` entry point in the
shared lint and formatting gates.

## Installing environments without running gates

For initial provisioning only, maintainers can run:

```bash
./scripts/dev env
```

This prepares dependencies without running validation. Run the standard
test and preflight commands separately. CI environments can reuse the uv cache.
For a cache on a different filesystem from the environments, `UV_LINK_MODE=copy`
explicitly accepts copying. For link-based reuse, place a personal `UV_CACHE_DIR`
on the same filesystem as the environments, provided it supports linking. Neither
choice removes shared-filesystem I/O costs, and neither belongs in committed machine-specific paths.

## Selecting tox gates

Bare `tox` runs only `preflight`, which already includes Unit and the required
Integration selection. Run `unit` or a scoped qexp lane while developing.
Validation preserves `tmp/` diagnostics.
The unused pytest-cov dependency and obsolete pip-cache override are removed;
tox-uv uses the uv cache settings described above.
The CI release profile uses the same shared Python runner as ordinary preflight
and replaces representative qexp coverage with the qexp integration gate.
Source validation runs on Python 3.13.

The unused `check_qexp_shared_filesystem.py` probe has been removed following
[ADR-QEXP-0003](../adr/qexp/0003-remove-filesystem-qualification-gate.md).
Store regression tests retain exclusive-create conflict and JSON readback
coverage; a local sequential probe does not certify cross-host filesystem semantics.

## Action runtime maintenance

Workflows use GitHub-hosted Ubuntu runners. JavaScript actions use Node 24:
checkout v7, setup-python v7, upload-artifact v7, github-script v9, and
softprops/action-gh-release v3. Node 24 actions require runner 2.327.1 or later;
any future self-hosted runner setup must account for each action's requirements.
The PyPI publisher follows its maintained `release/v1` channel and uses a
composite/container implementation. Action runtime versions are independent of
the Python version selected for package tests.

Review [checkout release notes](https://github.com/actions/checkout/releases),
[setup-python release notes](https://github.com/actions/setup-python/releases),
and the other actions' metadata when upgrading majors,
including checkout credential persistence and github-script API changes.
Preserve the owner credential boundary and the read-only PR inspection path.
