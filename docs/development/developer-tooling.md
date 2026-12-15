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

Run `./scripts/dev env` once on a new machine. Select the printed interpreter
in the IDE. The default is `~/.local/share/qqtools/tox/unit/bin/python`
(`unit/Scripts/python.exe` on Windows). The parent directory can be set with
`QQTOOLS_TOX_WORK_DIR`, otherwise it follows `XDG_DATA_HOME/qqtools/tox`
when XDG_DATA_HOME is set. Existing repository `.venv` directories are untouched.

Only `env` provisions the shared interpreter. It reuses a compatible Python 3.13
virtual environment, takes a temporary constraints snapshot of installed
non-editable dependencies, and installs editable `.[full]` and pytest-xdist.
The snapshot excludes qqtools itself. A version conflict requires deliberate
resolution. To try incompatible versions, set `QQTOOLS_TOX_WORK_DIR` to a
different directory for all commands. Run provisioning serially across worktrees.
A fresh installation can download large PyTorch packages.

`test` and the local source stage of `preflight` invoke that interpreter directly
with the current checkout's `src` on PYTHONPATH and bounded numerical threads.
They never install packages into it. Focused tests need only their actual
dependencies plus pytest and pytest-xdist. Preflight checks full requirements
and installed dependency consistency before running the gate. Rerun
`./scripts/dev env` to add missing dependencies. For multiple worktrees,
mark each checkout's `src` as a source root in its IDE. The shared editable
installation points to the last checkout used for provisioning.

`test` defaults to `tests/unit`. Explicit pytest paths, node IDs and options
override the defaults. An optional leading `--` is removed.
The isolated qexp integration stage still uses tox and can require network access.
Direct tox commands default to the repository `.tox/`. Avoid pointing tox's
unit provisioning at the shared interpreter because tox may recreate it.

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
