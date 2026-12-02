# eqe

EQE measurement functions for laboratory instruments.

For measurement setup and operating trade-offs, see the
[SR830 experiment configuration guide](docs/experiment-configuration.md).

The [instrument interfaces guide](docs/instruments.md) covers explicit
configuration-driven factories, attributes, shared resources, and sessions. The
main electrical roles are `LockInAmplifier`, `CurrentToVoltageConverter`, and
per-channel `LEDDriver`. The [concrete hardware adapters guide](docs/concrete-adapters.md)
covers the six optional device adapters and their installation requirements.

The [EQE experiment guide](docs/eqe-experiment.md) describes named sample and
numbered device scans, reference calibration selection, mirrored TSV storage, and utility
(alignment) commands. The hardware example is `examples/experiment_cli.py`; inspect `--help` before
using it and adapt `examples/experiment.toml` to the installation.
For an all-virtual production CLI demonstration, see
`examples/virtual-experiment.toml` and the command in
[the experiment guide](docs/eqe-experiment.md). It exercises reference then DUT
scans and writes results under `examples/virtual-measurements/`; its simulated
signals do not validate instrument behavior. The virtual TOML extends the
hardware template and overrides its resource addresses, explicit adapter modes,
and output directories. Configuration overlays and inferred instrument roles
are described in the [experiment guide](docs/eqe-experiment.md).

The [experiment-control server](docs/server.md) (`eqe-server`, the `server`
extra) runs scans and utilities for graphical clients and scripts over HTTP and
a WebSocket, one operation at a time, with a cooperative stop.
The [experiment-control GUI](docs/gui.md) (`eqe-gui`, the `gui` extra) is a
NiceGUI page for that server, generated from its description of the configured
settings, with live current and EQE plots. Check a real installation with the
[hardware acceptance checklist](docs/hardware-acceptance.md) before relying on
them.

## Quick start

To run the experiment server and GUI on one computer, start the launcher for
your system from the repository folder. It installs [uv](https://docs.astral.sh/uv/)
if needed (git must already be installed, to fetch the instrument drivers),
installs the locked dependencies, starts both services, and opens the page in
your default browser:

| System | Launcher |
|---|---|
| Windows | double-click `launchers\start-eqe-windows.cmd` |
| macOS | double-click `launchers/start-eqe-macos.command` |
| Linux | run `launchers/start-eqe-linux.sh` |

Pass your installation's configuration with `--config FILE`, or set the
`EQE_CONFIG` environment variable; otherwise the hardware-free virtual example
is used. Press Ctrl-C in the launcher's window to stop. See
[the GUI guide](docs/gui.md#starting-everything-on-one-computer) for details.

## Installation

Install from the repository using pip:

```sh
python -m pip install .
```

For development, use [uv](https://docs.astral.sh/uv/). It installs the Python
version pinned in `.python-version` and the exact dependency versions in
`uv.lock`, including each native driver at a locked commit:

```sh
uv sync --all-extras
```

Install the optional drivers for the concrete hardware adapters with
`python -m pip install '.[hardware]'`. This extra installs the six supported
drivers from their GitHub repositories; see the
[hardware adapter guide](docs/concrete-adapters.md) for configuration details.
The package has no runtime dependencies. NumPy and SciPy are available through
the optional `postprocessing` extra for numerical post-processing examples.

Packaging is configured entirely in `pyproject.toml`. Installation and use
require Python 3.13 or newer. To move the drivers to their latest commits, run
`uv lock --upgrade-package <driver>` (or `uv lock --upgrade` for everything) and
commit the updated `uv.lock`.

To build a source distribution and wheel:

```sh
uv build
```

## Code quality

Use ty for type checking, Ruff for linting and formatting, and pytest for tests.
Run these checks before committing Python changes; CI runs the same checks on
pushes and pull requests:

```sh
uv run ruff check .
uv run ruff format --check .
uv run ty check
uv run pytest
```

Tests under `tests/drivers/` exercise the adapters and the CLI through the
installed native drivers, using each driver's own virtual instrument rather
than copies of driver behavior. The rest of `tests/` needs no drivers. CI also
checks that the library works without them:

```sh
uv sync --extra postprocessing
uv run pytest --ignore=tests/drivers
```

Apply formatting with `uv run ruff format .`. Tool versions and configuration
are maintained in `pyproject.toml`.

The hardware-free post-processing example can be run with:

```sh
uv run python examples/integrated_jsc.py
```

It integrates fractional EQE with spectral irradiance in W/m²/nm using Simpson
integration and elementary charge, returning current density in mA/cm².

To see how the GUI renders, `tools/gui_screenshot.py --demo` serves the virtual
setup, runs scans, and saves a screenshot from headless Chromium; see
[the GUI guide](docs/gui.md#checking-the-page-visually).
