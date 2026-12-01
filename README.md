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
numbered device scans, reference calibration selection, incremental TSV storage, and alignment
commands. The hardware example is `examples/experiment_cli.py`; inspect `--help` before
using it and adapt `examples/experiment.toml` to the installation.
For an all-virtual production CLI demonstration, see
`examples/virtual-experiment.toml` and the command in
[the experiment guide](docs/eqe-experiment.md). It exercises reference then DUT
scans and writes results under `examples/virtual-measurements/`; its simulated
signals do not validate instrument behavior. The virtual TOML extends the
hardware template and overrides its resource addresses, explicit adapter modes,
and output directories. Configuration overlays and inferred instrument roles
are described in the [experiment guide](docs/eqe-experiment.md).

## Installation

Install from the repository using pip:

```sh
python -m pip install .
```

For development, use a virtual environment and an editable installation:

```sh
uv venv --python 3.13
uv pip install -e '.[dev,hardware,postprocessing]'
```

Install the optional drivers for the concrete hardware adapters with
`python -m pip install '.[hardware]'`. This extra installs the six supported
drivers from their GitHub repositories; see the
[hardware adapter guide](docs/concrete-adapters.md) for configuration details.
The package has no runtime dependencies. NumPy and SciPy are available through
the optional `postprocessing` extra for numerical post-processing examples.

Packaging is configured entirely in `pyproject.toml`. Installation and use
require Python 3.13 or newer.

To build a source distribution and wheel:

```sh
uv build
```

## Code quality

Use ty for type checking and Ruff for linting and formatting. Run them through
uv; --no-sync uses the environment prepared by uv pip install above. Run these checks
before committing Python changes; CI runs the same checks on pushes and pull requests:

```sh
uv run --no-sync ruff check .
uv run --no-sync ruff format --check .
uv run --no-sync ty check
uv run --no-sync python -m unittest discover -s tests
```

A unit-test environment can install `.[dev,postprocessing]` without native
drivers. The full development environment above supports native type checking
and installed-driver integration:

```sh
uv pip install -e '.[dev,hardware,postprocessing]'
uv run --no-sync ty check
uv run --no-sync python -m unittest discover -s tests/integration
```

CI runs two Python 3.13 jobs: unit tests without driver packages, and native-driver
integration with those packages installed. All test fixtures, fake transports,
and contract assertions live in this repository under `tests/support/` and
`tests/integration/`; no driver repository's test infrastructure is imported.

Apply formatting with `uv run --no-sync ruff format .`. Tool versions and configuration
are maintained in `pyproject.toml`. Ruff checks the library and examples, and
ty checks the library and examples.

The hardware-free post-processing example can be run with:

```sh
uv pip install -e '.[postprocessing]'
uv run --no-sync python examples/integrated_jsc.py
```

It integrates fractional EQE with spectral irradiance in W/m²/nm using Simpson
integration and elementary charge, returning current density in mA/cm².
