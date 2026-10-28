# eqe

EQE measurement functions for laboratory instruments.

The agreed [instrument abstraction design and implementation plan](docs/instrument-abstraction-plan.md)
describes upcoming configuration-driven factories and interfaces; it is not yet implemented.

## Installation

Install from the repository using pip:

```sh
python -m pip install .
```

For development, use a virtual environment and an editable installation:

```sh
python3 -m venv .venv
.venv/bin/python -m pip install -e '.[dev]'
```

The optional instrument libraries can be installed with
`python -m pip install '.[testing]'`. This extra does not include a test runner.

Packaging is configured entirely in `pyproject.toml`. Installation and use
require Python 3.10 or newer.

To build a source distribution and wheel:

```sh
python -m pip install build
python -m build
```

## Code quality

Use ty for type checking and Ruff for linting and formatting. Run these checks
before committing Python changes; CI runs the same checks on pushes and pull requests:

```sh
.venv/bin/ruff check .
.venv/bin/ruff format --check .
.venv/bin/ty check
```

Apply formatting with `.venv/bin/ruff format .`. Tool versions and configuration
are maintained in `pyproject.toml`. Ruff checks the library and examples. ty
excludes the legacy `examples/example.py`, whose scan API is outdated. Narrow
inline suppressions cover optional hardware imports and the existing obsolete
SciPy `simps` call; these do not establish hardware or numerical correctness.
