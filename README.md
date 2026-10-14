# eqe

EQE measurement functions for laboratory instruments.

## Installation

Install from the repository using pip:

```sh
python -m pip install .
```

For development, use a virtual environment and an editable installation:

```sh
python3 -m venv .venv
.venv/bin/python -m pip install -e .
```

The optional instrument libraries can be installed with
`python -m pip install '.[testing]'`. This extra does not include a test runner.

Packaging is configured entirely in `pyproject.toml`. Building from source
requires Python 3.9 or newer for the setuptools backend; built wheels retain
the declared Python 3.6+ support, subject to compatible dependency versions.

To build a source distribution and wheel:

```sh
python -m pip install build
python -m build
```
