# Repository guidance

## Project layout

`eqe` is a Python library for measuring external quantum efficiency with a
lock-in amplifier, monochromator, power supply, and source-measure unit (SMU).

- `src/eqe/eqe.py` contains legacy instrument operations `set_wavelength`, `wait_for_lia_to_settle`, `measure`, and `scan`.
- `src/eqe/instruments/` contains the new configuration, role interfaces,
  attribute descriptors, explicit per-role factories, assembly, and
  session lifecycle. Resources own their connection-field validation; the shared
  factory helper only selects/reuses compatible resources. It coexists with the legacy scan; native driver packages
  are optional external dependencies. See `docs/instruments.md` and the recorded design plan.
- `src/eqe/instruments/adapters/` contains optional concrete adapters for the
  Acton SP-2150, SRS SR830, Rigol DP800, Keithley 2400 with external shunt,
  Thorlabs MC2000B, and Snaith multiplexer. See
  `docs/concrete-adapters.md`, `examples/hardware-instruments.toml`, and
  `examples/device_selector.toml`; install
  their driver packages with the `hardware` extra.
- `src/eqe/__init__.py` re-exports the module and obtains the installed version
  through `importlib.metadata`, falling back to `0.0.0`.
- `src/eqe/experiment/` contains experiment request validation, reference
  selection/interpolation, incremental storage, and explicit scan sequencing.
  See `docs/eqe-experiment.md` and `docs/eqe-experiment-plan.md`.
- `examples/run_eqe.py` and `examples/experiment.toml` demonstrate real hardware
  scans and alignment actions. Do not run measurement/alignment commands without
  authorization; `--help` is hardware-free. Reference-detector CSV values in the
  example are illustrative and must be replaced before measurement.
- `examples/virtual-experiment.toml` configures all six roles without hardware.
  It uses native public virtual drivers for all six roles through the same
  concrete adapters as physical hardware, with virtual resource classes.
  Virtual roles are uncoupled and selected through the ordinary role factories.
  CLI integration tests run this configuration and inspect its saved data;
  generated demonstration files under `examples/virtual-measurements/` are ignored.
  The example includes illustrative Si and Ge calibration CSVs and a third mux route.
- `pyproject.toml` defines all package metadata, dependencies, the `src` layout,
  and the setuptools build backend. The package requires Python >=3.13.
- `examples/example.py` and `examples/config.ini` illustrate an older hardware
  workflow. They are not a test suite or a working reference for the current API.
- `examples/instrument_setup.py` and `examples/instruments.toml` are the runnable,
  hardware-free demonstration of the new API. `tests/` uses standard-library
  unittest and fake instruments/resources; no live devices are needed.
- `examples/lock_in_acquisition.py` demonstrates immutable RC filter settings,
  snapshot and timed acquisition, and full-record JSON storage without hardware.
- `ref/` is an ignored cache of SR830, SR860, and MFLI manuals and extracted text.
  Read those local copies before downloading manuals again. Source URLs, revisions,
  and hashes are listed in `docs/reference-manuals.md`.
- `docs/experiment-configuration.md` guides experiment operators through SR830
  settings, settling, aliasing, and one-shot versus sampled measurements.
- `README.md` documents installation and builds. The license is GPL-3.0-only.

## Development conventions

- Keep changes focused and follow the existing four-space indentation,
  snake_case names, and NumPy-style parameter/return docstrings.
- Document modules, classes, functions, methods, and properties, including
  nontrivial private helpers and test fixtures. Use a concise behavioral summary
  and NumPy-style `Parameters` and `Returns` sections wherever applicable.
  Describe constructor arguments on the class or initializer, units, defaults,
  side effects, lifecycle/ownership rules, and important exceptions. Omit `self`
  and `cls`, empty sections, and boilerplate `Returns` sections for `None`.
  Keep docstrings accurate when changing code; type hints do not replace them.
- Use plain text in docstrings apart from the requested NumPy-style headings.
  Do not add Sphinx/reStructuredText roles, directives, or inline markup unless
  explicitly requested. Explain technical terms when they help readers use an API.
- Always use ty for type checking and Ruff for linting and formatting. Keep
  their configuration and pinned development versions in `pyproject.toml`.
  Do not introduce alternative type checkers, linters, or formatters.
- Packaging declares Python >=3.13. Avoid introducing newer language features
  unless changing that support policy is part of the task.
- Runtime dependencies are NumPy and SciPy. The `hardware` extra installs
  the six native drivers from GitHub for the concrete adapters. The `testing` extra contains
  instrument libraries (`centralcontrol`, `srs_sr830`, `acton_sp2150`, and
  `rigol_dp800`), not a unit-test framework.
- Preserve public function signatures, instrument method contracts, wavelength
  units (nm), fractional EQE inputs, and measurement column order unless the
  requested change requires otherwise. Document numerical units and conversions.
- `measure` returns X, Y, Aux1–Aux4, R, Phase, Freq, Ch1, Ch2. `scan` prepends
  timestamp and wavelength to each row and calls `handler(data, **handler_kwargs)`.
- Instrument arguments are supplied objects; use fakes for automated checks
  rather than adding hardware-driver imports to the library's import path.
- In the new API, constructors perform no I/O and validate installation properties.
  Setup settings and runtime parameters are explicitly applied by the experiment;
  constructors only receive installation parameters.
  Property assignments validate supported settings and write them explicitly;
  hardware-backed setters reject disconnected writes without queuing values.
  Fixed passive properties can be read without a connection. Sessions connect shared resources once,
  initialize adapters, then call idempotent `cleanup()` before disconnecting.
  Resource.reset() is explicit; sessions call it once per resource only when
  resource configuration sets reset = true (default false); unsupported native
  resets raise NotImplementedError. Acquisition clears/discards stale sample data
  through the concrete adapter without resetting instrument settings.
  Prefer Python properties for settings and methods for actions. Unsupported
  optional attributes are absent, and fixed attributes are read-only.
- Instruments can omit their TOML driver field when referencing a resource;
  the parser infers it from the resource driver. roles.led_drivers declares a
  collection of LED instrument names, selected by assembly unless overridden.
  Experiment settings are grouped under experiment.settings by lock_in,
  converter, monochromator, chopper, and leds. Python scan request keys remain
  unchanged; fixed settings and variable default/limit tables are distinct.
- DeviceSelector selection is a (sample, device) tuple with an uppercase sample
  letter A..Z and a one-based device integer.
  Runtime ScanTarget objects supply a name and logical selection; concrete adapters
  translate selections using a fixed installation mapping to physical connections.
- Chopper cleanup preserves motion for manual alignment. Stop it explicitly.
  Experiment cleanup disables LEDs, zeros/opens bias, and returns the
  monochromator to the configured alignment wavelength, including failure paths.
- Public roles use LockInAmplifier, CurrentToVoltageConverter, and LEDDriver.
  Their singular configuration names are lock_in_amplifier and
  current_to_voltage_converter; selected LED channels are in led_drivers, with
  led_driver_names used for selection. A current-to-voltage converter may be an
  active TIA, a passive shunt, or an SMU-based arrangement; gain stays in V/A.
- LockInAmplifier exposes an immutable `low_pass_filter` RC configuration with time constant
  in seconds per stage and integer order. Assign whole configurations to validate
  and write through the adapter; use `dataclasses.replace()` for field changes. `acquire(duration=None)` returns one pair; positive
  durations return complete regular X/Y records at the explicitly selected
  sample_rate. Oversized records raise without changing rate. LockInAmplifier constructors
  take hardware_buffer_capacity (None for streaming) and optional max_record_samples;
  streaming requires the latter. The effective capacity is their minimum and read-only.
  Acquire includes private adapter settling: settling_time_constants=None uses
  the recommendation, positive values override it, and zero skips the wait.
  Optional synchronous-filter enable/activity states are recorded when supported;
  configuration is explicit, and active state is read-only.
  The SR830 concrete auto_range_mode property chooses native or bounded custom
  ranging; experiment examples use custom. It settles with Auto Reserve per
  candidate and rejects instrument-forced filter changes.
  Keep full data and settings for offline uncertainty analysis. New acquisition
  and filter modules use the standard library; legacy NumPy/SciPy remain.

## Setup and validation

For development, create a local environment and install the package:

```sh
uv venv --python 3.13
uv pip install -e '.[dev,hardware]'
```

Run project commands through uv. The checks use --no-sync after the explicit
installation above so the selected dependency extras are preserved.

For documentation-only changes, review the diff and run `git diff --check`.
For native type checking and installed-driver integration, install
`.[dev,hardware]`. These dependencies provide drivers only; all fakes, transports,
and assertions belong to this repo. Never import a driver repository's tests,
fixtures, or testing utilities. Production virtual driver implementations remain
runtime adapter choices, not sources of test fixtures.

For Python or tooling changes, run the required checks (also enforced by `.github/workflows/quality.yml`):

```sh
uv run --no-sync ruff check .
uv run --no-sync ruff format --check .
uv run --no-sync ty check
uv run --no-sync python -m unittest discover -s tests
```

Apply formatting with `uv run --no-sync ruff format .`. ty excludes the legacy
`examples/example.py` because it uses an outdated scan API. Keep suppressions
narrow: the legacy optional centralcontrol import has an inline suppression. Do not disable diagnostics globally to pass checks.

When dependencies are installed, check package import with:

```sh
uv run --no-sync python -c 'import eqe; print(eqe.__version__)'
```

Add focused hardware-free regression tests for substantive behavior changes.
Numerical changes should use known input/output cases; instrument changes should
check fake-device calls, gain limits, wavelength transitions, handler behavior,
and output cleanup as relevant. Report checks actually run and any limitations.
Syntax or import checks do not establish instrument or numerical correctness.
For changes to assembly or examples, also run
`uv run --no-sync python examples/instrument_setup.py` and, for lock-in changes,
`uv run --no-sync python examples/lock_in_acquisition.py`. CI runs quality checks, unittest,
and both demonstrations on Python 3.13. The separate SDK job runs ty,
`python -m pip check`, and `python -m unittest discover -s tests/integration`
against installed native driver packages, using this repo's fake transports.
Unit tests must also pass in an environment without those driver packages.

## Hardware and existing limitations

- Do not run `examples/example.py` or the `__main__` block in `eqe.py` as routine
  validation: they connect to instruments, and scans enable electrical outputs.
  Use live hardware only when the user has authorized that measurement work.
- The example has outdated `scan` keywords and SMU methods, Windows-specific
  paths, and configuration issues (duplicate PSU keys and a missing `[smu]`
  section). Check the library implementation before adapting it.
- `scan` currently performs output shutdown only on normal completion. Account
  for exception paths when modifying instrument control.
- `examples/integrated_jsc.py` demonstrates post-processing fractional EQE and
  spectral irradiance in W/m²/nm using SciPy Simpson integration and elementary
  charge, returning integrated current density in mA/cm².

## Development VM boundaries

This guest uses the host-managed network sandbox from `dev-vm`. Private and
local IPv4 destinations are blocked by default. Before concluding that hardware
is down, consider that policy. Ask the user to run this from the host's `dev-vm`
repository when an exception is needed:

```sh
./manage-network-access.sh add <IPv4-address>
```

For a persistent exception, the user can add the exact address to
`SANDBOX_ALLOWED_IPV4_DESTINATIONS` in the host's `vm-config.sh`. The guest cannot
change or bypass host policy.

Repositories under `/workspaces/projects` are private guest clones, not mounted
host working trees. The host cannot see uncommitted guest files, and the guest
does not have the host's upstream Git credentials. When returning work, commit
the intended changes and ensure the relevant repositories are clean. If
submodules are involved, commit deepest submodules first, then their parent
gitlinks. Tell the user to run this from the host's `dev-vm` repository:

```sh
./pull-project-changes.sh <host-project-path>
```

When the user says host changes were pushed into the VM or requests integration
of `host/*` refs, invoke `$integrate-host-changes`. Do not guess pending refs or
discard guest work. Project lifecycle scripts are host-side controls; ask the
user to run them on the host rather than executing them in the guest.

Agents run as the unprivileged `agent` account, with USB access through `dialout`
and their own rootless Docker daemon. Do not use sudo, switch to `dev`, or access
the rootful Docker socket. If guest administration is required, explain the
command and ask the user to perform it through the host-managed update workflow
or an administrative SSH session.
