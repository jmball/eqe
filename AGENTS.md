# Repository guidance

## Project layout

`eqe` is a Python library for measuring external quantum efficiency with a
lock-in amplifier, monochromator, power supply, and source-measure unit (SMU).

- `src/eqe/instruments/` contains configuration, role interfaces,
  attribute descriptors, explicit per-role factories, assembly, and
  session lifecycle. Resources own their connection-field validation; the shared
  factory helper only selects/reuses compatible resources. Native driver packages
  are optional external dependencies. See `docs/instruments.md`.
- `src/eqe/instruments/adapters/` contains optional concrete adapters for the
  Acton SP-2150, SRS SR830, Rigol DP800, Keithley 2400 with external shunt,
  Thorlabs MC2000B, and Snaith multiplexer, plus the resource-free `direct`
  device selector. See
  `docs/concrete-adapters.md` and `examples/experiment.toml`; install
  their driver packages with the `hardware` extra.
- `src/eqe/__init__.py` obtains the installed version
  through `importlib.metadata`, falling back to `0.0.0`.
- `src/eqe/experiment/` contains experiment request validation, reference
  selection/interpolation, incremental storage, and explicit scan sequencing.
  See `docs/eqe-experiment.md`.
- `src/eqe/server/` (the `server` extra: FastAPI, uvicorn) is the experiment-
  control backend, started with `eqe-server --config FILE`. It is the only owner
  of instrument work: one operation at a time (409 while busy, no queue), a fresh
  session per operation, cooperative stop, sequence-numbered events on
  `/events`, and cleanup-failure alerts. Core `eqe` never imports it. Driver-free
  tests in `tests/server/` use fake operations; `tests/drivers/integration/`
  runs it with the virtual instruments. See `docs/server.md`.
- `src/eqe/gui/` (the `gui` extra: NiceGUI, aiohttp) is the browser client,
  started with `eqe-gui --backend URL`. It must never import eqe.experiment,
  eqe.instruments, or eqe.server (tests/gui/test_imports.py enforces this): it
  builds every input from GET /config and leaves validation to the server.
  `tests/gui/` drives the page with NiceGUI's simulated user and a fake
  backend. See `docs/gui.md`.
- `launchers/start-eqe-{windows.cmd,macos.command,linux.sh}` install uv if
  missing, check for git, `uv sync --locked --inexact` the server, gui, and
  hardware extras, and run `eqe-launch` (`src/eqe/launch.py`) with the project
  interpreter. eqe-launch starts both services on 127.0.0.1 in their own
  process groups and forwards Ctrl-C/hangup (Ctrl+Break on Windows) so the
  server's cleanup always runs. Keep the .cmd file CRLF (`.gitattributes`) and
  the shell scripts executable and compatible with macOS bash 3.2.
- Hardware configurations take the machine-wide instrument lock
  (`eqe.instruments.lock`, `ExperimentConfig.lock()`): eqe-server for its whole
  lifetime, the experiment CLI per command, and eqe-launch checks it first. A
  second program is refused with the holder's details and told to stop the
  first; never suggest running another instance on other ports. All-virtual
  configurations take no lock. Tests use a private lock via
  `EQE_INSTRUMENT_LOCK` (tests/conftest.py).
- `tools/gui_screenshot.py` renders the GUI in headless Chromium over the
  DevTools protocol and saves a PNG (optionally evaluating JavaScript). With
  `--demo` it serves the virtual setup on free ports and runs scans first; it
  never touches hardware. After visual GUI changes, run it and look at the
  result: the simulated-user tests cannot see layout or styling.
- `docs/hardware-acceptance.md` is the operator checklist for the server and
  GUI on real instruments; keep it in step with their behaviour.
- `examples/experiment_cli.py` and `examples/experiment.toml` demonstrate real hardware
  scans and utility (alignment) actions. Do not run measurement/utility commands
  without authorization; `--help` is hardware-free. Reference-detector CSV values in the
  example are illustrative and must be replaced before measurement.
- `examples/virtual-experiment.toml` configures all six roles without hardware.
  It uses native public virtual drivers for all six roles through the same
  concrete adapters as physical hardware, with virtual resource classes.
  Virtual roles are uncoupled and selected through the ordinary role factories.
  CLI integration tests run this configuration and inspect its saved data;
  generated demonstration files under `examples/virtual-measurements/` are ignored.
  The example includes illustrative Si and Ge calibration CSVs (reference samples
  ref_si and ref_ge, each device 1) and a slot-A mux mapping for devices 1-6.
- `pyproject.toml` defines all package metadata, dependencies, the `src` layout,
  and the setuptools build backend. The package requires Python >=3.13.
- `examples/experiment.toml` and `examples/virtual-experiment.toml` are the only
  TOML templates. They share instruments and experiment settings; resource
  implementations, explicit adapter modes, and isolated output paths differ.
  The virtual template extends the hardware template through
  `src/eqe/configuration.py`. Tables merge recursively; arrays/scalars replace.
  Chains have one parent per layer, stay in one directory, and reject cycles or
  incompatible types. Save exact source snapshots and resolved JSON for each scan.
- `tests/` uses pytest. Tests that need the native drivers live in
  `tests/drivers/`; everything else in `tests/` must pass without them.
  Adapter tests use the drivers' own code, normally their virtual instruments,
  and never restate driver rules in repo fakes. `tests/support/drivers.py`
  records driver writes and calls while still running the real driver code.
  Repo-owned fakes stand in for hardware transports and for role instruments in
  experiment tests, not for driver libraries. Avoid borrowing standalone unit
  fixtures from examples; CLI tests in `tests/drivers/integration/` deliberately
  exercise them.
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
- Do not use `assert` outside tests (Ruff S101 enforces this): `python -O`
  removes asserts, and a bare AssertionError explains nothing. Raise an explicit
  exception instead, such as RuntimeError("internal error: ...") for conditions
  earlier validation already rules out, or restructure so type narrowing
  follows from ordinary checks.
- Always use ty for type checking and Ruff for linting and formatting. Keep
  their configuration and pinned development versions in `pyproject.toml`.
  Do not introduce alternative type checkers, linters, or formatters.
- Packaging declares Python >=3.13. Avoid introducing newer language features
  unless changing that support policy is part of the task.
- Configured reference detectors use experiment.reference_detectors and each
  wavelength interval uses reference_detector. Reference scans are measured data,
  distinct from detector definitions and calibration curves.
- The core library uses the standard library without required runtime dependencies.
  The `hardware` extra installs the six native drivers from GitHub. The
  `postprocessing` extra supplies NumPy and SciPy for the Jsc example.
- Preserve public function signatures, instrument method contracts, wavelength
  units (nm), fractional EQE inputs, and measurement column order unless the
  requested change requires otherwise. Document numerical units and conversions.
- Instrument arguments are supplied objects; use fakes for automated checks
  rather than adding hardware-driver imports to the library's import path.
- Constructors perform no I/O and validate installation properties.
  Fixed instrument settings and runtime parameters are applied explicitly after
  connecting (eqe.instruments.settings); constructors only receive installation
  parameters.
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
  the parser infers it from the resource driver. There is no roles input table.
  Supported adapter driver IDs determine singular roles and all enabled LEDs;
  duplicate singular roles and unknown active drivers fail before construction.
  SystemConfig retains derived roles for assembly and explicit Python selection.
  Place configuration by what changes it. Values that vary between
  measurements are runtime settings under experiment.settings, grouped by role
  (lock_in_amplifier, current_to_voltage_converter, monochromator, chopper,
  led_drivers), each a table with a default plus limits or choices; limits stay
  beside defaults. Fixed values describing the installation (wiring, fitted
  parts, ratings) are instruments.NAME.settings, written in the order listed for
  scans and utilities alike. Constructor inputs are instruments.NAME.properties.
  experiment.settings holds no fixed scalars. Stand-alone setup actions are
  utilities (`eqe.experiment.utilities`), configured under the optional
  top-level utilities.NAME.FIELD tables (default plus limits/choices; booleans
  take only a default). Utility defaults are the single source of the post-scan
  rest state; omitted fields fall back to 550 nm, chopper stopped, and chopper
  frequency unchanged.
- `SETTING_FIELDS`/`UTILITY_FIELDS` in `eqe.experiment.config` are the single
  table of accepted runtime fields with labels, units, and types; the parser and
  `eqe.experiment.schema` (GUI field descriptions and `check_form`) both use it.
  `check_request` collects every request error; `resolve_request` raises the
  first. Keep validation and field dependencies in the library, not in clients.
- Example TOMLs explicitly set supported constructor inputs and experiment
  settings. Document defaults and when optional values can be omitted. Inherited
  base values are explicit settings, not library fallbacks. Do not add driver-owned
  protocol fields or virtual-only construction fields to physical resources.
- DeviceSelector selection is a (slot, device_number) tuple with an uppercase
  mounting slot A..Z and a positive one-based device number. Runtime Device
  objects carry a sample name, device number, and required slot; concrete adapters
  map selections to physical mux connections. Sample identity and mount slot are
  independent. Experiment configurations always have a device selector whose
  mapping lists available slots/devices; directly wired installations use the
  resource-free `direct` driver (a no-op selector).
- Sample names, user names, and experiment IDs are path components validated by
  `validate_name` ([A-Za-z0-9._-], 1-64 characters, not starting with ".").
  Scans are mirrored to LOCATION/USER_NAME/EXPERIMENT_ID at every reachable
  experiment.output_directories entry (primary first), and EQE scans use only
  completed reference scans from that same experiment directory. Storage runs in
  background threads with experiment.write_timeout so a stalled share never
  blocks measurement or cleanup; each unavailable location warns once per scan,
  and a scan fails only when no location can save it. There is no auto-sync.
- The Keithley current range must stay fixed: autoranging near a range
  boundary disturbs the lock-in reading. The adapter turns autoranging off and
  compliance range synchronization on in initialize() and verifies both.
  current_compliance (A) is the only range control: a runtime experiment setting
  that also selects the smallest range containing it; current_range is
  read-only and recorded in scan metadata. shunt_resistance is a property and
  remote_sense an instrument setting.
- Chopper adapter/session cleanup preserves motion; stop it explicitly.
  Experiment cleanup disables LEDs, zeros/opens bias, and restores the utility
  rest state (monochromator wavelength, chopper frequency and motor state),
  including failure paths.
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
  Stopping is cooperative: acquire/auto_range and run_experiment take an
  optional stop threading.Event; host-side waits use wait_or_stop and raise
  MeasurementStopped (eqe.instruments.stopping), while a single in-progress
  instrument command completes. Never kill a process to stop, which skips
  cleanup. Adapters wait driver-calculated delays (SR830 settling_delay).
  Optional synchronous-filter enable/activity states are recorded when supported;
  configuration is explicit, and active state is read-only.
  The SR830 concrete auto_range_mode property chooses native or bounded custom
  ranging; experiment examples use custom. It settles with Auto Reserve per
  candidate and rejects instrument-forced filter changes.
  Keep full data and settings for offline uncertainty analysis. Acquisition
  and filter modules use the standard library.

## Setup and validation

Use uv for Python, environments, and dependencies. `.python-version` pins the
interpreter and `uv.lock` pins every dependency, including each native driver at
a commit. Create or update the development environment with:

```sh
uv sync --all-extras
```

Run project commands with `uv run`. Change dependencies through `pyproject.toml`
and `uv lock`, and commit `uv.lock` with them; do not use pip or `uv pip`.
Move drivers to newer commits with `uv lock --upgrade-package <name>`.

For documentation-only changes, review the diff and run `git diff --check`.
Never import a driver repository's tests, fixtures, or testing utilities; use
the installed driver packages themselves, including their virtual instruments.

For Python or tooling changes, run the required checks (also enforced by `.github/workflows/quality.yml`):

```sh
uv run ruff check .
uv run ruff format --check .
uv run ty check
uv run pytest
```

Apply formatting with `uv run ruff format .`. Do not disable diagnostics
globally to pass checks; keep any justified suppressions narrow.

When dependencies are installed, check package import with:

```sh
uv run python -c 'import eqe; print(eqe.__version__)'
```

Add focused hardware-free regression tests for substantive behavior changes.
Numerical changes should use known input/output cases; instrument changes should
check driver calls, gain limits, wavelength transitions, handler behavior,
and output cleanup as relevant. Report checks actually run and any limitations.
Syntax or import checks do not establish instrument or numerical correctness.
For changes to assembly or examples, also run the hardware-free CLI help:
`uv run python examples/experiment_cli.py --help`. For numerical
post-processing changes, run `uv run python examples/integrated_jsc.py`.
For server or GUI changes, also run `uv run eqe-server --help` and
`uv run eqe-gui --help`; for visual GUI changes, run
`uv run python tools/gui_screenshot.py --demo` and inspect the PNG.
CI runs the quality checks, all tests, the CLI, server, and GUI help, and the
post-processing example with every extra installed. A second job installs the
postprocessing, server, and gui extras but no drivers, imports the library and
server, and runs `uv run pytest --ignore=tests/drivers`, so library, server, and
GUI code must not import drivers at module level and non-driver tests must not
need them.
Documented `experiment_cli.py` commands in shell blocks of README.md and docs/
run as tests against the virtual configuration.

## Hardware and existing limitations

- Do not run measurement or utility commands against real hardware without
  explicit authorization. Use the virtual configuration and virtual drivers for
  routine validation. The CLI's --help does not connect to hardware.
- Preserve cleanup on failure: disable LEDs, zero/open bias, restore the utility
  rest state, and disconnect shared resources.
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
