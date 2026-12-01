# Running an EQE experiment

The experiment API uses the configured instrument adapters. Start with
[examples/experiment.toml](../examples/experiment.toml) and
[examples/experiment_cli.py](../examples/experiment_cli.py).

The example connects to instruments and enables outputs during scans. Replace
addresses, check wiring and limits, and provide the actual reference detector
EQE CSVs before running it. The supplied reference-si.csv and reference-ge.csv
contain illustrative values, not detector calibrations. Install the native driver packages with the hardware
extra. A resource is reset at session startup only when its resource
configuration sets `reset = true`; reset is disabled by default.

For a hardware-free production CLI walkthrough, use
[virtual-experiment.toml](../examples/virtual-experiment.toml). It configures all
six experiment roles with virtual resources and writes generated reference and
DUT results under `examples/virtual-measurements/`. Install `.[hardware]` to
make the native virtual drivers available. This example exercises CLI
configuration, sequencing, and storage,
but the simulations are uncoupled: spectra are not physically realistic, the
converter's fixed gain does not alter lock-in readings, and arbitrary SR830
values do not validate hardware behavior.

## Installation settings and runtime choices

The base TOML file contains resources, instruments, and an experiment table.
Roles are inferred from enabled instrument drivers: multiple enabled matches
for a singular role are an error, all enabled LED drivers are collected, and
disabled instruments are ignored. Paths in experiment are relative to the
configuration leaf file. The experiment table contains:

| Table or field | Purpose |
| --- | --- |
| output_directory | Parent of runtime experiment folders |
| reference_measurement_directory | Recursive search root for measured references |
| settings.monochromator.default_wavelength | Alignment wavelength after scans; defaults to 550 nm |
| reference_detectors.NAME.calibration_file | Detector EQE calibration CSV |
| intervals | Ordered inclusive start_nm/stop_nm/reference_detector assignments |
| settings | Fixed settings, defaults, and limits grouped by role |
| settings.led_drivers.NAME | Fixed voltage_limit and protection trip limits in volts/amperes, plus current setting |
| settings.lock_in_amplifier | Explicit TOML-only input/reference/synchronous-filter settings |
| settings.current_to_voltage_converter | Explicit TOML-only coupling, remote_sense, current_range, and source current_compliance settings |
| settings.chopper | Explicit TOML-only blade and reference input/output modes, plus frequency limits |

Chopper setup values are applied through ordinary adapter properties after
connecting. Scans and the chopper-start alignment command stop the motor before
applying blade and reference modes, then set frequency and start it. The stop
command only stops the motor. These settings are not constructor arguments.

In TOML, runtime setting tables belong to lock_in, converter, monochromator,
chopper, or leds beneath experiment.settings. For example:

```toml
[experiment.settings.lock_in_amplifier.filter_order]
default = 1
choices = [1, 2, 3, 4]

[experiment.settings.chopper]
blade = "MC1F10HP"
reference_input_mode = "internal_outer"
reference_output_mode = "inner"

[experiment.settings.chopper.frequency]
default = 137.0
minimum = 20.0
maximum = 1000.0

[experiment.settings.led_drivers.bias_light]
voltage_limit = 5.0
[experiment.settings.led_drivers.bias_light.current]
default = 0.0
minimum = 0.0
maximum = 0.02
```

The Python ScanRequest carries Device objects, and the CLI uses `--device`;
the loader resolves role-grouped TOML into the request. Fixed input
settings such as input_coupling are scalar values under settings.lock_in_amplifier, whereas
caller-variable settings have default/limit tables.

Runtime settings are bias (V), start_nm, stop_nm, step_nm, time_constant (s),
filter_order, sample_rate (samples/s), duration (s), auto_settle,
settling_time_constants, and chopper_frequency (Hz). Setting tables accept
default, minimum, maximum, and choices. Hardware capabilities are also enforced;
configuration cannot add unsupported hardware settings. Bias and LED current
defaults are zero. LED currents may vary at runtime; voltage limits and
overvoltage/overcurrent protection thresholds are fixed. Protection thresholds
are set above normal operating limits and applied before outputs are enabled.
Some LED adapters do not provide these optional properties.

Duration zero requests one X/Y pair; positive durations request a regular record.
No sample-rate adjustment happens automatically. The SR830 template maximum of
262128 seconds corresponds to its entire native buffer at its slowest rate;
the selected rate imposes the additional limit duration * rate <= capacity.

auto_settle defaults true and ignores manual settling values. With auto_settle
false, supply settling_time_constants explicitly or define its default in TOML.
Zero skips settling; positive values override the adapter recommendation.
Settling occurs after auto-ranging at every wavelength. SR830 native auto-ranging
has adapter/driver restrictions, including its time-constant restriction; see
[concrete adapter notes](concrete-adapters.md). Long time constants may therefore
be rejected by native auto-ranging even if valid low-pass settings.

The experiment calls auto_range() without a timeout override. In native mode
it uses the driver's completion budget (currently 300 seconds for SR830 Auto
Gain). In custom mode the search visits a bounded number of sensitivity settings
and each Auto Reserve uses its driver's default command budget. Direct callers
can use lock_in.auto_range(timeout=45.0) to request a different budget in seconds.
This does not disable auto-ranging or change the communication timeout. Expiry
raises TimeoutError and may leave the native function running; the adapter does
not retry it or reconnect automatically. Acquisition settling remains separate.

Scans require start <= stop and positive step. Decimal step generation includes
stop only when reached exactly; no shorter final step is inserted. Default and
requested settings are validated before enabling outputs. Each sample uses the
same runtime settings within an invocation. For per-sample conditions, use
separate invocations under the same runtime experiment folder.

## Python callers

```python
from eqe.experiment import (
    Device,
    ScanRequest,
    load_experiment_config,
    run_experiment,
)
from eqe.instruments import InstrumentSession, build_instruments

config = load_experiment_config("setup.toml")
instruments = build_instruments(config.system, led_driver_names=config.led_drivers)
request = ScanRequest(
    devices=(Device("reference_sample", 1, "A"), Device("cell_a", 3, "B")),
    experiment_folder="alice/experiment_a",
    settings={"start_nm": 400, "stop_nm": 700, "step_nm": 10, "duration": 2},
    led_currents={"bias_light": 0.01},
)
with InstrumentSession(instruments):
    results = run_experiment(instruments, config, request)
```

Each Device has a physical specimen `sample_name`, one-based `device_number`, and
an optional uppercase mounting `slot` A through Z. The device number identifies
the numbered unit on a specimen; slot identifies where that specimen is mounted.
The DeviceSelector maps `(slot, device_number)` to a native mux slot/pixel. The
sample name remains independent of that wiring and identifies measurement output.
When slot is omitted, the selector's configured default slot is used. A device
whose `(sample_name, device_number)` matches a configured reference detector
produces a raw reference measurement. Other devices produce EQE measurements and
require references. References measured earlier in the invocation
become available to subsequent DUTs, provided their files are under the configured
reference search directory. All scans are saved under the output parent and
runtime folder; the reference search path does not redirect reference output.

The caller owns connections. The experiment turns LEDs off and zeros/opens bias
before device_selector selection, applies settings, enables requested outputs, and
completes the full wavelength scan before moving to the next sample. On success
or failure it attempts electrical shutdown and return to the alignment wavelength.
The chopper remains running, including after session exit. Stopping it is explicit.
Any failure stops the invocation; completed points remain saved. Both measurement
and cleanup errors are retained when multiple steps fail.

An optional on_point callback receives (summary_row, scan_directory, samples_file)
after each point is saved. Its exceptions stop the run and trigger cleanup. Return
values retain summaries and paths, not full buffers. Do not access the instruments
concurrently or change their settings from the callback.

## Command-line example

The example first reads --config, then builds measurement options from that
file's setting definitions and LED names. Commands, sample identities, and output
folder arguments remain explicit in Python. Omitted measurement options use the
TOML defaults; help shows those defaults, choices, and numeric limits.

To inspect a different installation without connecting to hardware:

```sh
uv run --no-sync python examples/experiment_cli.py --config setup.toml --help
uv run --no-sync python examples/experiment_cli.py --config setup.toml scan --help
```

The configuration must be readable even for help. With no --config override, the
example loads experiment.toml beside the script.

The all-virtual configuration uses the same production CLI as a hardware scan:

```sh
uv run --no-sync python examples/experiment_cli.py \
  --config examples/virtual-experiment.toml scan \
  --experiment-folder demo --device reference_sample:1:A --device sample:2:B
```

It first records device 1 of `reference_sample`, then measures `sample` against that reference. The
default 500–501 nm range uses Si. Ge is explicitly configured for 1100–1500 nm;
measure ref_ge under that name before requesting DUT wavelengths needing Ge.
The supplied reference-si.csv and reference-ge.csv contain illustrative values,
not manufacturer calibrations. The
resulting `.ref`, `.eqe`, sample records, metadata, and copied reference files
are placed beneath `examples/virtual-measurements/demo/`. The TOML uses a
positive duration for regular records; pass `--duration 0` for a one-shot X/Y
pair. Chopper start/stop and monochromator alignment commands are also safe with
this configuration because every configured role is virtual. Do not use those
alignment commands with a hardware configuration unless the hardware operation
is intended.

The virtual configuration extends the hardware example in the same directory.
It replaces resource driver IDs and addresses, sets every instrument mode to
`virtual`, and sends both experiment output directories to
`virtual-measurements`. It inherits reset settings, instrument properties,
device mappings, calibrations, scan intervals, and experiment settings from the
hardware file. The selector overlay adds `slots = ["A"]`; inherited selector
properties are valid for the virtual resource. This keeps the virtual example
small while making its hardware-free mode explicit.

An `extends` value names one base TOML file. The base must be in the same
directory; parent lists and inheritance cycles are rejected. Tables merge
recursively, while scalar and list values in the leaf replace inherited values.
A value cannot change from a table to a scalar or vice versa. Source paths are
resolved relative to the leaf file, including paths inherited from the base.
The CLI resolves configuration before showing help, and `--config` selects a
different leaf configuration.

For code that needs the decoded, fully merged mapping before experiment
validation, call `eqe.configuration.load_toml(path)`. The higher-level
`load_experiment_config(path)` validates that mapping and returns the typed
experiment configuration.

Each scan saves the resolved configuration as `configuration.resolved.json`,
the supplied leaf as `configuration.toml` for compatibility, and the original
bytes of the base and leaf under `configuration-sources/`.

Three logical LEDs share the virtual DP800 resource on channels 1, 2, and 3.
Their voltage_limit values are fixed installation settings. Each
experiment.settings.led_drivers.NAME.current table defines default, minimum, and maximum in
amperes. The CLI exposes independent --led-NAME-current options. SR830
time_constant choices are listed explicitly in seconds; values between those
choices are not supported even when within the smallest and largest values.

The runtime CLI accepts `--device SAMPLE_NAME:DEVICE_NUMBER[:SLOT]`; the first
two fields are required and slot is optional. For example,
`--device sample:1:B` selects device 1 on sample `sample`, mounted in slot B.
Python callers pass `Device("sample", 1, "B")`. Configure explicit mappings under
`[instruments.NAME.properties.mapping]`; they map `(slot, device_number)` to native
mux slot/pixel values. Sample identity is independent of mounting slot.

Multiple detector calibration files use the same configuration in virtual and
physical runs. Add one named reference per detector and assign wavelength ranges:

```toml
[experiment.reference_detectors.ref_si]
sample_name = "reference_sample"
device_number = 1
calibration_file = "reference-si.csv"

[experiment.reference_detectors.ref_ge]
sample_name = "reference_sample"
device_number = 2
calibration_file = "reference-ge.csv"

[[experiment.intervals]]
start_nm = 300.0
stop_nm = 1100.0
reference_detector = "ref_si"

[[experiment.intervals]]
start_nm = 1100.0
stop_nm = 1500.0
reference_detector = "ref_ge"
```

The virtual configuration includes this arrangement with illustrative data.
For physical measurements, replace those values with actual calibration data.
Each CSV contains wavelength_nm and fractional eqe values covering its assigned
range. Measure each reference by its configured sample_name and device_number
before measuring a DUT that needs it, using its actual slot. The newest measured scan for each selected
detector supplies reference current; its saved calibration snapshot supplies EQE.
The full-range and shared-boundary rules described below still apply. This does
not merge several calibration CSVs for one named detector: each reference entry
currently accepts one calibration_file.

After adapting the template, commands include:

```sh
uv run --no-sync python examples/experiment_cli.py --config setup.toml chopper start --frequency 137
uv run --no-sync python examples/experiment_cli.py --config setup.toml monochromator --wavelength 550
uv run --no-sync python examples/experiment_cli.py --config setup.toml scan \
  --experiment-folder alice/experiment_a \
  --device reference_sample:1:A --device cell_a:2:B \
  --start-nm 400 --stop-nm 700 --step-nm 10 --duration 2
uv run --no-sync python examples/experiment_cli.py --config setup.toml chopper stop
```

Omit the runtime experiment folder to use a UTC timestamp. Nested relative folders
are supported; absolute paths and paths escaping the output parent are rejected.
Each configured LED gets an option such as --led-bias_light-current CURRENT_A,
validated against its configured limits. The earlier --led NAME:CURRENT_A syntax
also remains supported. Use --duration 0 for one-shot acquisition,
and --no-auto-settle --settling-time-constants 0 to explicitly skip settling.
Alignment commands connect only the selected role's resource. Chopper start uses
the configured frequency default when omitted; monochromator uses the default
alignment wavelength when omitted.

## Calibration and saved data

Detector calibration CSVs contain wavelength_nm and eqe columns. EQE is fractional,
finite, and nonnegative, with no upper bound of one. Wavelengths must increase
strictly. A reference scan snapshots this file and must stay within its coverage.

Before every DUT scan, select each required detector's newest recorded reference
by its timezone-aware start timestamp. Do not fall back to older scans or combine
partial scans. Incomplete scans remain eligible; missing coverage fails before
enabling DUT outputs. Copied references/ folders are excluded from discovery.

If one configured interval covers the entire requested wavelength scan, use its
detector throughout. Otherwise use the first matching inclusive interval at each
point. Thus intervals A=300..1100 and B=1100..1500 use A for a 300..1100 scan,
B for a 1100..1500 scan, and A at the shared point in a wider scan when A is first.

Linear interpolation is used without extrapolation. Interpolate corrected
reference current and detector EQE separately. Then calculate:

```text
current_a = raw_R_v / gain_v_per_a
DUT_EQE = detector_EQE * DUT_current_a / reference_current_a
```

Reference current and detector EQE must be positive at required wavelengths.
Zero DUT current is valid. No dark correction or uncertainty calculation is applied.
X and Y are averaged before deriving R and phase; raw R is always preserved.

Each scan folder is [output_parent]/[runtime_folder]/[timestamp]_[sample_name]_device_[device_number]/:

- [timestamp]_[sample_name]_device_[device_number].ref or .eqe contains wavelength, mean X/Y,
  raw R, phase in degrees, conversion gain, and corrected current. DUT summaries
  also contain detector name, reference current, reference EQE, and DUT EQE.
- samples/ contains one time_s/x_v/y_v TSV per wavelength, including snapshots.
- metadata.json contains resolved settings, instrument modes, point acquisition
  settings, sample_name, device_number, slot, reference identities, timestamps,
  and completion/error information. Metadata format_version is 2; readers may
  use legacy metadata.device where it is available.
- configuration.toml preserves the selected leaf setup file.
- configuration-sources/ preserves all original base and leaf sources.
- configuration.resolved.json saves the complete merged configuration.
- references/ contains complete selected reference scan copies for DUT results.
- detector_eqe.csv preserves detector calibration for reference results.

Sample files are written first, then metadata and the summary are updated at each
point. Atomic summary replacement prevents readers seeing partially appended rows.
This protects completed points during ordinary interruptions; it is not a guarantee
against storage hardware failure. Each scan folder is newly created, never reused.

The SR830 example configurations explicitly set reference_trigger to
TTL_RISING_EDGE and line_notch_filter to BOTH under experiment.settings.lock_in_amplifier.
Review these against the actual reference signal and measurement frequencies.
Per-point auxiliary metadata contains aux1 through aux4 in volts, read after
collecting X/Y rather than as simultaneous buffered channels.

Integrated short-circuit current density is demonstrated separately in
examples/integrated_jsc.py. Its spectrum must be expressed in W/m²/nm on the
same wavelength grid as fractional EQE; the result is in mA/cm². This calculation
is post-processing and does not change the measurement or reference selection.

SR830 setup can select auto_range_mode = "native" or "custom" under
experiment.settings.lock_in_amplifier. The adapter defaults to native; the example scan
configurations select custom. Custom mode starts at the largest full-scale range,
uses Auto Reserve at each candidate, waits for settling, and targets 20--80% of
full scale. It accepts weak signals at minimum full scale and full-scale signals
at the maximum range. If a range reversal revisits a candidate, it rechecks the
larger range and stops rather than oscillating. Unresolved overload, reference
unlock, nonfinite measurements, or an instrument-forced RC filter change fail
explicitly. Each candidate needs settling; long time constants can make this
search slow. Final acquisition still performs its configured settling.

A supplied custom auto_range timeout is an overall budget checked between
operations; remaining time is passed to Auto Reserve. Native settling sleeps and
transport calls cannot be interrupted. Without an override, search steps remain
bounded but there is no overall duration budget. Both modes are recorded in
per-point acquisition settings.

For the Keithley converter, experiment.settings.current_to_voltage_converter.current_range fixes the
current measurement range in amperes and disables autoranging before bias is
enabled. The example uses 0.01 A, inherited by the virtual overlay. This is a
measurement range, separate from current_compliance, which is also an experiment
setting and controls the source current limit. The concrete adapter exposes the
actual instrument range through its getter.

Configured reference detectors are named under experiment.reference_detectors.
Each experiment.intervals entry selects one using reference_detector. The
sample_name and device_number identify the physical reference; the configured
alias selects its calibration curve. A reference scan measures that physical
specimen and device; saved references/ folders and metadata
references entries contain selected reference scans rather than detector
definitions. Detector calibration and measured reference current are separate
inputs to the DUT EQE calculation.
