# Running an EQE experiment

The new experiment API uses the configured instrument adapters. The legacy
eqe.scan function remains unchanged. Start with
[examples/experiment.toml](../examples/experiment.toml) and
[examples/run_eqe.py](../examples/run_eqe.py).

The example connects to instruments and enables outputs during scans. Replace
addresses, check wiring and limits, and provide the actual reference detector
EQE CSV before running it. The supplied reference-detector.csv is illustrative,
not a detector calibration. Install the native driver packages with the hardware
extra. No instruments are reset automatically.

For a hardware-free production CLI walkthrough, use
[virtual-experiment.toml](../examples/virtual-experiment.toml). It configures all
six experiment roles with virtual resources and writes generated reference and
DUT results under `examples/virtual-measurements/`. Install `.[hardware]` to
make the existing native virtual drivers available; the hardware extra is
unchanged. This example exercises CLI configuration, sequencing, and storage,
but the simulations are uncoupled: spectra are not physically realistic, the
converter's fixed gain does not alter lock-in readings, and arbitrary SR830
values do not validate hardware behavior.

## Installation settings and runtime choices

One TOML file contains resources, instruments, roles, and an experiment table.
Paths in experiment are relative to that file. The experiment table contains:

| Table or field | Purpose |
| --- | --- |
| output_directory | Parent of runtime experiment folders |
| reference_measurement_directory | Recursive search root for measured references |
| default_wavelength | Alignment wavelength after scans; defaults to 550 nm |
| slots | Logical slot names mapped to configured multiplexor route names |
| references.NAME.calibration_file | Detector EQE calibration CSV |
| intervals | Ordered inclusive start_nm/stop_nm/detector assignments |
| settings | Defaults and limits for runtime measurement settings |
| leds.NAME | Fixed voltage_limit in volts and current setting in amperes |
| lock_in | Explicit TOML-only input/reference/synchronous-filter settings |
| converter | Explicit TOML-only coupling and remote_sense settings |

Runtime settings are bias (V), start_nm, stop_nm, step_nm, time_constant (s),
filter_order, sample_rate (samples/s), duration (s), auto_settle,
settling_time_constants, and chopper_frequency (Hz). Setting tables accept
default, minimum, maximum, and choices. Hardware capabilities are also enforced;
configuration cannot add unsupported hardware settings. Bias and LED current
defaults are zero. LED currents may vary at runtime; voltage limits may not.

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

Scans require start <= stop and positive step. Decimal step generation includes
stop only when reached exactly; no shorter final step is inserted. Default and
requested settings are validated before enabling outputs. Each sample uses the
same runtime settings within an invocation. For per-sample conditions, use
separate invocations under the same runtime experiment folder.

## Python callers

```python
from eqe.experiment import (
    Sample,
    ScanRequest,
    load_experiment_config,
    run_experiment,
)
from eqe.instruments import InstrumentSession, build_instruments

config = load_experiment_config("setup.toml")
instruments = build_instruments(config.system, led_driver_names=config.leds)
request = ScanRequest(
    samples=(Sample("ref_si", "left"), Sample("cell_a", "right")),
    experiment_folder="alice/experiment_a",
    settings={"start_nm": 400, "stop_nm": 700, "step_nm": 10, "duration": 2},
    led_currents={"bias_light": 0.01},
)
with InstrumentSession(instruments):
    results = run_experiment(instruments, config, request)
```

Configure the logical slots in TOML for this example. With direct wiring, omit
the slots table and pass an empty slot string. A sample name matching a configured
reference name produces a raw reference measurement. Other names produce EQE
measurements and require references. References measured earlier in the invocation
become available to subsequent DUTs, provided their files are under the configured
reference search directory. All scans are saved under the output parent and
runtime folder; the reference search path does not redirect reference output.

The caller owns connections. The experiment turns LEDs off and zeros/opens bias
before multiplexor selection, applies settings, enables requested outputs, and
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
python examples/run_eqe.py --config setup.toml --help
python examples/run_eqe.py --config setup.toml scan --help
```

The configuration must be readable even for help. With no --config override, the
example loads experiment.toml beside the script.

The all-virtual sample uses the same production CLI as a hardware scan:

```sh
.venv/bin/python examples/run_eqe.py \
  --config examples/virtual-experiment.toml scan \
  --experiment-folder demo --dut ref_si:left --dut sample:right
```

It first records `ref_si`, then measures `sample` against that reference. The
resulting `.ref.tsv`, `.eqe.tsv`, sample records, metadata, and copied reference
files are placed beneath `examples/virtual-measurements/demo/`. The TOML uses a
positive duration for regular records; pass `--duration 0` for a one-shot X/Y
pair. Chopper start/stop and monochromator alignment commands are also safe with
this configuration because every configured role is virtual. Do not use those
alignment commands with a hardware configuration unless the hardware operation
is intended.

After adapting the template, commands include:

```sh
python examples/run_eqe.py --config setup.toml chopper start --frequency 137
python examples/run_eqe.py --config setup.toml monochromator --wavelength 550
python examples/run_eqe.py --config setup.toml scan \
  --experiment-folder alice/experiment_a \
  --dut ref_si:left --dut cell_a:right \
  --start-nm 400 --stop-nm 700 --step-nm 10 --duration 2
python examples/run_eqe.py --config setup.toml chopper stop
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

Each scan folder is [output_parent]/[runtime_folder]/[timestamp]_[sample_name]/:

- [timestamp]_[sample_name].ref.tsv or .eqe.tsv contains wavelength, mean X/Y,
  raw R, phase in degrees, conversion gain, and corrected current. DUT summaries
  also contain detector name, reference current, reference EQE, and DUT EQE.
- samples/ contains one time_s/x_v/y_v TSV per wavelength, including snapshots.
- metadata.json contains resolved settings, instrument modes, point acquisition
  settings, reference identities, timestamps, and completion/error information.
- configuration.toml preserves the supplied setup file.
- references/ contains complete selected reference scan copies for DUT results.
- detector_eqe.csv preserves detector calibration for reference results.

Sample files are written first, then metadata and the summary are updated at each
point. Atomic summary replacement prevents readers seeing partially appended rows.
This protects completed points during ordinary interruptions; it is not a guarantee
against storage hardware failure. Each scan folder is newly created, never reused.
