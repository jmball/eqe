# EQE experiment design

This records agreed decisions from the experiment design interview. The initial
implementation lives in src/eqe/experiment/. See eqe-experiment.md for usage.

## Configuration and runtime requests

- TOML describes installation settings, defaults, and global limits. Limits
  restrict, rather than expand, concrete adapter capabilities. Bias limits are
  global, not per slot.
- Installation configuration and runtime requests are separate objects. Resolve
  defaults and validate requests before enabling outputs; save resolved settings.
- Experiment settings are grouped under experiment.settings.lock_in, converter,
  monochromator, chopper, and leds. Fixed setup values are scalars; variable
  settings have default/limit tables. roles.led_drivers declares the LED collection.
  Instruments normally inherit their driver identifier from their resource;
  this inference does not imply settings inheritance between TOML tables.
- TOML configures device_selector connection details and explicitly maps logical
  sample letters A through Z and positive one-based device numbers to physical
  slot/pixel pairs. Logical selections are independent of physical wiring.
  Runtime supplies ordered DUT names with those logical identifiers. A matching
  reference name identifies a reference scan.
- Runtime settings include bias, LED currents, wavelength start/stop/step,
  low-pass filter, sample rate, acquisition duration, settling override, and
  chopper frequency. Each has TOML defaults and applicable limits. Bias and LED
  currents default to zero. LED voltage limits are fixed in TOML; positive
  current enables an LED during measurement.
- Continuous setting tables use default, minimum, maximum; discrete tables use
  default and choices. Duration zero means one-shot at the experiment level and
  is translated to acquire(duration=None). Positive durations are buffered.
  The SR830 example's duration maximum is 262128 seconds (16383/0.0625), with
  an additional rate-dependent capacity check. Reject overflow; never lower rate.
- auto_settle defaults true and ignores manual settling overrides. When false,
  require a manual settling_time_constants value from TOML or runtime. Zero
  explicitly skips settling. Positive values specify a multiplier.
- Lock-in input mode, coupling, grounding, reference source, harmonic, and
  synchronous-filter enable are TOML-only setup settings. Omitted settings are
  left unchanged; explicitly unsupported settings fail rather than being ignored.
- Converter coupling and remote sense are also TOML-only setup settings.
- Wavelength scans increase, with start <= stop and positive step. Include stop
  only when the step reaches it. The initial API uses start/stop/step rather than
  arbitrary wavelength sequences.
- One invocation uses the same resolved runtime settings for all samples,
  including references. Complete one sample's scan before switching to the next.

## Measurement and lifecycle

- Accept already connected Instruments; the caller owns InstrumentSession.
  Keep configuration explicit rather than adding a bulk adapter configure method.
- At every wavelength, move the monochromator, call auto_range(), then acquire().
  Auto-ranging is unconditional experiment behaviour, not a runtime option.
- Acquisition includes adapter settling and retains full buffered X/Y records.
  Calculate mean X and Y first, then derive raw R and phase. Preserve all four.
- Preserve raw R in volts and expose corrected current in amperes explicitly:
  current = raw R / conversion gain (V/A). Record the gain for each point.
- Before device_selector changes, turn LEDs off, explicitly set bias to zero, and
  open bias if writable. Configure and enable requested outputs after selection.
- On failure, stop the entire invocation and retain completed data. Attempt all
  output cleanup; preserve measurement and cleanup errors. Coordinate bias/LED
  shutdown before device_selector cleanup, not merely generic session cleanup order.
- Enable the chopper for measurement, but leave it running afterward, including
  errors and session exit. Chopper cleanup must preserve motor state. Explicit
  start/stop CLI commands connect only what they need and do no measurement.
  Start accepts frequency or uses the configured default, subject to limits.
- Return the monochromator to the TOML default wavelength (550 nm initially)
  after each scan, including errors after attempting electrical-output shutdown.
  Also provide a CLI command to set wavelength without measurement, using that
  default when omitted.

## References and EQE

- Reference and DUT modes share the scan routine. Reference detector names and
  detector EQE calibration file paths are configured in TOML. Calibration CSV
  columns are wavelength_nm and eqe; EQE is always a fraction. Require finite
  data, strictly increasing wavelengths, nonnegative EQE; no upper bound of one.
- Each reference scan snapshots its detector EQE calibration file. A reference
  scan may cover any subset of the calibration range, but cannot exceed it.
- Linear interpolation only initially. No extrapolation or nearest neighbour.
  PCHIP is deferred in future-enhancements.md.
- Explicit detector wavelength intervals select references. If one interval
  covers the entire requested scan, use that detector throughout. Otherwise use
  intervals with inclusive endpoints and configuration order to resolve overlaps.
  For A=300..1100 and B=1100..1500, a 300..1100 scan uses only A; a
  1100..1500 scan uses only B; a 300..1500 scan uses both, with A at 1100
  when A is configured first.
- Immediately before each DUT scan, select the newest recorded scan for each
  needed detector using its UTC start time, not filesystem modification time.
  Incomplete reference scans are eligible. No older-scan override or fallback,
  no merging of partial scans, and no optical-setup compatibility filtering.
- Validate selected reference coverage for wavelengths assigned to each detector
  before enabling DUT outputs. Do not require the detector's full calibration
  range. Fail clearly on missing coverage or malformed reference records.
- Interpolate corrected reference current and detector EQE separately onto DUT
  wavelengths. DUT EQE = detector EQE * DUT current / reference current.
  Reject nonpositive reference current or detector EQE at required wavelengths;
  zero DUT current is valid. Preserve reference quantities in DUT results.
- A mixed invocation may measure references followed by DUTs. New reference
  scans become eligible immediately; each DUT fixes its own reference selection
  before scanning. A later validation failure retains earlier completed scans.
- Search reference_measurement_directory recursively, excluding copied
  references/ subfolders. Copy complete selected reference scans, including raw
  buffered data and calibration snapshots, into each DUT scan folder.

## Storage and example CLI

- TOML configures the output parent and reference_measurement_directory.
  Runtime supplies an experiment folder, which may be nested, e.g.
  alice/20261109_experiment_a. It must remain beneath the configured parent;
  reject absolute paths and traversal that escapes the parent.
- The example accepts --experiment-folder and defaults to a timestamp when
  omitted. It accepts repeated --dut name[:sample:device] arguments in measurement order,
  plus runtime bias, LED currents, wavelength, and acquisition options.
- Every scan is saved under
  [configured_parent]/[runtime_experiment_folder]/[timestamp]_[DUT_name]/.
- The summary is [timestamp]_[DUT_name].eqe.tsv for DUT EQE scans or
  [timestamp]_[DUT_name].ref.tsv for reference scans (no EQE column).
- Include metadata, per-wavelength full time/X/Y TSVs under samples/, and complete
  reference copies under references/. Save every completed wavelength immediately
  and update the summary incrementally so interrupted scans remain useful.

## Public API and validation

run_experiment(instruments, config, request, on_point=None) is a function, not a
stateful experiment object. Return saved scan paths and summary records; write
and release full buffers at each point. The optional callback receives a summary,
scan directory, and samples path after saving. Callback errors stop the run.

All settings share one TOML file, with experiment configuration under experiment.
No dark/background correction is performed. Validation uses hardware-free tests
and fake transports; no live measurements are authorized by this design work.
