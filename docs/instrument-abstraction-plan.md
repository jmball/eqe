# Instrument abstraction design and implementation plan

Status: first implementation complete. The package now requires Python 3.13 and
provides the new API alongside the unchanged legacy measurement code. This
document records the agreed design interview and initial implementation scope;
the construction design was later simplified to explicit factory dispatch as
described in the implementation guide. See
[the implementation guide](instruments.md) for public names, usage, and examples.
Production adapters and migration of `scan()` remain separate follow-up work.

## Scope of the first implementation

Introduce configuration-driven instrument construction alongside the existing
API. Include role interfaces, attribute metadata, driver dispatch, factories,
assembly, and session connection and cleanup. Leave `scan()` and existing
measurement behavior unchanged.

Raise the minimum Python version to 3.13 and use standard-library `tomllib`.
Start with TOML only, keeping parsing separate from validation so another source
or format can be added later. Use dataclasses and small explicit validators.

Production hardware, virtual, and disabled adapters are separate follow-up work.
The first implementation uses test fakes to exercise the architecture. It does
not introduce simulation physics or coupling between virtual devices.

## Responsibilities and terminology

| Component | Responsibility |
| --- | --- |
| Role | Instrument function: lock-in, monochromator, current-to-voltage converter, chopper, LED output, or device_selector |
| Driver | Existing hardware communication code or virtual-device implementation |
| Adapter | Presents a role's common interface and translates to a concrete driver |
| Role factory | Explicitly dispatches adapter identifiers, selects the matching resource implementation, and constructs one disconnected adapter |
| Physical resource | Shared controller or connection used by logical adapters |
| Assembly function | Resolves selected instruments and resources, invokes factories, and returns a collection |
| Session | Connects resources, initializes adapters, and owns cleanup and disconnection |
| Experiment procedure | Explicitly applies settings and sequences measurement operations |

Use a small abstract base class for each role, with a common instrument base for
lifecycle, identity, implementation mode, and discoverable attribute metadata.
Optional capabilities are not mandatory abstract properties.
Lock-in optional properties have actual declarations carrying shared type/unit
metadata. Unimplemented optional declarations are excluded from instance
capabilities; concrete getters and setters establish supported access.

One adapter fulfils each singular role; an adapter may coordinate several
physical devices internally. LED outputs are a named collection, each adapter
representing one independently controlled output.

## Tango-like interface model

Keep the library independent of Tango while following its conceptual separation:

- Attributes describe values and settings, exposed as Python properties.
- Commands perform actions, exposed as methods.
- Device properties describe installation configuration supplied at construction.
- Attribute metadata describes type, access, units, limits, and supported choices.

Use a small property-like descriptor combining metadata and accessors. Infer
read/write access from implemented handlers. Permit instance-specific metadata,
such as installation-dependent limits. Automatically validate writes before
calling the adapter setter: types, finite numeric values, bounds, and choices.
Setters retain responsibility for hardware-specific checks and communication.
Avoid building a replacement Tango server framework.

Unsupported attributes are absent from both advertised metadata and the adapter
interface. Known fixed values are exposed as read-only attributes. Adjustable
values are read/write. An unknown value must not be represented as a known fixed
value. Direct writes to read-only attributes fail explicitly.

Read-only values are installation properties, not defaults to assign. An
experiment needing a particular fixed value compares the exposed attribute
explicitly. Unsupported assignments fail rather than being queued for connection
or silently rounded/coerced. Hardware-backed setters reject disconnected writes.

Use physical values consistently in Python and configuration: seconds, volts,
amperes, hertz, nanometres, and V/A as appropriate. Use the same attribute names
in both interfaces. Metadata documents units. TOML uses descriptive enum strings;
callers explicitly construct Python enums, and adapters translate to driver codes.

## Configuration and construction

Keep immutable installation `properties` in instrument configuration. Runtime
settings are caller-owned input data and are assigned explicitly through adapter
properties after connection. Validate instrument support on assignment; there is
no generic defaults table, bulk configure() method, or pending setting workflow.

For example, a manually interchangeable passive current-to-voltage converter can take its fixed gain
from installation properties. Validate the value before connection, establish a
read-only gain attribute during construction. Experiments can compare this value
explicitly without I/O. It is immutable for that object's lifetime.

Configuration describes named physical resources separately from logical
instruments and their channel assignments. Named singular instruments are
selected through role mappings. System configuration can contain several
instruments of the same kind. Select only the LED outputs needed by a run,
including none; experiment code iterates over them without hardcoded LED names.
Reject duplicate logical LED outputs targeting the same physical channel.

Illustrative configuration shape (driver names and schema are not final):

```toml
[resources.led_controller]
driver = "example_controller"

[resources.led_controller.properties]
address = "example-address"

[instruments.blue_led]
driver = "example_led_channel"
mode = "hardware"
resource = "led_controller"

[instruments.blue_led.properties]
channel = 1

[instruments.passive_converter]
driver = "example_passive_converter"
mode = "hardware"

[instruments.passive_converter.properties]
fixed_gain_v_per_a = 1e6

[roles]
current_to_voltage_converter = "passive_converter"
```

Validate keys, types, required fields, references, and driver-specific constraints
before connection whenever possible. Reject unknown keys. Each selected driver
validates its installation properties in the selected adapter constructor.
Construction establishes fixed attributes and declared capabilities. Adjustable
settings are checked on assignment after connection; discovered constraints can
update metadata during initialization. There is no deferred-validation pass.

## Factories and assembly

Use explicit `if`/`elif` dispatch in per-role factories rather than registries
or caller registration. Configuration selects only known adapter and resource
identifiers; it cannot provide arbitrary import paths. Each selected factory
branch requires the resource identifier to match the adapter identifier,
selects both implementations, and imports their adapter module. That module
imports the native driver when needed for fixed model metadata or connection.
Reading fixed metadata during construction performs no hardware I/O. Missing
dependencies identify the unavailable driver package.

Factories return adapters directly. Expose identity, mode, and attribute metadata
through the common base; retain configuration bookkeeping in the assembled setup.
Constructors do not connect, apply measurement settings, or enable outputs.

Provide an assembly convenience function as well as individual factories.
Assembly resolves role mappings and selected LED names, validates resource and
channel assignments, and passes a shared resource cache to all role factories.
Factories create or borrow each required resource by its configuration name;
only resources needed by selected adapters are created. A cached object must be
an instance of the resource class expected by that factory branch. Passive
adapters require no connection resource. Standalone factory callers can provide
their own mutable cache to share resources across adapters.

The returned collection holds named role adapters and a mapping of selected LED
outputs. It does not run an experiment. Individual factory callers can assemble
and manage instruments themselves.

## Implementation modes

All modes use the same role factory dispatch. No disabled implementations are
currently bundled; unknown identifiers and unsupported modes are rejected:

| Mode | Meaning |
| --- | --- |
| `hardware` | Controls physical hardware; failures are reported |
| `virtual` | Uses a virtual implementation with simulated state/readings |
| `disabled` | Represents a defined absence or physical bypass |

Disabled adapters support only meaningful bypass behavior and reject incompatible
requests; they do not indiscriminately ignore calls or fabricate measurements.
For example, a disabled device_selector can represent one directly wired DUT, not
pretend to switch among several DUTs.

Hardware failures never silently select another mode. Mixed hardware and virtual
setups are permitted only through explicit configuration. Expose each role's mode
so future measurement output records modes and marks runs containing simulation.
Do not couple virtual devices: changing virtual current-to-voltage converter gain does not change virtual
lock-in readings. Reuse the user's existing virtual implementations through
adapters where needed. Production mode implementations remain follow-up work.

## Session lifecycle and ownership

Session entry connects shared resources once, performs any explicitly configured
resource resets, and initializes all adapters, including passive and disabled
ones. Their lifecycle methods may perform no I/O. Initialization establishes
communication and capabilities; it does not apply runtime settings or enable
outputs.

Support a context manager and explicit `connect()` / `close()` operations.
Adapters expose `cleanup()` rather than `safe_state()`. Both adapter cleanup and
session close are idempotent. Adapters do not close borrowed resources.

On normal exit or failure, attempt adapter cleanup before disconnecting shared
resources, each once per session lifecycle. Continue attempting cleanup when a
step fails. On partial startup failure, clean up acquired resources and adapters
whose initialization was attempted, including partially initialized adapters.
Preserve the original error and report cleanup failures alongside it. Exact error
aggregation and lifecycle method names beyond the agreed commands are left to
implementation.

Cleanup behavior is role-specific: disable LED outputs, set controllable current-to-voltage converter bias
to zero and open its circuit where supported. The later experiment design changed
chopper cleanup to preserve motion for manual alignment; stopping is explicit.
Do not claim that unsupported physical outputs have been disabled.

## Role contracts established during the interview

### Lock-in amplifier

- Common configuration includes low_pass_filter, input mode (including
  differential input), input coupling, input grounding, reference source, and
  detection harmonic. low_pass_filter currently uses RCFilter(time_constant,
  order), with seconds per stage and a positive integer number of stages.
  RCFilter is immutable. Whole-value assignment validates and updates the adapter;
  dataclasses.replace() constructs modified values without instrument I/O.
  Other filter types remain follow-up work. Optional synchronous/sinc enable and
  read-only active state are separate properties; record supported states.
- Sensitivity, input range, and reserve mode are not common role properties.
  Concrete adapters handle native ranging controls through one-time auto_range(),
  checking overload and reporting failure without changing measurement units.
- Autoranging is explicit. Acquisition includes settling, through a private
  concrete-adapter method, before snapshots or timed recording.
- acquire(duration=None) returns one fresh X/Y pair; positive durations return
  complete regular instrument-timed samples. sample_rate is a user-settable
  property; shared acquisition code uses its actual value without automatic rate
  selection or fallback. Zero duration is invalid. Oversized or incomplete records
  raise. No public acquisition-plan object is required.
- Concrete constructors pass a known hardware_buffer_capacity or None for streaming,
  and an optional installation max_record_samples ceiling. Both must be positive
  integers when supplied. A configured ceiling is required for streaming and
  optional for fixed-buffer instruments. Effective buffer_capacity is the smaller
  supplied limit, read-only for the adapter lifetime. Intermediate stream buffers
  are drained by the adapter and do not define complete-record capacity.
- LockInAcquisition retains owned standard-library sample arrays, actual timing,
  filter/settings snapshots, and adapter-defined auxiliary readings. It exposes
  mean X/Y and derives magnitude/phase from those means. Explicit JSON saving
  preserves full records and experiment context for offline uncertainty analysis.
- Record diagnostics include one-sided RC equivalent noise bandwidth, Nyquist
  frequency, RC attenuation at Nyquist and 2f, and the apparent frequency of 2f.
  Use actual detection frequency including a known harmonic; return None when
  required inputs are unknown. Save diagnostics with units for offline analysis.
- Ideal RC attenuation at Nyquist is a diagnostic. An acceptable aliasing rejection
  threshold has not been selected; filters are not automatically changed.
- acquire(..., settling_time_constants=None) uses the adapter recommendation for
  the complete active filter chain. Positive finite values override the nominal
  low-pass multiplier; zero skips all settling. The private _wait_to_settle()
  implements the delay, including additional active stages. Wait afresh on every
  call without tracking elapsed time, detecting stability, or changing settings.

### Lock-in adapter work and operating policy

The role now implements explicit rate/capacity policy, acquisition/settling,
vector averages, provenance, diagnostics, and saving. Production adapter work remains:

1. Connect the selected driver/resource and expose actual rate/filter values.
2. Implement assignment validation against native and sustainable transfer limits.
   Parse max_record_samples in each adapter's installation-property schema and
   pass it to the role constructor. Do not queue runtime assignments.
3. Configure immediate/free-running native recording and disable stale external
   trigger/gate modes before collecting samples. Preserve native sample timing,
   stop on all exits, and detect overflow, reference loss, and missing data.
4. Implement native autoranging and settling for the active filter chain, including
   synchronous/sinc state and any instrument-specific range/scale interactions.
5. Check native completion/progress. Regular acquisition takes a predictable N/fs
   under normal conditions, but successful communications can still return an empty
   stream or nonadvancing count. Keep communication timeouts at the resource/driver;
   use native error/progress checks or bounded waits inside adapters as needed.
   Do not add a generic role acquisition-timeout argument at this stage.

The current experiment uses external reference only; no common internal-frequency
control is needed. Keep phase fixed at a documented baseline and record it where
available. Constant phase rotation changes X/Y and reported phase, while preserving
ideal vector magnitude. No common phase-setting or auto-phase command is required
for the magnitude-based EQE workflow. Line-notch filters remain adapter-specific;
the reviewed instruments do not all expose the SR830's input line-notch controls.

Whole-instrument reset is an explicit Resource.reset() method controlled at session
startup by a resource's `reset = true` configuration; it is never a per-role/channel
action. Supporting resources require connection,
wait for native completion, document effects on all shared roles, and propagate
failures. The base method raises NotImplementedError for unsupported resources.
Disable native reset-on-connect behaviour. Call reset before initializing and
configuring borrowing adapters; a later explicit reset may require repeating
initialization and settings. It is distinct from acquisition preparation:
_read_samples() clears buffers or discards stale streamed samples after settling,
without resetting instrument settings.

### Monochromator

- Wavelength is in nm; assignment blocks until movement completes.
- Automatically choose grating and optical filter using system-configured
  wavelength thresholds. Include their movement in completion handling.
- Retain explicit grating and filter properties where supported.

### Current-to-voltage converter

- Converts DUT current to lock-in input voltage; gain is in V/A.
- Covers active transimpedance amplifiers, passive shunt resistors, and SMU-based
  conversion. A passive unloaded shunt has gain numerically equal to resistance
  in ohms. Document loading/frequency limits; do not imply active amplification.
- Supported attributes include gain, AC/DC coupling, DUT bias, and remote sense.
  Fixed, absent, and adjustable capabilities follow the common attribute model.
- `bias` assignment blocks until the voltage change completes.
- Use `bias_enabled`, not an amplifier power property: true applies the configured
  bias; false opens the circuit without changing the stored bias setting. Zero
  bias and open circuit are separate operations.
- Skip optional bias-enable writes when the attribute is absent or not writable.
  Explicit experiment requirements for open circuit must still fail validation
  if unsupported. Communication errors are never treated as missing capability.
- Defer concrete SMU integration to adapter implementation work.

### Optical chopper

- Expose frequency in Hz and enabled state where supported.
- Lock-in reference source remains independently configurable; physical reference
  wiring is not implied by assigning chopper frequency.

### LED output

- One adapter per independently controlled LED output, with independently settable
  properties. Current, voltage limit, and enabled state are capability-dependent.
- Logical outputs can share a physical controller or span controllers.
- Disabling an output blocks until complete. Channel operations must not reset
  siblings or close their shared connection.

### DeviceSelector

- `selection` uses a logical sample letter A through Z and a positive, one-based
  device number. An explicit per-instrument mapping translates each logical pair
  to physical (slot, pixel) connections; the logical values are independent of
  physical wiring, and physical pixels remain one-based. The adapter translates
  this mapping into required relay commands.
- Selection assignment blocks until switching completes; the adapter owns local
  switching details and interlocks.

## Future experiment integration requirements

These inform interfaces but are not a request to rewrite `scan()` in phase one.
The experiment, not a factory or device_selector adapter, coordinates instruments:

1. Disable the run's LED outputs.
2. Set current-to-voltage converter bias explicitly to zero and wait for assignment to complete.
3. Open the bias circuit if `bias_enabled` is writable.
4. Select the next DUT and wait for switching completion.
5. Configure its requested bias and LED settings explicitly.
6. Enable bias where supported and enable requested LEDs. Without bias-enable
   control, apply requested voltage directly after switching.
7. Acquire; the adapter waits for settling before collecting samples.

Session cleanup remains available independently of measurement sequencing.

## Implementation sequence and acceptance checks

1. Raise Python requirements, classifiers, Ruff/ty targets, CI, and documentation
   to 3.13 together. Add configuration dataclasses, TOML loading, and validators.
2. Implement the attribute descriptor, metadata, shared base, and role bases.
   Test read-only/absent/read-write behavior, per-instance metadata, numeric and
   enum validation, and rejection before setter side effects.
3. Add per-role factories with explicit dispatch. Test dispatch, invalid driver
   names, driver-specific validation, lazy optional imports, and disconnected
   construction. Verify all modes use the same dispatch mechanism with test fakes.
4. Add assembly and shared-resource ownership. Test role references, selected LED
   subsets, duplicate channel rejection, passive adapters, and resource reuse.
5. Add sessions with context-manager and explicit lifecycle support. Test partial
   connection/initialization failure, cleanup order, idempotence, shared resource
   disconnection, and preservation of primary and cleanup failures.
6. Document a small complete configuration and explicit caller workflow using
   test/example adapters, clearly distinguished from production drivers. Preserve
   the existing API and keep measurement behavior unchanged.

Use hardware-free tests. Choose a test runner during implementation; no new test
runner has yet been agreed. Always run Ruff linting, Ruff formatting checks, ty,
and the relevant tests. Test package builds/imports when packaging changes.

Keep implementation readable and small. Full Tango integration, YAML/database
configuration, plugin auto-discovery, coupled simulation, signal-stability
detection, bulk settings application, production adapters, and measurement API
migration are outside the first implementation.

## Concrete adapter implementation

The subsequent hardware phase adds SP-2150, SR830, DP800 channel, MC2000B,
and Keithley 2400 with external-shunt adapters. Factory dispatch is explicit
per role; there is no registry or registration API. The virtual identifiers
`virtual_sr830`, `virtual_sp2150`, and `virtual_dp800` use those same factories
and shared resource lifecycle, without coupling simulated devices. Driver
dependencies come from GitHub through the hardware extra and native classes
import when fixed model metadata or connection first requires them. See
[concrete adapters](concrete-adapters.md) for configuration and native limits.
Tests use unittest and fake devices; the legacy scan remains unchanged.
