# Instrument interfaces and configuration

For choosing measurement settings and assessing data, see the
[SR830 experiment configuration guide](experiment-configuration.md).

The `eqe.instruments` package provides disconnected factories, role interfaces,
Tango-like attributes, shared-resource assembly, and session lifecycle management.
It coexists with the original `eqe.scan()` API; that function has not migrated to
these interfaces. Python 3.13+ is required.

The [concrete adapters](concrete-adapters.md) support five hardware drivers from
GitHub through explicit per-role factory dispatch. Each selected role factory
chooses both its adapter and its resource implementation. Virtual SR830, SP-2150,
and DP800 adapters are available through the same factories. There is no runtime
registration or plugin discovery.
The runnable [demonstration](../examples/instrument_setup.py) uses in-memory test
adapters and [TOML configuration](../examples/instruments.toml), without connecting
hardware:

```sh
python examples/instrument_setup.py
```

## Role naming

The public roles are LockInAmplifier, CurrentToVoltageConverter, LEDDriver,
Monochromator, Chopper, and Multiplexor. CurrentToVoltageConverter covers active
TIAs, passive shunts, and SMU-based conversion; gain remains in V/A and unsupported
controls remain absent. Each LEDDriver represents one independently controlled
logical channel, even when several channels share a physical power supply.

The role API and configuration vocabulary have been renamed together:

| Previous name | Current name |
| --- | --- |
| TIA | CurrentToVoltageConverter |
| LockIn | LockInAmplifier |
| LEDOutput | LEDDriver |
| create_tia | create_current_to_voltage_converter |
| create_lockin | create_lock_in_amplifier |
| create_led_output | create_led_driver |
| instruments.tia / roles.tia | current_to_voltage_converter field/key |
| instruments.lockin / roles.lockin | lock_in_amplifier field/key |
| build_instruments(..., led_names=...) | build_instruments(..., led_driver_names=...) |

Update imports and role keys together. Logical instrument names
remain arbitrary; for example, current_to_voltage_converter may select an
instrument named passive_converter. LockInAcquisition retains its name because
it represents acquired data. The legacy scan interface is unchanged.

## Configuration and selection

Load a file with `load_config(path)`, or pass a decoded mapping to `parse_config()`.
Both return dataclasses. Top-level tables are `resources`, `instruments`, and
`roles`. Unknown keys, invalid types, and unresolved references are rejected.

```toml
[resources.controller]
driver = "my_controller"

[resources.controller.properties]
address = "installation-specific-address"

[instruments.red]
driver = "my_led_channel"
mode = "hardware"
resource = "controller"

[instruments.red.properties]
channel = 1

[instruments.red.defaults]
current = 0.02
enabled = false

[instruments.converter_a]
driver = "my_passive_converter"
mode = "hardware"

[instruments.converter_a.properties]
fixed_gain_v_per_a = 1e6

[roles]
current_to_voltage_converter = "converter_a"
```

This is a schema illustration; driver identifiers are handled by the built-in
factories.

- `properties` contains installation parameters consumed by the selected driver's
  validator and constructor, such as channel number or fixed gain. Validators
  return driver-specific configuration dataclasses and reject unknown fields.
- `defaults` contains desired instrument attribute values. Runtime overrides are
  keyed by logical instrument name and take precedence. Values remain ordinary
  configuration input: assembly and session entry neither validate them against
  the instrument nor apply them. Explicit property assignments validate and write.
- `mode` is required for each instrument and must be supported by its selected
  factory branch: `hardware`, `virtual`, or `disabled`. There is no fallback on
  hardware failure.
- `resource` optionally refers to a named shared controller. Register each physical
  connection once; reuse that name across its logical adapters. A passive adapter
  need not reference a resource.
- Singular roles are `lock_in_amplifier`, `monochromator`, `current_to_voltage_converter`, `chopper`, and `multiplexor`.
  A role maps to one named adapter. Missing roles remain `None` in the collection;
  measurement code must require the roles it needs. A disabled role is an actual
  selected adapter, rather than `None`.
- LEDs are selected separately through `led_driver_names`, a list of logical names.
  Assembly rejects two selected LED adapters targeting the same channel on the
  same named resource, even if they use different drivers. Each LED
  driver supplies a canonical channel identity for that check. Unselected outputs
  and their unused resources are not constructed or connected.

The virtual identifiers `virtual_sr830`, `virtual_sp2150`, and `virtual_dp800`
select virtual lock-in, monochromator, and LED supply adapters through the same
role factories and resource assembly path as hardware. Virtual devices are
independent; there is no coupled simulation. A disabled adapter represents a
defined absence or bypass and rejects incompatible operations.

## Properties and metadata

Use `@instrument_attribute` on a getter and `@name.setter` for adjustable values:

```python
from eqe.instruments import CurrentToVoltageConverter, Mode, instrument_attribute


class PassiveConverter(CurrentToVoltageConverter):
    def __init__(self, name: str, mode: Mode, config):
        super().__init__(name, mode)
        self._gain = config.fixed_gain_v_per_a

    @instrument_attribute(float, unit="V/A")
    def gain(self) -> float:
        return self._gain

    def initialize(self) -> None:
        pass  # No physical connection needed.
```

Declare optional attributes only if the adapter can provide them. An absent
attribute is absent from `adapter.attributes`; a known fixed value is read-only.
The LockInAmplifier role declares its common optional settings as real instrument
properties with types and units, rather than just annotations. Its declarations
combine optional=True with an abstract getter: unlike mandatory abstract
properties, leaving them unimplemented does not prevent construction. They are
excluded from instance metadata and reject reads and writes until implemented.
Check instance metadata before using an optional capability. Other role classes
currently document optional names with annotations.

An adapter can reuse a role declaration's metadata instead of repeating it:

```python
@LockInAmplifier.input_coupling.getter
def input_coupling(self) -> Coupling:
    return Coupling(self._driver.input_coupling)


@input_coupling.setter
def input_coupling(self, value: Coupling) -> None:
    self._driver.input_coupling = value.value
```

These methods go inside a concrete adapter class. Implementing only the getter
exposes a read-only value; adding the setter enables validated writes. Concrete
adapters can supply supported choices or bounds with update_attribute(), or
replace the declaration with their own instrument_attribute decorator. Neither
path changes the role declaration or another adapter's metadata.

The read-only `attributes` mapping exposes `AttributeInfo` objects with `dtype`,
`readable`, `writable`, `unit`, `minimum`, `maximum`, and `choices`.
Access is inferred from the descriptor; all currently
supported descriptors have a getter, and setters make them writable. Metadata
inspection does not evaluate getters or perform I/O.

Writes validate type, finite numbers, inclusive bounds, and choices before calling
setters. Float attributes accept real numbers including integers, but not booleans
or numeric strings. Enum attributes require enum objects in Python. Convert
configuration strings explicitly, for example Coupling(settings["input_coupling"]),
before assignment. Values are never
silently rounded to an instrument's supported setting.

An adapter can call `update_attribute("bias", minimum=-1.0, maximum=1.0)` for
instance-specific constraints. Access and dtype cannot be overridden this way.
Installation-fixed values such as passive current-to-voltage converter gain remain readable without a
connection. Constructor validators check those installation parameters. Every
assignment to a read-only property fails, even if it requests the current value.
Experiments can compare fixed properties explicitly when they have requirements.

During initialization, adapters may use omit_attribute() to remove an unsupported
optional property, or update_attribute() to change discovered limits. There is
no pending-capability flag, requested-settings validator, or post-connection
configuration validation pass. Metadata and property setters validate assignments.

Hardware-backed setters check their Resource/driver connection state and raise
while disconnected. They must not queue values for later connection or report a
rejected write as applied. Passive adapters can expose installation-fixed values
without a connection. The framework does not add a connection flag to attribute
metadata or impose one connection-state representation on all drivers.

## Explicit factories

Built-in role factories use ordinary `if`/`elif` dispatch on the configured
adapter identifier. Each factory selects its adapter and matching resource
implementation in the same branch. Its public signature follows this form:
`create_lock_in_amplifier(name, config, resource_config=None, *,
resources=None)`. The other role factories use the same arguments. `resource_config`
is the configuration for the named resource referenced by the instrument, or
`None` for an adapter without a resource. `resources` is an optional mutable
cache keyed by resource name. A factory borrows a compatible cached resource or
creates and stores one; this lets callers share a connection across adapters.
`build_instruments(config, *, led_driver_names=None, overrides=None)` supplies
one cache to all selected factories. Omitting led_driver_names selects the
collection declared by roles.led_drivers; passing an empty tuple selects none.
Each instrument references a resource. The optional instrument driver identifier
defaults to that resource's driver, so normal installations declare it only once
on the resource. Explicit identifiers remain supported for adapters with distinct
identifiers and for resource-free instruments.

For standalone construction, the caller can own the cache directly:

```python
from eqe.instruments import create_led_driver, load_config

config = load_config("examples/hardware-instruments.toml")
resource_cache = {}
led = create_led_driver(
    "bias_light",
    config.instruments["bias_light"],
    config.resources["led_supply"],
    resources=resource_cache,
)
```

To add a supported identifier, add a branch to its role factory that imports
the selected adapter and resource implementations. Adapter modules import the
installed native class in their driver constructor when it is first needed.
SR830 model metadata and MC2000B enums are needed during adapter construction;
other native drivers can remain unconstructed until connection. No constructor
opens hardware. No module paths or classes are loaded from configuration.

For example:

```python
from eqe.instruments import build_instruments, load_config

instruments = build_instruments(
    load_config("examples/hardware-instruments.toml"),
    led_driver_names=("bias_light",),
)
```

Each resource class declares its physical driver_id and validates its own
connection fields through construction or from_properties(). The cache helper
accepts any Resource subclass; it does not impose VISA resource_name fields.
A role factory selects the compatible resource class, so the adapter identifier
can differ from that class's physical driver_id. Resource configuration must
match the selected resource class's identifier, and cached instances must have
that class's type.

Every adapter exposes a read-only resource property. It returns the borrowed
controller, or None for resource-free implementations. Concrete driver resources
retain their native driver type, enabling ty to check adapter calls against the
installed SDK. Native reset and completion calls are explicit resource methods.

Factories construct disconnected adapters. Resources remain shared by name
and are explicitly connected, reset, cleaned up, and disconnected through the
resource/session lifecycle; reset is never implicit.

## Assembly, settings, and sessions

```python
from typing import cast

instruments = build_instruments(
    config,
    led_driver_names=["red"],
    overrides={"red": {"current": 0.03}},
)

with InstrumentSession(instruments):
    for name, led in instruments.led_drivers.items():
        settings = instruments.settings[name]
        # Explicit assignments in the order chosen by the experiment.
        led.current = cast(float, settings["current"])
        led.enabled = cast(bool, settings["enabled"])
```

The executable demo includes typed assignments. The generic settings mapping has
object-valued entries because attribute types differ. Narrow/cast those values
according to your experiment's expected input types. A cast is only a type-checker
hint: each property assignment performs runtime validation. Construct enums and
filter values explicitly from configuration data. Fixed read-only values belong
in installation properties, not defaults for assignment.

The collection exposes role properties, `led_drivers`, named `adapters`, `resources`,
unapplied input `settings`, `modes`, and `contains_simulation`. Use the last two in future
measurement provenance; they distinguish disabled adapters from simulated ones.

A session connects each resource, initializes every adapter (including passive and
bypass adapters). It neither validates nor applies measurement settings. `connect()` is idempotent while open. `close()` is idempotent;
a closed or failed session is not reusable. Construct a new session for another
connection cycle, with adapters/resources that support reinitialization.

Cleanup attempts all initialized/partially initialized adapters in reverse order,
then all connected/partially connected resources in reverse order. Adapter
`cleanup()` must tolerate partial initialization and repeated calls. Resource
`disconnect()` has the corresponding requirement. Adapters never disconnect a
borrowed resource. Base current-to-voltage converter cleanup attempts zero bias then open circuit when
writable; base LED cleanup disables its writable output. Chopper cleanup
preserves motor state for manual alignment; stopping is an explicit action. Concrete
adapters override cleanup when they need additional steps.

Cleanup failures do not stop other cleanup attempts. Python exception groups retain
both the primary failure and cleanup failures; ordinary primary failures are
re-raised unchanged when cleanup succeeds. Exceptions include notes identifying
the failing adapter/resource. Unsupported controls are skipped, not reported as
physically disabled. Lifecycle code cannot guarantee an output is off after a
hardware failure or when no disable control exists.

### Explicit resource reset and acquisition buffers

Resource.reset() is a whole-physical-instrument action, separate from connect()
and disconnect(). Sessions never invoke it automatically, including on startup,
cleanup, or error recovery. Concrete resource wrappers must also disable native
reset-on-connect defaults where available. The base reset() raises
NotImplementedError so an unsupported operation cannot silently appear successful.
A supporting wrapper delegates to the driver's native reset, requires connection,
waits for completion, and propagates failures without reconnecting implicitly.

```python
resource.connect()
try:
    resource.reset()  # Explicit choice, before adapter initialization and settings.
    # Initialize all borrowing adapters, then apply experiment settings explicitly.
finally:
    resource.disconnect()
```

This illustrates resource lifecycle only. Measurement code must also clean up
adapter outputs before disconnecting, as the session normally does. Reset affects
all logical channels sharing a controller, can invalidate previous settings and
adapter initialization, and may discard stored data. A resource documents those
native defaults and effects. If reset is called within an already initialized
session, reinitialize affected adapters and reapply settings explicitly before
continuing. No forwarding reset method is added to each role.

Acquisition preparation is different: acquire() delegates buffer clearing or
stale-stream-data rejection to the concrete _read_samples() implementation after
settling, so every returned record contains fresh samples. It must not call
Resource.reset() or restore instrument defaults. This applies to snapshots as
well as timed records, and preserves the caller's filter, range, input, and
sampling configuration.

## Role attribute and command vocabulary

| Role | Attributes (when supported) | Commands and completion |
| --- | --- | --- |
| Lock-in | `low_pass_filter` (RC configuration), `sample_rate` (samples/s), read-only `buffer_capacity`, `input_mode`, `input_coupling`, `input_grounding`, `reference_source`, `harmonic`, optional `synchronous_filter_enabled` / read-only `synchronous_filter_active` | `acquire(duration=None)` returns a snapshot or complete `LockInAcquisition`; `auto_range()` adjusts acquisition ranges once; `acquire(..., settling_time_constants=None)` includes the adapter-recommended wait; zero skips it |
| Monochromator | `wavelength` (nm), `grating`, `filter` | Wavelength assignment selects configured grating/filter and blocks for all movement |
| current-to-voltage converter | `gain` (V/A), `coupling`, `bias` (V), `bias_enabled`, `remote_sense` | Bias assignment blocks; disabling bias opens the circuit without changing the stored voltage |
| Chopper | `frequency` (Hz), `enabled` | Driver-specific completion; lock-in reference source remains independent |
| LED output | `current` (A), `voltage_limit` (V), `enabled` | Independent output; disable blocks without resetting siblings |
| Multiplexor | `selection` (named DUT) | Selection assignment blocks; relay mapping/interlocks belong to the adapter |

Enums are `Coupling.AC/DC`, `InputMode.SINGLE_ENDED/DIFFERENTIAL`,
`InputGrounding.GROUNDED/FLOATING`, and
`ReferenceSource.INTERNAL/EXTERNAL`. Their TOML values are lowercase (`"ac"`,
`"differential"`, and so on).

Lock-in configuration properties use the existing optional-attribute strategy:
concrete adapters declare the supported properties and their limits or choices.
Grounding describes the input shield connection; each adapter documents its
electrical meaning, and floating does not imply galvanic isolation. Lock-in
input coupling is independent of coupling on the external current-to-voltage converter.

The common lock-in interface does not expose `sensitivity`, `input_range`, or
`reserve_mode`. Its one-time `auto_range()` command handles acquisition ranging
through native commands or an adapter algorithm, including instrument-specific
coupling between controls. It blocks until adjustment completes, checks overload,
and reports failure if it cannot establish usable settings. It leaves measurement
units unchanged and does not enable continuous ranging or perform final signal
settling. Native manual controls may still be provided by a concrete adapter.

### Low-pass filters and sample acquisition

The low-pass filter is one configuration object, replacing the former separate
`time_constant` and `filter_slope` role properties:

```python
from dataclasses import replace

from eqe.instruments import RCFilter

lock_in.low_pass_filter = RCFilter(time_constant=0.1, order=4)
lock_in.low_pass_filter = replace(lock_in.low_pass_filter, time_constant=0.3, order=2)

lock_in.auto_range()
snapshot = lock_in.acquire()  # One fresh filtered X/Y pair.
record = lock_in.acquire(duration=2.0)  # Complete regular X/Y samples.
print(record.mean_x, record.mean_y, record.magnitude, record.phase)
record.save("point_450.json", metadata={"wavelength_nm": 450, "dut": "cell_1"})
```

`RCFilter` is an immutable dataclass containing time_constant and order.
Time constant is in seconds per stage. Order is a positive integer counting
identical cascaded RC stages: orders 1–4 correspond to slopes 6–24 dB/octave.
Construction and dataclasses.replace() reject nonpositive/nonfinite values and
booleans. Adapter validation rejects unsupported discrete settings when a whole
configuration is assigned, before issuing hardware commands where possible.

Reading low_pass_filter returns the current configuration value. Its fields can
be read normally, but assigning an individual field raises FrozenInstanceError.
Use dataclasses.replace() to construct a modified value and assign it to
low_pass_filter. Constructing or replacing an RCFilter performs no I/O; only
assignment to the instrument property applies it. A previously read value stays
unchanged after later hardware writes and can be retained directly in an
acquisition record. Configurations have no callbacks, instrument ownership, or
snapshot() method.

If a hardware write fails, the error propagates; adapters must read actual
hardware state rather than cache the requested state as success. Multiple hardware
writes cannot generally be made atomic.

Only RC filters are implemented. Other filter families can have their own
configuration types when concrete instrument support is added. Advanced and
synchronous filtering are not approximated as RC filters or included
in the mathematical RC model. Optional synchronous/sinc controls are separate
instrument properties. The RC diagnostics describe only the modeled RC cascade.

RCFilter exposes bandwidth_3db and equivalent_noise_bandwidth in hertz, and
attenuation(frequency) in decibels. Equivalent noise bandwidth is the one-sided
integral of the squared DC-normalized response: it describes transmitted white
noise, rather than uncertainty of the sample mean. For orders 1–4 it is 1/(4T),
1/(8T), 3/(32T), and 5/(64T), respectively, where T is the per-stage time constant.
All response calculations include only the modeled RC cascade; additional
synchronous or advanced filtering is excluded.

Adapters implement the low_pass_filter getter and setter directly. Reuse the
role metadata with @LockInAmplifier.low_pass_filter.getter followed by
@low_pass_filter.setter, or declare an instrument_attribute(RCFilter) property.
The getter returns an immutable configuration. The setter checks connection
state and supported time constants/orders before writing hardware. Acquisition
reads this same public property; there are no separate filter read/write hooks.

TOML defaults can contain ordinary input tables:

```toml
[instruments.lock_in_amplifier.defaults.low_pass_filter]
type = "rc"
time_constant = 0.1
order = 4
```

These are not automatically parsed or applied by the LockInAmplifier role. Callers
explicitly interpret their expected configuration and assign a value after
connection, for example:

```python
values = instruments.settings["lock_in_amplifier"]["low_pass_filter"]
if values["type"] != "rc":
    raise ValueError("This experiment expects an RC filter")
lock_in.low_pass_filter = RCFilter(
    time_constant=values["time_constant"], order=values["order"]
)
```

RCFilter construction validates basic consistency; the assignment checks actual
instrument support. Fields are not merged with hardware state. Defaults and
overrides are never cached as pending instrument state or replayed on connection.

`acquire(duration=None)` takes one X/Y pair with no meaningful sampling rate.
A positive finite duration selects regular buffered or streamed acquisition;
zero, negative, nonfinite, and boolean durations are rejected. Autoranging remains
an explicit command. Acquisition waits for settling before sampling unless
settling_time_constants=0 is supplied. The sample sequence comes from the
instrument's clock, not sleeps between Python queries.

Assign sample_rate explicitly after connection. Concrete adapters expose the
actual selected rate through the getter, advertise supported values in sample_rates,
and reject unsupported settings on assignment. acquire() uses that rate and
requires ceil(duration * rate) pairs. Oversized requests raise before settling
or recording and never cause automatic rate changes. Snapshots ignore the timed
recording rate and return sample_rate=None in their result.

Concrete lock-in constructors pass hardware_buffer_capacity (a positive native
pair capacity, or None for streaming) and optional max_record_samples into
LockInAmplifier.__init__(). The effective buffer_capacity is the minimum supplied ceiling.
A configured ceiling cannot increase the native capacity. Streaming adapters
must receive max_record_samples because their complete retained record has no
fixed onboard limit. Both limits and the effective capacity are read-only and
validated during construction without I/O. This is installation configuration,
not a queued hardware setting. Intermediate streaming buffers must still be
drained regularly; their size is not the complete-record limit.

For a selected adapter, the configured ceiling belongs to installation
properties, while sample rate remains an explicitly applied default/input:

```toml
[instruments.lock_in_amplifier.properties]
max_record_samples = 4096

[instruments.lock_in_amplifier.defaults]
sample_rate = 128.0
```

Each concrete driver's properties validator accepts the appropriate schema and
passes the ceiling to the role constructor. Other required connection/channel
properties depend on that driver. The hardware-free lock-in example loads its
own companion lock_in_acquisition.toml and demonstrates the same separation.

A timed record's nominal duration is len(record.x) / record.sample_rate; its
first-to-last span is one interval shorter. Selected rate, requested/actual
duration, and the capacity limits are recorded. At 128 samples/s, 2 s produces
256 pairs; at 512 samples/s it produces 1,024. A 60 s record at 512 samples/s
exceeds 16,383 pairs and fails; explicitly choosing 256 samples/s permits 15,360
pairs if no tighter configured ceiling applies.

Adapters configure immediate/free-running acquisition with no external trigger
or gate dependency and unscaled X/Y traces. Overflow, reference loss, overload,
missing samples, and incomplete recording raise rather than silently truncate
or interpolate. There is no role timeout argument. Driver/resource communication
timeouts handle failed I/O. Adapters also avoid endless progress polling if valid
status replies show no sample production; configure correctly and check native
errors, using bounded native waits where needed.

Acquisition results expose equivalent_noise_bandwidth, nyquist_frequency,
nyquist_attenuation_db, twice_detection_alias_frequency, and
twice_detection_attenuation_db (the last two refer to residual 2f ripple).
Frequency quantities are in hertz; attenuation quantities are in decibels.
The alias frequency is abs(remainder(2 * detection_frequency, sample_rate)),
folded from DC through Nyquist. It predicts where a component would appear if
present, not its amplitude. A DC alias could be a constant offset that averaging
cannot remove. Frequency drift can move that offset into a slow fluctuation.

Detection frequency includes the detection harmonic. Adapters may provide
LockInAcquisition.detection_frequency directly. Otherwise acquire() derives it
from an actual reference_frequency and a known positive integer harmonic,
obtained from the common property or the adapter's saved settings. Unknown
harmonics are not assumed to be one. Snapshot alias/Nyquist frequencies and
unavailable filter/detection diagnostics are None. RC noise bandwidth and 2f
attenuation remain meaningful for snapshots when their inputs are known.

These diagnostics and their units are included in saved JSON alongside the
reference and detection frequencies. The result's nyquist_attenuation_db reports
ideal RC attenuation at half the actual rate. This is a diagnostic, not a universal aliasing check: no acceptable
rejection threshold has been agreed, and unknown interference amplitudes cannot
be inferred from filter settings. Rate selection does not automatically change
the low-pass filter or chopper frequency.

Adapters implement `_read_samples(sample_count, sample_rate)` returning a
LockInAcquisition. A None rate requests a snapshot. Clear stale buffers, configure
unscaled X/Y traces in volts, stop acquisition on failure as well as success, and
return exactly the requested count with its actual rate. Report hardware timing
where available; otherwise construct relative seconds from the actual regular
rate and set `timestamps_inferred=True`. Do not silently substitute a different
rate or fill gaps. The role checks the count, regular timing, rate, and unchanged
low-pass settings, then adds an owned filter snapshot, common optional settings,
and a host start timestamp. Native ranging and additional settings belong in the
adapter's result settings mapping. Snapshot X/Y should be read together where
supported.

LockInAcquisition owns copies of X, Y, and relative times as standard-library
`array('d')` buffers. Those buffers remain mutable. Means use math.fsum;
magnitude and phase are calculated from mean X and mean Y, rather than averaging
individual magnitudes or angles. Phase is in degrees and is NaN when both means
are zero. A snapshot uses the same result type with one pair. Optional reference
frequency is in hertz. Auxiliary values retain stable adapter-defined channel
names and documented units, not installation-specific role labels; they are not
assumed simultaneous with each X/Y pair.

`record.save(path, metadata=...)` explicitly saves versioned JSON containing all
samples, times, timing provenance, units, filter/settings snapshots, and derived
means, magnitude, and phase. Undefined phase is stored as JSON null. The
experiment supplies wavelength, DUT, current-to-voltage converter gain, chopper settings, and other context
through metadata. Existing files are never overwritten. Acquisition itself does
not write files. Uncertainty estimation and correlation correction remain offline;
no uncertainty fields are invented from single readings.

Each concrete adapter implements the private _wait_to_settle(time_constants)
method. acquire(duration=None, settling_time_constants=None) validates the request
before waiting, then calls that method for either acquisition mode. None selects
the adapter recommendation for the complete active filter chain. A positive finite
value overrides the nominal low-pass time-constant multiplier; the adapter also
accounts for additional active stages. Zero skips all settling and does not invoke
the hook. Negative/nonfinite values and booleans are rejected. Every requested
wait is full length from invocation; no cached settings or elapsed-time tracking
are used. Failure to settle prevents sample collection. The host started_at field
marks recording after settling. The override is saved in record.settings.

```python
record = lock_in.acquire(duration=2.0)  # Recommended settling, then recording.
record = lock_in.acquire(duration=2.0, settling_time_constants=12)
next_record = lock_in.acquire(duration=2.0, settling_time_constants=0)
```

Only use zero when intentionally accepting responsibility for signal stability.
There is no public wait_to_settle() command or separate settle boolean.

Synchronous/sinc filtering is explicitly configured through the optional
synchronous_filter_enabled property. Its native enable request may be true even
when hardware frequency gating makes the filter inactive. The optional read-only
synchronous_filter_active property reports actual activity. Adapters exposing
enablement must expose readable activity so acquisition can record both states.
Reuse the role's optional-property metadata when implementing the getter/setter.
Unsupported adapters advertise neither capability and no false state is invented.
Acquisition never automatically toggles the filter.

Supported enable/activity values are read after settling and saved under their
names in record.settings (and therefore JSON). They are checked again after
recording; changes invalidate the record rather than labeling a mixed-filter
record with one state. Concrete settling implementations must account for active
synchronous/sinc filtering, including native frequency/reference-mode behaviour.
Noise bandwidth and attenuation diagnostics still describe the RC stages only;
they do not claim to model the complete active chain.

Run `python examples/lock_in_acquisition.py` for a synthetic, hardware-free
example of immutable filter assignment, both acquisition modes, and saving. It returns
synthetic samples immediately and is not a hardware simulator or production
adapter.

`wavelength_position(wavelength, thresholds)` is a small helper preserving the
original one-based threshold convention: equality stays on the lower position.
Adapters still own installation threshold configuration, motion, and waiting.

## Validation and follow-up work

Run hardware-free tests and all quality tools:

```sh
python -m unittest discover -s tests
ruff check .
ruff format --check .
ty check
```

CI checks Python 3.13. A dependency-free unit job runs the hardware-free demos;
a second job installs the native drivers and runs type checking and integration
tests with repo-owned fake transports. Tests cover descriptor
validation and metadata, config errors, factories/modes, resource and channel
ownership, assignment validation, disconnected-write rejection, settling, and lifecycle failures.

Production adapters, migration of `scan()`, experiment sequencing and recording integration,
Tango servers, YAML/database inputs, and plugin auto-discovery remain follow-up
work. See the [agreed design](instrument-abstraction-plan.md) for experiment
requirements to preserve during that later integration.
