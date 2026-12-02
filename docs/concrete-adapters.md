# Concrete hardware adapters

The package includes six adapters for supported laboratory hardware. The
[experiment configuration](../examples/experiment.toml) shows the resource,
instrument, and role identifiers together. It uses VISA resource names and
ordinary installation values; it does not depend on local Python module paths.

Install the optional vendor drivers with `python -m pip install '.[hardware]'`.
Each per-role factory dispatches explicitly on the adapter identifier and
selects the matching adapter and resource implementation in that branch. The
resource identifier must match the physical driver_id declared by the class
selected in that branch; it need not equal the role-adapter identifier.
Native driver classes and enums are imported by their adapter modules when
needed. Constructing an SR830 adapter requires its installed driver to read fixed
model metadata; constructing an MC2000B adapter requires its named setting enums.
Snaith resources construct their native driver without connecting, and their
adapters read the driver's public pixel map for route validation. None of these
operations connects to hardware. Shared resource instances are cached by resource name, and a cached
resource must have the class expected by the selected factory branch.

The three configuration layers have distinct responsibilities:

- A resource owns one native driver instance and its connection arguments.
- An instrument is an adapter borrowing that resource, such as one DP800 channel.
- Enabled instrument drivers infer their role. A singular role must have exactly
  one enabled match; all enabled LED drivers are collected automatically.

For example, three LED instruments share one resource and one connection:

```text
instruments.bias_light   (channel 1) -> resources.led_supply
  -> instruments.bias_light_2 (channel 2) -> resources.led_supply
  -> instruments.bias_light_3 (channel 3) -> resources.led_supply
```

The resource's driver chooses its controller implementation. An instrument
references that resource by name; its driver field is optional and defaults to
the resource's driver. The selected role determines which adapter factory is
used. An explicit instrument driver remains available when a distinct adapter
identifier is required. The examples omit repeated instrument driver fields.
Mode remains explicit to distinguish virtual and hardware operation.

| Resource / adapter identifier | Role | Adapter | Main configuration |
| --- | --- | --- | --- |
| `acton_sp2150` | `monochromator` | SP-2150 wavelength, grating, and filter control | Optional `grating_thresholds` and `filter_thresholds`, in nm |
| `srs_sr830` | `lock_in_amplifier` | SR830 voltage input and timed X/Y acquisition | Optional `max_record_samples`; buffer holds 16,383 pairs per channel |
| `rigol_dp800` | `led_drivers` | One independently controlled output per adapter | Required one-based `channel` from 1 through 3 |
| `keithley_2400` | `current_to_voltage_converter` | DUT bias with external current-sensing shunt | Required `shunt_resistance` in ohms; `remote_sense` is an instrument setting; runtime `current_compliance` also fixes the range |
| `thorlabs_mc2000b` | `chopper` | MC2000B motor and frequency control | Instrument settings `blade`, `reference_input_mode`, and `reference_output_mode` |
| `snaith_mux` | `device_selector` | TCP controlled routing of pixels to measurement channels | Mounting slots and one-based device numbers map to physical slots and pixels in instrument properties |

The identifier in the table is used for both the resource driver and the
corresponding role adapter. The five VISA-based resources accept `resource_name`
and native connection options in `connect_options`. Use the address format
accepted by that driver's VISA backend, such as `ASRL2::INSTR`; do not put a
machine-specific module path in configuration.

The Snaith multiplexer uses a different resource schema: `host`, optional
`port` (default 23), `timeout` (default 5 seconds), and
`max_response_bytes` (default 2048). It does not use VISA. `virtual_snaith_mux`
selects the hardware-free resource, whose available slots default to A, which
covers the example mapping. List more slots, such as `slots = ["A", "B"]`, on
the virtual resource when the mapping uses them.
The `device_selector` role supports both hardware and virtual modes. The resource
contains connection settings and, for virtual resources, the supported slot
inventory. Configure each instrument's `properties.mapping` from mounting slots
A through Z and positive one-based device numbers to physical slots and pixels.
Sample names identify specimens and are independent of this mapping. The adapter
validates physical routes against the driver's public `SLOTS` (A through H) and
`PIXELS` (1 through 8; pixel 0 deselects a slot) and selects with the
controller's pixel-number command.

The experiment configurations select the device_selector role and include an
illustrative mapping from mounting slot and device number to native mux slot and
pixel. Replace the placeholder hostname with the instrument address. A sample
name identifies the physical specimen; device_number identifies a numbered unit
on that specimen; slot identifies the specimen's mounting location. Every
experiment configuration has a device selector, so the slot is always required
and the CLI form is `--device SAMPLE_NAME:DEVICE_NUMBER:SLOT`.

### Direct selector

For directly wired devices without a multiplexer, the built-in `direct` driver
provides the `device_selector` role without a resource or native driver. Its
`properties.mapping` lists device numbers per mounting slot, such as
`A = [1, 2, 3, 4, 5, 6]`. Selecting a device checks it against the mapping and
records it in memory; nothing is switched, so the operator must wire the
selected device. See
[the experiment guide](eqe-experiment.md#samples-devices-and-slots).

## Virtual resources

The project also supports hardware-free resources for CLI and sequencing
demonstrations. The virtual configuration in
[virtual-experiment.toml](../examples/virtual-experiment.toml) covers all six
experiment roles. It uses `virtual_sr830`, `virtual_sp2150`,
`virtual_dp800`, `virtual_snaith_mux`, `virtual_keithley_2400`, and
`virtual_thorlabs_mc2000b` through the ordinary role factories. Each factory
selects the matching resource and reuses the concrete adapter used for physical
hardware. No local simulation model or separate virtual factory is needed.

The Keithley resource imports the public `keithley2400.virtual_keithley2400`
class; the Thorlabs resource imports `thorlabs_mc2000b.VirtualMC2000B`. Both
accept the same `resource_name` and `connect_options` fields as physical resources
but never open external connections. The converter installation property is
`shunt_resistance`; `current_compliance` is a runtime experiment setting. The
chopper's blade, reference input mode, and reference output mode are
`instruments.chopper.settings`, inherited by the virtual configuration; both use
MC1F10HP, internal_outer, and inner.
Install `.[hardware]` for the native driver distributions, including their
virtual implementations.

The VISA-style virtual resources retain a resource_name argument to share the
physical driver's connection interface. Names such as virtual-dp800 are
placeholders; no VISA resource is opened. The virtual multiplexer instead
retains its driver's host argument, which is also ignored for external I/O.

The MC2000B `blade`, `reference_input_mode`, and `reference_output_mode`
properties are writable settings. Configure them in `instruments.chopper.settings`;
scans and starting the chopper utility stop the motor, write them, then set the
frequency and start it. `validate_frequency` checks a frequency against the configured blade's
range before anything is written. Python callers can assign the properties
directly after connecting, before setting frequency or enabling the motor.

These simulations do not model optical spectra or connect instrument behavior:
the converter gain does not change the lock-in signal, and the virtual SR830
returns arbitrary values. They support CLI, configuration, sequencing, and file
output demonstrations only, and do not validate hardware operation. See the
[experiment guide](eqe-experiment.md) for the production CLI command and output
locations.

## Connection and configuration sequence

Create the system and adapters while disconnected, then open an
`InstrumentSession`. The session connects each shared resource once, resets
resources configured with `reset = true`, initializes its adapters, and calls
adapter cleanup before disconnecting. Reset defaults to false; unsupported reset
requests fail setup. The hardware example opts into reset for the SR830, DP800,
and Keithley. The SP-2150, MC2000B, and Snaith multiplexer do not support reset.
Review reset effects before enabling it; reset may disable outputs or affect all
channels sharing a controller. Assign measurement settings through adapter
properties after the session connects; setters reject disconnected hardware
access instead of queuing writes.

Adapter initialization is device-specific. The SP-2150 initializer verifies
the connection. The SR830 initializer discovers periodic sample-rate choices
and harmonic bounds. The DP800 initializer checks the selected channel and
reads its current and voltage limits. These operations apply no settings. The Keithley
converter requires output off, then selects fixed voltage sourcing, high
impedance output-off behavior, and the configured current compliance. It does
not enable bias or change the programmed voltage. A resource's explicit
`reset()` is separate from initialization; it affects every adapter sharing
that physical device. Reset is unsupported for the SP-2150, MC2000B, and Snaith
multiplexer resources. Supported resources reset only when `reset = true` is
configured.

For example, after editing the template for your installation:

```python
from eqe.experiment import load_experiment_config
from eqe.instruments import (
    InstrumentSession,
    RCFilter,
    build_instruments,
)

instruments = build_instruments(
    load_experiment_config("examples/experiment.toml").system,
    led_driver_names=("bias_light",),
)
with InstrumentSession(instruments):
    lock_in = instruments.lock_in_amplifier
    assert lock_in is not None
    lock_in.low_pass_filter = RCFilter(time_constant=0.3, order=4)
    lock_in.sample_rate = 128.0
    chopper = instruments.chopper
    assert chopper is not None
    chopper.enabled = False
    chopper.blade = "MC1F10HP"
    chopper.reference_input_mode = "internal_outer"
    chopper.reference_output_mode = "inner"
    chopper.frequency = 137.0
    # Configure and enable the remaining instruments explicitly.
```

Opening this session communicates with hardware. The template is not used by
the hardware-free demonstrations or automated checks. Runtime settings remain
caller-owned input data and are assigned explicitly.

## Native setting metadata

The SR830 adapter uses the public TimeConstant.seconds, SampleRate.hertz,
and LowPassFilterSlope.decibels_per_octave properties in the updated srs_sr830
driver. It does not maintain its own setting-code tables or parse enum names.
Trigger-driven sampling has no periodic rate and is excluded. RC order is the
slope in dB/oct divided by six. Time-constant matching permits relative
floating-point roundoff up to 1e-12; unsupported values are rejected before writes.
Driver metadata is imported when needed, and sample-rate choices are published
in attribute metadata during initialization. Construction still performs no I/O.

The SR830 adapter obtains fixed buffer capacity and harmonic bounds from its
owned native driver before connection. The resource's native_driver accessor
constructs that instance without connecting; driver remains the guarded accessor
for connected operations. Connecting reuses the same native instance. Native
auto_gain() validates eligibility and waits for completion; the adapter does not
repeat that wait. synchronous_filter_active reports activity
or an unknown state. The adapter rejects unknown activity rather than inventing
a boolean for acquisition records or settling.

In native mode, auto_range(timeout=...) passes a positive completion budget in seconds to native
auto_gain(). Omitting timeout, or passing None, preserves the driver's default
(currently 300 seconds for SR830 auto gain). This budget is separate from the
VISA communication timeout and the subsequent filter-settling delay. The driver
owns waiting, temporary I/O timeouts, validation, and fault checking after command
completion; the adapter does not add another wait or retry. TimeoutError propagates
and does not mean that the instrument stopped auto-ranging. Depending on the
transport, the driver may require reconnection before further I/O.

DP800 available_channels and channel current_limits/voltage_limits supply the
model-dependent capabilities. Initialization updates attribute bounds, including
negative output voltages where the driver reports them. Reinitialize after
changing the supply's output range outside the adapter to refresh these bounds.

MC2000B Blade, ReferenceInputMode, and ReferenceOutputMode supply named,
blade-specific choices. Assign the desired settings after connection:

```toml
blade = "MC1F10HP"
reference_input_mode = "internal_outer"
reference_output_mode = "inner"
```

Use the named values exposed by the driver. The chopper frequency is passed
directly to the native driver in hertz; the adapter does not scale frequency or
maintain blade-specific limits. The native driver owns setting validation and
restrictions. External shunt gain and grating/filter switching thresholds remain
installation configuration.

## Hardware-specific behavior

- The SP-2150 wavelength setter selects grating and filter positions from the
  configured thresholds and waits for the driver's native command response.
  Thresholds are installation choices. Empty thresholds select position 1;
  they do not preserve the currently selected grating or filter.
- The SR830 adapter uses the instrument's 16,383-pair storage buffer per X/Y
  channel. Select a periodic sample rate explicitly before timed acquisition.
  Auto range requires a low-pass time constant of at most 1 second. Synchronous
  filter activity cannot be determined inside the 199.21 to 203.12 Hz
  hysteresis band, so the adapter raises there rather than guessing. Buffered
  acquisition selects X/Y displays with ratios and offsets off, unity expansion,
  and periodic one-shot storage with trigger-start and fast transfer off. These
  native storage/display/output-scaling settings remain in effect afterward.
  The driver exposes raw, latched LIAS events and leaves measurement acceptance
  to callers. After settling, the adapter discards events from earlier setup,
  then rejects input/filter/output overload and reference-unlock events observed
  during the new snapshot or buffered record. These reads consume the LIAS events;
  ordinary trigger and time-constant events are not measurement failures.
- Each DP800 adapter controls only its configured channel. Setters wait for the
  driver's completion operation; native instrument errors propagate.
- The Keithley converter assumes an external shunt in series with the DUT and
  lock-in input across the shunt. Configure the shunt's effective resistance in
  V/A and wire sense terminals across the DUT if remote sensing is used. Choose
  current compliance for the circuit, account for shunt drop and frequency
  response, and verify polarity. Output off uses the driver's high-impedance
  mode; it does not itself guarantee a safe circuit.
- The MC2000B adapter passes frequency values directly in native hertz. Its
  `blade`, `reference_input_mode`, and `reference_output_mode` properties are
  writable; assign them after connecting and before frequency or enable
  operations. The native driver enforces supported choices and restrictions.
  The adapter does not automatically start the motor. Adapter cleanup preserves
  motion; set `enabled = False` explicitly to stop it. Experiment cleanup
  restores the configured chopper utility state, stopping it by default.

- The Snaith device_selector checks connection during initialization without
  probing hardware presence or resetting it. Selecting a route always sends
  deselect-all and waits for acknowledgement, then selects the requested pixel
  and waits for its acknowledgement. There is no configurable delay. The
  `selection` property reports the last commanded mapped selection; it is not
  contact readback and raises when the selection is unknown, all outputs are
  off, the physical target is unmapped, or the resource is disconnected.
  Cleanup requests all-off and waits for acknowledgement when connected.
  Resource reset remains
  unsupported because the native reset closes its connection without waiting;
  configured reset requests therefore fail session setup. The experiment remains responsible
  for explicitly setting DUT bias to 0 V and disabling LEDs before selection
  or mux cleanup, including before leaving the session. The session does not
  infer this cross-instrument sequence from configuration.

These adapters are covered by hardware-free fakes, not live-device validation.
Confirm wiring, device configuration, and operating limits on the bench before
using them for measurements.

## Python 3.13 and driver verification

The project requires Python 3.13+. The five VISA driver distributions declare
Python >=3.10; snaith-mux declares Python >=3.13. All permit Python 3.13. Their installed metadata, imports,
and selected native operations are checked in the Python 3.13 integration job.
No incompatible requirement was found in these six drivers or the runtime
dependencies installed for them.

Adapter tests in `tests/drivers/` run each adapter against its installed driver,
normally the driver's own virtual instrument, so driver rules are not restated
in this repository. Tests record what an adapter asks the driver to do with
`tests/support/drivers.py`, which still runs the real driver code. Protocol
tests in `tests/drivers/integration/` drive the hardware driver classes over
this repository's recording VISA and TCP transports, and CLI tests run the
all-virtual configuration as an application. No tests, fixtures, or testing
infrastructure are imported from driver distributions.

Run them with the rest of the suite:

```sh
uv sync --all-extras
uv run pytest tests/drivers
```

### SR830 setup and auxiliary inputs

The concrete adapter exposes reference_trigger and line_notch_filter as writable
properties using the native driver's enum names. Configure them with the other
fixed SR830 settings, which are written after connecting:

```toml
[instruments.lock_in.settings]
reference_trigger = "TTL_RISING_EDGE"
line_notch_filter = "BOTH"
```

`synchronous_filter_enabled = true` requests synchronous filtering whenever the
detection frequency (reference times harmonic) is below 200 Hz. Above 200 Hz the
SR830 leaves it inactive without an error, so the setting is safe with any
chopper frequency. Each acquisition records whether it was active.

Reference trigger choices are ZERO_CROSSING, TTL_RISING_EDGE, and
TTL_FALLING_EDGE. Line-notch choices are OFF, LINE, SECOND_HARMONIC, and BOTH.
These are SR830-specific settings; they do not extend the common lock-in role.

Each acquisition also reads auxiliary inputs 1 through 4, saved as aux1 through
aux4 in volts in the acquisition's auxiliary mapping and scan point metadata.
These are individual readings after the X/Y acquisition, not synchronous buffered
auxiliary records over the acquisition interval.

The monochromator's filter_thresholds construction parameter contains wavelength
boundaries in nm. For thresholds [370, 640], position 1 is used through 370 nm,
position 2 above 370 through 640 nm, and position 3 above 640 nm. The adapter
selects the filter before moving to the requested wavelength. An empty list
selects position 1 throughout; configure boundaries for the installed filters.

### SR830 custom ranging and FA-2448 setup

The concrete auto_range_mode property selects native or custom ranging and is
set explicitly after connection. Its default is native; the experiment TOMLs use
custom. Custom searches driver-declared sensitivity values, calls Auto Reserve
and settles for each candidate, and targets 20--80% of full scale. A range
reversal causes a fresh check at the larger range instead of unbounded cycling.
Weak signals at the smallest range are accepted. Reference unlock, unresolved
overload, or a forced RC filter change raises rather than yielding a reading.
Requested timeouts are checked between operations; a timeout does not cut a
settling wait short, but a stop request does. Acquisition metadata records the
selected mode and actual native sensitivity and reserve codes.

The native driver calculates settling delays (`settling_delay()`), and the
adapter waits them on the host. With a `stop` event, settling, custom ranging,
and buffer polling end promptly when it is set: buffer storage is paused and
`MeasurementStopped` is raised. Native Auto Gain and each Auto Reserve are
single instrument commands, checked for a stop only before they start.

The manufacturer identifies the FA-2448-F set as nominal 320, 590, 665, and
715 nm filters. These are filter labels, not documented switching boundaries:
[manufacturer filter-set listing](https://www.teledynevisionsolutions.com/products/order-sorting-filters/?model=FA-2448-F&vertical=tvs-princeton-instruments&segment=tvs).

Both experiment configurations use the installation switching thresholds 370,
640, 715, and 765 nm. They assume position 1 is open and positions 2--5 contain
those filters in order. This is an installation setting, not a manufacturer-
specified universal schedule; virtual operation does not model the optical
filter wheel.

### Explicit example settings and virtual selector inventory

Example configurations spell out supported resource/adapter construction inputs
and experiment settings. The virtual overlay inherits the explicit base values;
these inherited values are not library fallbacks. Comments identify defaults and
explain when optional inputs may be omitted. Native driver protocol constants and
VISA manager objects are driver/application responsibilities rather than TOML
settings. The examples explicitly set VISA timeout options in milliseconds and
Snaith socket timeout in seconds.

The physical Snaith resource has no slots construction property: installed boards
are determined by the controller. Inventory querying can probe/reinitialize mux
hardware, so the adapter does not do it automatically. The virtual resource's
slots property constructs that simulated inventory, ["A", "B"] in the virtual
example; its native default is ["A"]. A resource represents one controller
connection and can expose multiple physical slots. Several controllers would
have separate resources. Logical sample/device selections remain an adapter
mapping and need not match those physical slot letters.

The examples set a manual settling default of ten time constants. Automatic
settling remains enabled and ignores that manual value; the manual default is
used only when auto_settle is false. Omit the manual default only when a runtime
multiplier should be required in manual mode.

### Keithley fixed current measurement range

The Keithley's current measurement range must stay fixed: autoranging near a
range boundary disturbs the lock-in reading. `initialize()` therefore turns
current autoranging off and compliance range synchronization on
(`:SENS:CURR:PROT:RSYN ON`), and verifies both. With synchronization on, the
2400 keeps the measurement range on the range of the compliance setting.

`current_compliance` is the only control. Assigning it writes the range first,
then the compliance (the 2400 rejects a compliance below 0.1% of the present
range), waits, checks errors, and verifies the range is still fixed and contains
the compliance. The read-only `current_range` reports the result as full scale,
5% above the nominal range: 0.0105 A on the 10 mA range. Scan metadata records
it as `converter_current_range_a`. None of this changes the shunt gain,
programmed bias, or output state. Instrument limits for the compliance (1e-8 to
1.05 A on the 2400) are published as attribute metadata.

```toml
[instruments.converter.settings]
remote_sense = true

[experiment.settings.current_to_voltage_converter.current_compliance]
default = 0.01
minimum = 0.00000001
maximum = 1.05
```

Choose a compliance above the total DUT current, including illumination and bias
contributions. The source then clamps at the compliance (real compliance) rather
than at the range limit.
