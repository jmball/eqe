# Concrete hardware adapters

The package includes six adapters for supported laboratory hardware. The
[hardware example](../examples/hardware-instruments.toml) shows the resource,
instrument, and role identifiers together. This configuration uses VISA
resource names and ordinary installation values; it does not depend on local
Python module paths.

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
- A role selects the instrument used by the experiment. led_drivers selects a
  collection of named LED instruments; the other roles each select one instrument.

For example, three LED instruments share one resource and one connection:

```text
roles.led_drivers
  -> instruments.bias_light   (channel 1) -> resources.led_supply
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
| `keithley_2400` | `current_to_voltage_converter` | DUT bias with external current-sensing shunt | Required `shunt_resistance` in ohms and `current_compliance` in amperes |
| `thorlabs_mc2000b` | `chopper` | MC2000B motor and optical frequency mapping | Required `optical_frequency_ratio`; optional expected blade/reference/output indices |
| `snaith_mux` | `multiplexor` | TCP controlled routing of DUT pixels to measurement channels | Required `routes` mapping DUT names to a slot and pixel |

The identifier in the table is used for both the resource driver and the
corresponding role adapter. The five VISA-based resources accept `resource_name`
and native connection options in `connect_options`. Use the address format
accepted by that driver's VISA backend, such as `ASRL2::INSTR`; do not put a
machine-specific module path in configuration.

The Snaith multiplexer uses a different resource schema: `host`, optional
`port` (default 23), `timeout` (default 5 seconds), and
`max_response_bytes` (default 2048). It does not use VISA. `virtual_snaith_mux`
selects the hardware-free resource, whose available slots default to A. Set `slots = ["A", "B"]` on the virtual
resource to use both slots in the example.
The `multiplexor` role supports both hardware and virtual modes. Configure
routes as nested TOML tables, with each DUT mapped to a slot and a nonzero
pixel from the driver's public `PIXEL_MASKS`. Physical slot/pixel targets must
be unique; aliases are rejected.

The hardware example is in [multiplexor.toml](../examples/multiplexor.toml).
It defines two DUT routes and selects the multiplexor role. Replace the
placeholder hostname with the address configured for the instrument.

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
but never open external connections. Converter properties remain
`shunt_resistance` and `current_compliance`; chopper properties retain their
optical-frequency mapping and expected blade/reference/output checks. The
example matches the virtual chopper preset MC1F2 / internal_outer / target.
Install `.[hardware]` for the native driver distributions, including their
virtual implementations; the dependency group is unchanged.

The VISA-style virtual resources retain a resource_name argument to share the
physical driver's connection interface. Names such as virtual-dp800 are
placeholders; no VISA resource is opened. The virtual multiplexer instead
retains its driver's host argument, which is also ignored for external I/O.

The MC2000B expected_blade, expected_reference, and expected_reference_output
properties are assertions about existing driver settings, not commands to change
them. Their values come from TOML, with adapter defaults if omitted. The concrete
adapter checks them during initialization and frequency access so its configured
optical-frequency ratio is not used with a different blade or reference mode.
This applies to physical and virtual instruments. The virtual example matches
the public virtual driver's preset; changing only an expected value will cause
a mismatch error rather than reconfigure the driver.

These simulations do not model optical spectra or connect instrument behavior:
the converter gain does not change the lock-in signal, and the virtual SR830
returns arbitrary values. They support CLI, configuration, sequencing, and file
output demonstrations only, and do not validate hardware operation. See the
[experiment guide](eqe-experiment.md) for the production CLI command and output
locations.

## Connection and configuration sequence

Create the system and adapters while disconnected, then open an
`InstrumentSession`. The session connects each shared resource once, initializes
its adapters, and calls adapter cleanup before disconnecting. It does not reset
instruments or apply configured defaults automatically. Assign measurement
settings through adapter properties after the session connects; setters reject
disconnected hardware access instead of queuing writes.

Adapter initialization is device-specific. The SP-2150 initializer verifies
the connection. The SR830 initializer discovers periodic sample-rate choices
and harmonic bounds. The DP800 initializer checks the selected channel and
reads its current and voltage limits. These operations apply no settings. The Keithley
converter requires output off, then selects fixed voltage sourcing, high
impedance output-off behavior, and the configured current compliance. It does
not enable bias or change the programmed voltage. A resource's explicit
`reset()` is separate from initialization; it affects every adapter sharing
that physical device. Reset is unsupported for the SP-2150 and MC2000B resources
and is never called automatically.

For example, after editing the template for your installation:

```python
from eqe.instruments import (
    InstrumentSession,
    RCFilter,
    build_instruments,
    load_config,
)

instruments = build_instruments(
    load_config("examples/hardware-instruments.toml"),
    led_driver_names=("bias_light",),
)
with InstrumentSession(instruments):
    lock_in = instruments.lock_in_amplifier
    assert lock_in is not None
    lock_in.low_pass_filter = RCFilter(time_constant=0.3, order=4)
    lock_in.sample_rate = 128.0
    # Configure the remaining instruments explicitly before measurement.
```

Opening this session communicates with hardware. The template is not used by
the hardware-free demonstrations or automated checks. Defaults in TOML remain
ordinary input data and are not applied automatically.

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

auto_range(timeout=...) passes a positive completion budget in seconds to native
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
blade-specific choices. For example, the hardware template uses:

```toml
expected_blade = "MC1F10HP"
expected_reference = "internal_outer"
expected_reference_output = "inner"
```

Numeric indices in older configurations must be replaced with these names.
Blade.frequency_range supplies internal-frequency limits where documented. The
adapter scales those bounds into optical units for its attribute metadata;
it does not maintain another blade-limit table. The native driver rejects
fractional internal hertz. Optical frequencies can be fractional when the
configured ratio maps them to integer internal hertz; the adapter removes only
binary arithmetic roundoff during that unit conversion, not genuine fractions.
The driver also exposes blade geometry, but it does not identify the beam path
used by the experiment. External shunt gain, grating/filter switching thresholds,
and the chosen optical frequency ratio remain installation configuration.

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
- The MC2000B driver's frequency is its internal reference frequency. The
  adapter requires an explicit positive optical-frequency ratio and verifies
  the configured blade, internal reference mode, and reference output against
  `expected_blade`, `expected_reference`, and `expected_reference_output`.
  Defaults (MC1F10HP, internal_outer, inner) match the driver's example.
  Choose and verify the ratio for the actual installed blade and optical path.
  The adapter does not select the blade or mode and does not automatically start
  the motor; explicit assignments and cleanup can stop it when connected.

- The Snaith multiplexor checks connection during initialization without
  probing hardware presence or resetting it. Selecting a route always sends
  deselect-all and waits for acknowledgement, then selects the requested pixel
  and waits for its acknowledgement. There is no configurable delay. The
  `selection` property reports the last commanded mapped selection; it is not
  contact readback and raises when the selection is unknown, all outputs are
  off, the physical target is unmapped, or the resource is disconnected.
  Cleanup requests all-off and waits for acknowledgement when connected.
  Resource reset remains
  unsupported because the native reset closes its connection without waiting;
  reset is never performed automatically. The experiment remains responsible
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
dependencies installed for them. The legacy testing extra and centralcontrol
example are separate from this current-driver coverage.

Integration tests exercise public native driver classes through EQE adapters
with recording VISA and TCP transports defined in tests/integration/. Unit fakes and
reusable resource-contract assertions live in tests/support/. No tests, fixtures,
or testing infrastructure are imported from driver distributions. Protocol tests
use this repository's recording transports. Additional CLI integration tests run
the all-virtual configuration as an application, using the public virtual drivers
as runtime instruments, and verify the generated reference and DUT records.

Run the installed-driver checks from the repository root:

```sh
uv pip install -e '.[dev,hardware]'
uv pip check
uv run --no-sync ty check
uv run --no-sync python -m unittest discover -s tests/integration
```
