# Configuring an SR830 EQE experiment

This guide is for the person choosing measurement settings and assessing a run.
It explains how to balance noise, measurement time, filtering, and data volume.
Start with a short trial on the actual optical system and DUT before committing
those settings to a full wavelength scan. Precision means repeatability here;
more averaging cannot be relied on to fix calibration errors, overload, drift,
or alias bias.

The operating procedure below is independent of the library API. Currently the
repository provides role interfaces and hardware-free examples, not a production
SR830 adapter or a migrated experiment routine. The new interface has explicit
sample_rate assignment and a read-only effective record capacity: the smaller of
hardware capacity and an optional configured max_record_samples. Streaming
adapters require the configured limit. Acquisition includes recommended settling;
settling_time_constants overrides that recommendation and zero skips waiting.
Synchronous-filter enablement is explicit and its actual activity is recorded
when supported. The standalone lock-in example demonstrates sample-rate and
capacity inputs using its companion TOML file; a production setup needs the
corresponding concrete adapter. The legacy scan remains separate. See the
[instrument interfaces guide](instruments.md) and [cached manual index](reference-manuals.md).

## What the settings control

| Setting | Meaning | Increasing it generally does this |
| --- | --- | --- |
| Chopper frequency, Hz | Rate of optical modulation at the DUT | Moves detection away from slow noise, but can expose DUT/converter bandwidth limits |
| Time constant, s | Response time of each RC filter stage | Reduces white noise and ripple, but lengthens settling |
| Filter order | Number of cascaded RC stages | Improves high-frequency rejection, but lengthens settling at the same time constant |
| Sample rate, samples/s | Rate at which filtered X/Y values enter the recorded data | Resolves faster output changes and reduces aliasing, while increasing data volume |
| Acquisition duration, s | Time spent collecting samples after settling | Reduces random variation of the mean when noise is stationary, while lengthening each point |

For fundamental detection, detection frequency equals reference frequency. At
harmonic number h it equals h times the reference frequency. Use the actual
measured reference, which should track the physical optical modulation, rather
than assuming the requested chopper setting is exact.

The SR830 offers filter orders 1–4, corresponding to 6–24 dB/octave. Its regular
recording rates are 0.0625, 0.125, 0.25, 0.5, 1, 2, 4, 8, 16, 32, 64, 128, 256,
and 512 samples/s. Each of its two simultaneous display traces can store 16,383
samples. Configure these traces as unscaled X and Y. Read back settings: native
gain/reserve restrictions can affect the available time constant.
[SR830 manual, Time Constants and Data Storage](https://www.thinksrs.com/downloads/pdfs/manuals/SR830m.pdf)

## Choose a chopper frequency that the measurement chain can follow

A frequency of a few hundred hertz can be a useful trial point where the chopper,
DUT, converter, and reference connection support it. It is a starting point to test, not
a requirement. Increasing frequency can move detection out of a noisy low-frequency
region. Eventually the DUT or converter response may attenuate or phase-shift the signal.
A quieter reading at that point may simply be a smaller signal.

At representative wavelengths, change chopper frequency and compare amplitude and
phase after settling. Look for a region with a stable, interpretable response and
low interference. Keep reference-detector calibration at the same frequency, or
account for its frequency response. Avoid strong interference near the detection
frequency, including mains harmonics; a small frequency offset may still fall
inside the detection bandwidth. Optical alignment, chopper duty cycle, and the
reference wiring also need to remain consistent.

The reference multiplication produces both a desired DC component and a component
at twice the detection frequency, even for a purely sinusoidal input. Harmonics
of chopped light and other input components create additional mixing products.
The low-pass filter suppresses those unwanted components before X/Y are recorded.
[SRS explanation of lock-in detection](https://www.thinksrs.com/downloads/pdfs/applicationnotes/Lock-In%20Basics.pdf)

## Choose time constant and order together

Two bandwidths answer different questions:

- The minus-three-decibel bandwidth describes the response to a changing signal.
- Equivalent noise bandwidth (ENBW) describes how much white noise passes through.
  It is not an error bar for an acquired reading.

For an ideal cascade of n identical RC stages with per-stage time constant τ:

\[
f_{-3\mathrm{dB}} = \frac{\sqrt{2^{1/n}-1}}{2\pi\tau}.
\]

The following values describe the RC filter only. Settling percentages refer to
remaining error as a fraction of the preceding signal step, not uncertainty or a
percentage of the final signal value.

| Order | Slope | ENBW | Wait for 1% step residual | Wait for 0.1% step residual |
| --- | --- | --- | --- | --- |
| 1 | 6 dB/octave | 1/(4τ) | 4.61τ | 6.91τ |
| 2 | 12 dB/octave | 1/(8τ) | 6.64τ | 9.23τ |
| 3 | 18 dB/octave | 3/(32τ) | 8.41τ | 11.23τ |
| 4 | 24 dB/octave | 5/(64τ) | 10.05τ | 13.06τ |

These follow the ideal RC step and noise responses; Zurich's
[filter-response discussion](https://blogs.zhinst.com/en/resources/principles-of-lock-in-detection/)
provides the corresponding filter characteristics.

For example, order 4 and 100 ms give a signal bandwidth of approximately 0.692 Hz,
ENBW of 0.781 Hz, and waits of approximately 1.00 s for 1% or 1.31 s for 0.1% step
residual. A large bright-to-dark wavelength transition may need a tighter residual
criterion than a small transition. Allocate a settling-error budget relative to
the change and the signal being measured, then verify it experimentally.

For stationary white noise and a fixed order, increasing τ tenfold reduces output
noise standard deviation by about √10. At a fixed τ, adding stages also reduces
ENBW, but changes settling and rejection at the same time. Comparing filters at
the same time constant is therefore not comparing equal noise bandwidths.

For a step-and-measure scan, order 4 is a reasonable trial when strong ripple
rejection matters. A lower order can respond faster at the same τ. Neither is
universally fastest at a specified noise level: compare complete settling plus
recording time rather than filter settings alone.

The SR830 synchronous filter is an additional option for detection below roughly
200 Hz. It suppresses reference-related ripple and changes settling; the instrument
switches its active state around that boundary. Time constants above 30 s also
require the low detection-frequency range. The library's current RC calculations
do not model synchronous filtering. For the RC-only worked examples, leave it off
and record its state in real runs.
[SR830 manual, Synchronous Filters](https://www.thinksrs.com/downloads/pdfs/manuals/SR830m.pdf)

## Choose sample rate for the filtered output

The recording rate samples filtered X/Y, not the original chopped photocurrent.
It can be much lower than the chopper frequency. Place its Nyquist frequency,
half the sample rate, comfortably above the filtered signal bandwidth and check
that unwanted components above Nyquist have been sufficiently suppressed.

A sampling rate around ten times the minus-three-decibel bandwidth is a starting
estimate, not an acceptance criterion. For a single RC stage that ratio gives
only about 14 dB attenuation at Nyquist. Higher order improves rejection. Using a
higher supported recording rate is an easy way to increase margin when storage
and readout time are inexpensive. The SR830 manual recommends the highest rate
that fits the desired storage time; validate lower-rate choices against that
conservative approach. A single high-frequency interference component
can matter even when most broadband noise is adequately filtered.

Check these quantities together:

| Quantity | How to interpret it |
| --- | --- |
| Actual rate and Nyquist frequency | Use the instrument's actual values, not just requested labels |
| RC attenuation at Nyquist | Rejection near the boundary; not a complete aliasing guarantee |
| RC attenuation at twice detection frequency | Modelled suppression of the principal demodulation ripple |
| Apparent frequency of that ripple | Near DC, surviving ripple may bias the mean rather than average away |

For detection frequency f and recording rate fs, residual 2f ripple appears at

\[
f_{\mathrm{alias}}=\min_{k\in\mathbb Z}|2f-kf_s|,
\qquad 0\le f_{\mathrm{alias}}\le f_s/2.
\]

At 128 samples/s:

| Fundamental chopping/detection frequency | Residual ripple frequency | Apparent recorded frequency |
| --- | --- | --- |
| 256 Hz | 512 Hz | DC |
| 257 Hz | 514 Hz | 2 Hz |
| 288 Hz | 576 Hz | 64 Hz |
| 320 Hz | 640 Hz | DC |

For 320 Hz, it is 640 Hz, not 320 Hz, that is an integer multiple of 128 Hz.
Prime-number frequencies and distance from powers of two provide no general
protection. Avoid 2f close to a multiple of the chosen sample rate where practical,
but prioritize suppressing ripple before sampling. Changing those ratios moves
residual energy; it does not remove it. Frequency drift may turn a predicted DC
offset into a slow variation. A large theoretical RC attenuation is a model
prediction, not a claim of that much real instrument rejection.

For a record of duration T, N = ceil(T × fs). A 2 s record at 128 samples/s contains
256 pairs; at 512 samples/s it contains 1,024. Nominal duration is N/fs; the span
from first to last sample is (N−1)/fs. At 128 samples/s the SR830 capacity permits
127.992 s per record; at 512 samples/s, 31.998 s. A full 32 s at 512 samples/s
would require 16,384 pairs and exceed capacity. Leave no ambiguity about
whether a quoted duration includes settling: in this guide it does not.

## Decide between one settled reading and an averaged record

A one-shot reading is already filtered by the instrument. It does not mean
measuring instantaneous unfiltered current. A longer time constant lets the
instrument perform more smoothing before returning that one X/Y pair.

An averaged record uses a shorter time constant, waits for its shorter settling
period, and then averages regularly sampled X/Y. Calculate magnitude and phase
from mean X and mean Y. Averaging magnitudes or wrapped phase angles gives a
different result. Magnitude can still be biased near the noise floor.

| Longer time constant, one shot | Shorter time constant, sampled record |
| --- | --- |
| Small data volume and little transfer overhead | Preserves the signal history for offline checks |
| Strong filtering before output sampling | Faster response before recording begins |
| Longer settling after every wavelength change | Requires recording time after settling |
| No empirical noise estimate from that single point | Supports offline noise analysis if the record is long enough |
| Limited ability to identify drift within a point | More data, transfer time, and storage |

Samples closer together than the filter's correlation time are not independent.
Increasing rate eventually gives little extra precision for a fixed recording
length. Do not calculate standard error as sample standard deviation divided by
√N without accounting for correlation. Nor should you deliberately wait many
time constants between samples: record regularly and retain the complete data.
Uncertainty analysis remains an offline task.

Here is a modelled comparison targeting approximately the same X or Y noise
standard deviation within each row. Assume white stationary input noise, a DUT
that responds much faster than the instrument, settled RC filters, and no
appreciable ripple, drift, or quantization effects. Both methods wait to 1% step
residual before reading/recording. The target noise differs between the two rows.

| Order | Long τ | One-shot settle / total time | Short τ | Short settle | Recording rate | Samples | Recording time | Short total time |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 1 s | 4.61 s / 4.61 s | 0.1 s | 0.461 s | 128 samples/s | 243 | 1.898 s | 2.36 s |
| 4 | 1 s | 10.05 s / 10.05 s | 0.1 s | 1.005 s | 128 samples/s | 791 | 6.180 s | 7.18 s |

Each one-shot case contains one pair with no recording-rate requirement. Times
exclude motion, autoranging, transfer, and file writing. They illustrate a possible
speed advantage, not a promise: slow drift, coherent ripple, longer DUT response,
or expensive transfer can change the outcome. Equal predicted noise does not
establish equal accuracy. For a fixed total time, also compare taking more samples
with the long filter; the table compares the two particular procedures requested.

The counts above include correlation using

\[
\operatorname{Var}(\bar X)=\frac{\sigma_X^2}{N^2}
\left[N+2\sum_{k=1}^{N-1}(N-k)\rho(k/f_s)\right].
\]

Here σX is the stationary filtered-output standard deviation. For order 1,
ρ(t) = exp(−u). For order 4, ρ(t) = exp(−u)(1 + u + 2u²/5 + u³/15), with
u = |t|/τ. The short filter's instantaneous variance is ten times the long
filter's for these settings; the selected counts reduce its averaged variance
to approximately the one-shot target. This calculation explains the example;
it is not an uncertainty calculation implemented by acquisition.

## A trial configuration and how to refine it

Where supported by the optical system, try fundamental detection at 288 Hz,
100 ms time constant, order 4, 128 samples/s, and 2 s acquisition per wavelength:
256 pairs per point. The model gives 0.692 Hz signal bandwidth, 0.781 Hz ENBW,
64 Hz apparent 2f frequency, and about 1.31 s settling for 0.1% step residual.
Allow approximately 3.31 s for settling plus recording, before other overhead.
This trial's 2 s record is not the 6.180 s equal-noise comparison above.

1. Check optical alignment, DUT bias, converter gain/bandwidth, reference lock, and input
   configuration. Remove overload before evaluating precision.
2. At representative bright and weak wavelengths, inspect X/Y histories and
   repeat points. After a large wavelength step, verify that extending the wait
   does not materially shift the mean. Do the same after a range change.
3. If random scatter is too high, increase duration or time constant. Doubling
   the number of highly correlated points by increasing rate is not equivalent.
4. If there is ripple, compare frequency/filter settings. If the mean changes
   materially when sampling rate changes, investigate aliasing rather than just
   averaging longer. Drift or reproducible transients need their own diagnosis.
5. Repeat a small scan with a slower reference configuration and compare means,
   not just smoothness. Choose settings based on acceptable differences and run
   time on the actual system.

At every wavelength save the complete X/Y/time record, means, derived magnitude
and phase, actual sample rate and count, actual reference/detection frequencies,
filter settings and diagnostics, and timestamp provenance. Also retain wavelength,
DUT identity, converter gain/bias, input/ranging settings, chopper settings, and synchronous
filter state. For a one-shot run, save the same available context and its one pair;
that point alone cannot supply an empirical standard error. Complete records make
it possible to revisit noise, drift, and uncertainty without repeating the scan.
