# Hardware acceptance checklist

Automated tests run against the drivers' virtual instruments, which do not
model real timing, optics, or failures. Before relying on the server and GUI for
measurements, an authorized operator should work through this checklist on the
real installation and record the results. Repeat it after changing instruments,
drivers, wiring, or the configuration.

Each step lists what to do and what you should observe. Stop at the first
unexpected result, put the setup in a safe state with the instruments' own
controls, and investigate before continuing.

## Before you start

- [ ] You are authorized to operate the setup, and anyone else in the lab knows
  you are testing it.
- [ ] The configuration describes the installation: resource addresses, wiring
  and fixed settings, LED voltage and protection limits, current compliance
  limits, chopper blade, monochromator thresholds, device mapping, and real
  reference calibration files (not the illustrative examples).
- [ ] `output_directories` lists the backed-up network share first and a local
  disk second, and both exist. `write_timeout` suits the share (default 10 s).
- [ ] A dummy or sacrificial device and a reference detector are mounted. Know
  how to switch off the LED supply, the source-measure unit output, and the
  chopper by hand.
- [ ] Record the versions: `git rev-parse HEAD` in this repository, and the
  locked driver commits in `uv.lock`.

## 1. Startup

- [ ] Start `uv run eqe-server --config FILE --host HOST`. It starts without
  errors and **no instrument changes state** (no relays click, no outputs turn
  on, no motor moves). A deliberate configuration error makes it refuse to
  start with a clear message.
- [ ] Start `uv run eqe-gui --backend http://HOST:8000` and open the page,
  also from a second machine if the GUI will be used remotely. The header
  shows **Connected** and **Idle**; **Stop** is grey.
- [ ] The page matches the installation: setting groups, units and limits,
  slot A with the expected device numbers, the reference samples, the
  utilities, and the save locations in the server's `/config`.

## 2. Utilities

- [ ] **Monochromator:** set a visible wavelength (such as 550 nm) and Apply.
  The grating moves, the light at the sample looks right, and the card shows
  the applied value with your name.
- [ ] Set a wavelength outside the limits. It is refused with a message and
  nothing moves.
- [ ] **Chopper:** set 280 Hz, switch Motor running on, and Apply. The
  controller shows the configured blade and 280 Hz, the motor runs, and the
  lock-in locks to the reference.
- [ ] Change the frequency while it runs and Apply: the motor stops briefly,
  then runs at the new frequency.
- [ ] Switch Motor running off and Apply: the motor stops.
- [ ] While a utility runs, the scan controls and other Apply buttons are
  disabled.

## 3. Reference and EQE scans

- [ ] Enter a test user name and a new experiment ID; the page says new
  folders will be created. Choose the reference sample in slot A; its device
  number is selected and locked.
- [ ] Before measuring the reference, choose a DUT sample instead: the summary
  says the reference is missing and Start is disabled.
- [ ] Run a short reference scan. The header shows each step, the current plot
  updates point by point, and the EQE plot says no EQE is calculated. At the
  end, the monochromator, chopper, LED supply, and source-measure unit are in
  the rest state shown on the utility cards, and outputs are off.
- [ ] The scan folder exists under `USER/EXPERIMENT` at **both** save
  locations, with identical files, and `metadata.json` has status `complete`.
- [ ] Run a DUT scan over a range the reference covers. Both plots update; the
  EQE values are plausible for the device; the DUT folder contains a copy of
  the reference it used.
- [ ] A DUT range the reference does not cover is refused before any
  instrument is used.
- [ ] Change a lock-in setting on its front panel between two scans. The next
  scan starts from the configured state (the instrument is reset and the
  configuration is applied), not from your manual change.

## 4. Stop

For each case, start a scan, press **Stop** (from a second browser tab or
machine for at least one case), and check that the outcome is "stopped", the
saved points are kept, `metadata.json` has status `interrupted` and
`stopped: true`, LEDs are off, the bias is zero and the output open, and the
monochromator and chopper are in the rest state.

- [ ] **During a long settling wait:** use a long time constant (such as 3 s)
  with manual settling of 10 time constants. The scan ends within about a
  second of pressing Stop.
- [ ] **During a long record:** use a record duration of 30 s or more. The
  scan ends within about a second, and the lock-in stops storing data.
- [ ] **During a monochromator move:** use a large wavelength step so a move
  takes several seconds. The move finishes, then the scan stops; the header
  shows "stopping…" meanwhile.
- [ ] A stopped reference scan is not used: a DUT scan afterwards still asks
  for (or uses an earlier) complete reference.

## 5. Several clients and connection loss

- [ ] While EQE runs, start a second launcher, `eqe-server`, or CLI command,
  including from another user account on the same computer. Each is refused
  with the name of the user and program holding the instruments, and nothing
  else starts. After the first EQE stops, the second starts normally.
- [ ] End the running server abnormally (for example with the task manager).
  A new launch is not blocked by a leftover lock.

- [ ] With two browser tabs or machines open, start a scan in one. The other
  shows the same progress and plots, and its Start and Apply buttons are
  disabled. Starting another operation from it is refused.
- [ ] Close the browser during a scan and reopen it. The scan has continued
  and the plots show every point measured so far.
- [ ] Stop `eqe-gui` during a scan. The scan continues; restart the GUI and it
  reconnects and shows the run.
- [ ] Interrupt the network between the GUI and the server during a scan (or
  stop the server's network interface). The page shows **Server unreachable**
  and disables every control, including Stop, and the scan continues. When the
  network returns, the page reconnects by itself.

## 6. Server shutdown

- [ ] Press Ctrl-C in the `eqe-server` terminal during a scan. The log says it
  is stopping the running operation; the server exits only after cleanup, and
  all outputs are off and in the rest state.
- [ ] Note that a second Ctrl-C exits immediately and may leave outputs on;
  only use it if cleanup is stuck, and then make the setup safe by hand.

## 7. Save locations

- [ ] Disconnect or unmount the network share, then run a short scan. One
  warning per scan names the share and the scan folder that is missing there;
  the scan completes and is saved locally; `metadata.json` lists the share as
  unavailable. The scan is not slowed while waiting for the share beyond the
  write timeout.
- [ ] Disconnect the share **during** a scan. One warning appears, the scan
  continues and completes locally, and the share's copy is left with status
  `running`.
- [ ] Reconnect the share. Later scans are saved to both locations again.
  Copy the local-only scan folders to the share by hand: nothing is synchronized
  automatically.
- [ ] With every save location unavailable, a scan is refused before any
  output is switched on.

## 8. Cleanup failure

Only if it can be done safely, for example with a dummy device:

- [ ] During a scan, disconnect the LED supply's or source-measure unit's
  communication cable. The outcome is "failed to clean up", a red banner
  appears in every client listing the failed steps, and the utility status
  becomes unknown. **Check and switch off the outputs by hand.**
- [ ] Reconnect the instrument and Acknowledge the banner; it disappears in
  every client. Alternatively, a later operation that cleans up successfully
  clears it.

## Record

| Section | Result | Notes |
|---|---|---|
| 1. Startup | | |
| 2. Utilities | | |
| 3. Reference and EQE scans | | |
| 4. Stop | | |
| 5. Several clients and connection loss | | |
| 6. Server shutdown | | |
| 7. Save locations | | |
| 8. Cleanup failure | | |

Operator: ____________ Date: ____________ Commit: ____________
