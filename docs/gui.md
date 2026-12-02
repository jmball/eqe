# Experiment-control GUI

`eqe-gui` serves a browser page for running experiments through
[`eqe-server`](server.md). It is a thin client: it talks to the server only over
HTTP and a WebSocket, never imports the experiment or instrument code, and
needs neither the drivers nor the configuration file. Install it with the `gui`
extra (NiceGUI); it can run on the instrument PC or any machine that can reach
the server.

```sh
uv sync --extra server --extra gui --extra hardware
uv run eqe-server --config examples/virtual-experiment.toml
uv run eqe-gui --backend http://127.0.0.1:8000
```

Then open <http://127.0.0.1:8080>. `--host 0.0.0.0` serves the page to other
machines; like the server, it has no authentication. Several browser tabs, on
any machine, share one connection to the server and see the same state.

## The page

- **Header:** connection and busy/idle state, the running operation's current
  step, and **Stop**. Stop is enabled whenever an operation runs and the server
  can be reached. If the server is unreachable, a banner says so and every
  control, including Stop, is disabled until it returns; use the instruments'
  own controls in an emergency.
- **Run:** user name and experiment ID, chosen from existing folders or typed as
  new names (a hint says when a new folder will be created). Nothing is
  remembered between page loads. Results are saved under
  `LOCATION/USER_NAME/EXPERIMENT_ID/`.
- **Device:** one row per mounting slot. The sample list offers the reference
  samples, which select their device number automatically, or a typed sample
  name with a free choice of device. One sample and one device are scanned per
  run.
- **Settings:** one section per settings group, generated from the server's
  description: a list for fields with choices, a switch for on/off values, and
  a number otherwise, in base SI units (nm for wavelengths). Only values you
  change are sent, and recorded, as overrides. The server checks the form as
  you type: errors appear on the fields, inactive fields (such as manual
  settling while automatic settling is on) are disabled, and the summary shows
  the number of wavelengths and the references an EQE scan would use. **Start
  scan** is enabled only when the check passes. **Reset settings** restores the
  configured defaults.
- **Plots:** measured current and EQE (%) against wavelength for the current or
  last scan, each with a log-scale switch. A reference scan shows no EQE.
- **Utilities:** one card per configured utility. Changes are staged until
  **Apply**, which sends all of the card's fields in one operation; "Not applied
  yet" marks staged values that differ from the last applied state. "Last
  applied" shows the values, who applied them, and when, including the rest
  state restored after each scan; it reads "unknown" after a server restart or
  a failure.
- **Notices:** outcomes, save-location warnings, and a red banner when cleanup
  failed (outputs may still be on), which stays until someone acknowledges it
  or a later operation cleans up successfully.

Controls are disabled while an operation runs. The GUI decides nothing itself:
labels, units, limits, field dependencies, and validation all come from the
server, so new settings appear without GUI changes.
