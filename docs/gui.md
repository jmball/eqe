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

## Starting everything on one computer

The scripts in `launchers/` set up and start both services on the computer they
run on:

- `start-eqe-windows.cmd` (double-click, or run it in a terminal),
- `start-eqe-macos.command` (double-click in Finder; if macOS blocks it,
  right-click it and choose Open),
- `start-eqe-linux.sh` (run it in a terminal).

Each script:

1. finds uv, or installs it with the official installer from
   <https://astral.sh/uv>, which adds it to your user `PATH`;
2. checks that git is installed (uv needs it to fetch the instrument drivers
   from GitHub) and explains how to install it if not;
3. installs the locked dependencies with the server, gui, and hardware extras,
   leaving any other installed extras in place;
4. runs `eqe-launch`, which starts `eqe-server`, waits until it answers,
   starts `eqe-gui`, and opens <http://127.0.0.1:8080> in the default browser.

Options after the script name go to `eqe-launch`: `--config FILE` (default:
the `EQE_CONFIG` environment variable, else the hardware-free virtual
example), `--server-port` (8000), `--gui-port` (8080), and `--no-browser`. Both
services listen only on this computer (127.0.0.1); start `eqe-server` and
`eqe-gui` yourself to serve other machines.

**Stop with Ctrl-C** in the launcher's window. The launcher stops the GUI,
then the server, and waits for the server to stop any running scan and switch
the outputs off. A second Ctrl-C exits at once and may leave outputs on. On
Linux and macOS, closing the terminal window also stops EQE safely. **On
Windows, closing the console window ends everything without cleanup**, so use
Ctrl-C there.

If EQE is already using the instruments, started by you or by another user
account on this computer, the launcher says who started it and stops; stop
that one first, then launch again (see
[the instrument lock](server.md#one-program-on-the-instruments-at-a-time)). If
only a port is in use, another program has it: close it, or choose other
ports.

The Linux launcher and `eqe-launch` are tested automatically; the Windows and
macOS scripts follow the same steps but are checked only for syntax and
structure, so try them once on those systems before relying on them.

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

Before relying on the GUI with real instruments, work through the
[hardware acceptance checklist](hardware-acceptance.md).

## Checking the page visually

Automated tests drive the page with NiceGUI's simulated user, which checks
behaviour but not how the page looks in a browser. `tools/gui_screenshot.py`
renders it in headless Chromium (or Chrome) and saves a full-page PNG. With
`--demo` it needs nothing running and never touches hardware: it serves the
virtual configuration from a temporary folder on free ports, runs a reference
scan and an EQE scan, takes the screenshot, and stops everything:

```sh
uv run python tools/gui_screenshot.py --demo --output gui.png
```

To capture a GUI that is already running, pass its address instead:

```sh
uv run python tools/gui_screenshot.py --url http://127.0.0.1:8080 --output gui.png
```

`--eval EXPRESSION` evaluates JavaScript in the page after loading and prints
the result, which is useful for checking states that are hard to judge from a
picture, for example:

```sh
uv run python tools/gui_screenshot.py --demo --no-scans --eval "document.title"
```

`--wait` sets how long to wait for live updates (6 s by default),
`--width`/`--height` the viewport, `--viewport-only` skips the full-page
capture, and `--browser` names the browser executable. The browser sandbox is
off by default because it often fails in containers and the page is local;
`--sandbox` keeps it. If the demo fails, the services' log path is printed.
A test runs the demo whenever a Chromium-based browser is installed.
