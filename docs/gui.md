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

- **App bar:** the status (Idle, "Scanning · 12/41", "Applying chopper",
  Stopping…, or Offline) with the step in progress, the connection state, a
  theme switch (follow the system, dark, or light), and **Stop**. Stop is red
  whenever an operation runs and the server can be reached, and otherwise a
  grey outline. If the server is unreachable, a banner says so and every
  control, including Stop, is disabled until it returns; use the instruments'
  own controls in an emergency.
- **Measure tab** (left):
  - **Run:** user name and experiment ID, chosen from existing folders or
    typed as new names (a hint says when a new folder will be created).
    Nothing is remembered between page loads. Results are saved under
    `LOCATION/USER_NAME/EXPERIMENT_ID/`.
  - **Device:** one sample field per mounting slot. Reference samples select
    their device and lock it; a typed sample name takes any device. One
    sample and one device are scanned per run.
  - **Settings:** one collapsible section per settings group, generated from
    the server's description. Collapsed sections summarise their values;
    sections with changes or errors are highlighted and open. Fields with
    choices are lists, on/off values are switches, and numbers show their
    unit as a suffix and their allowed range while editing, in base SI units
    (nm for wavelengths). A changed field offers a reset to its default, and
    **Reset all** restores every default. Only changed values are sent, and
    recorded, as overrides. Inactive fields, such as manual settling while
    automatic settling is on, are disabled.
  - **Start** stays at the bottom of the panel. It names what it will do
    ("Start EQE scan"), shows the number of wavelengths and the reference each
    detector will use, and explains what is still needed when it is disabled.
    The server checks the form as you type; problems with names and the
    device are shown once you have edited them or tried to start.
- **Instruments tab:** one card per configured utility. Changes are staged
  until **Apply**, which sends all of the card's fields in one operation; the
  card shows whether its values are applied and what was last applied, by
  whom, and when, including the rest state restored after each scan. It reads
  "unknown" after a server restart or a failure.
- **Run summary** (right): the sample and device, scan type, and result; a
  progress bar with elapsed and estimated remaining time; the latest
  wavelength, current, EQE, and phase; and where the scan was saved, with a
  copy button.
- **Plots:** photocurrent and EQE (%) against wavelength for the current or
  last scan, with engineering-unit axes, a linear/log switch, zoom, and PNG
  export. A reference scan shows no EQE.
- **Notices:** outcomes and save-location warnings appear briefly at the
  bottom right. A red banner reports a cleanup failure (outputs may still be
  on) until someone acknowledges it or a later operation cleans up.

The layout keeps the panel and plots side by side down to tablet width and
stacks them on narrower screens.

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
