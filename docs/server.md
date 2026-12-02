# Experiment-control server

`eqe-server` exposes experiment control over HTTP and a WebSocket so that
graphical clients, scripts, and several viewers can share one installation. The
server is the only owner of instrument work. Install it with the `server` extra
(and `hardware` for real or virtual instruments):

```sh
uv sync --extra server --extra hardware
uv run eqe-server --config examples/virtual-experiment.toml
```

`--host` defaults to `127.0.0.1`. Use `--host 0.0.0.0` (or a specific
interface) for clients on other machines. There is no authentication: anyone who
can reach the port can start, stop, and change things, so only expose it on a
trusted laboratory network. `--port` defaults to 8000.

The configuration is loaded once at startup and fixed until restart. Startup
constructs the instrument adapters without connecting, so an invalid
configuration stops the server before it listens; it never touches hardware
until a client starts an operation.

## One program on the instruments at a time

Two programs driving the same instruments would interfere: one session's
resets and cleanup would act on the other's measurement. So a server whose
configuration includes hardware instruments holds a **machine-wide instrument
lock** for as long as it runs, and the experiment CLI holds it for each
command. A second server, launcher, or CLI command on the same computer, under
any user account, is refused with who is using the instruments, for example:

```text
EQE is already using the instruments: eqe-server run by alice (PID 1234,
started at 14:02, http://127.0.0.1:8000). Stop it first, with Ctrl-C in its
window or by asking its user, then start again.
```

Stop that one first; running two side by side on other ports is not
supported. The lock is an operating-system file lock, released automatically
when its holder exits or crashes, so a stale lock never blocks anyone. It is
`/tmp/eqe-instruments.lock` on Linux and macOS and
`%ProgramData%\eqe\instruments.lock` on Windows, shared by every account; the
lock works even when another account created the file and others can only read
it. Set `experiment.instrument_lock` to use another path, for example a folder
an administrator has made writable for a lab group, or if the default location
is not shared between accounts on your computers. Every program using the same
instruments must use the same path. All-virtual configurations take no lock,
because they cannot interfere with physical instruments.

## Operations

The server runs **one operation at a time**: a scan or a utility. While it is
busy, other start requests get `409 Conflict` with the running operation; nothing
is queued. Each operation opens its own instrument session, so a scan always
starts from the reset state the configuration describes, and nothing stays
connected while idle. Utilities connect only the role they control.

- **Stop** (`POST /stop`) works from any client. It is cooperative: lock-in
  settling, ranging, and record waits end at once, but an instrument command
  already in progress, such as a monochromator move, completes first. Cleanup
  then runs as for any failure. See
  [the experiment guide](eqe-experiment.md#stopping-a-run).
- **Outcomes** are `completed`, `stopped`, `failed`, or `cleanup_failed`. A
  cleanup failure means an output may still be on; it raises an alert on every
  client until someone acknowledges it or a later operation cleans up
  successfully. New operations are still allowed.
- **Shutdown** (Ctrl-C or SIGTERM) stops a running operation and waits for its
  cleanup, however long it takes. A second interrupt exits immediately, which
  may leave outputs on.
- **Disconnected clients** do not affect a running operation.
- The **utility status** records the last applied utility values, or the rest
  state restored after a scan, with who set them and when. It is kept in memory
  only and reads `null` (unknown) after a restart or a failure.

## API

| Method and path | Purpose |
|---|---|
| `GET /config` | Settings and utility field groups, slots and devices, reference samples, the name pattern, save locations, record capacity |
| `GET /state` | Snapshot: `busy`, `operation` (step, stopping, warnings), `run` (device, kind, wavelengths, rows so far), `outcome`, `alert`, `utilities`, `sequence` |
| `POST /scan/check` | Validate a scan form without instruments; returns field states, errors, point count, and reference availability |
| `POST /scan` | Start a scan (`202`), or `422` with the check result, or `409` |
| `POST /utilities/{name}` | Start a utility with `{"user_name", "values"}` (`202`, `404`, `422`, `409`) |
| `POST /stop` | Request a stop (`202`), or `409` when idle |
| `POST /alerts/{id}/ack` | Clear the cleanup-failure alert |
| `GET /users`, `GET /users/{user}/experiments` | Folder names across save locations, and unreachable locations |
| `WS /events` | Every later state change |

A scan form is:

```json
{
  "user_name": "alice",
  "experiment_id": "run-1",
  "device": {"sample_name": "cell", "device_number": 2, "slot": "A"},
  "values": {"chopper.frequency": 280.0, "monochromator.stop_nm": 900.0}
}
```

`values` holds only the settings a user changed, keyed by setting path as
listed in `/config`; omitted settings use their configured defaults, and only
these values are recorded as overrides. All validation, including dependencies
between fields, happens on the server. `/scan/check` reports, for each setting
path, whether it is `active` and its `errors`; form-level `errors` for
`devices`, `user_name`, `experiment_id`, and `request`; `points`; `kind`
(`reference` or `eqe`); and, for EQE scans, which completed reference each
detector would use, including whether it covers the scan.

## Events

Each WebSocket message is `{"sequence": N, "type": TYPE, "data": ...}`:

- `status`: busy state and the running operation, including its current step;
- `run`: a scan started (device, kind, wavelengths); rows reset;
- `point`: a saved point's summary row and index;
- `warning`: a save location became unavailable (at most once per location per
  scan);
- `outcome`: an operation finished;
- `alert`: a cleanup-failure alert was raised, or cleared (`null`);
- `utilities`: the utility status changed.

Sequence numbers increase by one per event. To miss nothing, connect to
`/events` first, then read `GET /state`, and ignore events whose sequence is not
greater than the snapshot's. Reconnecting clients do the same.

Before relying on the server with real instruments, work through the
[hardware acceptance checklist](hardware-acceptance.md).

Saving follows the experiment's [save-location rules](eqe-experiment.md#save-locations):
stalled network shares never block the server, and folder listings and
reference checks report unreachable locations instead of waiting.
