"""Command-line entry point: eqe-server --config FILE."""

import argparse
import logging
from collections.abc import Sequence
from pathlib import Path


def main(argv: Sequence[str] | None = None) -> None:
    """Load the configuration and serve the API until interrupted.

    The configuration is fixed while the server runs. Startup constructs the
    instrument adapters without connecting, so a configuration problem stops
    the server before it listens. A configuration with hardware instruments
    holds the machine-wide instrument lock while the server runs, so a second
    server or CLI command on this computer is refused (exit status 2). Interrupting it stops any running operation
    and waits for its cleanup; a second interrupt exits immediately, which may
    leave outputs on.

    Parameters
    ----------
    argv : sequence of str or None, optional
        Arguments excluding the program name; None reads the process arguments.
    """
    parser = argparse.ArgumentParser(
        prog="eqe-server", description="Serve EQE experiment control over HTTP."
    )
    parser.add_argument("--config", type=Path, required=True, help="Experiment TOML")
    parser.add_argument(
        "--host",
        default="127.0.0.1",
        help="Interface to listen on (default 127.0.0.1); use 0.0.0.0 for the LAN. "
        "There is no authentication.",
    )
    parser.add_argument("--port", type=int, default=8000, help="Port (default 8000)")
    parser.add_argument("--log-level", default="info", help="Log level (default info)")
    args = parser.parse_args(argv)

    import uvicorn

    from ..experiment.config import load_experiment_config
    from ..instruments.lock import InstrumentsBusy
    from .app import create_app

    logging.basicConfig(
        level=args.log_level.upper(),
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    try:
        config = load_experiment_config(args.config)
    except (OSError, TypeError, ValueError, ImportError) as error:
        parser.error(f"cannot start with {args.config}: {error}")
    lock = config.lock("eqe-server", url=f"http://{args.host}:{args.port}")
    try:
        if lock is not None:
            lock.acquire()
    except InstrumentsBusy as error:
        parser.exit(2, f"eqe-server: {error}\n")
    except OSError as error:
        parser.exit(2, f"eqe-server: cannot use the instrument lock: {error}\n")
    try:
        try:
            app = create_app(config)
        except (OSError, TypeError, ValueError, ImportError) as error:
            parser.error(f"cannot start with {args.config}: {error}")
        uvicorn.run(app, host=args.host, port=args.port, log_level=args.log_level)
    finally:
        if lock is not None:
            lock.release()


if __name__ == "__main__":
    main()
