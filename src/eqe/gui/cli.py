"""Command-line entry point: eqe-gui --backend URL."""

import argparse
import logging
from collections.abc import Sequence


def main(argv: Sequence[str] | None = None) -> None:
    """Serve the experiment-control page for a running eqe-server.

    Every browser tab shares one connection to the server. The page needs only
    the server URL: forms are generated from the server's description.

    Parameters
    ----------
    argv : sequence of str or None, optional
        Arguments excluding the program name; None reads the process arguments.
    """
    parser = argparse.ArgumentParser(
        prog="eqe-gui", description="Serve the EQE experiment-control page."
    )
    parser.add_argument(
        "--backend",
        default="http://127.0.0.1:8000",
        help="eqe-server URL (default http://127.0.0.1:8000)",
    )
    parser.add_argument(
        "--host",
        default="127.0.0.1",
        help="Interface for browsers to connect to (default 127.0.0.1); use "
        "0.0.0.0 for the LAN. There is no authentication.",
    )
    parser.add_argument("--port", type=int, default=8080, help="Port (default 8080)")
    parser.add_argument(
        "--show", action="store_true", help="Open a browser tab after starting"
    )
    args = parser.parse_args(argv)

    from nicegui import app, ui

    from .backend import HttpBackend
    from .link import BackendLink
    from .page import build_root

    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s"
    )
    link = BackendLink(HttpBackend(args.backend))
    app.on_shutdown(link.stop)
    try:
        ui.run(
            build_root(link),
            host=args.host,
            port=args.port,
            title="EQE Control",
            reload=False,
            show=args.show,
        )
    except KeyboardInterrupt:
        # Uvicorn re-raises Ctrl-C after shutting down gracefully.
        pass


if __name__ == "__main__":
    main()
