"""Small in-process VISA transport for native-driver integration checks."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any
from unittest.mock import Mock

from pyvisa.resources import MessageBasedResource


class FakeVisa:
    """Supply a minimal message-based resource and record native-driver I/O.

    Parameters
    ----------
    response : callable
        Function returning a response for each query sent by a driver.
    """

    def __init__(self, response: Callable[[str], str] | None = None) -> None:
        self.commands: list[tuple[str, str]] = []
        self.response = response or (lambda command: "0")
        self.resource = Mock(spec=MessageBasedResource)
        self.resource.timeout = 1000
        self.resource.query.side_effect = self.query
        self.resource.write.side_effect = self.write
        self.resource.read.return_value = ""
        self.resource.query_ascii_values.side_effect = self.query_ascii_values
        self.manager = Mock()
        self.manager.open_resource.return_value = self.resource

    def query(self, command: str, *args: Any, **kwargs: Any) -> str:
        """Record and answer one driver query.

        Parameters
        ----------
        command : str
            Native protocol query.
        *args, **kwargs : object
            Additional transport options accepted by the native driver.

        Returns
        -------
        str
            Configured protocol response.
        """
        self.commands.append(("query", command))
        return self.response(command)

    def write(self, command: str, *args: Any, **kwargs: Any) -> int:
        """Record one driver command and report its byte count.

        Parameters
        ----------
        command : str
            Native protocol command.
        *args, **kwargs : object
            Additional transport options accepted by the native driver.

        Returns
        -------
        int
            Command length in bytes for the ASCII test protocol.
        """
        self.commands.append(("write", command))
        return len(command)

    def query_ascii_values(self, command: str, *args: Any, **kwargs: Any) -> list[str]:
        """Record an ASCII transfer and split its comma-separated response.

        Parameters
        ----------
        command : str
            Native ASCII data-transfer query.
        *args, **kwargs : object
            Additional transport options accepted by the native driver.

        Returns
        -------
        list of str
            Individual ASCII sample fields.
        """
        self.commands.append(("query_ascii_values", command))
        return self.response(command).split(",")
