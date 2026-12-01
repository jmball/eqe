"""Small in-process transports for native-driver integration checks."""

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


class EchoedChopperVisa(FakeVisa):
    """Supply firmware-style echoed MC2000B frames through write/read calls.

    Parameters
    ----------
    response : callable
        Reply payload for each command, excluding its echo and prompt. An
        embedded greater-than sign splits the response into separate VISA reads.
    """

    def __init__(self, response: Callable[[str], str]) -> None:
        super().__init__(response)
        self._chunks: list[str] = []
        self.resource.read.side_effect = self.read

    def write(self, command: str, *args: Any, **kwargs: Any) -> int:
        """Record a command and queue its echo and payload as VISA read chunks.

        Parameters
        ----------
        command : str
            Command sent by the native driver.
        *args, **kwargs : object
            Additional transport options accepted by the fake resource.

        Returns
        -------
        int
            Number of command characters written.
        """
        count = super().write(command, *args, **kwargs)
        payload = self.response(command)
        frame = f" {command}\r" + (f"{payload}\r" if payload else "")
        self._chunks.extend(frame.split(">"))
        return count

    def read(self) -> str:
        """Return the next chunk with the VISA greater-than terminator removed.

        Returns
        -------
        str
            One queued fragment of the echoed response.
        """
        if not self._chunks:
            raise RuntimeError("No queued chopper response")
        return self._chunks.pop(0)


class FakeSocket:
    """Supply prompt-delimited TCP responses for the native SnaithMux driver.

    Parameters
    ----------
    responses : list of bytes, optional
        Prompt-terminated responses queued after the initial welcome prompt.
        When omitted, each command receives a normal prompt.
    """

    def __init__(self, responses: list[bytes] | None = None) -> None:
        self.commands: list[bytes] = []
        self.timeout: float | None = None
        self.closed = False
        self._incoming = bytearray(b"SnaithMux ready >>> ")
        self._responses = list(responses or [])

    def settimeout(self, timeout: float | None) -> None:
        """Record the timeout configured by the native driver.

        Parameters
        ----------
        timeout : float or None
            Socket timeout in seconds.
        """
        self.timeout = timeout

    def sendall(self, data: bytes) -> None:
        """Record one command and queue its response followed by a prompt.

        Parameters
        ----------
        data : bytes
            Bytes sent by the native driver.
        """
        self.commands.append(data)
        response = self._responses.pop(0) if self._responses else b""
        self._incoming.extend(response)
        if not response.endswith(b">>> "):
            self._incoming.extend(b">>> ")

    def recv(self, size: int) -> bytes:
        """Return up to the requested number of queued response bytes.

        Parameters
        ----------
        size : int
            Maximum byte count requested by the native driver.

        Returns
        -------
        bytes
            Next available bytes, or empty bytes after close.
        """
        if self.closed:
            return b""
        result = bytes(self._incoming[:size])
        del self._incoming[:size]
        return result

    def close(self) -> None:
        """Mark the fake connection closed."""
        self.closed = True
