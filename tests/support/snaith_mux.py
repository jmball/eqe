"""Repo-owned public-driver fixture for Snaith mux adapter tests."""


class FakeSnaithMux:
    """Record the small public driver surface used by the mux adapter."""

    def __init__(self, max_response_bytes=2048, slots=("A",)):
        """Initialize a disconnected driver with no selected pixel.

        Parameters
        ----------
        max_response_bytes : int, optional
            Public native response-size setting, default 2048.
        slots : tuple of str, optional
            Slot letters retained as fixture metadata, default A.
        """
        self.max_response_bytes = max_response_bytes
        self.slots = tuple(slots)
        self.connected = False
        self.commanded_selection = None
        self.calls = []
        self.fail_select = False

    def connect(self, host, *, port=23, timeout=5.0):
        """Record exact connection options and mark connected.

        Parameters
        ----------
        host : str
            Controller hostname supplied by the resource.
        port : int, optional
            TCP port, default 23.
        timeout : float, optional
            Communications timeout in seconds, default 5.
        """
        self.calls.append(("connect", host, port, timeout))
        self.connected = True

    def close(self):
        """Record transport closure and mark disconnected."""
        self.calls.append(("close",))
        self.connected = False

    def disconnect(self):
        """Record the public driver's disconnect operation."""
        self.close()

    def deselect_all(self):
        """Record deselection and clear commanded selection."""
        self.calls.append(("deselect_all",))
        self.commanded_selection = (None, 0)

    def select_pixel(self, slot, pixel):
        """Record a selection, optionally failing before state update.

        Parameters
        ----------
        slot : str
            Requested slot letter.
        pixel : int
            Requested native pixel number, not a relay mask.
        """
        self.calls.append(("select_pixel", slot, pixel))
        if self.fail_select:
            self.connected = False
            self.commanded_selection = None
            raise OSError("simulated mux write failure")
        self.commanded_selection = (slot, {1: 259, 2: 515}[pixel])
