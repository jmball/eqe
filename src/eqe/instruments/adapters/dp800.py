"""LED output adapter for one channel of a Rigol DP800 power supply."""

from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING, Any, cast

from ..attributes import instrument_attribute
from ..config import Mode
from ..filters import positive_number
from ..roles import LEDDriver
from .common import DriverResource

if TYPE_CHECKING:
    from dp800 import DP800, DP800Channel
    from virtual_dp800 import DP800 as VirtualDP800


class DP800LEDDriver(LEDDriver):
    """Expose one DP800 channel as an independently controlled LED output.

    The adapter borrows a shared DriverResource and never connects or
    disconnects its supply. Current maps to the channel current setting in
    amperes, voltage_limit maps to its voltage setting in volts, and enabled
    maps to its output enable state. Protection limit assignments set the
    threshold and enable that protection without enabling the output. These
    limits are separate from normal current and voltage setpoints; protection
    trips are not cleared automatically. Setters wait for pending SCPI
    operations to complete before returning.

    Parameters
    ----------
    name : str
        Logical LED output name.
    resource : DriverResource
        Shared resource owning the connected DP800 driver.
    channel : int
        One-based physical channel number supported by the connected model.
    mode : Mode, optional
        Implementation mode, defaulting to hardware.

    Raises
    ------
    TypeError
        If channel is not an integer or mode is not a Mode.
    ValueError
        If channel is not positive.
    """

    def __init__(
        self,
        name: str,
        resource: DriverResource[DP800],
        *,
        channel: int,
        mode: Mode = Mode.HARDWARE,
    ) -> None:
        """Store the selected channel without connecting or changing outputs."""
        if isinstance(channel, bool) or not isinstance(channel, int):
            raise TypeError("channel must be an integer")
        if channel < 1:
            raise ValueError("channel must be positive")
        if not isinstance(mode, Mode):
            raise TypeError("mode must be a Mode")
        self._channel = channel
        self._channel_available = False
        super().__init__(name, mode, resource=resource)

    @property
    def resource(self) -> DriverResource[DP800]:
        """Return the typed shared DP800 resource.

        Returns
        -------
        DriverResource
            Shared resource containing the native power supply driver.
        """
        return cast(DriverResource["DP800"], super().resource)

    def initialize(self) -> None:
        """Verify that the shared supply is connected without writing settings.

        Raises
        ------
        RuntimeError
            If the shared resource is disconnected.
        """
        if not self.resource.connected:
            raise RuntimeError(f"{self.name}: DP800 resource is disconnected")
        self._channel_available = False
        driver = self.resource.driver
        available = driver.available_channels
        if self._channel not in available:
            raise ValueError(
                f"{self.name}: channel {self._channel} is unavailable; "
                f"available channels are {available}"
            )
        self._channel_available = True
        channel = driver.channels[self._channel]
        current_minimum, current_maximum = channel.current_limits
        voltage_minimum, voltage_maximum = channel.voltage_limits
        self.update_attribute(
            "current", minimum=current_minimum, maximum=current_maximum
        )
        self.update_attribute(
            "voltage_limit", minimum=voltage_minimum, maximum=voltage_maximum
        )

    def cleanup(self) -> None:
        """Disable this channel when connected, without affecting sibling LEDs."""
        if self.resource.connected and self._channel_available:
            super().cleanup()

    def _channel_view(self) -> DP800Channel:
        """Return the selected view after enforcing the shared connection guard.

        Returns
        -------
        object
            Native DP800 channel view borrowed from the shared driver.
        """
        return self.resource.driver.channels[self._channel]

    @instrument_attribute(float, unit="A")
    def current(self) -> float:
        """Read the configured current limit in amperes.

        Returns
        -------
        float
            Configured channel current in amperes.
        """
        return self._channel_view().current

    @current.setter
    def current(self, value: float) -> None:
        """Set the configured current limit and wait for command completion.

        Parameters
        ----------
        value : float
            Current limit in amperes.
        """
        self._channel_view().current = value
        self.resource.driver.wait()

    @instrument_attribute(float, unit="V")
    def voltage_limit(self) -> float:
        """Read the configured channel voltage in volts.

        Returns
        -------
        float
            Configured channel voltage in volts.
        """
        return self._channel_view().voltage

    @voltage_limit.setter
    def voltage_limit(self, value: float) -> None:
        """Set the configured channel voltage and wait for completion.

        Parameters
        ----------
        value : float
            Voltage limit in volts.
        """
        self._channel_view().voltage = value
        self.resource.driver.wait()

    @instrument_attribute(bool)
    def enabled(self) -> bool:
        """Read whether this channel output is enabled.

        Returns
        -------
        bool
            True when this channel output is enabled.
        """
        return self._channel_view().output_enabled

    @enabled.setter
    def enabled(self, value: bool) -> None:
        """Set this channel output state and wait for completion.

        Parameters
        ----------
        value : bool
            Whether this channel output should be enabled.
        """
        self._channel_view().output_enabled = value
        self.resource.driver.wait()

    @instrument_attribute(float, unit="V")
    def overvoltage_limit(self) -> float:
        """Read this channel's overvoltage protection threshold in volts.

        Returns
        -------
        float
            Actual configured overvoltage trip threshold in volts.
        """
        return self._channel_view().ovp_value

    @overvoltage_limit.setter
    def overvoltage_limit(self, value: float) -> None:
        """Set a positive threshold and enable overvoltage protection.

        Assignment does not enable the output or clear a protection trip.

        Parameters
        ----------
        value : float
            Positive overvoltage protection threshold in volts.

        Raises
        ------
        ValueError
            If value is not positive and finite.
        RuntimeError
            If the instrument does not enable protection.
        """
        value = positive_number(value, "overvoltage_limit")
        channel = self._channel_view()
        channel.ovp_value = value
        self.resource.driver.wait()
        channel.ovp_enabled = True
        self.resource.driver.wait()
        if not channel.ovp_enabled:
            raise RuntimeError(f"{self.name}: overvoltage protection did not enable")

    @instrument_attribute(float, unit="A")
    def overcurrent_limit(self) -> float:
        """Read this channel's overcurrent protection threshold in amperes.

        Returns
        -------
        float
            Actual configured overcurrent trip threshold in amperes.
        """
        return self._channel_view().ocp_value

    @overcurrent_limit.setter
    def overcurrent_limit(self, value: float) -> None:
        """Set a positive threshold and enable overcurrent protection.

        Assignment does not enable the output or clear a protection trip.

        Parameters
        ----------
        value : float
            Positive overcurrent protection threshold in amperes.

        Raises
        ------
        ValueError
            If value is not positive and finite.
        RuntimeError
            If the instrument does not enable protection.
        """
        value = positive_number(value, "overcurrent_limit")
        channel = self._channel_view()
        channel.ocp_value = value
        self.resource.driver.wait()
        channel.ocp_enabled = True
        self.resource.driver.wait()
        if not channel.ocp_enabled:
            raise RuntimeError(f"{self.name}: overcurrent protection did not enable")


def _create_driver() -> DP800:
    """Import the installed DP800 driver and construct it without connecting.

    Returns
    -------
    object
        Disconnected native driver; its resource owns the connection lifecycle.
    """
    from dp800 import DP800

    return DP800()


class DP800Resource(DriverResource["DP800"]):
    """Own the native DP800 driver connection used by this module's adapter.

    Parameters
    ----------
    resource_name : str
        VISA resource address or alias.
    connect_options : mapping, optional
        Native connection keyword arguments; no settings are applied here.
    """

    driver_id = "rigol_dp800"

    def __init__(
        self, resource_name: str, *, connect_options: Mapping[str, Any] | None = None
    ):
        super().__init__(
            resource_name,
            driver_factory=_create_driver,
            connect_options=connect_options,
        )

    def reset(self) -> None:
        """Restore DP800 defaults and require the supply to confirm completion.

        Reset can change every channel setting and output state shared through
        this resource. Reinitialize adapters and reapply experiment settings.
        """
        self.driver.reset()
        if self.driver.get_opc() != 1:
            raise RuntimeError("DP800 did not confirm reset completion")


def _create_virtual_driver() -> VirtualDP800:
    """Import the existing virtual DP800 driver without opening hardware.

    Returns
    -------
    object
        Disconnected virtual driver from the same installed driver distribution.
    """
    from virtual_dp800 import DP800

    return DP800()


class VirtualDP800Resource(DriverResource["VirtualDP800"]):
    """Own an existing virtual DP800 driver without coupling it to other devices.

    Parameters
    ----------
    resource_name : str
        Resource name passed to the virtual driver's connection interface.
    connect_options : mapping, optional
        Keyword arguments accepted by that virtual driver.
    """

    driver_id = "virtual_dp800"

    def __init__(
        self, resource_name: str, *, connect_options: Mapping[str, Any] | None = None
    ):
        super().__init__(
            resource_name,
            driver_factory=_create_virtual_driver,
            connect_options=connect_options,
        )

    def reset(self) -> None:
        """Restore virtual DP800 defaults and require completion confirmation."""
        self.driver.reset()
        if self.driver.get_opc() != 1:
            raise RuntimeError("DP800 did not confirm reset completion")
