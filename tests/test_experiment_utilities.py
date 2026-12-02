"""Hardware-free tests for utility configuration, validation, and actions."""

from collections.abc import Mapping
from pathlib import Path

import pytest

from eqe.experiment.config import load_experiment_config
from eqe.experiment.utilities import (
    resolve_utility,
    rest_chopper,
    rest_wavelength,
    run_utility,
    set_chopper,
)
from eqe.instruments import (
    Chopper,
    Instruments,
    Mode,
    Monochromator,
    instrument_attribute,
)

BASE = """
[instruments.mono]
driver = "virtual_sp2150"
mode = "virtual"
[instruments.chopper]
driver = "virtual_thorlabs_mc2000b"
mode = "virtual"
[instruments.chopper.settings]
blade = "slow"
[instruments.mux]
driver = "direct"
mode = "hardware"
[instruments.mux.properties.mapping]
A = [1]

[experiment]
output_directories = ["out"]
[experiment.settings.current_to_voltage_converter.bias]
default = 0
[experiment.settings.monochromator.start_nm]
default = 500
[experiment.settings.monochromator.stop_nm]
default = 500
[experiment.settings.monochromator.step_nm]
default = 1
[experiment.settings.lock_in_amplifier.time_constant]
default = 0.1
[experiment.settings.lock_in_amplifier.filter_order]
default = 1
[experiment.settings.lock_in_amplifier.sample_rate]
default = 16
[experiment.settings.lock_in_amplifier.duration]
default = 0
[experiment.settings.chopper.frequency]
default = 40
"""

UTILITIES = """
[utilities.monochromator.wavelength]
default = 550.0
minimum = 300.0
maximum = 1500.0
[utilities.chopper.frequency]
default = 30.0
minimum = 1.0
maximum = 1000.0
[utilities.chopper.enabled]
default = false
"""


class RecordingChopper(Chopper):
    """Record writes and limit frequency by the selected blade.

    Parameters
    ----------
    enabled_writable : bool, optional
        Whether the motor can be started and stopped; default True.
    """

    MAXIMUM_HZ = {"fast": 200.0, "slow": 50.0}

    def __init__(self, enabled_writable: bool = True) -> None:
        super().__init__("chopper", Mode.VIRTUAL)
        self._blade = "fast"
        self._frequency = 10.0
        self._enabled = True
        self.writes: list[tuple[str, object]] = []
        if not enabled_writable:
            self.omit_attribute("enabled")

    @instrument_attribute(str, choices=("fast", "slow"))
    def blade(self) -> str:
        """Return the selected blade.

        Returns
        -------
        str
            Blade name.
        """
        return self._blade

    @blade.setter
    def blade(self, value: str) -> None:
        """Record a blade change.

        Parameters
        ----------
        value : str
            Blade name.
        """
        self._blade = value
        self.writes.append(("blade", value))

    @instrument_attribute(float, unit="Hz", minimum=0.0)
    def frequency(self) -> float:
        """Return the frequency.

        Returns
        -------
        float
            Frequency in Hz.
        """
        return self._frequency

    @frequency.setter
    def frequency(self, value: float) -> None:
        """Record a frequency change.

        Parameters
        ----------
        value : float
            Frequency in Hz.
        """
        self._frequency = value
        self.writes.append(("frequency", value))

    @instrument_attribute(bool)
    def enabled(self) -> bool:
        """Return whether the motor runs.

        Returns
        -------
        bool
            Motor state.
        """
        return self._enabled

    @enabled.setter
    def enabled(self, value: bool) -> None:
        """Record a motor start or stop.

        Parameters
        ----------
        value : bool
            Whether the motor runs.
        """
        self._enabled = value
        self.writes.append(("enabled", value))

    def validate_frequency(
        self, frequency: object, settings: Mapping[str, object] | None = None
    ) -> float:
        """Check frequency against the blade the settings select.

        Parameters
        ----------
        frequency : object
            Frequency in Hz.
        settings : mapping or None, optional
            Settings that may select a blade.

        Returns
        -------
        float
            Validated frequency in Hz.
        """
        value = super().validate_frequency(frequency, settings)
        blade = str((settings or {}).get("blade", self._blade))
        if value > self.MAXIMUM_HZ[blade]:
            raise ValueError(f"{value:g} Hz exceeds the {blade} blade")
        return value

    def initialize(self) -> None:
        """Initialize without hardware."""


class RecordingMonochromator(Monochromator):
    """Record wavelength moves; optionally report a different position.

    Parameters
    ----------
    offset : float, optional
        Added to the requested wavelength when read back, in nm.
    """

    def __init__(self, offset: float = 0.0) -> None:
        super().__init__("mono", Mode.VIRTUAL)
        self._wavelength = 0.0
        self._offset = offset
        self.positions: list[float] = []

    @instrument_attribute(float, unit="nm", minimum=0.0)
    def wavelength(self) -> float:
        """Return the read-back wavelength.

        Returns
        -------
        float
            Wavelength in nm.
        """
        return self._wavelength + self._offset

    @wavelength.setter
    def wavelength(self, value: float) -> None:
        """Record a move.

        Parameters
        ----------
        value : float
            Wavelength in nm.
        """
        self._wavelength = value
        self.positions.append(value)

    def initialize(self) -> None:
        """Initialize without hardware."""


class UtilityTests:
    """Check parsing, fallbacks, validation, and write order."""

    @pytest.fixture(autouse=True)
    def prepare(self, tmp_path: Path) -> None:
        """Provide a temporary configuration path.

        Parameters
        ----------
        tmp_path : pathlib.Path
            Per-test directory supplied by pytest.
        """
        self.path = tmp_path / "setup.toml"

    def load(self, utilities: str = UTILITIES):
        """Write and load a configuration with the given utility tables.

        Parameters
        ----------
        utilities : str, optional
            TOML utility tables.

        Returns
        -------
        ExperimentConfig
            Loaded configuration.
        """
        self.path.write_text(BASE + utilities, encoding="utf-8")
        return load_experiment_config(self.path)

    def test_parses_utilities_and_rest_state(self) -> None:
        """Configured defaults define the rest state."""
        config = self.load()
        assert list(config.utilities) == ["monochromator", "chopper"]
        assert list(config.utilities["chopper"]) == ["frequency", "enabled"]
        assert rest_wavelength(config) == 550.0
        assert rest_chopper(config) == (30.0, False)

    def test_missing_utilities_use_safe_fallbacks(self) -> None:
        """Omitted fields rest at 550 nm, motor stopped, frequency unchanged."""
        config = self.load("")
        assert config.utilities == {}
        assert rest_wavelength(config) == 550.0
        assert rest_chopper(config) == (None, False)
        partial = self.load("[utilities.chopper.enabled]\ndefault = true\n")
        assert rest_chopper(partial) == (None, True)

    @pytest.mark.parametrize(
        ("tables", "error", "match"),
        [
            ("[utilities.lamp.current]\ndefault = 1\n", ValueError, "unknown utility"),
            (
                "[utilities.chopper.speed]\ndefault = 1\n",
                ValueError,
                "unknown utilities.chopper.speed",
            ),
            (
                "[utilities.chopper.enabled]\ndefault = 1\n",
                TypeError,
                "boolean default",
            ),
            (
                "[utilities.chopper.enabled]\ndefault = true\nchoices = [true]\n",
                TypeError,
                "boolean default",
            ),
            (
                "[utilities.monochromator.wavelength]\ndefault = true\n",
                TypeError,
                "numeric",
            ),
            (
                "[utilities.monochromator.wavelength]\ndefault = 200\nminimum = 300\n",
                ValueError,
                "below minimum",
            ),
            (
                "[utilities.monochromator.wavelength]\nminimum = 300\n",
                ValueError,
                "requires default",
            ),
        ],
    )
    def test_rejects_invalid_utility_tables(
        self, tables: str, error: type[Exception], match: str
    ) -> None:
        """Unknown names, wrong types, and out-of-range defaults fail at load.

        Parameters
        ----------
        tables : str
            Invalid utility TOML.
        error : type
            Expected exception type.
        match : str
            Expected message fragment.
        """
        with pytest.raises(error, match=match):
            self.load(tables)

    def test_utility_requires_its_role(self) -> None:
        """A utility for an instrument that is not configured fails at load."""
        self.path.write_text(
            BASE.replace('[instruments.mono]\ndriver = "virtual_sp2150"\n', "").replace(
                'mode = "virtual"\n[instruments.chopper]', "[instruments.chopper]"
            )
            + UTILITIES,
            encoding="utf-8",
        )
        with pytest.raises(ValueError, match="requires a configured monochromator"):
            load_experiment_config(self.path)

    def test_resolve_fills_defaults_and_checks_limits(self) -> None:
        """Values resolve against limits; unconfigured fields are rejected."""
        config = self.load()
        assert resolve_utility(config, "chopper", {"enabled": True}) == {
            "frequency": 30.0,
            "enabled": True,
        }
        for values, error in (
            ({"frequency": 2000.0}, ValueError),
            ({"enabled": "yes"}, TypeError),
            ({"speed": 1.0}, ValueError),
        ):
            with pytest.raises(error):
                resolve_utility(config, "chopper", values)
        with pytest.raises(ValueError, match="not configured"):
            resolve_utility(self.load(""), "chopper", {})
        with pytest.raises(ValueError, match="unknown utility"):
            resolve_utility(config, "lamp", {})

    def test_starting_the_chopper_stops_applies_blade_then_starts(self) -> None:
        """Fixed settings are written with the motor stopped."""
        config = self.load()
        chopper = RecordingChopper()
        instruments = Instruments({"chopper": chopper}, {}, {"chopper": "chopper"}, {})
        applied = run_utility(instruments, config, "chopper", {"enabled": True})
        assert applied == {"frequency": 30.0, "enabled": True}
        assert chopper.writes == [
            ("enabled", False),
            ("blade", "slow"),
            ("frequency", 30.0),
            ("enabled", True),
        ]

    def test_stopping_the_chopper_stops_before_frequency(self) -> None:
        """Stopping stops first, writes the blade, then sets the frequency."""
        config = self.load()
        chopper = RecordingChopper()
        set_chopper(chopper, config, 30.0, False)
        assert chopper.writes == [
            ("enabled", False),
            ("blade", "slow"),
            ("frequency", 30.0),
        ]

    def test_frequency_is_checked_for_the_blade_before_writing(self) -> None:
        """A frequency too fast for the configured blade writes nothing."""
        config = self.load()
        chopper = RecordingChopper()
        instruments = Instruments({"chopper": chopper}, {}, {"chopper": "chopper"}, {})
        with pytest.raises(ValueError, match="slow blade"):
            run_utility(
                instruments, config, "chopper", {"frequency": 100.0, "enabled": True}
            )
        assert chopper.writes == []

    def test_start_stop_requires_writable_enabled(self) -> None:
        """A chopper without start/stop control rejects motor changes."""
        config = self.load()
        chopper = RecordingChopper(enabled_writable=False)
        with pytest.raises(ValueError, match="start/stop"):
            set_chopper(chopper, config, 30.0, True)
        set_chopper(chopper, config, 30.0, None)
        assert chopper.writes == [("frequency", 30.0)]

    def test_monochromator_moves_and_checks_read_back(self) -> None:
        """The utility reports the read-back position and rejects mismatches."""
        config = self.load()
        mono = RecordingMonochromator()
        instruments = Instruments({"mono": mono}, {}, {"monochromator": "mono"}, {})
        applied = run_utility(instruments, config, "monochromator", {})
        assert applied == {"wavelength": 550.0}
        assert mono.positions == [550.0]
        with pytest.raises(ValueError, match="above maximum"):
            run_utility(instruments, config, "monochromator", {"wavelength": 2000.0})
        assert mono.positions == [550.0]
        shifted = Instruments(
            {"mono": RecordingMonochromator(offset=0.5)},
            {},
            {"monochromator": "mono"},
            {},
        )
        with pytest.raises(RuntimeError, match="returned"):
            run_utility(shifted, config, "monochromator", {"wavelength": 600.0})
