"""Record limits for form checks come from constructed lock-in adapters."""

from pathlib import Path

from eqe.experiment.config import Device, load_experiment_config
from eqe.experiment.schema import check_form
from eqe.instruments import build_instruments

EXAMPLES = Path(__file__).resolve().parents[2] / "examples"


def capacity_for(path: Path) -> int:
    """Construct the configured instruments without connecting and read capacity.

    Parameters
    ----------
    path : pathlib.Path
        Experiment configuration.

    Returns
    -------
    int
        The lock-in adapter's effective buffer_capacity in X/Y pairs.
    """
    config = load_experiment_config(path)
    lock_in = build_instruments(config.system).lock_in_amplifier
    assert lock_in is not None
    # Adapter construction performs no I/O, so no session is opened here.
    return lock_in.buffer_capacity


def test_driver_capacity_applies_without_configured_cap(tmp_path: Path) -> None:
    """An SR830 without max_record_samples still reports its 16383-pair limit."""
    text = (EXAMPLES / "virtual-experiment.toml").read_text(encoding="utf-8")
    base = (EXAMPLES / "experiment.toml").read_text(encoding="utf-8")
    base = base.replace("max_record_samples = 16383\n", "")
    assert "max_record_samples" not in base.split("[instruments.lock_in.settings]")[0]
    (tmp_path / "experiment.toml").write_text(base, encoding="utf-8")
    (tmp_path / "setup.toml").write_text(text, encoding="utf-8")
    for name in ("reference-si.csv", "reference-ge.csv"):
        (tmp_path / name).write_bytes((EXAMPLES / name).read_bytes())
    capacity = capacity_for(tmp_path / "setup.toml")
    assert capacity == 16383
    config = load_experiment_config(tmp_path / "setup.toml")
    result = check_form(
        config,
        devices=[Device("cell", 1, "A")],
        user_name="alice",
        experiment_id="run-1",
        values={"lock_in_amplifier.duration": 200.0},
        record_capacity=capacity,
    )
    assert result["fields"]["lock_in_amplifier.duration"]["errors"]


def test_configured_cap_below_hardware_is_the_limit(tmp_path: Path) -> None:
    """A smaller max_record_samples caps the effective capacity."""
    text = (EXAMPLES / "virtual-experiment.toml").read_text(encoding="utf-8")
    base = (EXAMPLES / "experiment.toml").read_text(encoding="utf-8")
    base = base.replace("max_record_samples = 16383\n", "max_record_samples = 1000\n")
    (tmp_path / "experiment.toml").write_text(base, encoding="utf-8")
    (tmp_path / "setup.toml").write_text(text, encoding="utf-8")
    for name in ("reference-si.csv", "reference-ge.csv"):
        (tmp_path / name).write_bytes((EXAMPLES / name).read_bytes())
    assert capacity_for(tmp_path / "setup.toml") == 1000
