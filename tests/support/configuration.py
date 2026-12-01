"""Repository-owned installation configurations for assembly tests."""

from eqe.instruments.config import SystemConfig, parse_config


def hardware_config() -> SystemConfig:
    """Return a fresh parsed physical-instrument installation fixture.

    Returns
    -------
    SystemConfig
        Five shared resources and five instruments including one LED channel,
        three reset-enabled resources, and the four singular physical roles.
    """
    return parse_config(
        {
            "resources": {
                "monochromator": {
                    "driver": "acton_sp2150",
                    "properties": {"resource_name": "ASRL1::INSTR"},
                },
                "lock_in": {
                    "driver": "srs_sr830",
                    "reset": True,
                    "properties": {"resource_name": "GPIB0::8::INSTR"},
                },
                "led_supply": {
                    "driver": "rigol_dp800",
                    "reset": True,
                    "properties": {
                        "resource_name": "TCPIP0::led-supply.example::INSTR"
                    },
                },
                "chopper": {
                    "driver": "thorlabs_mc2000b",
                    "properties": {"resource_name": "ASRL2::INSTR"},
                },
                "bias_source": {
                    "driver": "keithley_2400",
                    "reset": True,
                    "properties": {"resource_name": "GPIB0::24::INSTR"},
                },
            },
            "instruments": {
                "monochromator": {
                    "mode": "hardware",
                    "resource": "monochromator",
                    "properties": {
                        "grating_thresholds": [],
                        "filter_thresholds": [370.0, 640.0, 715.0, 765.0],
                    },
                },
                "lock_in": {
                    "mode": "hardware",
                    "resource": "lock_in",
                    "properties": {"max_record_samples": 16383},
                },
                "bias_light": {
                    "mode": "hardware",
                    "resource": "led_supply",
                    "properties": {"channel": 1},
                },
                "converter": {
                    "mode": "hardware",
                    "resource": "bias_source",
                    "properties": {
                        "shunt_resistance": 1000.0,
                    },
                },
                "chopper": {"mode": "hardware", "resource": "chopper"},
            },
        }
    )


def selector_config() -> SystemConfig:
    """Return a fresh parsed two-slot Snaith selector installation fixture.

    Returns
    -------
    SystemConfig
        A selector at a placeholder host, with A/B mounted slot keys and
        relative devices 1/2 mapped to corresponding physical mux slots/pixels.
    """
    return parse_config(
        {
            "resources": {
                "device_selector": {
                    "driver": "snaith_mux",
                    "properties": {
                        "host": "placeholder.example",
                        "port": 23,
                        "timeout": 5.0,
                        "max_response_bytes": 2048,
                    },
                }
            },
            "instruments": {
                "device_selector": {
                    "mode": "hardware",
                    "resource": "device_selector",
                    "properties": {
                        "mapping": {
                            "A": {1: ["A", 1], 2: ["A", 2]},
                            "B": {1: ["B", 1], 2: ["B", 2]},
                        }
                    },
                }
            },
        }
    )
