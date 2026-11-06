"""Register installed GitHub drivers explicitly without importing or connecting them."""

from collections.abc import Callable, Mapping
from importlib import import_module
from typing import Any, cast

from ..config import Mode, validate_fields
from ..factories import Registries
from ..filters import positive_number
from .common import DriverResource
from .dp800 import DP800LEDDriver
from .keithley2400 import Keithley2400Converter
from .mc2000b import MC2000BChopper
from .sp2150 import SP2150Monochromator
from .sr830 import SR830LockInAmplifier


class SP2150Resource(DriverResource):
    """Identify a shared Acton SP-2150 connection for factory resource checks."""


class SR830Resource(DriverResource):
    """Identify a shared SRS SR830 connection for factory resource checks."""


class DP800Resource(DriverResource):
    """Identify a shared Rigol DP800 connection for factory resource checks."""


class MC2000BResource(DriverResource):
    """Identify a shared Thorlabs MC2000B connection for factory resource checks."""


class Keithley2400Resource(DriverResource):
    """Identify a shared Keithley 2400 connection for factory resource checks."""


def _connection(properties: Mapping[str, object]) -> dict[str, Any]:
    """Validate connection fields without importing an optional hardware package.

    Parameters
    ----------
    properties : mapping
        Required resource_name and optional connect_options table.

    Returns
    -------
    dict
        Constructor arguments with a copied connection-options table.
    """
    validate_fields(properties, {"resource_name": str}, {"connect_options": dict})
    if not str(properties["resource_name"]).strip():
        raise ValueError("resource_name must be nonempty")
    options = dict(cast(Mapping[str, Any], properties.get("connect_options", {})))
    if "resource_name" in options:
        raise ValueError("connect_options must not override resource_name")
    return {"resource_name": properties["resource_name"], "connect_options": options}


def _properties(
    required: Mapping[str, type], optional: Mapping[str, type]
) -> Callable[[Mapping[str, object]], dict[str, Any]]:
    """Build a strict validator for adapter construction fields.

    Parameters
    ----------
    required, optional : mapping
        Accepted field names and Python types, excluding unknown keys.

    Returns
    -------
    callable
        Validator returning ordinary copied construction arguments.
    """

    def validate(properties: Mapping[str, object]) -> dict[str, Any]:
        """Check construction properties and normalize TOML threshold lists.

        Parameters
        ----------
        properties : mapping
            Installation parameters supplied by configuration.

        Returns
        -------
        dict
            Validated constructor keyword arguments.
        """
        result: dict[str, Any] = dict(properties)
        for key, expected in {**required, **optional}.items():
            if key in result and expected is float:
                result[key] = positive_number(result[key], key)
        validate_fields(result, required, optional)
        for key in ("grating_thresholds", "filter_thresholds"):
            if key in result:
                result[key] = tuple(result[key])
        return result

    return validate


def _resource_factory(
    resource_type: type[DriverResource],
    module: str,
    symbol: str,
    reset: str | None = None,
    complete: str | None = None,
) -> Callable[[dict[str, Any]], DriverResource]:
    """Prepare a resource constructor whose native dependency loads on connect.

    Parameters
    ----------
    resource_type : type
        Concrete connection identity used by the role factory.
    module, symbol : str
        Installed driver module and public constructor name.
    reset, complete : str or None, optional
        Native explicit reset and completion method names.

    Returns
    -------
    callable
        Resource constructor requiring no hardware dependency at construction.
    """

    def create(properties: dict[str, Any]) -> DriverResource:
        """Construct a disconnected resource from validated connection properties.

        Parameters
        ----------
        properties : dict
            VISA address and connection keyword arguments.

        Returns
        -------
        DriverResource
            Shared connection with deferred native import and construction.
        """

        def driver_factory() -> Any:
            """Load and construct the installed driver only when connecting.

            Returns
            -------
            object
                Disconnected native driver instance.
            """
            try:
                constructor = getattr(import_module(module), symbol)
            except ImportError as error:
                raise ImportError(
                    f"Install eqe[hardware] to use {module}: {error}"
                ) from error
            return constructor()

        return resource_type(
            **properties,
            driver_factory=driver_factory,
            reset_method=reset,
            completion_method=complete,
        )

    return create


def register_drivers(registries: Registries) -> None:
    """Register the five hardware resources and their role adapters explicitly.

    No optional driver package is imported here. Configuration uses the same
    identifier for a physical resource and its corresponding role adapter.
    Reset is explicit and supported only where a completion barrier is known.

    Parameters
    ----------
    registries : Registries
        Registry collection to populate; duplicate identifiers raise ValueError.
    """
    resources = (
        ("acton_sp2150", SP2150Resource, "sp2150", "sp2150", None, None),
        ("srs_sr830", SR830Resource, "sr830", "SR830", "reset", "wait_until_ready"),
        ("rigol_dp800", DP800Resource, "dp800", "DP800", "reset", "get_opc"),
        (
            "thorlabs_mc2000b",
            MC2000BResource,
            "thorlabs_mc2000b",
            "MC2000B",
            None,
            None,
        ),
        (
            "keithley_2400",
            Keithley2400Resource,
            "keithley2400",
            "keithley2400",
            "reset",
            "wait_complete",
        ),
    )
    for name, resource_type, module, symbol, reset, complete in resources:
        registries.resources.register(
            name,
            validate=_connection,
            create=_resource_factory(resource_type, module, symbol, reset, complete),
        )
    registries.monochromator.register(
        "acton_sp2150",
        mode=Mode.HARDWARE,
        resource_type=SP2150Resource,
        validate=_properties(
            {}, {"grating_thresholds": list, "filter_thresholds": list}
        ),
        create=lambda name, mode, properties, resource: SP2150Monochromator(
            name, cast(DriverResource, resource), mode=mode, **properties
        ),
    )
    registries.lock_in_amplifier.register(
        "srs_sr830",
        mode=Mode.HARDWARE,
        resource_type=SR830Resource,
        validate=_properties({}, {"max_record_samples": int}),
        create=lambda name, mode, properties, resource: SR830LockInAmplifier(
            name, cast(DriverResource, resource), mode=mode, **properties
        ),
    )
    registries.led_drivers.register(
        "rigol_dp800",
        mode=Mode.HARDWARE,
        resource_type=DP800Resource,
        validate=_properties({"channel": int}, {}),
        channel=lambda properties: properties["channel"],
        create=lambda name, mode, properties, resource: DP800LEDDriver(
            name, cast(DriverResource, resource), mode=mode, **properties
        ),
    )
    registries.current_to_voltage_converter.register(
        "keithley_2400",
        mode=Mode.HARDWARE,
        resource_type=Keithley2400Resource,
        validate=_properties(
            {"shunt_resistance": float, "current_compliance": float}, {}
        ),
        create=lambda name, mode, properties, resource: Keithley2400Converter(
            name, cast(DriverResource, resource), mode=mode, **properties
        ),
    )
    registries.chopper.register(
        "thorlabs_mc2000b",
        mode=Mode.HARDWARE,
        resource_type=MC2000BResource,
        validate=_properties(
            {"optical_frequency_ratio": float},
            {
                "expected_blade": int,
                "expected_reference": int,
                "expected_reference_output": int,
            },
        ),
        create=lambda name, mode, properties, resource: MC2000BChopper(
            name, cast(DriverResource, resource), mode=mode, **properties
        ),
    )
