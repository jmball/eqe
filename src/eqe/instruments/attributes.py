"""Property-like instrument attributes with discoverable, per-instance metadata."""

from collections.abc import Callable, Mapping
from dataclasses import dataclass, replace
from enum import Enum
from math import isfinite
from numbers import Real
from types import MappingProxyType
from typing import Any, Generic, TypeVar, overload

T = TypeVar("T")


@dataclass(frozen=True)
class AttributeInfo:
    """Description of one attribute; numeric bounds are inclusive."""

    dtype: type
    unit: str | None = None
    minimum: float | None = None
    maximum: float | None = None
    choices: tuple[object, ...] | None = None
    readable: bool = True
    writable: bool = False
    requires_connection: bool = False

    def __post_init__(self) -> None:
        for bound in (self.minimum, self.maximum):
            if bound is not None and not isfinite(bound):
                raise ValueError("Attribute bounds must be finite")
        if (
            self.minimum is not None
            and self.maximum is not None
            and self.minimum > self.maximum
        ):
            raise ValueError("Attribute minimum exceeds maximum")

    def validate(self, value: object, *, from_config: bool = False) -> Any:
        """Validate without coercion, except enum strings in configuration."""
        if from_config and issubclass(self.dtype, Enum) and isinstance(value, str):
            try:
                value = self.dtype(value)
            except ValueError:
                raise ValueError(
                    f"Expected one of {[member.value for member in self.dtype]}"
                ) from None
        if self.dtype is float:
            valid = isinstance(value, Real) and not isinstance(value, bool)
        elif self.dtype is int:
            valid = isinstance(value, int) and not isinstance(value, bool)
        else:
            valid = isinstance(value, self.dtype)
        if not valid:
            raise TypeError(
                f"Expected {self.dtype.__name__}, got {type(value).__name__}"
            )
        if isinstance(value, Real):
            if not isfinite(value):
                raise ValueError("Expected a finite number")
            if self.minimum is not None and value < self.minimum:
                raise ValueError(f"Expected value >= {self.minimum}")
            if self.maximum is not None and float(value) > self.maximum:
                raise ValueError(f"Expected value <= {self.maximum}")
        if self.choices is not None and value not in self.choices:
            raise ValueError(f"Expected one of {self.choices!r}")
        return value


class InstrumentAttribute(Generic[T]):
    """Descriptor; use :func:`instrument_attribute` to declare it."""

    def __init__(
        self,
        getter: Callable[[Any], T],
        info: AttributeInfo,
        setter: Callable[[Any, T], None] | None = None,
    ):
        self.getter = getter
        self.info = info
        self.writer = setter
        self.name = getattr(getter, "__name__", "attribute")
        self.__doc__ = getter.__doc__

    @property
    def __isabstractmethod__(self) -> bool:
        return bool(getattr(self.getter, "__isabstractmethod__", False))

    def setter(self, writer: Callable[[Any, T], None]) -> "InstrumentAttribute[T]":
        return InstrumentAttribute(
            self.getter, replace(self.info, writable=True), writer
        )

    @overload
    def __get__(
        self, instance: None, owner: type | None = None
    ) -> "InstrumentAttribute[T]": ...

    @overload
    def __get__(self, instance: Any, owner: type | None = None) -> T: ...

    def __get__(self, instance: Any, owner: type | None = None) -> Any:
        if instance is None:
            return self
        if self.name not in instance.attributes:
            raise AttributeError(f"{instance.name}.{self.name} is unsupported")
        return self.getter(instance)

    def __set__(self, instance: Any, value: T) -> None:
        if self.name not in instance.attributes:
            raise AttributeError(f"{instance.name}.{self.name} is unsupported")
        if self.writer is None:
            raise AttributeError(f"{instance.name}.{self.name} is read-only")
        info = instance.attributes[self.name]
        try:
            checked = info.validate(value)
        except (TypeError, ValueError) as error:
            raise type(error)(f"{instance.name}.{self.name}: {error}") from error
        self.writer(instance, checked)


def instrument_attribute(
    dtype: type[T],
    *,
    unit: str | None = None,
    minimum: float | None = None,
    maximum: float | None = None,
    choices: tuple[object, ...] | None = None,
    requires_connection: bool = False,
) -> Callable[[Callable[[Any], T]], InstrumentAttribute[T]]:
    """Declare metadata alongside a getter and optional ``@name.setter``."""
    info = AttributeInfo(
        dtype,
        unit,
        minimum,
        maximum,
        choices,
        requires_connection=requires_connection,
    )
    return lambda getter: InstrumentAttribute(getter, info)


def discover_attributes(cls: type) -> Mapping[str, AttributeInfo]:
    """Honor inheritance and ordinary overrides without evaluating getters."""
    attributes: dict[str, AttributeInfo] = {}
    for base in reversed(cls.__mro__):
        for name, member in vars(base).items():
            attributes.pop(name, None)
            if isinstance(member, InstrumentAttribute):
                attributes[name] = member.info
    return MappingProxyType(attributes)
