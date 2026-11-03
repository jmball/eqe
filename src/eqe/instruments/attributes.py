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
    """Describe one attribute with inclusive numeric bounds.

    Parameters
    ----------
    dtype : type
        Required Python value type; enum classes describe categorical values.
    unit : str or None, optional
        Physical unit used by both Python and configuration values.
    minimum, maximum : float or None, optional
        Inclusive finite bounds, or None for an unbounded end.
    choices : tuple[object, ...] or None, optional
        Exact supported values, or None if there is no discrete choice constraint.
    readable : bool, optional
        Whether a read handler exists. Current descriptors always provide one.
    writable : bool, optional
        Whether a write handler exists. Defaults to false.
    """

    dtype: type
    unit: str | None = None
    minimum: float | None = None
    maximum: float | None = None
    choices: tuple[object, ...] | None = None
    readable: bool = True
    writable: bool = False

    def __post_init__(self) -> None:
        """Reject non-finite or inverted bounds after dataclass initialization.

        Raises
        ------
        ValueError
            If either bound is non-finite or minimum exceeds maximum.
        """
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
        """Validate without coercion, except enum strings in configuration.

        Parameters
        ----------
        value : object
            Requested value in this attribute's documented unit.
        from_config : bool, optional
            Convert descriptive strings into enum members when true. Direct
            Python assignments require the enum member itself.

        Returns
        -------
        object
            Original value, or the converted enum member. Float attributes accept
            real numbers without changing their numeric type.

        Raises
        ------
        TypeError
            If the value has an incompatible type, including booleans for numbers.
        ValueError
            If a number is non-finite, outside bounds, or not a supported choice.
        """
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
    """Implement an instrument property with metadata and write validation.

    Adapter authors create these objects by putting @instrument_attribute above
    a getter method, in the same place they would normally put @property. They
    can add a write handler with @name.setter. Callers then read or assign the
    property normally, for example tia.gain or tia.gain = 1e6.

    This class is a Python descriptor: an object whose __get__ and __set__ methods
    handle reading and assigning an attribute on another object. Those methods
    let this property validate writes and expose metadata. Adapter authors
    normally use the decorator rather than constructing this class directly.
    """

    def __init__(
        self,
        getter: Callable[[Any], T],
        info: AttributeInfo,
        setter: Callable[[Any, T], None] | None = None,
        *,
        optional: bool = False,
    ):
        """Bind a getter, metadata, and an optional write handler.

        Parameters
        ----------
        getter : callable
            Function accepting an instrument instance and returning its value.
        info : AttributeInfo
            Metadata copied into each instrument's attribute mapping.
        setter : callable or None, optional
            Function accepting an instrument and validated value, or None for
            a read-only attribute. Use the public decorator and setter helper
            to keep access metadata consistent.
        optional : bool, optional
            Allow abstract accessors to declare an optional role property without
            requiring every subclass to implement it. Such declarations are not
            advertised on instances until their accessors are implemented.
        """
        self._getter = getter
        self.info = info
        self.writer = setter
        self.optional = optional
        self.name = getattr(getter, "__name__", "attribute")
        self.__doc__ = getter.__doc__

    @property
    def __isabstractmethod__(self) -> bool:
        """Tell Python whether an unimplemented property prevents construction.

        Returns
        -------
        bool
            Whether an accessor remains abstract and the declaration is mandatory.
            Optional declarations never prevent construction.
        """
        return self._has_abstract_accessor and not self.optional

    @property
    def _has_abstract_accessor(self) -> bool:
        """Check whether a getter or setter still declares an unimplemented operation.

        Returns
        -------
        bool
            Whether either accessor is marked abstract.
        """
        return bool(
            getattr(self._getter, "__isabstractmethod__", False)
            or getattr(self.writer, "__isabstractmethod__", False)
        )

    def getter(self, reader: Callable[[Any], T]) -> "InstrumentAttribute[T]":
        """Implement an inherited property while retaining its metadata.

        Parameters
        ----------
        reader : callable
            Concrete getter accepting an instrument and returning the value.

        Returns
        -------
        InstrumentAttribute
            New descriptor for use with @Role.property_name.getter. A concrete
            getter makes a read-only optional declaration available on instances.
        """
        return InstrumentAttribute(
            reader, self.info, self.writer, optional=self.optional
        )

    def setter(self, writer: Callable[[Any, T], None]) -> "InstrumentAttribute[T]":
        """Create a writable descriptor while preserving the getter and constraints.

        Parameters
        ----------
        writer : callable
            Function accepting an instrument instance and validated value.

        Returns
        -------
        InstrumentAttribute
            New descriptor with writable metadata, suitable for @name.setter.
        """
        return InstrumentAttribute(
            self._getter,
            replace(self.info, writable=True),
            writer,
            optional=self.optional,
        )

    @overload
    def __get__(
        self, instance: None, owner: type | None = None
    ) -> "InstrumentAttribute[T]": ...

    @overload
    def __get__(self, instance: Any, owner: type | None = None) -> T: ...

    def __get__(self, instance: Any, owner: type | None = None) -> Any:
        """Read a supported attribute, or expose the descriptor on class access.

        Parameters
        ----------
        instance : Instrument or None
            Instrument to read, or None when accessed through the class.
        owner : type or None, optional
            Owning class supplied by Python's descriptor protocol.

        Returns
        -------
        object
            Getter result for an instance, or this descriptor for class access.

        Raises
        ------
        AttributeError
            If the property is an unimplemented optional declaration or was
            removed from this instance's capabilities after discovery.
        """
        if instance is None:
            return self
        if self.name not in instance.attributes:
            raise AttributeError(f"{instance.name}.{self.name} is unsupported")
        return self._getter(instance)

    def __set__(self, instance: Any, value: T) -> None:
        """Validate a value before invoking the instrument's write handler.

        Parameters
        ----------
        instance : Instrument
            Target instrument whose current metadata supplies validation limits.
        value : object
            Requested value in the attribute's documented unit.

        Raises
        ------
        AttributeError
            If the attribute is unsupported or read-only.
        TypeError
            If the requested value has an incompatible type.
        ValueError
            If the value violates bounds, finite-number, or choice constraints.
        """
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
    optional: bool = False,
) -> Callable[[Callable[[Any], T]], InstrumentAttribute[T]]:
    """Decorate a getter to make an instrument property with validation metadata.

    Write @instrument_attribute(float, unit="V/A") above a getter method in an
    adapter class. This replaces @property. Add @gain.setter, for example, to
    make a property named gain writable. Normal property reads and assignments
    then invoke the getter or validated setter.

    Parameters
    ----------
    dtype : type
        Python value type or enum class accepted by the attribute.
    unit : str or None, optional
        Physical unit shared by Python values and configuration.
    minimum, maximum : float or None, optional
        Inclusive numeric bounds; None leaves that end unbounded.
    choices : tuple[object, ...] or None, optional
        Exact supported values, when the setting has discrete choices.
    optional : bool, optional
        If true, abstract accessors declare an optional role property. Inherited
        unimplemented declarations are absent from instance metadata and reject
        reads and writes. Concrete implementations are discovered normally.
        Defaults to false, so abstract accessors remain mandatory.

    Returns
    -------
    callable
        Decorator that wraps a getter in an InstrumentAttribute descriptor.
    """
    info = AttributeInfo(dtype, unit, minimum, maximum, choices)
    return lambda getter: InstrumentAttribute(getter, info, optional=optional)


def discover_attributes(cls: type) -> Mapping[str, AttributeInfo]:
    """Discover descriptors, honoring inheritance without evaluating getters.

    Parameters
    ----------
    cls : type
        Instrument class whose method resolution order should be inspected.

    Returns
    -------
    Mapping[str, AttributeInfo]
        Read-only mapping of implemented attributes, respecting subclass overrides
        and excluding unimplemented optional declarations.
    """
    attributes: dict[str, AttributeInfo] = {}
    for base in reversed(cls.__mro__):
        for name, member in vars(base).items():
            attributes.pop(name, None)
            if isinstance(member, InstrumentAttribute) and not (
                member.optional and member._has_abstract_accessor
            ):
                attributes[name] = member.info
    return MappingProxyType(attributes)
