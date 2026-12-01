"""Observe real native drivers in adapter tests without replacing their behavior.

Adapter tests run the installed drivers' own virtual instruments. These helpers
only record what an adapter asked a driver to do; every recorded operation still
runs through the driver's code, so tests never restate driver rules.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable
from typing import Any

# Depth of recorded driver operations in progress. Operations a driver performs
# internally while running a recorded one (such as its own error checks) are not
# recorded, so histories show only what the adapter itself asked for.
_depth = 0


def _run(operation: Callable[[], Any], record: Callable[[], None]) -> Any:
    """Run a driver operation, recording it only when not nested in another.

    Parameters
    ----------
    operation : callable
        The real driver operation.
    record : callable
        Appends this operation to its history.

    Returns
    -------
    object
        The operation's result.
    """
    global _depth
    outermost = _depth == 0
    _depth += 1
    try:
        result = operation()
    finally:
        _depth -= 1
    if outermost:
        record()
    return result


def spy_writes(
    driver: Any,
    names: Iterable[str],
    history: list[tuple[object, ...]] | None = None,
    *,
    prefix: str = "",
) -> list[tuple[object, ...]]:
    """Record assignments to selected driver properties, in order.

    The driver's class is replaced by a subclass whose __setattr__ delegates to
    the real property setter and then records the assignment. A rejected
    assignment, or one the driver makes internally during another recorded
    operation, is not recorded.

    Parameters
    ----------
    driver : object
        Native driver (or driver-owned view) to observe; modified in place.
    names : iterable of str
        Property names whose assignments are recorded.
    history : list or None, optional
        Shared history to append to, so several objects record one sequence.
        Default None starts a new list.
    prefix : str, optional
        Text prepended to recorded names, such as "ch1." for a channel view.

    Returns
    -------
    list of tuple
        Live (prefix + name, value) history.
    """
    watched = frozenset(names)
    records: list[tuple[object, ...]] = [] if history is None else history
    base = type(driver)

    def __setattr__(self: Any, name: str, value: object) -> None:
        """Delegate an assignment to the driver, recording watched names.

        Parameters
        ----------
        name : str
            Attribute being assigned.
        value : object
            Assigned value.
        """
        if name not in watched:
            base.__setattr__(self, name, value)
            return
        _run(
            lambda: base.__setattr__(self, name, value),
            lambda: records.append((prefix + name, value)),
        )

    driver.__class__ = type(base.__name__, (base,), {"__setattr__": __setattr__})
    return records


def spy_calls(
    driver: Any,
    names: Iterable[str],
    history: list[tuple[object, ...]] | None = None,
    *,
    prefix: str = "",
) -> list[tuple[object, ...]]:
    """Record calls to selected driver methods while still running them.

    Parameters
    ----------
    driver : object
        Native driver whose bound methods are wrapped on the instance.
    names : iterable of str
        Method names to record.
    history : list or None, optional
        Shared history to append to. Default None starts a new list.
    prefix : str, optional
        Text prepended to recorded names.

    Returns
    -------
    list of tuple
        Live (prefix + name, *args) history, appended after each call returns;
        keyword arguments, when present, follow as a final dict.
        Calls made internally during another recorded operation are omitted.
    """
    records: list[tuple[object, ...]] = [] if history is None else history
    for name in names:
        method = getattr(driver, name)

        def wrapper(
            *args: Any, _method: Any = method, _name: str = name, **kwargs: Any
        ) -> Any:
            """Run the real method, then record the call.

            Parameters
            ----------
            *args, **kwargs : object
                Arguments forwarded unchanged.

            Returns
            -------
            object
                The real method's result.
            """
            entry = (prefix + _name, *args, *((kwargs,) if kwargs else ()))
            return _run(lambda: _method(*args, **kwargs), lambda: records.append(entry))

        object.__setattr__(driver, name, wrapper)
    return records
