"""Display formatting for values in base SI units."""

import math

_PREFIXES = (
    (1e9, "G"),
    (1e6, "M"),
    (1e3, "k"),
    (1.0, ""),
    (1e-3, "m"),
    (1e-6, "µ"),
    (1e-9, "n"),
    (1e-12, "p"),
    (1e-15, "f"),
)

# Units that take SI prefixes; others, such as nm or unitless counts, do not.
PREFIXED_UNITS = frozenset({"s", "Hz", "V", "A", "W"})


def format_value(value: object, unit: str = "") -> str:
    """Format a value for display, with an engineering prefix where it helps.

    Parameters
    ----------
    value : object
        Number, boolean, or None.
    unit : str, optional
        Base unit, such as s, Hz, A, or nm.

    Returns
    -------
    str
        For example "10 ms", "280 Hz", "1.5 nA", "550 nm", "on", or "—".
    """
    if value is None:
        return "—"
    if isinstance(value, bool):
        return "on" if value else "off"
    if not isinstance(value, (int, float)) or not math.isfinite(value):
        return str(value)
    if unit not in PREFIXED_UNITS or value == 0:
        number = f"{value:g}"
        return f"{number} {unit}".strip()
    magnitude = abs(value)
    for scale, prefix in _PREFIXES:
        if magnitude >= scale * 0.999999:
            return f"{value / scale:.4g} {prefix}{unit}"
    scale, prefix = _PREFIXES[-1]
    return f"{value / scale:.4g} {prefix}{unit}"


def field_label(field: dict) -> str:
    """Build an input label from a field description.

    Parameters
    ----------
    field : dict
        Field description from the server, with label and unit.

    Returns
    -------
    str
        Label with the unit in parentheses, when it has one.
    """
    unit = field.get("unit") or ""
    return f"{field['label']} ({unit})" if unit else str(field["label"])
