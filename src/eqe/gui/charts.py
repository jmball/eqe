"""Line charts of measured current and EQE against wavelength."""

from typing import Any

from nicegui import ui

from .theme import SERIES_COLORS

# Format a number with an engineering prefix, as format.format_value does.
_ENGINEERING = """
const eng = (value, unit) => {
  if (value === null || value === undefined || !isFinite(value)) { return '—'; }
  if (value === 0) { return '0 ' + unit; }
  const steps = [[1e9, 'G'], [1e6, 'M'], [1e3, 'k'], [1, ''], [1e-3, 'm'],
                 [1e-6, 'µ'], [1e-9, 'n'], [1e-12, 'p'], [1e-15, 'f']];
  const size = Math.abs(value);
  for (const [scale, prefix] of steps) {
    if (size >= scale * 0.999999) {
      return +(value / scale).toPrecision(4) + ' ' + prefix + unit;
    }
  }
  return +(value / 1e-15).toPrecision(4) + ' f' + unit;
};
"""

AXIS_COLOR = "#8b949e"
GRID_COLOR = "rgba(139, 148, 158, 0.18)"


def _axis_formatter(unit: str) -> str:
    """Return JavaScript formatting y-axis labels in engineering units.

    Parameters
    ----------
    unit : str
        Unit, such as A; empty for plain numbers.

    Returns
    -------
    str
        Function source for ECharts.
    """
    if not unit or unit == "%":
        return "value => +value.toPrecision(4) + ''"
    return f"value => {{ {_ENGINEERING} return eng(value, '{unit}'); }}"


def _tooltip_formatter(label: str, unit: str) -> str:
    """Return JavaScript formatting the hover tooltip.

    Parameters
    ----------
    label : str
        Quantity name.
    unit : str
        Unit of the y values.

    Returns
    -------
    str
        Function source for ECharts.
    """
    if unit == "%":
        value = "(+p.value[1].toPrecision(4)) + ' %'"
    else:
        value = f"eng(p.value[1], '{unit}')"
    return (
        f"params => {{ {_ENGINEERING} const p = params[0]; "
        f"return '<b>' + (+p.value[0].toFixed(2)) + ' nm</b><br>' + p.marker + "
        f"'{label} ' + {value}; }}"
    )


def line_chart(label: str, unit: str, color_index: int) -> ui.echart:
    """Create an empty, styled line chart of a quantity against wavelength.

    Parameters
    ----------
    label : str
        Quantity name, such as Current.
    unit : str
        Unit of the quantity, such as A or %.
    color_index : int
        Index into SERIES_COLORS.

    Returns
    -------
    nicegui.ui.echart
        Chart with zoom, image export, and engineering-unit labels.
    """
    axis_style: dict[str, Any] = {
        "axisLine": {"lineStyle": {"color": AXIS_COLOR}},
        "axisLabel": {"color": AXIS_COLOR},
        "splitLine": {"lineStyle": {"color": GRID_COLOR}},
        "nameTextStyle": {"color": AXIS_COLOR},
    }
    return ui.echart(
        {
            "animation": False,
            "backgroundColor": "transparent",
            "grid": {"left": 64, "right": 20, "top": 44, "bottom": 52},
            "tooltip": {
                "trigger": "axis",
                ":formatter": _tooltip_formatter(label, unit),
            },
            "toolbox": {
                "right": 4,
                "top": 0,
                "itemSize": 14,
                "itemGap": 10,
                "iconStyle": {"borderColor": AXIS_COLOR},
                "feature": {
                    "dataZoom": {
                        "yAxisIndex": "none",
                        "title": {"zoom": "Zoom", "back": "Undo zoom"},
                    },
                    "restore": {"title": "Reset"},
                    "saveAsImage": {"title": "Save as PNG", "name": label.lower()},
                },
            },
            "xAxis": {
                "type": "value",
                "name": "Wavelength (nm)",
                "nameLocation": "middle",
                "nameGap": 32,
                **axis_style,
                "axisLabel": {"color": AXIS_COLOR, "hideOverlap": True},
            },
            "yAxis": {
                "type": "value",
                "name": f"{label} ({unit})" if unit else label,
                "nameLocation": "end",
                "scale": True,
                **axis_style,
                "axisLabel": {
                    "color": AXIS_COLOR,
                    ":formatter": _axis_formatter(unit),
                },
            },
            "series": [
                {
                    "type": "line",
                    "data": [],
                    "showSymbol": True,
                    "symbolSize": 5,
                    "lineStyle": {"width": 2},
                    "color": SERIES_COLORS[color_index],
                    "areaStyle": {"opacity": 0.06},
                }
            ],
        }
    ).classes("w-full h-72")
