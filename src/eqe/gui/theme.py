"""Colours, typography, and component styling for the control page.

The palette favours calm neutrals so that state colours stand out: blue for
action and progress, green for success, amber for attention, and red only for
Stop, failures, and lost connections. Every style has a dark variant, because
optical labs are often dim; the page follows the operating system's light or
dark preference unless the user chooses one.
"""

from nicegui import ui

COLORS = {
    "primary": "#2563eb",
    "secondary": "#475569",
    "accent": "#7c3aed",
    "positive": "#16a34a",
    "negative": "#dc2626",
    "warning": "#d97706",
    "info": "#0284c7",
    "dark": "#161b22",
    "dark_page": "#0d1117",
}

SERIES_COLORS = ("#2563eb", "#16a34a")
"""Line colours for the current and EQE plots."""

CSS = """
:root {
  --eqe-bg: #f4f6f9;
  --eqe-surface: #ffffff;
  --eqe-border: rgba(15, 23, 42, 0.10);
  --eqe-muted: #64748b;
  --eqe-text: #0f172a;
  --eqe-subtle: #f1f5f9;
}
.body--dark {
  --eqe-bg: #0d1117;
  --eqe-surface: #161b22;
  --eqe-border: rgba(240, 246, 252, 0.10);
  --eqe-muted: #8b949e;
  --eqe-text: #e6edf3;
  --eqe-subtle: #1c2330;
}
body {
  font-family: Inter, "Segoe UI", system-ui, -apple-system, Roboto, sans-serif;
  background: var(--eqe-bg);
  color: var(--eqe-text);
}
.nicegui-content { padding: 0; }
.eqe-header {
  background: var(--eqe-surface) !important;
  color: var(--eqe-text) !important;
  border-bottom: 1px solid var(--eqe-border);
}
.eqe-shell { height: calc(100vh - 64px); width: 100%; }
.eqe-sidebar {
  width: 440px; min-width: 440px; height: 100%;
  background: var(--eqe-surface);
  border-right: 1px solid var(--eqe-border);
  display: flex; flex-direction: column;
}
.eqe-sidebar .q-tab-panels { flex: 1 1 auto; min-height: 0; background: transparent; }
.eqe-sidebar .q-panel, .eqe-sidebar .q-tab-panel { padding: 0; height: 100%; }
.eqe-sidebar .q-scrollarea__content { width: 100%; }
.eqe-sidebar .q-tab { min-height: 48px; }
.eqe-main { flex: 1 1 auto; height: 100%; overflow-y: auto; padding: 20px 24px; }
.eqe-card {
  background: var(--eqe-surface);
  border: 1px solid var(--eqe-border);
  border-radius: 12px;
  box-shadow: 0 1px 2px rgba(15, 23, 42, 0.04);
}
.eqe-section {
  border: 1px solid var(--eqe-border);
  border-radius: 10px;
  background: var(--eqe-surface);
}
.eqe-overline {
  font-size: 11px; font-weight: 600; letter-spacing: 0.08em;
  text-transform: uppercase; color: var(--eqe-muted);
}
.eqe-muted { color: var(--eqe-muted); }
.eqe-mono { font-family: ui-monospace, "SF Mono", Menlo, Consolas, monospace; font-size: 12px; }
.eqe-footer { border-top: 1px solid var(--eqe-border); background: var(--eqe-surface); }
.eqe-metric { background: var(--eqe-subtle); border-radius: 10px; padding: 10px 14px; min-width: 0; }
.eqe-metric-label { font-size: 12px; color: var(--eqe-muted); }
.eqe-metric-value {
  font-size: 22px; font-weight: 600; line-height: 1.3;
  font-variant-numeric: tabular-nums; white-space: nowrap;
}
.eqe-pill {
  display: inline-flex; align-items: center; gap: 6px;
  padding: 4px 12px; border-radius: 999px; font-size: 13px; font-weight: 600;
  white-space: nowrap;
}
.eqe-pill-idle { background: var(--eqe-subtle); color: var(--eqe-muted); }
.eqe-pill-busy { background: rgba(37, 99, 235, 0.12); color: #2563eb; }
.eqe-pill-stopping { background: rgba(217, 119, 6, 0.14); color: #b45309; }
.eqe-pill-offline { background: rgba(220, 38, 38, 0.12); color: #dc2626; }
.body--dark .eqe-pill-busy { color: #79a6ff; }
.body--dark .eqe-pill-stopping { color: #f0b45a; }
.body--dark .eqe-pill-offline { color: #ff7b72; }
.eqe-dot { width: 8px; height: 8px; border-radius: 50%; display: inline-block; }
.eqe-banner { border-radius: 10px; padding: 12px 16px; }
.eqe-banner-negative {
  background: rgba(220, 38, 38, 0.10); border: 1px solid rgba(220, 38, 38, 0.35);
}
.eqe-banner-warning {
  background: rgba(217, 119, 6, 0.10); border: 1px solid rgba(217, 119, 6, 0.35);
}
.eqe-empty { padding: 48px 24px; text-align: center; }
.eqe-changed-dot { width: 6px; height: 6px; border-radius: 50%; background: #2563eb; }
.eqe-expansion .q-item { min-height: 52px; padding: 8px 12px 8px 16px; }
.eqe-expansion .q-item__section--avatar { min-width: 28px; padding-right: 8px; }
.eqe-expansion .q-item__section--main { min-width: 0; }
.eqe-expansion .q-item__label--caption {
  white-space: nowrap; overflow: hidden; text-overflow: ellipsis;
}
.q-field--outlined .q-field__control { border-radius: 8px; }
.eqe-device-toggle, .eqe-scale {
  border: 1px solid var(--eqe-border); border-radius: 8px; overflow: hidden;
}
.eqe-device-toggle .q-btn { min-width: 0; padding: 0 4px; font-weight: 600; }
.eqe-scale .q-btn { padding: 2px 12px; font-size: 13px; }
.q-btn { text-transform: none; letter-spacing: 0; font-weight: 600; border-radius: 8px; }
.eqe-stop { min-width: 120px; height: 40px; font-size: 15px; }
.eqe-start { height: 48px; font-size: 16px; }
@media (max-width: 1280px) {
  .eqe-sidebar { width: 380px; min-width: 380px; }
  .eqe-main { padding: 16px; }
}
@media (max-width: 820px) {
  .eqe-shell { flex-direction: column; height: auto; }
  .eqe-sidebar {
    width: 100%; min-width: 0; height: 75vh; border-right: none;
    border-bottom: 1px solid var(--eqe-border);
  }
  .eqe-main { height: auto; width: 100%; overflow: visible; }
}
"""


def apply_theme() -> None:
    """Apply the palette and styles to the current page."""
    ui.colors(**COLORS)
    ui.add_css(CSS)
