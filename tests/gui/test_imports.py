"""The GUI talks to the server only over HTTP and WebSockets."""

import ast
from pathlib import Path

GUI = Path(__file__).resolve().parents[2] / "src" / "eqe" / "gui"
FORBIDDEN = ("eqe.experiment", "eqe.instruments", "eqe.server")


def imported_modules(path: Path) -> set[str]:
    """List the absolute module names a source file imports.

    Parameters
    ----------
    path : pathlib.Path
        Python source file in eqe.gui.

    Returns
    -------
    set of str
        Imported modules, with relative imports resolved against eqe.gui.
    """
    modules = set()
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.Import):
            modules.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            if node.level:
                base = ["eqe", "gui"][: 2 - (node.level - 1)]
                name = ".".join([*base, node.module] if node.module else base)
            else:
                name = node.module or ""
            modules.add(name)
    return modules


def test_gui_never_imports_the_library_or_server() -> None:
    """No GUI module imports experiment, instrument, or server code."""
    files = sorted(GUI.glob("*.py"))
    assert files
    for path in files:
        bad = {
            module for module in imported_modules(path) if module.startswith(FORBIDDEN)
        }
        assert not bad, f"{path.name} imports {sorted(bad)}"
