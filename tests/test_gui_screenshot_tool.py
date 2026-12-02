"""Tests of the GUI screenshot development tool that need no browser."""

import importlib.util
import sys
from pathlib import Path

import pytest

TOOL = Path(__file__).resolve().parents[1] / "tools" / "gui_screenshot.py"


@pytest.fixture(scope="module")
def tool():
    """Import the tool script as a module.

    Returns
    -------
    module
        tools/gui_screenshot.py.
    """
    spec = importlib.util.spec_from_file_location("gui_screenshot", TOOL)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules["gui_screenshot"] = module
    spec.loader.exec_module(module)
    return module


def test_browser_search_and_explicit_choice(tool, monkeypatch) -> None:
    """The first browser found on PATH is used unless one is named."""
    found = {"google-chrome": "/opt/chrome"}
    monkeypatch.setattr(tool.shutil, "which", found.get)
    assert tool.find_browser() == "/opt/chrome"
    with pytest.raises(FileNotFoundError):
        tool.find_browser("firefox")
    monkeypatch.setattr(tool.shutil, "which", lambda name: None)
    with pytest.raises(FileNotFoundError, match="--browser"):
        tool.find_browser()


def test_options(tool) -> None:
    """A source is required; demo scans and full-page capture are defaults."""
    parser = tool.parser()
    with pytest.raises(SystemExit):
        parser.parse_args([])
    arguments = parser.parse_args(["--demo"])
    assert arguments.scans and arguments.full_page and not arguments.sandbox
    arguments = parser.parse_args(
        ["--url", "http://127.0.0.1:8080", "--viewport-only", "--no-scans"]
    )
    assert arguments.url and not arguments.full_page and not arguments.scans


def test_free_ports_are_usable(tool) -> None:
    """free_port returns a valid port number."""
    assert 0 < tool.free_port() < 65536
