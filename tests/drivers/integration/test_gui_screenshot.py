"""Run the screenshot tool against the virtual setup when a browser exists."""

import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[3]
BROWSERS = ("chromium", "chromium-browser", "google-chrome", "google-chrome-stable")


@pytest.mark.skipif(
    not any(shutil.which(name) for name in BROWSERS),
    reason="no Chromium-based browser installed",
)
def test_demo_screenshot_renders_the_page(tmp_path: Path) -> None:
    """The demo serves the GUI, which renders connected with Stop disabled."""
    output = tmp_path / "gui.png"
    result = subprocess.run(
        [
            sys.executable,
            str(ROOT / "tools" / "gui_screenshot.py"),
            "--demo",
            "--no-scans",
            "--wait",
            "4",
            "--output",
            str(output),
            "--eval",
            "['Connected', 'Idle'].filter(t => document.body.innerText.includes(t))"
            ".join(',') + '|' + [...document.querySelectorAll('button')]"
            ".find(b => /stop/i.test(b.innerText)).disabled",
        ],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=180,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert output.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"
    assert result.stdout.strip().splitlines()[-1] == "Connected,Idle|true"
