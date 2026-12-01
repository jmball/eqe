"""Run every documented example CLI command against the virtual configuration.

Documentation states commands that operators copy. Running them keeps the
documented syntax, such as the --device slot form, consistent with the CLI.
"""

import re
import shlex
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
CLI = "examples/experiment_cli.py"
VIRTUAL_CONFIG = "examples/virtual-experiment.toml"
DOCUMENTS = (ROOT / "README.md", *sorted((ROOT / "docs").glob("*.md")))
EXAMPLE_FILES = (
    "virtual-experiment.toml",
    "experiment.toml",
    "reference-si.csv",
    "reference-ge.csv",
)


def documented_commands() -> list[tuple[str, list[str]]]:
    """Collect example CLI commands from fenced shell blocks, in document order.

    Returns
    -------
    list of tuple
        Location label and command words for each command line that runs the
        example CLI. Backslash continuations are joined first.
    """
    commands = []
    for document in DOCUMENTS:
        text = document.read_text(encoding="utf-8")
        for block in re.findall(r"```(?:sh|bash|shell)\n(.*?)```", text, re.DOTALL):
            for line in block.replace("\\\n", " ").splitlines():
                if CLI in line:
                    label = f"{document.relative_to(ROOT)}: {line.strip()}"
                    commands.append((label, shlex.split(line)))
    return commands


class DocumentedCommandTests:
    """Execute documented commands in an isolated copy of the virtual setup."""

    def test_documented_commands_run(self, subtests) -> None:
        """Every documented CLI command succeeds with the virtual configuration."""
        commands = documented_commands()
        assert commands, "no documented CLI commands were found"
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            for name in EXAMPLE_FILES:
                shutil.copy2(ROOT / "examples" / name, directory / name)
            config = directory / "virtual-experiment.toml"
            for label, words in commands:
                with subtests.test(command=label):
                    assert VIRTUAL_CONFIG in words, (
                        "documented CLI commands must pass --config "
                        f"{VIRTUAL_CONFIG} so they can be run as tests"
                    )
                    arguments = words[words.index(CLI) + 1 :]
                    arguments[arguments.index(VIRTUAL_CONFIG)] = str(config)
                    result = subprocess.run(
                        [sys.executable, str(ROOT / CLI), *arguments],
                        cwd=ROOT,
                        capture_output=True,
                        text=True,
                        timeout=60,
                        check=False,
                    )
                    assert result.returncode == 0, result.stdout + result.stderr
