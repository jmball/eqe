#!/usr/bin/env bash
# Start the EQE experiment server and GUI on this machine (macOS).
#
# Double-click this file in Finder to run it in Terminal, or run it from a
# terminal. If macOS blocks it, right-click it and choose Open.
#
# Installs uv if needed, installs the locked dependencies (including the
# instrument drivers, which needs git), then starts the server and GUI and opens
# the page in the default browser. Press Ctrl-C in this terminal to stop; the
# server finishes any cleanup first.
#
# Usage: launchers/start-eqe-macos.command [--config FILE] [eqe-launch options]
# Without --config, the EQE_CONFIG environment variable is used, or else the
# hardware-free virtual example. Run with --help for every option.
set -euo pipefail

root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

fail() {
    echo "Error: $*" >&2
    exit 1
}

ensure_uv() {
    if command -v uv >/dev/null 2>&1; then
        return
    fi
    for dir in "$HOME/.local/bin" "$HOME/.cargo/bin"; do
        if [ -x "$dir/uv" ]; then
            export PATH="$dir:$PATH"
            return
        fi
    done
    echo "uv is not installed. Installing it with the official installer from https://astral.sh/uv ..."
    if command -v curl >/dev/null 2>&1; then
        curl -LsSf https://astral.sh/uv/install.sh | sh
    elif command -v wget >/dev/null 2>&1; then
        wget -qO- https://astral.sh/uv/install.sh | sh
    else
        fail "neither curl nor wget is available to download uv; install one of them, or install uv (https://docs.astral.sh/uv/)"
    fi
    export PATH="$HOME/.local/bin:$PATH"
    command -v uv >/dev/null 2>&1 || fail "uv was installed but cannot be found; open a new terminal and try again"
}

ensure_uv
git --version >/dev/null 2>&1 || fail "git is required to install the instrument drivers; install the Xcode command-line tools with: xcode-select --install"

cd "$root"
echo "Installing EQE and its dependencies (first run may take a few minutes)..."
uv sync --locked --inexact --extra server --extra gui --extra hardware

config="${EQE_CONFIG:-}"
if [ -z "$config" ]; then
    config="$root/examples/virtual-experiment.toml"
    case " ${*:-} " in
        *" --config "* | *" --config="*) ;;
        *) echo "No --config or EQE_CONFIG given: using the hardware-free virtual example." ;;
    esac
fi

python="$(uv run --no-sync python -c 'import sys; print(sys.executable)')"
# Run the launcher directly so only it receives Ctrl-C; a later --config wins.
# ${1+"$@"} passes no arguments safely under set -u in macOS bash 3.2.
exec "$python" -m eqe.launch --config "$config" ${1+"$@"}
