@echo off
rem Start the EQE experiment server and GUI on this machine (Windows).
rem
rem Double-click this file, or run it from a terminal. It installs uv if needed,
rem installs the locked dependencies (including the instrument drivers, which
rem needs git), then starts the server and GUI and opens the page in the default
rem browser. Press Ctrl-C in this window to stop; the server finishes any cleanup
rem first. Do not close the window while a scan runs: that skips cleanup.
rem
rem Usage: launchers\start-eqe-windows.cmd [--config FILE] [eqe-launch options]
rem Without --config, the EQE_CONFIG environment variable is used, or else the
rem hardware-free virtual example. Run with --help for every option.
setlocal
cd /d "%~dp0.."

where uv >nul 2>nul
if errorlevel 1 call :install_uv
where uv >nul 2>nul
if errorlevel 1 (
    echo Error: uv was installed but cannot be found; open a new window and try again.
    goto fail
)

where git >nul 2>nul
if errorlevel 1 (
    echo Error: git is required to install the instrument drivers.
    echo Install it from https://git-scm.com/download/win or with: winget install --id Git.Git
    goto fail
)

echo Installing EQE and its dependencies ^(first run may take a few minutes^)...
uv sync --locked --inexact --extra server --extra gui --extra hardware
if errorlevel 1 goto fail

set "CONFIG=%EQE_CONFIG%"
if not defined CONFIG (
    set "CONFIG=%CD%\examples\virtual-experiment.toml"
    echo If no --config is given, the hardware-free virtual example is used.
)

set "PYTHON="
for /f "usebackq delims=" %%p in (`uv run --no-sync python -c "import sys; print(sys.executable)"`) do set "PYTHON=%%p"
if not defined PYTHON goto fail

rem Run the launcher directly so only it receives Ctrl-C; a later --config wins.
"%PYTHON%" -m eqe.launch --config "%CONFIG%" %*
set "STATUS=%ERRORLEVEL%"
if not "%STATUS%"=="0" pause
exit /b %STATUS%

:install_uv
if exist "%USERPROFILE%\.local\bin\uv.exe" (
    set "PATH=%USERPROFILE%\.local\bin;%PATH%"
    exit /b 0
)
echo uv is not installed. Installing it with the official installer from https://astral.sh/uv ...
powershell -NoProfile -ExecutionPolicy ByPass -Command "irm https://astral.sh/uv/install.ps1 | iex"
set "PATH=%USERPROFILE%\.local\bin;%PATH%"
exit /b 0

:fail
echo.
echo EQE could not be started.
pause
exit /b 1
