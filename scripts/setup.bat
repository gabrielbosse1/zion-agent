@echo off
rem One-time setup of the lightweight base environment (.venv) on Windows.
setlocal
cd /d "%~dp0\.."
if defined ZION_AGENT_PYTHON (set "PYTHON_BIN=%ZION_AGENT_PYTHON%") else (set "PYTHON_BIN=py -3.12")
%PYTHON_BIN% -m venv .venv || goto :error
set "PIP=.venv\Scripts\python.exe -m pip"
%PIP% install --upgrade pip
%PIP% install -e .
%PIP% install "mujoco>=3.1" pytest pytest-qt
%PIP% install motorbridge 2>nul
%PIP% install pyrealsense2 2>nul
echo.
echo Base environment ready in .venv. Start with scripts\start.bat
exit /b 0
:error
echo Setup failed.
exit /b 1
