@echo off
rem Launch the Zion Agent desktop application (Windows).
rem Usage: scripts\start.bat [--config PATH] [--data-dir DIR] [--no-connect]
setlocal
cd /d "%~dp0\.."

if defined ZION_AGENT_VENV (
  set "VENV=%ZION_AGENT_VENV%"
) else (
  set "VENV=.venv"
)

if not exist "%VENV%\Scripts\python.exe" (
  echo Zion Agent environment not found at %VENV%.
  echo Run scripts\setup.bat once to create it, then start again.
  exit /b 1
)

set "PYTHONPATH=%CD%\src;%PYTHONPATH%"
rem On Windows MuJoCo uses WGL (no MUJOCO_GL override needed).
"%VENV%\Scripts\python.exe" -m zion_agent %*
endlocal
