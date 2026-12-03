@echo off
setlocal

set "PY_CMD="
where py >nul 2>nul
if not errorlevel 1 set "PY_CMD=py -3"
if not defined PY_CMD (
    where python >nul 2>nul
    if not errorlevel 1 set "PY_CMD=python"
)
if not defined PY_CMD (
    echo Error: Python 3 was not found in PATH. Please install Python 3.10+.
    exit /b 1
)

rem launch.py checks the version, creates or reuses a virtualenv, installs the
rem requirements when they are missing and re-runs itself inside that env, so this
rem script only has to find an interpreter and hand over.
%PY_CMD% launch.py %*
