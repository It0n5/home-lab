@echo off
rem Home lab launcher for Windows. Double-click it, or run:  start.cmd --port 8080
setlocal
cd /d "%~dp0"

set "TARGET=launcher"
if exist "labctl.pyz" set "TARGET=labctl.pyz"

rem The py launcher ships with python.org installers; plain "python" covers the rest.
where py >nul 2>&1
if not errorlevel 1 (
    py -3 -c "import sys; sys.exit(0 if sys.version_info >= (3, 9) else 1)" >nul 2>&1
    if not errorlevel 1 (
        py -3 "%TARGET%" %*
        goto done
    )
)
where python >nul 2>&1
if not errorlevel 1 (
    python -c "import sys; sys.exit(0 if sys.version_info >= (3, 9) else 1)" >nul 2>&1
    if not errorlevel 1 (
        python "%TARGET%" %*
        goto done
    )
)

echo.
echo Home lab needs Python 3.9 or newer, and none was found.
echo Install it from https://www.python.org/downloads/ and tick "Add python.exe to PATH",
echo or run:  winget install Python.Python.3.12
echo.
pause
exit /b 1

:done
if errorlevel 1 pause
exit /b %errorlevel%
