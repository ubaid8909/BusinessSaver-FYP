@echo off
setlocal EnableExtensions

cd /d "%~dp0"
echo ============================================================================
echo   BusinessSaver - First-Time Setup on New Laptop
echo ============================================================================
echo.

set "PYTHON_CMD="

py -3.12 --version >nul 2>&1
if not errorlevel 1 (
    set "PYTHON_CMD=py -3.12"
) else (
    python --version >nul 2>&1
    if not errorlevel 1 (
        set "PYTHON_CMD=python"
    )
)

if "%PYTHON_CMD%"=="" (
    echo [ERROR] Python 3.12 was not found on this laptop.
    echo Please install Python 3.12 from https://www.python.org/downloads/
    echo and tick "Add python.exe to PATH" during installation.
    echo.
    pause
    exit /b 1
)

echo [1/3] Found Python:
%PYTHON_CMD% --version
echo.

if not exist ".venv\Scripts\python.exe" (
    echo [2/3] Creating virtual environment ^(.venv^)...
    %PYTHON_CMD% -m venv ".venv"
    if errorlevel 1 (
        echo.
        echo [ERROR] Failed to create .venv virtual environment.
        pause
        exit /b 1
    )
) else (
    echo [2/3] Existing .venv found. Reusing it...
)

echo.
echo [3/3] Installing packages from requirements.txt...
".venv\Scripts\python.exe" -m pip install --upgrade pip
if errorlevel 1 (
    echo.
    echo [WARNING] pip upgrade failed; continuing with existing pip...
)

".venv\Scripts\python.exe" -m pip install -r "%~dp0requirements.txt"
if errorlevel 1 (
    echo.
    echo [ERROR] Package installation failed. Check internet connection and try again.
    pause
    exit /b 1
)

echo.
echo ============================================================================
echo   Setup Complete!
echo   You can now double-click:
echo     - 2_START_BUSINESSSAVER.bat      (Server + Browser + Live Camera)
echo     - 3_START_DASHBOARD_ONLY.bat     (Server + Browser Demo Mode)
echo ============================================================================
echo.
pause
endlocal
