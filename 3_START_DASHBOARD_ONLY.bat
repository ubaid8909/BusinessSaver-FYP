@echo off
setlocal EnableExtensions

cd /d "%~dp0"

if not exist ".venv\Scripts\python.exe" (
    echo [ERROR] Virtual environment ^(.venv^) not found.
    echo Please double-click 1_SETUP_ON_NEW_LAPTOP.bat first.
    echo.
    pause
    exit /b 1
)

echo Starting BusinessSaver Backend Server ^(Dashboard-Only Mode^)...
start "BusinessSaver Server" cmd /k ".venv\Scripts\python.exe -m uvicorn server.app:app --host 127.0.0.1 --port 8000"

echo Waiting 3 seconds for server startup...
timeout /t 3 /nobreak >nul

echo Opening BusinessSaver Dashboard in default browser...
start "" "http://127.0.0.1:8000"

echo.
echo Dashboard-only mode is running at http://127.0.0.1:8000
echo Use the Demo Simulator buttons on the dashboard to test seats without a webcam.
endlocal
