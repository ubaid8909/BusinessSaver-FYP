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

echo Starting BusinessSaver Backend Server...
start "BusinessSaver Server" cmd /k ".venv\Scripts\python.exe -m uvicorn server.app:app --host 127.0.0.1 --port 8000"

echo Waiting 3 seconds for server startup...
timeout /t 3 /nobreak >nul

echo Opening BusinessSaver Dashboard in default browser...
start "" "http://127.0.0.1:8000"

echo Starting Camera Detector in a second window...
start "BusinessSaver Camera Detector" cmd /k ".venv\Scripts\python.exe -m camera.detector"

echo.
echo BusinessSaver is running!
echo Close the two opened windows ^(or press 'q' in the camera preview^) to stop.
endlocal
