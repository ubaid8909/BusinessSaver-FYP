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

echo Starting BusinessSaver Pose Dataset Recorder...
echo Controls:
echo   1 = Seated-Active
echo   2 = Looking Away / Turned
echo   3 = Leaning / Head Down
echo   4 = Using Mobile Phone
echo   0 or Space = Pause recording
echo   q = Save and quit
echo.

.\.venv\Scripts\python.exe -m camera.record_dataset
if errorlevel 1 (
    echo.
    echo [ERROR] Dataset recorder exited with an error.
    pause
    exit /b 1
)

endlocal
