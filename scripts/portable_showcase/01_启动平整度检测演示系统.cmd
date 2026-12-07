@echo off
setlocal
pushd "%~dp0" || exit /b 1
if not exist "runtime\python.exe" (
    echo Please extract the entire ZIP archive before running this file.
    pause
    popd
    exit /b 1
)
echo Launching Showcase Workbench... Keep this window open while using the browser UI.
"runtime\python.exe" -B -X utf8 "scripts\calibration_web.py" --port 0 --open %*
set "WORKBENCH_EXIT=%ERRORLEVEL%"
if not "%WORKBENCH_EXIT%"=="0" pause
popd
exit /b %WORKBENCH_EXIT%
