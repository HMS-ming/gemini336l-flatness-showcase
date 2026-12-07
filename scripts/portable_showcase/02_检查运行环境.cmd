@echo off
setlocal
pushd "%~dp0" || exit /b 1
if not exist "runtime\python.exe" (
    echo Please extract the entire ZIP archive before running this file.
    pause
    popd
    exit /b 1
)
"runtime\python.exe" -B -X utf8 "scripts\portable_check.py"
pause
popd
exit /b %ERRORLEVEL%
