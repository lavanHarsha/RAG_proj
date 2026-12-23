@echo off
setlocal
pushd "%~dp0" || exit /b 1
if not exist ".venv\Scripts\python.exe" goto setup_required
if not exist ".env" goto setup_required
if not exist "frontend\dist\index.html" goto setup_required

echo Open http://localhost:8000/ in your browser. Press Ctrl+C to stop the server.
".venv\Scripts\python.exe" -m uvicorn backend.main:app --host 127.0.0.1 --port 8000 --workers 1 --no-access-log --no-proxy-headers
set "result=%ERRORLEVEL%"
popd
exit /b %result%

:setup_required
echo Setup is incomplete. Run setup.ps1 in PowerShell first.
popd
exit /b 1
