@echo off
rem Echo - double-click to start the server and open the app (run from the scripts folder).
setlocal
cd /d "%~dp0.."

if not exist ".venv\Scripts\python.exe" (
  echo.
  echo  [Echo] The Python environment ^(.venv^) was not found in %CD%.
  echo         Create it first:  python -m venv .venv  ^&^&  .venv\Scripts\pip install -r requirements.txt
  echo.
  pause
  exit /b 1
)

rem Is something already using port 8000?
netstat -ano | findstr /R /C:":8000 .*LISTENING" >nul
if %errorlevel%==0 (
  echo.
  echo  [Echo] Port 8000 is already in use. Echo may already be running.
  echo         Opening http://localhost:8000 ...
  start "" "http://localhost:8000"
  echo.
  pause
  exit /b 0
)

echo.
echo  [Echo] Starting... the first start takes about 10 seconds.
echo         Keep this window open while you use Echo. Close it to stop.
echo.

rem Open the browser once the server answers.
start "" /b powershell -NoProfile -WindowStyle Hidden -Command ^
  "for ($i=0; $i -lt 90; $i++) { try { Invoke-WebRequest -UseBasicParsing http://127.0.0.1:8000/api/health -TimeoutSec 2 | Out-Null; Start-Process 'http://localhost:8000'; break } catch { Start-Sleep 1 } }"

".venv\Scripts\python.exe" scripts\run_server.py --port 8000

echo.
echo  [Echo] The server stopped. If you see an error above, copy it and share it.
pause
