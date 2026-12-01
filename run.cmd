@echo off
setlocal
cd /d "%~dp0"
set "PYTHONPATH=E:\project\pylibs;%~dp0"
set "MPLCONFIGDIR=%~dp0artifacts\.mplcache"
set "STREAMLIT_SERVER_HEADLESS=true"

echo Starting Driving Behavior Monitoring System...
echo URL: http://127.0.0.1:8501
echo Close this window to stop the server.
echo.

rem If an old Streamlit instance is still on 8501, kill it but do NOT open
rem another browser tab: the old tab is still there and will reconnect.
set "REUSED=0"
for /f "tokens=5" %%p in ('netstat -ano ^| findstr ":8501" ^| findstr "LISTENING"') do (
  taskkill /f /pid %%p >nul 2>&1
  set "REUSED=1"
)

if "%REUSED%"=="0" start "" /min cmd /c "timeout /t 6 >nul & explorer http://127.0.0.1:8501"

where py >nul 2>nul
if %errorlevel%==0 (
  py -3.12 -m streamlit run app.py --server.port 8501 --server.address 127.0.0.1 --server.headless true --browser.serverAddress 127.0.0.1 --browser.gatherUsageStats false
) else (
  python -m streamlit run app.py --server.port 8501 --server.address 127.0.0.1 --server.headless true --browser.serverAddress 127.0.0.1 --browser.gatherUsageStats false
)

pause
