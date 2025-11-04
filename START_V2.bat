@echo off
REM Two-Phase CV Matcher Launcher
REM Starts API + New Gradio Interface (v2)

echo.
echo ========================================================================
echo           STARTING TWO-PHASE CV MATCHER SYSTEM
echo ========================================================================
echo.

REM Kill any existing Python processes on ports 8000 and 7861
echo Stopping any existing services...
for /f "tokens=5" %%a in ('netstat -aon ^| find ":8000" ^| find "LISTENING"') do taskkill /F /PID %%a >nul 2>&1
for /f "tokens=5" %%a in ('netstat -aon ^| find ":7861" ^| find "LISTENING"') do taskkill /F /PID %%a >nul 2>&1

echo.
echo Starting API Backend (port 8000)...
start "CV Matcher API" cmd /k "call .venv\Scripts\activate.bat && python run.py"

timeout /t 5 /nobreak >nul

echo Starting Gradio Interface V2 (port 7861)...
start "CV Matcher Gradio V2" cmd /k "call .venv\Scripts\activate.bat && python gradio_interface_v2.py"

timeout /t 3 /nobreak >nul

echo.
echo ========================================================================
echo           ALL SERVICES STARTED!
echo ========================================================================
echo.
echo   LM Studio:        http://localhost:1234
echo   API Backend:      http://localhost:8000
echo   Gradio V2:        http://localhost:7861
echo.
echo ========================================================================
echo  GRADIO INTERFACE - TWO PHASE SYSTEM
echo ========================================================================
echo.
echo   Phase 1: Upload CV    -^> Extract Structured JSON
echo   Phase 2: Match to Job -^> AI-Powered Analysis (Coming Soon)
echo.
echo   Open in browser: http://localhost:7861
echo.
echo ========================================================================
echo.

pause
