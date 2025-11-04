@echo off
echo.
echo ================================================================
echo          AI CV MATCHER - COMPLETE STARTUP
echo ================================================================
echo.
echo [1/3] Activating virtual environment...
call .venv\Scripts\activate.bat
echo       Virtual environment activated!
echo.
echo [2/3] Starting API Backend (port 8000)...
start "API Backend" cmd /k "call .venv\Scripts\activate.bat && python run.py"
timeout /t 5 /nobreak > nul
echo       API Backend started!
echo.
echo [3/3] Starting Gradio Interface (port 7861)...
start "Gradio UI" cmd /k "call .venv\Scripts\activate.bat && python gradio_interface.py"
timeout /t 3 /nobreak > nul
echo       Gradio Interface started!
echo.
echo ================================================================
echo                  ALL SERVICES RUNNING!
echo ================================================================
echo.
echo Access Points:
echo   Gradio UI:       http://localhost:7861
echo   API Backend:     http://localhost:8000
echo   API Docs:        http://localhost:8000/docs
echo.
echo How to Use:
echo   1. Open http://localhost:7861 in your browser
echo   2. Upload a Resume PDF
echo   3. Enter Job Description
echo   4. Click 'ANALYZE CV'
echo   5. Get AI-powered analysis!
echo.
echo To stop: Close the CMD windows that opened
echo.
pause
