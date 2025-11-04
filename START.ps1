# AI CV Matcher - Start Everything
# Run this script to start both API and Gradio

Write-Host ""
Write-Host "╔══════════════════════════════════════════════════════════════╗" -ForegroundColor Cyan
Write-Host "║                                                              ║" -ForegroundColor Cyan
Write-Host "║         AI CV MATCHER - COMPLETE STARTUP                     ║" -ForegroundColor Green
Write-Host "║                                                              ║" -ForegroundColor Cyan
Write-Host "╚══════════════════════════════════════════════════════════════╝" -ForegroundColor Cyan
Write-Host ""

# Activate virtual environment
Write-Host "[1/3] Activating virtual environment..." -ForegroundColor Yellow
& .\.venv\Scripts\Activate.ps1
Write-Host "      Virtual environment activated!" -ForegroundColor Green
Write-Host ""

# Start API Backend
Write-Host "[2/3] Starting API Backend (port 8000)..." -ForegroundColor Yellow
Start-Process powershell -ArgumentList "-NoExit", "-Command", ".\.venv\Scripts\Activate.ps1; python run.py"
Start-Sleep -Seconds 5
Write-Host "      API Backend started!" -ForegroundColor Green
Write-Host ""

# Start Gradio Interface
Write-Host "[3/3] Starting Gradio Interface (port 7861)..." -ForegroundColor Yellow
Start-Process powershell -ArgumentList "-NoExit", "-Command", ".\.venv\Scripts\Activate.ps1; python gradio_interface_v2.py"
Start-Sleep -Seconds 3
Write-Host "      Gradio Interface started!" -ForegroundColor Green
Write-Host ""

Write-Host "╔══════════════════════════════════════════════════════════════╗" -ForegroundColor Green
Write-Host "║                   ALL SERVICES RUNNING!                      ║" -ForegroundColor Green
Write-Host "╚══════════════════════════════════════════════════════════════╝" -ForegroundColor Green
Write-Host ""
Write-Host "Access Points:" -ForegroundColor Yellow
Write-Host "  Gradio UI:       http://localhost:7861" -ForegroundColor White
Write-Host "  API Backend:     http://localhost:8000" -ForegroundColor White
Write-Host "  API Docs:        http://localhost:8000/docs" -ForegroundColor White
Write-Host ""
Write-Host "How to Use:" -ForegroundColor Yellow
Write-Host "  1. Open http://localhost:7861 in your browser" -ForegroundColor White
Write-Host "  2. Upload a Resume PDF" -ForegroundColor White
Write-Host "  3. Enter Job Description" -ForegroundColor White
Write-Host "  4. Click 'ANALYZE CV'" -ForegroundColor White
Write-Host "  5. Get AI-powered analysis!" -ForegroundColor White
Write-Host ""
Write-Host "To stop: Close the PowerShell windows that opened" -ForegroundColor Gray
Write-Host ""
