@echo off
TITLE RAG Study Assistant Launcher
COLOR 0A

echo =======================================================================
echo                 RAG Study Assistant                                     
echo =======================================================================
echo.

:: Check if virtual environment exists
if not exist ".venv\Scripts\activate.bat" (
    echo [ERROR] Virtual environment not found at .venv\
    echo Please create it first using: python -m venv .venv
    echo.
    pause
    exit /b 1
)

:: Check for .env file, copy from .env.example if missing
if not exist ".env" (
    if exist ".env.example" (
        echo [INFO] .env file missing. Creating from .env.example...
        copy .env.example .env >nul
    )
)

echo [1/2] Starting backend silently in background (http://localhost:8000)...
powershell -Command "Start-Process -FilePath '.venv\Scripts\uvicorn.exe' -ArgumentList 'app.main:app --host 127.0.0.1 --port 8000' -WindowStyle Hidden"

:: Brief pause to let backend start up
timeout /t 2 /nobreak >nul

echo [2/2] Starting frontend silently in background (http://localhost:8501)...
powershell -Command "Start-Process -FilePath '.venv\Scripts\streamlit.exe' -ArgumentList 'run frontend/streamlit_app.py' -WindowStyle Hidden"

:: Wait for frontend to initialize
timeout /t 3 /nobreak >nul

:: Open browser automatically
start http://localhost:8501

echo.
echo =======================================================================
echo   Services are running smoothly in the background!
echo   
echo   - Frontend UI      : http://localhost:8501
echo   - Backend API Docs : http://localhost:8000/docs
echo =======================================================================
echo.
timeout /t 3 >nul
