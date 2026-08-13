@echo off
TITLE AI Buddy Launcher
COLOR 0A

echo =======================================================================
echo                 AI Buddy — Conversational AI ^& RAG System             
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

echo [1/2] Starting AI Buddy Backend (Uvicorn) on http://localhost:8000 ...
start "AI Buddy Backend (FastAPI)" cmd /k ".venv\Scripts\activate.bat && uvicorn app.main:app --reload --host 0.0.0.0 --port 8000"

:: Brief pause to let backend start up
timeout /t 3 /nobreak >nul

echo [2/2] Starting AI Buddy Frontend (Streamlit) on http://localhost:8501 ...
start "AI Buddy Frontend (Streamlit)" cmd /k ".venv\Scripts\activate.bat && streamlit run frontend/streamlit_app.py"

echo.
echo =======================================================================
echo   Both services are starting in separate windows!
echo   
echo   - Backend API Docs : http://localhost:8000/docs
echo   - AI Buddy UI      : http://localhost:8501
echo =======================================================================
echo.
pause
