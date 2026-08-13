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

echo [1/2] Starting backend (Uvicorn) on http://localhost:8000 ...
start "Backend (FastAPI)" cmd /k ".venv\Scripts\activate.bat && uvicorn app.main:app --host 127.0.0.1 --port 8000"

:: Brief pause to let backend start up
timeout /t 3 /nobreak >nul

echo [2/2] Starting frontend (Streamlit) on http://localhost:8501 ...
start "Frontend (Streamlit)" cmd /k ".venv\Scripts\activate.bat && streamlit run frontend/streamlit_app.py"

echo.
echo =======================================================================
echo   Both services are starting in separate windows!
echo   
echo   - Backend API Docs : http://localhost:8000/docs
echo   - Frontend UI      : http://localhost:8501
echo =======================================================================
echo.
pause
