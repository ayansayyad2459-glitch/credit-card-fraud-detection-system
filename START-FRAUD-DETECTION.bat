@echo off
setlocal
cd /d "%~dp0"
title Fraud Detection ML+DL

echo Checking Python...
py --version >nul 2>&1
if errorlevel 1 (
  echo Python was not found. Install Python 3.11 or newer from python.org, then run this again.
  pause
  exit /b 1
)

if not exist ".venv\Scripts\python.exe" (
  echo Creating virtual environment...
  py -m venv .venv
)

echo Installing dependencies (first run can take a few minutes)...
.venv\Scripts\python.exe -m pip install --upgrade pip -q
.venv\Scripts\python.exe -m pip install -r requirements.txt -q
if errorlevel 1 (
  echo Dependency installation failed. Check your internet connection and try again.
  pause
  exit /b 1
)

if not exist "models\xgboost.json" (
  echo Training models...
  .venv\Scripts\python.exe scripts\train.py
)

echo.
echo Starting dashboard at http://localhost:8000
echo Press Ctrl+C to stop.
start "" http://localhost:8000
.venv\Scripts\python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 8000
pause
