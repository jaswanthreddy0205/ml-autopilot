@echo off
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
    echo Creating virtual environment...
    py -3 -m venv .venv 2>nul || python -m venv .venv
)
if not exist ".venv\Scripts\python.exe" (
    echo Python was not found. Install Python 3.12 from python.org and try again.
    pause
    exit /b 1
)
echo Checking packages, the first run takes a few minutes...
".venv\Scripts\python.exe" -m pip install -q -r requirements.txt || (pause & exit /b 1)
".venv\Scripts\python.exe" -m streamlit run app.py
pause
