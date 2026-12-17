@echo off
REM One-click setup + dashboard for Windows. Double-click this file.
cd /d "%~dp0"
if not exist .venv (
  python -m venv .venv
)
call .venv\Scripts\activate
pip install -r requirements.txt
streamlit run app\streamlit_app.py
pause
