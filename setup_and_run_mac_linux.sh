#!/usr/bin/env bash
# One-command setup + dashboard for macOS / Linux:  bash setup_and_run_mac_linux.sh
cd "$(dirname "$0")"
[ -d .venv ] || python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
streamlit run app/streamlit_app.py
