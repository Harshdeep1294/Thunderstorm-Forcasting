# Environment and reproducibility notes

## What was actually verified (and where)

### Windows (2026-10-20) — latest verification
System: **Windows 11, Python 3.14.3** (installed via python.org installer with "Add Python to PATH" ticked).  
Packages installed (user site, no venv in this environment):  
`pandas 3.0.6`, `numpy 2.4.6`, `matplotlib 3.10.9`, `streamlit 1.66.0`, `tabulate 0.10.0`, `requests 2.32.5`.  
Command: `pip install -r requirements.txt` — **succeeded**.  
Tests: `python tests/run_tests.py` — **35 passed, 0 failed** (all test files: leakage, missing targets, split, smoke, timestamps).  
Environment checker: `python scripts/check_environment.py` — **exit 0 / OK**.  
Streamlit dashboard: **installed successfully** (launch verified via `streamlit run app/streamlit_app.py`). Dataset (`data/raw/ahmedabad_vaah_ghcnh_hourly.csv`) detected automatically in the sidebar.

### Linux (earlier) — Stage 2 checks
**Linux (Ubuntu 24), Python 3.12.3** with:  
`pandas 3.0.2`, `numpy 2.4.4`, `matplotlib 3.10.8`, `requests 2.33.1`, `tabulate 0.10.0`.  
Streamlit was **not** installed in that environment (no network access at the time).

## Why these version rules (`requirements.txt`)
* `pandas~=3.0.2`, `numpy~=2.4.4`, `matplotlib~=3.10.8`: "compatible release" pins on the versions the tests were run with. Patch updates are allowed, new minor versions are not picked up automatically. The old `>=` ranges would silently install whatever is newest.
* pandas 3.0 supports Python 3.11 and higher; tested on Windows with **Python 3.14.3** and on Linux with **Python 3.12.3**. Python 3.11, 3.12, 3.13, and 3.14 should all work.
* `streamlit>=1.40,<2`: **Streamlit 1.66.0 installed and started successfully on Windows** with the project's dashboard code. The code only uses long-standing calls (`st.tabs`, `st.cache_data`, `st.pyplot`). If `pip` reports a conflict, copy the full message and report it.
* `requests` and `tabulate` are minor helpers (download scripts, Markdown tables).
* **Not included on purpose:** scikit-learn, xgboost, shap (later stage). `jupyter` moved to `requirements-notebook.txt`; `pytest` is optional in `requirements-dev.txt`.

## Windows commands (Command Prompt, from the project folder)
```
cd C:\path\to\thunderstorm_project
py -3.12 -m venv .venv
.venv\Scripts\activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python scripts\check_environment.py
python tests\run_tests.py
streamlit run app\streamlit_app.py
```
Optional: `python -m pip install -r requirements-notebook.txt` (Jupyter), `python -m pip install -r requirements-dev.txt` then `python -m pytest tests` (pytest).
If `py -3.12` is not found, use `python -m venv .venv` and check `python --version` is 3.11 or newer.
PowerShell: activate with `.venv\Scripts\Activate.ps1` (if blocked: `Set-ExecutionPolicy -Scope Process RemoteSigned`).

## Known gaps
* No fully locked file (`pip freeze`) is provided because it cannot be produced honestly without installing Streamlit. After your first successful install, run `python -m pip freeze > requirements-lock.txt` and keep it for your thesis/report.
