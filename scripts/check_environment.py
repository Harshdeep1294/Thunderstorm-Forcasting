"""Print the Python/package versions in use and compare them with the tested ones.

Run from the project folder:   python scripts/check_environment.py
Exit code 0 = everything importable (version differences are only warnings);
exit code 1 = a required package is missing or Python is too old.
"""
import importlib
import sys
from importlib import metadata

MIN_PYTHON = (3, 11)
# (package, version the project's checks were run with, required for tests?)
PACKAGES = [
    ("pandas", "3.0.2", True),
    ("numpy", "2.4.4", True),
    ("matplotlib", "3.10.8", True),
    ("requests", "2.33.1", False),
    ("tabulate", "0.10.0", False),
    ("streamlit", None, False),  # never verified by the author of this update
]


def main() -> int:
    ok = True
    print(f"Python {sys.version.split()[0]}  ({sys.executable})")
    if sys.version_info < MIN_PYTHON:
        print(f"  ERROR: Python {MIN_PYTHON[0]}.{MIN_PYTHON[1]}+ is required (pandas 3.0).")
        ok = False
    for name, tested, needed in PACKAGES:
        try:
            importlib.import_module(name)
            found = metadata.version(name)
        except Exception:
            print(f"  {name:<11} NOT INSTALLED" + ("  <-- required" if needed else "  (needed for that feature)"))
            ok = ok and not needed
            continue
        note = ""
        if tested is None:
            note = "  (no tested reference version - tell the project owner if the dashboard fails)"
        elif found != tested:
            note = f"  (checks were run with {tested}; a different version is only a warning)"
        print(f"  {name:<11} {found}{note}")
    print("OK" if ok else "PROBLEM FOUND - see messages above")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
