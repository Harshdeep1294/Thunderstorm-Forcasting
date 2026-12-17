"""Run every test in tests/ WITHOUT needing pytest.

    python tests/run_tests.py

Finds each tests/test_*.py, calls every function named test_*, prints PASS/FAIL per test
and a summary. Exit code 0 = all passed, 1 = at least one failed. (pytest also works if installed.)
"""
import importlib.util
import sys
import traceback
from pathlib import Path

HERE = Path(__file__).resolve().parent


def main() -> int:
    passed, failed = [], []
    for path in sorted(HERE.glob("test_*.py")):
        spec = importlib.util.spec_from_file_location(path.stem, path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[path.stem] = module
        try:
            spec.loader.exec_module(module)
        except Exception:
            failed.append((f"{path.name} (import)", traceback.format_exc()))
            continue
        for name in sorted(n for n in vars(module) if n.startswith("test_") and callable(vars(module)[n])):
            label = f"{path.name}::{name}"
            try:
                vars(module)[name]()
                passed.append(label)
                print(f"PASS  {label}")
            except Exception:
                failed.append((label, traceback.format_exc()))
                print(f"FAIL  {label}")
    for label, tb in failed:
        print(f"\n--- {label} ---\n{tb}")
    print(f"\n{len(passed)} passed, {len(failed)} failed")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
