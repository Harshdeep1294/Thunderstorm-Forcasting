"""Turn NOAA GHCNh .psv files into one clean hourly CSV used by the notebook and dashboard.

Usage:
    python scripts/prepare_ghcnh.py --input "C:/path/to/folder_with_psv_files"
Output: data/raw/ahmedabad_vaah_ghcnh_hourly.csv
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from thunderstorm.config import DATA_RAW  # noqa: E402
from thunderstorm.ghcnh import GHCNhError, read_psv_files, to_hourly  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True, help="folder containing GHCNh_*.psv files")
    ap.add_argument("--out", default=str(DATA_RAW / "ahmedabad_vaah_ghcnh_hourly.csv"))
    a = ap.parse_args()
    files = sorted(Path(a.input).glob("GHCNh_*.psv"))
    try:
        raw = read_psv_files(files)
        hourly, info = to_hourly(raw)
    except GHCNhError as exc:
        sys.exit(f"Error: {exc}")
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    hourly.to_csv(a.out, index=False)
    print(f"Files read: {len(files)}")
    for k, v in info.items():
        print(f"{k}: {v}")
    print(f"Saved -> {a.out}")


if __name__ == "__main__":
    main()
