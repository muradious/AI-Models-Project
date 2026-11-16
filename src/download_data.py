"""Download and extract the UCI "Default of Credit Card Clients" dataset (UCI id 350).

Usage (from the Code/ folder):
    python src/download_data.py            # downloads into data/raw/ (skips if already there)
    python src/download_data.py --force    # download again

The zip is extracted into its own folder (data/raw/uci_350/). Prints the SHA-256 of the
zip so every member can check they hold exactly the same file.
"""
import argparse
import hashlib
import sys
import urllib.request
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import RAW_DIR, UCI_URL  # noqa: E402

ZIP_NAME = "default_of_credit_card_clients.zip"
EXPECTED_MEMBER = "default of credit card clients.xls"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out-dir", type=Path, default=RAW_DIR, help="where to put the zip and the extracted folder")
    ap.add_argument("--force", action="store_true", help="download again even if the files exist")
    args = ap.parse_args()

    out = args.out_dir
    out.mkdir(parents=True, exist_ok=True)
    zip_path = out / ZIP_NAME
    extract_dir = out / "uci_350"

    if zip_path.exists() and not args.force:
        print(f"Zip already present: {zip_path}")
    else:
        print(f"Downloading {UCI_URL}")
        req = urllib.request.Request(UCI_URL, headers={"User-Agent": "ai615-course-project"})
        with urllib.request.urlopen(req, timeout=120) as resp, open(zip_path, "wb") as f:
            f.write(resp.read())

    with zipfile.ZipFile(zip_path) as zf:
        names = zf.namelist()
        if names != [EXPECTED_MEMBER]:
            raise SystemExit(f"Unexpected zip contents: {names}")
        extract_dir.mkdir(exist_ok=True)
        zf.extractall(extract_dir)

    print(f"Zip:        {zip_path} ({zip_path.stat().st_size / 1e6:.2f} MB)")
    print(f"SHA-256:    {sha256(zip_path)}")
    print(f"Extracted:  {extract_dir / EXPECTED_MEMBER}")


if __name__ == "__main__":
    main()
