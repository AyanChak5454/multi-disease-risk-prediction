"""
download_data.py - re-download the raw datasets from the UCI repository.

The raw files are already included in data/raw/, so you only need this if they
are deleted or you want a fresh copy. Needs an internet connection.

Run:  python -m src.download_data
"""
import io
import urllib.request
import zipfile

from ucimlrepo import fetch_ucirepo

from src.config import DISEASES, RAW_DIR

if __name__ == "__main__":
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    for name, cfg in DISEASES.items():
        if "zip_url" in cfg:
            # Thyroid is not available through ucimlrepo: take one file from the zip.
            data = urllib.request.urlopen(cfg["zip_url"]).read()
            with zipfile.ZipFile(io.BytesIO(data)) as z:
                (RAW_DIR / cfg["raw_file"]).write_bytes(z.read(cfg["raw_file"]))
            print(f"{name}: extracted {cfg['raw_file']}")
            continue
        df = fetch_ucirepo(id=cfg["uci_id"]).data.original
        df.to_csv(RAW_DIR / cfg["raw_file"], index=False)
        print(f"{name}: {df.shape[0]} rows x {df.shape[1]} columns -> {cfg['raw_file']}")
