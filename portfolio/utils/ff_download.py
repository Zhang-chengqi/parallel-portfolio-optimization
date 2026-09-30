#!/usr/bin/env python3
"""Download Fama-French data from Ken French's data library."""

import urllib.request
import zipfile
import os
import io

BASE = "https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/"
FILES = {
    "FF5_Monthly": "F-F_Research_Data_5_Factors_2x3_CSV.zip",
    "100_Portfolios": "100_Portfolios_10x10_CSV.zip",
}

DST = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "data"))
os.makedirs(DST, exist_ok=True)

def download_and_unzip(name, filename):
    url = BASE + filename
    print(f"Downloading {name} from {url}...")
    with urllib.request.urlopen(url) as r:
        data = r.read()
    with zipfile.ZipFile(io.BytesIO(data)) as z:
        names = z.namelist()
        print(f"  Files in zip: {names}")
        for f in names:
            ext = os.path.splitext(f)[1].upper()
            if ext in (".CSV", ".TXT") and not f.startswith("_"):
                out = os.path.join(DST, f"{name}.csv")
                tmp = out + ".tmp"
                with z.open(f) as src, open(tmp, "wb") as dst:
                    dst.write(src.read())
                os.replace(tmp, out)
                print(f"  Saved {out} ({os.path.getsize(out)} bytes)")
                return out
    raise RuntimeError(f"No CSV/TXT found in {filename}")

if __name__ == "__main__":
    for name, fn in FILES.items():
        download_and_unzip(name, fn)
    print("Done.")
