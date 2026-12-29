#!/usr/bin/env python3
"""Stream lexical one-token pairs from Lexpanded-PPDB S.

This extracts candidates only. It does NOT certify semantic equivalence.
Run from AMIPO project root:
    python scripts/extract_lexpanded_lexical_pairs.py
"""
import gzip
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCE = Path.home() / "Downloads" / "lexpanded-ppdb-1.0-s.gz"
OUT_DIR = ROOT / "data" / "resources" / "lexpanded_ppdb"
RAW_OUT = OUT_DIR / "lexical_pairs_raw.tsv"
UNIQUE_OUT = OUT_DIR / "lexical_pairs.tsv"

TOKEN = re.compile(r"[A-Za-z]+(?:[-'][A-Za-z]+)*\Z")
MIN_LEN = 2
MAX_LEN = 30

def main():
    if not SOURCE.is_file():
        raise SystemExit(f"Missing archive: {SOURCE}")
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    total = malformed = controls = nonlexical = kept = 0
    with gzip.open(SOURCE, "rt", encoding="utf-8", errors="replace", newline="") as src, \
         RAW_OUT.open("w", encoding="utf-8", newline="") as dst:
        for line in src:
            total += 1
            fields = line.rstrip("\r\n").split("\t")
            if len(fields) != 2:
                malformed += 1
                continue
            left, right = (x.strip().strip('"').strip() for x in fields)
            if not left.isprintable() or not right.isprintable():
                controls += 1
                continue
            if not TOKEN.fullmatch(left) or not TOKEN.fullmatch(right):
                nonlexical += 1
                continue
            if not (MIN_LEN <= len(left) <= MAX_LEN and MIN_LEN <= len(right) <= MAX_LEN):
                nonlexical += 1
                continue
            left, right = left.lower(), right.lower()
            if left == right:
                continue
            dst.write(f"{left}\t{right}\n")
            kept += 1
            if total % 5_000_000 == 0:
                print(f"Scanned {total:,}; lexical candidates {kept:,}", flush=True)

    print("\nExtraction complete")
    print(f"Records scanned       : {total:,}")
    print(f"Malformed records     : {malformed:,}")
    print(f"Control-character rows: {controls:,}")
    print(f"Non-lexical rows       : {nonlexical:,}")
    print(f"Lexical candidates     : {kept:,}")
    print(f"Raw candidates        : {RAW_OUT}")
    print("\nDeduplicate with:")
    print(f"LC_ALL=C sort -u {RAW_OUT} -o {UNIQUE_OUT}")
    print(f"Then use: {UNIQUE_OUT}")

if __name__ == "__main__":
    main()
