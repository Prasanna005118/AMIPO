#!/usr/bin/env python3
"""Audit lexical PPDB candidates against LINKSOCIAL bio token frequencies."""
from pathlib import Path
from collections import Counter, defaultdict
import csv
import re
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
PAIRS = ROOT / "data/resources/lexpanded_ppdb/lexical_pairs.tsv"
PROFILES = ROOT / "data/cross_platform/linksocial/profiles.parquet"
OUT = ROOT / "results/protectors/research/lexpanded_ppdb_coverage"
TOKEN = re.compile(r"[A-Za-z]+(?:[-'][A-Za-z]+)*")

def main():
    df = pd.read_parquet(PROFILES, columns=["bio", "platform", "split"])
    freq = Counter()
    for bio in df["bio"].fillna("").astype(str):
        freq.update(t.lower() for t in TOKEN.findall(bio))

    pairs = defaultdict(set)
    with PAIRS.open(encoding="utf-8") as f:
        for row in csv.reader(f, delimiter="\t"):
            if len(row) == 2:
                a, b = row[0].strip().lower(), row[1].strip().lower()
                if a and b and a != b:
                    pairs[a].add(b)

    rows = []
    for src, targets in pairs.items():
        if src in freq:
            rows.append({
                "source": src,
                "bio_token_frequency": freq[src],
                "candidate_count": len(targets),
                "candidate_examples": " | ".join(sorted(targets)[:8]),
            })
    rows.sort(key=lambda r: (-r["bio_token_frequency"], r["source"]))
    OUT.mkdir(parents=True, exist_ok=True)
    dest = OUT / "bio_candidate_word_audit.csv"
    pd.DataFrame(rows).to_csv(dest, index=False)

    total_tokens = sum(freq.values())
    covered_tokens = sum(freq[w] for w in pairs if w in freq)
    print(f"Total bio tokens          : {total_tokens:,}")
    print(f"Tokens with candidate     : {covered_tokens:,}")
    print(f"Token-frequency coverage  : {100*covered_tokens/total_tokens:.2f}%")
    print(f"Distinct covered words    : {len(rows):,}")
    print(f"Mean candidates per word  : {sum(r['candidate_count'] for r in rows)/len(rows):.2f}" if rows else "Mean candidates per word: 0")
    print(f"\nTop 40 words by corpus frequency:")
    for r in rows[:40]:
        print(f"{r['source']} ({r['bio_token_frequency']}) -> {r['candidate_examples']}")
    print(f"\nFull audit: {dest}")

if __name__ == "__main__":
    main()
