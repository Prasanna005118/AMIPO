#!/usr/bin/env python3
"""Measure Lexpanded-PPDB lexical candidate coverage in LINKSOCIAL bios."""
from pathlib import Path
import csv
import json
import re
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
PAIRS = ROOT / "data/resources/lexpanded_ppdb/lexical_pairs.tsv"
PROFILES = ROOT / "data/cross_platform/linksocial/profiles.parquet"
OUT = ROOT / "results/protectors/research/lexpanded_ppdb_coverage"
TOKEN = re.compile(r"[A-Za-z]+(?:[-'][A-Za-z]+)*")

def main():
    for p in (PAIRS, PROFILES):
        if not p.is_file():
            raise SystemExit(f"Missing input: {p}")
    OUT.mkdir(parents=True, exist_ok=True)

    pair_set = set()
    left_words, right_words = set(), set()
    with PAIRS.open(encoding="utf-8") as f:
        for row in csv.reader(f, delimiter="\t"):
            if len(row) != 2:
                continue
            a, b = row[0].strip().lower(), row[1].strip().lower()
            if a and b and a != b:
                pair_set.add((a, b))
                left_words.add(a)
                right_words.add(b)

    df = pd.read_parquet(PROFILES, columns=["bio", "platform", "split"])
    bios = df["bio"].fillna("").astype(str)
    nonempty = bios.str.strip().ne("")
    profile_tokens = []
    all_tokens = set()
    for bio in bios:
        toks = {t.lower() for t in TOKEN.findall(bio)}
        profile_tokens.append(toks)
        all_tokens.update(toks)

    left_covered = all_tokens & left_words
    either_covered = all_tokens & (left_words | right_words)
    profile_left = sum(bool(t & left_words) for t in profile_tokens)
    profile_either = sum(bool(t & (left_words | right_words)) for t in profile_tokens)
    total_nonempty = int(nonempty.sum())

    report = {
        "unique_directed_pairs": len(pair_set),
        "unique_source_words": len(left_words),
        "unique_target_words": len(right_words),
        "unique_bio_tokens": len(all_tokens),
        "source_word_coverage_in_bio_vocabulary": len(left_covered),
        "either_side_word_coverage_in_bio_vocabulary": len(either_covered),
        "profiles_total": len(df),
        "profiles_with_nonempty_bio": total_nonempty,
        "nonempty_profiles_with_source_word": profile_left,
        "nonempty_profiles_with_either_side_word": profile_either,
        "source_word_profile_coverage_pct": round(100 * profile_left / total_nonempty, 2) if total_nonempty else 0,
        "either_side_profile_coverage_pct": round(100 * profile_either / total_nonempty, 2) if total_nonempty else 0,
        "platform_breakdown": {},
        "split_breakdown": {},
    }
    for col, dest in (("platform", "platform_breakdown"), ("split", "split_breakdown")):
        for value, idx in df.groupby(col).groups.items():
            indices = list(idx)
            n = sum(bool(profile_tokens[i]) for i in indices)
            covered = sum(bool(profile_tokens[i] & (left_words | right_words)) for i in indices)
            report[dest][str(value)] = {
                "nonempty_profiles": n,
                "profiles_with_candidate_word": covered,
                "coverage_pct": round(100 * covered / n, 2) if n else 0,
            }

    out_file = OUT / "coverage_report.json"
    out_file.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    print(f"\nSaved: {out_file}")

if __name__ == "__main__":
    main()
