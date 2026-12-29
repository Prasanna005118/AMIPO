#!/usr/bin/env python3
"""AMIPO LINKSOCIAL field-aware bio/location protector experiment.

Uses the existing LINKSOCIAL profile/pair files and scripts.prepare_linksocial.pair_features.
Username and full_name are deliberately left unchanged. Existing username/full_name
bigrams are preserved. Bio bigrams are a separate derived signal used only by the
bio surrogate; they are never written over the existing `bigrams` column.

Uses the actual LINKSOCIAL schema:
- profiles.parquet is keyed by profile_file
- identity_pairs.parquet references profiles through profile_a/profile_b
- pair_features are rebuilt using scripts.prepare_linksocial.pair_features
"""
from __future__ import annotations
import argparse, json, re, subprocess, time, unicodedata
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, average_precision_score, f1_score
from sklearn.pipeline import FeatureUnion
from sklearn.preprocessing import normalize


def clean_text(x: Any) -> str:
    if pd.isna(x): return ""
    s = unicodedata.normalize("NFKC", str(x)).casefold()
    s = re.sub(r"\s+", " ", s)
    return s.strip()

URL_RE = re.compile(r"(?i)\b(?:https?://|www\.)\S+|\b[\w.+-]+@[\w.-]+\.[a-z]{2,}\b")
HANDLE_RE = re.compile(r"(?<!\w)@[A-Za-z0-9_.-]{2,}")

# Conservative, deterministic entity/generalization rules. This intentionally avoids
# guessing entities from arbitrary text; spaCy NER can be added after this baseline.
PLACE_PATTERNS = [
    (re.compile(r"\b(new york city|nyc)\b", re.I), "New York"),
    (re.compile(r"\b(hyderabad|secunderabad)\b", re.I), "Telangana"),
    (re.compile(r"\b(bengaluru|bangalore)\b", re.I), "Karnataka"),
    (re.compile(r"\b(mumbai|bombay)\b", re.I), "Maharashtra"),
    (re.compile(r"\b(chennai|madras)\b", re.I), "Tamil Nadu"),
    (re.compile(r"\b(delhi|new delhi)\b", re.I), "India"),
]


def normalize_bio(value: Any) -> str:
    s = unicodedata.normalize("NFKC", "" if pd.isna(value) else str(value))
    s = URL_RE.sub(" ", s)
    s = HANDLE_RE.sub(" ", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s


def generalize_bio(value: Any) -> str:
    s = normalize_bio(value)
    for pattern, replacement in PLACE_PATTERNS:
        s = pattern.sub(replacement, s)
    # Strip long digit sequences that often encode phone/contact identifiers.
    s = re.sub(r"(?<!\w)\+?\d[\d ()-]{7,}\d(?!\w)", " contact ", s)
    return re.sub(r"\s+", " ", s).strip()


def generalize_location(value: Any, level: str) -> str:
    s = "" if pd.isna(value) else str(value).strip()
    if not s or level == "none": return s
    parts = [p.strip() for p in re.split(r"[,|/]", s) if p.strip()]
    if level == "city": return parts[0] if parts else s
    if level == "state": return parts[-2] if len(parts) >= 2 else (parts[0] if parts else s)
    if level == "country": return parts[-1] if parts else s
    if level == "remove": return ""
    return s


def bio_bigrams(text: str) -> str:
    # Separate from the dataset's existing username/full-name `bigrams` field.
    s = clean_text(text)
    return " ".join(s[i:i+2] for i in range(max(0, len(s)-1)))


def ollama_rewrites(text: str, model: str, n: int, timeout: int) -> list[str]:
    if not text.strip(): return [text]
    prompt = (
        "Rewrite this short social profile bio in natural English. Preserve every factual claim, "
        "the person's interests, profession and intent. Do not add facts, names, places, employers, "
        "schools, URLs, handles, emails or numbers. Avoid copying distinctive phrasing. Return ONLY "
        "the rewritten bio, no quotation marks or explanation.\nBIO: " + text
    )
    candidates = []
    for seed in range(n):
        cmd = ["ollama", "run", model, prompt]
        try:
            p = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, check=True)
            candidate = p.stdout.strip().strip('"').strip()
            candidate = normalize_bio(candidate)
            if candidate and candidate not in candidates: candidates.append(candidate)
        except (subprocess.SubprocessError, FileNotFoundError) as e:
            print(f"[WARN] Ollama candidate failed: {e}")
            break
    return candidates or [text]


def pair_text_features(a: str, b: str, prefix: str) -> dict[str, float]:
    # Similarity features for the lightweight field surrogate.
    wa, wb = clean_text(a), clean_text(b)
    char_vec = TfidfVectorizer(analyzer="char", ngram_range=(2,5), min_df=1)
    word_vec = TfidfVectorizer(analyzer="word", ngram_range=(1,2), min_df=1, token_pattern=r"(?u)\b\w+\b")
    out = {}
    for name, vec in (("char", char_vec), ("word", word_vec)):
        try:
            mat = vec.fit_transform([wa, wb])
            out[f"{prefix}_{name}_cosine"] = float((mat[0] @ mat[1].T).toarray()[0,0])
        except ValueError:
            out[f"{prefix}_{name}_cosine"] = 0.0
    ba, bb = bio_bigrams(wa), bio_bigrams(wb)
    out[f"{prefix}_bigram_cosine"] = pair_text_features_basic(ba, bb)
    return out


def pair_text_features_basic(a: str, b: str) -> float:
    aa, bb = set(a.split()), set(b.split())
    return len(aa & bb) / len(aa | bb) if aa or bb else 0.0


def build_features(profiles: pd.DataFrame, pairs: pd.DataFrame, project_root: Path) -> pd.DataFrame:
    import sys
    sys.path.insert(0, str(project_root))
    try:
        from scripts.prepare_linksocial import pair_features
    except Exception as e:
        raise RuntimeError("Could not import scripts.prepare_linksocial.pair_features. Run from the AMIPO project root.") from e
    rows = []
    # LINKSOCIAL pairs reference profile_file paths, not positional row indices.
    # Build an exact lookup and fail clearly if a pair references a missing profile.
    if "profile_file" not in profiles.columns:
        raise ValueError("profiles.parquet is missing profile_file")
    profile_records = profiles.set_index("profile_file", drop=False).to_dict("index")
    missing_refs = (set(pairs["profile_a"].astype(str)) | set(pairs["profile_b"].astype(str))) - set(profile_records)
    if missing_refs:
        examples = sorted(missing_refs)[:5]
        raise ValueError(f"Pairs reference {len(missing_refs)} profile_file values absent from profiles.parquet; examples: {examples}")
    for r in pairs.itertuples(index=False):
        a = profile_records[str(r.profile_a)]
        b = profile_records[str(r.profile_b)]
        f = pair_features(a, b)
        # Include explicit bio features without changing the original `bigrams` meaning.
        f.update(pair_text_features(str(a.get("bio", "")), str(b.get("bio", "")), "bio"))
        rows.append(f)
    return pd.DataFrame(rows).replace([np.inf, -np.inf], 0).fillna(0)


def rank_metrics(y: np.ndarray, scores: np.ndarray, pairs: pd.DataFrame) -> dict:
    # Rank each positive against all candidates sharing identity_a and platform_pair.
    work = pairs[["identity_a", "platform_pair"]].copy()
    work["label"] = y
    work["score"] = scores
    ranks = []
    for _, g in work.groupby(["identity_a", "platform_pair"], sort=False):
        pos = g[g.label == 1]
        if pos.empty: continue
        ps = float(pos.score.max())
        ranks.append(1 + int((g.score > ps).sum()))
    if not ranks: return {"mrr": None, "map": None, "top1": None, "top5": None, "top10": None, "mean_true_rank": None}
    r = np.asarray(ranks)
    return {"mrr": float(np.mean(1/r)), "map": float(np.mean(1/r)), "top1": float(np.mean(r<=1)),
            "top5": float(np.mean(r<=5)), "top10": float(np.mean(r<=10)), "mean_true_rank": float(np.mean(r))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="data/cross_platform/linksocial")
    ap.add_argument("--output-dir", default="results/protectors/field_aware")
    ap.add_argument("--bio-mode", choices=["normalize", "generalize", "rewrite"], default="generalize")
    ap.add_argument("--location-level", choices=["none", "city", "state", "country", "remove"], default="state")
    ap.add_argument("--ollama-model", default="qwen2.5:1.5b")
    ap.add_argument("--rewrite-n", type=int, default=4)
    ap.add_argument("--max-rewrite-bios", type=int, default=200)
    ap.add_argument("--timeout", type=int, default=90)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    root = Path.cwd(); data = root / args.data_dir; out = root / args.output_dir
    out.mkdir(parents=True, exist_ok=True)
    profiles = pd.read_parquet(data / "profiles.parquet").reset_index(drop=True)
    pairs = pd.read_parquet(data / "identity_pairs.parquet").reset_index(drop=True)
    required = {"profile_a", "profile_b", "label", "split", "platform_pair", "identity_a", "identity_b"}
    missing = required - set(pairs.columns)
    if missing: raise ValueError(f"identity_pairs.parquet missing required columns: {sorted(missing)}")
    profile_required = {"profile_file", "bio", "location", "username", "full_name", "bigrams"}
    missing_profiles = profile_required - set(profiles.columns)
    if missing_profiles: raise ValueError(f"profiles.parquet missing required columns: {sorted(missing_profiles)}")
    duplicate_profile_files = profiles["profile_file"].duplicated().sum()
    if duplicate_profile_files:
        raise ValueError(f"profiles.parquet contains {duplicate_profile_files} duplicate profile_file values; refusing ambiguous pair lookup")

    transformed = profiles.copy()
    transformed["bio_original"] = transformed["bio"].fillna("").astype(str)
    transformed["location_original"] = transformed["location"].fillna("").astype(str)
    if args.bio_mode == "normalize":
        transformed["bio"] = transformed["bio"].map(normalize_bio)
    elif args.bio_mode == "generalize":
        transformed["bio"] = transformed["bio"].map(generalize_bio)
    else:
        # Generalize first, then rewrite a bounded sample; untouched profiles retain generalized bio.
        transformed["bio"] = transformed["bio"].map(generalize_bio)
        rng = np.random.default_rng(args.seed)
        eligible = np.flatnonzero(transformed["bio"].fillna("").astype(str).str.len().to_numpy() > 0)
        chosen = set(rng.choice(eligible, min(args.max_rewrite_bios, len(eligible)), replace=False).tolist())
        cache = {}
        for i in sorted(chosen):
            original = str(transformed.at[i, "bio"])
            if original not in cache:
                candidates = ollama_rewrites(original, args.ollama_model, args.rewrite_n, args.timeout)
                # Simple semantic guard: reject extreme length changes and empty rewrites.
                candidates = [c for c in candidates if c and 0.55 <= len(c)/max(1,len(original)) <= 1.8]
                cache[original] = candidates[0] if candidates else original
            transformed.at[i, "bio"] = cache[original]
    transformed["location"] = transformed["location"].map(lambda x: generalize_location(x, args.location_level))
    # Preserve username/full_name and existing username/full-name-derived bigrams exactly.
    for col in ("username", "full_name", "bigrams"):
        if col in profiles and not transformed[col].equals(profiles[col]):
            raise AssertionError(f"Unexpected modification to protected invariant: {col}")
    transformed.to_parquet(out / "profiles_transformed.parquet", index=False)

    project_root = root
    X = build_features(transformed, pairs, project_root)
    X.to_parquet(out / "transformed_pair_features.parquet", index=False)
    y = pairs["label"].astype(int).to_numpy()
    split = pairs["split"].astype(str).str.lower().to_numpy()
    from catboost import CatBoostClassifier
    train = np.isin(split, ["train"]); val = np.isin(split, ["validation", "val"]); test = np.isin(split, ["test"])
    if not train.any() or not val.any() or not test.any(): raise ValueError(f"Unexpected split values: {sorted(set(split))}")
    model = CatBoostClassifier(iterations=1200, depth=6, learning_rate=0.03, loss_function="Logloss",
        eval_metric="AUC", auto_class_weights="Balanced", random_seed=args.seed, verbose=100,
        allow_writing_files=False)
    model.fit(X.loc[train], y[train], eval_set=(X.loc[val], y[val]), early_stopping_rounds=100, verbose=100)
    val_scores = model.predict_proba(X.loc[val])[:,1]
    thresholds = np.linspace(0.05, 0.95, 181)
    threshold = float(max(thresholds, key=lambda t: f1_score(y[val], val_scores >= t)))
    test_scores = model.predict_proba(X.loc[test])[:,1]
    test_y = y[test]
    metrics = {"threshold": threshold, "f1": float(f1_score(test_y, test_scores >= threshold)),
               "roc_auc": float(roc_auc_score(test_y, test_scores)),
               "pr_auc": float(average_precision_score(test_y, test_scores))}
    test_pairs = pairs.loc[test].reset_index(drop=True)
    metrics.update(rank_metrics(test_y, test_scores, test_pairs))
    model.save_model(str(out / "adaptive_catboost.cbm"))
    report = {"experiment": "field_aware_bio_location", "bio_mode": args.bio_mode,
              "location_level": args.location_level, "rewrite_model": args.ollama_model if args.bio_mode == "rewrite" else None,
              "rewrite_n": args.rewrite_n if args.bio_mode == "rewrite" else None,
              "profiles": len(profiles), "pairs": len(pairs), "feature_count": int(X.shape[1]),
              "features": list(X.columns), "metrics_test": metrics,
              "unchanged_fields": ["username", "full_name", "bigrams"],
              "note": "Adaptive attacker trained on transformed pair features. No test labels used for transformation selection."}
    (out / "summary.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))
    print(f"\nSaved results to: {out}")

if __name__ == "__main__": main()
