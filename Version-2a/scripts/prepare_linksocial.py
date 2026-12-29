#!/usr/bin/env python3
"""Build leakage-aware LINKSOCIAL pair features. Run from Version-2."""
import json
import random
import re
from collections import Counter
from difflib import SequenceMatcher
from itertools import combinations
from pathlib import Path
from urllib.parse import urlparse

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.neighbors import NearestNeighbors

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "data/source/LINKSOCIAL/3.profile.data"
OUT = ROOT / "data/cross_platform/linksocial"
SEED = 42
PLATFORMS = ("googleplus", "instagram", "twitter")
PLATFORM_PAIRS = (("googleplus", "instagram"), ("googleplus", "twitter"),
                  ("instagram", "twitter"))


def text(value):
    if value is None:
        return ""
    if isinstance(value, str):
        return value.strip()
    if isinstance(value, (list, tuple, set)):
        return " ".join(str(x).strip() for x in value if x is not None).strip()
    if isinstance(value, dict):
        return " ".join(f"{k} {v}" for k, v in sorted(value.items())).strip()
    return str(value).strip()


def clean(value):
    return re.sub(r"\s+", " ", text(value).casefold()).strip()


def platform_from_name(name):
    name = name.casefold()
    return next((p for p in PLATFORMS if name.startswith(p + "-")), None)


def load_profiles():
    if not SOURCE.is_dir():
        raise FileNotFoundError(SOURCE)
    identities = sorted(p for p in SOURCE.iterdir() if p.is_dir())
    records, problems = [], []
    for folder in identities:
        files = sorted(folder.glob("*.json"))
        found = {}
        for path in files:
            platform = platform_from_name(path.name)
            if platform is None or platform in found:
                problems.append(f"Unexpected/duplicate profile: {path}")
                continue
            try:
                raw = json.loads(path.read_text(encoding="utf-8"))
            except Exception as exc:
                problems.append(f"Invalid JSON {path}: {exc}")
                continue
            if not isinstance(raw, dict):
                problems.append(f"JSON is not an object: {path}")
                continue
            found[platform] = (path, raw)
        if len(files) != 3 or set(found) != set(PLATFORMS):
            problems.append(f"{folder.name}: expected 3 platform profiles; got {sorted(found)}")
            continue
        for platform in PLATFORMS:
            path, raw = found[platform]
            bigrams = raw.get("bigrams", [])
            if not isinstance(bigrams, list):
                bigrams = text(bigrams).split()
            records.append({
                "identity_id": folder.name,  # label/audit key only
                "platform": platform,
                "profile_file": str(path.relative_to(ROOT)),
                "username": text(raw.get("userName")),
                "full_name": text(raw.get("fullName")),
                "bio": text(raw.get("bio")),
                "external_url": text(raw.get("externalUrl")),
                "bigrams": [clean(x) for x in bigrams],
                "location": text(raw.get("location")),
                "picture_url": text(raw.get("pictureURL")),
                "output_profile_name_present": bool(text(raw.get("outputProfileName"))),
            })
    if problems:
        raise ValueError(f"{len(problems)} source problem(s):\n" + "\n".join(problems[:20]))
    df = pd.DataFrame(records)
    if len(df) != len(identities) * 3 or df.duplicated(["identity_id", "platform"]).any():
        raise AssertionError("Profile count or identity/platform uniqueness check failed")
    return df.sort_values(["identity_id", "platform"]).reset_index(drop=True)


def split_identities(ids):
    train, holdout = train_test_split(sorted(ids), test_size=.30,
                                      random_state=SEED, shuffle=True)
    valid, test = train_test_split(holdout, test_size=.50,
                                   random_state=SEED, shuffle=True)
    return pd.DataFrame(
        [(x, "train") for x in train] +
        [(x, "validation") for x in valid] +
        [(x, "test") for x in test],
        columns=["identity_id", "split"]
    )


def token_set(value):
    return set(re.findall(r"[a-z0-9]+", clean(value)))


def ngrams(value, n=2):
    value = clean(value)
    return ({value} if value and len(value) < n else
            {value[i:i+n] for i in range(len(value)-n+1)} if value else set())


def jaccard(a, b):
    return len(a & b) / len(a | b) if a | b else 0.0


def cosine_sets(a, b):
    return len(a & b) / np.sqrt(len(a)*len(b)) if a and b else 0.0


def str_features(a, b, prefix):
    a, b = clean(a), clean(b)
    return {
        f"{prefix}_ratio": SequenceMatcher(None, a, b).ratio() if a and b else 0.0,
        f"{prefix}_char2_jaccard": jaccard(ngrams(a), ngrams(b)),
        f"{prefix}_char2_cosine": cosine_sets(ngrams(a), ngrams(b)),
        f"{prefix}_token_jaccard": jaccard(token_set(a), token_set(b)),
        f"{prefix}_both_present": int(bool(a) and bool(b)),
        f"{prefix}_either_present": int(bool(a) or bool(b)),
    }


def domains(value):
    result = set()
    for item in re.split(r"[\s,;]+", value or ""):
        item = item.strip().strip("()[]{}<>.,;")
        if not item:
            continue
        try:
            host = (urlparse(item if "://" in item else "//" + item).hostname or "").casefold()
            if host.startswith("www."):
                host = host[4:]
            if host:
                result.add(host)
        except ValueError:
            pass
    return result


def pair_features(a, b):
    f = {}
    for field, prefix in (("username", "username"), ("full_name", "full_name"),
                          ("bio", "bio"), ("location", "location")):
        f.update(str_features(a[field], b[field], prefix))
    da, db = domains(a["external_url"]), domains(b["external_url"])
    f.update({
        "external_url_domain_jaccard": jaccard(da, db),
        "external_url_domain_cosine": cosine_sets(da, db),
        "external_url_exact_domain_match": int(bool(da & db)),
        "external_url_both_present": int(bool(da) and bool(db)),
        "external_url_either_present": int(bool(da) or bool(db)),
        "external_url_count_min": min(len(da), len(db)),
        "external_url_count_max": max(len(da), len(db)),
    })
    ba, bb = set(a["bigrams"]), set(b["bigrams"])
    f.update({
        "bigrams_jaccard": jaccard(ba, bb),
        "bigrams_cosine": cosine_sets(ba, bb),
        "bigrams_both_present": int(bool(ba) and bool(bb)),
        "bigrams_either_present": int(bool(ba) or bool(bb)),
    })
    pa, pb = a["picture_url"], b["picture_url"]
    f.update({
        "picture_both_present": int(bool(pa) and bool(pb)),
        "picture_either_present": int(bool(pa) or bool(pb)),
        "picture_url_exact_match": int(bool(pa) and pa == pb),
    })
    return f


def search_text(profile):
    return " ".join((profile["username"], profile["full_name"])).strip() or "unknownprofile"


def hard_negative_map(left, right):
    """Nearest username/full-name lexical match from a different identity."""
    corpus = [search_text(p) for p in left + right]
    vec = TfidfVectorizer(analyzer="char", ngram_range=(2, 4),
                          max_features=150000, sublinear_tf=True,
                          dtype=np.float32)
    matrix = vec.fit_transform(corpus)
    lm, rm = matrix[:len(left)], matrix[len(left):]
    nn = NearestNeighbors(n_neighbors=min(12, len(right)),
                          metric="cosine", algorithm="brute", n_jobs=-1)
    nn.fit(rm)
    distances, indices = nn.kneighbors(lm)
    result = {}
    for i, lp in enumerate(left):
        for j in indices[i]:
            rp = right[int(j)]
            if rp["identity_id"] != lp["identity_id"]:
                result[lp["identity_id"]] = rp["identity_id"]
                break
    return result


def build_pairs(profiles, split_map):
    lookup = {(r.identity_id, r.platform): r._asdict()
              for r in profiles.itertuples(index=False)}
    split_lookup = dict(zip(split_map.identity_id, split_map.split))
    rng = random.Random(SEED)
    rows, counter = [], 0
    for split in ("train", "validation", "test"):
        ids = sorted(uid for uid, s in split_lookup.items() if s == split)
        for pa, pb in PLATFORM_PAIRS:
            left = [lookup[(uid, pa)] for uid in ids]
            right = [lookup[(uid, pb)] for uid in ids]
            hard = hard_negative_map(left, right)
            for uid in ids:
                a, positive_b = lookup[(uid, pa)], lookup[(uid, pb)]

                def add(uid_b, b, label, kind):
                    nonlocal counter
                    counter += 1
                    rows.append({
                        "pair_id": f"{split}_{pa}_{pb}_{counter:08d}",
                        "split": split, "platform_pair": f"{pa}__{pb}",
                        "identity_a": uid, "identity_b": uid_b,
                        "profile_a": a["profile_file"], "profile_b": b["profile_file"],
                        "label": int(label), "negative_type": kind,
                    })

                add(uid, positive_b, 1, "positive")
                hard_uid = hard.get(uid)
                if hard_uid:
                    add(hard_uid, lookup[(hard_uid, pb)], 0, "hard")
                candidates = [x for x in ids if x != uid and x != hard_uid]
                if candidates:
                    random_uid = rng.choice(candidates)
                    add(random_uid, lookup[(random_uid, pb)], 0, "random")
    frame = pd.DataFrame(rows)
    if frame.duplicated(["split", "platform_pair", "identity_a", "identity_b"]).any():
        raise AssertionError("Duplicate pairs detected")
    return frame


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    profiles = load_profiles()
    split_map = split_identities(profiles.identity_id.unique().tolist())
    profiles = profiles.merge(split_map, on="identity_id", validate="many_to_one")
    if not (profiles.groupby("identity_id").split.nunique() == 1).all():
        raise AssertionError("Identity leakage across splits")
    pairs = build_pairs(profiles, split_map)

    p_lookup = {r.profile_file: r._asdict()
                for r in profiles.itertuples(index=False)}
    feats = [pair_features(p_lookup[r.profile_a], p_lookup[r.profile_b])
             for r in pairs.itertuples(index=False)]
    pair_features_df = pd.concat(
        [pairs.reset_index(drop=True),
         pd.DataFrame(feats).replace([np.inf, -np.inf], np.nan).fillna(0)],
        axis=1
    )

    profiles.to_parquet(OUT / "profiles.parquet", index=False)
    split_map.to_parquet(OUT / "identity_splits.parquet", index=False)
    pairs.to_parquet(OUT / "identity_pairs.parquet", index=False)
    pair_features_df.to_parquet(OUT / "pair_features.parquet", index=False)

    split_sets = {s: set(split_map.loc[split_map.split == s, "identity_id"])
                  for s in ("train", "validation", "test")}
    if any(split_sets[a] & split_sets[b]
           for a, b in combinations(split_sets, 2)):
        raise AssertionError("Split identity overlap")
    feature_cols = [c for c in pair_features_df.columns if c not in {
        "pair_id", "split", "platform_pair", "identity_a", "identity_b",
        "profile_a", "profile_b", "label", "negative_type"
    }]
    manifest = {
        "source": str(SOURCE.relative_to(ROOT)),
        "seed": SEED,
        "identity_counts": {s: len(v) for s, v in split_sets.items()},
        "profile_count": len(profiles),
        "profiles_by_platform": profiles.platform.value_counts().to_dict(),
        "pair_count": len(pairs),
        "pairs_by_split": pairs.split.value_counts().to_dict(),
        "pairs_by_platform_pair": pairs.platform_pair.value_counts().to_dict(),
        "labels": pairs.label.value_counts().to_dict(),
        "negative_types": pairs.loc[pairs.label == 0, "negative_type"].value_counts().to_dict(),
        "feature_columns": feature_cols,
        "split_proportions": {"train": 0.70, "validation": 0.15, "test": 0.15},
        "negative_sampling": "up to one lexical hard negative and one random negative per positive",
        "hard_negative_method": "character TF-IDF cosine nearest neighbor on username + full_name within split",
        "exclusions": ["identity directory name", "outputProfileName", "raw picture URL",
                       "profile paths", "pair IDs", "negative_type", "split"],
        "notes": ["Bigrams are derived from username/full-name evidence, not an independent modality.",
                  "Picture URLs are not downloaded; only presence and exact equality are features.",
                  "LINKSOCIAL is a static-profile benchmark, not a temporal event dataset."]
    }
    (OUT / "manifest.json").write_text(json.dumps(manifest, indent=2, default=str),
                                        encoding="utf-8")
    print("Preparation complete:", OUT)
    print("Profiles:", len(profiles), "| identities:", manifest["identity_counts"])
    print("Pairs:", len(pairs), "| labels:", manifest["labels"])
    print("Negative types:", manifest["negative_types"])
    print("Numeric features:", len(feature_cols))
    print("Manifest:", OUT / "manifest.json")


if __name__ == "__main__":
    main()
