
from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
from nltk import pos_tag
from nltk.corpus import stopwords, wordnet
from nltk.wsd import lesk
from pandas.testing import assert_frame_equal


# ------------------------------------------------------------
# PATHS AND CONFIGURATION
# ------------------------------------------------------------

ROOT = Path(__file__).resolve().parents[1]

INPUT = ROOT / "data/cross_platform/linksocial/profiles.parquet"
OUTPUT_DIR = ROOT / "results/protectors/research/fasp_v3"

REVIEW_FILE = OUTPUT_DIR / "candidate_review.csv"
AUDIT_FILE = OUTPUT_DIR / "transformation_audit.csv"
SCORES_FILE = OUTPUT_DIR / "vulnerability_scores.csv"
OUTPUT_FILE = OUTPUT_DIR / "linksocial_profiles_protected.parquet"
MANIFEST_FILE = OUTPUT_DIR / "run_manifest.json"

SEED = 42

TEXT_COLUMN = "bio"
IDENTITY_COLUMN = "identity_id"
PLATFORM_COLUMN = "platform"
SPLIT_COLUMN = "split"

MIN_WORD_LENGTH = 4
MIN_TOKEN_SUPPORT = 3
MIN_VULNERABILITY = 0.001

MAX_REPLACEMENTS_PER_PROFILE = 2
MAX_REPLACEMENT_FRACTION = 0.15
MIN_BIO_LENGTH = 20

MAX_CONTEXT_EXAMPLES = 5

TOKEN_PATTERN = re.compile(
    r"[^\W\d_]+(?:['’-][^\W\d_]+)*",
    re.UNICODE,
)

PROTECTED_SPAN_PATTERN = re.compile(
    r"https?://\S+|"
    r"www\.\S+|"
    r"[\w.+-]+@[\w.-]+\.[A-Za-z]{2,}|"
    r"[@#][\w]+",
    re.IGNORECASE,
)

STOPWORDS = set(stopwords.words("english"))


# ------------------------------------------------------------
# SHARED HELPERS
# ------------------------------------------------------------

def normalise(token: str) -> str:
    return token.casefold().replace("’", "'")


def penn_to_wordnet(tag: str):
    if tag.startswith("NN"):
        return wordnet.NOUN
    if tag.startswith("VB"):
        return wordnet.VERB
    if tag.startswith("JJ"):
        return wordnet.ADJ
    if tag.startswith("RB"):
        return wordnet.ADV
    return None


def penn_to_category(tag: str) -> str | None:
    if tag.startswith("NN"):
        return "noun"
    if tag.startswith("VB"):
        return "verb"
    if tag.startswith("JJ"):
        return "adjective"
    if tag.startswith("RB"):
        return "adverb"
    return None


def protected_span_overlap(
    text: str,
    start: int,
    end: int,
) -> bool:
    return any(
        start < match.end() and end > match.start()
        for match in PROTECTED_SPAN_PATTERN.finditer(text)
    )


def is_protected_token(token: str) -> bool:
    if not token or len(token) < MIN_WORD_LENGTH:
        return True

    if any(char.isdigit() for char in token):
        return True

    if not token.isalpha():
        return True

    if token.isupper() and len(token) > 1:
        return True

    # Conservative protection: avoid names, titles and
    # sentence-initial capitalised words.
    if token.istitle():
        return True

    if normalise(token) in STOPWORDS:
        return True

    return False


def preserve_case(source: str, replacement: str) -> str:
    if source.isupper():
        return replacement.upper()

    if source.istitle():
        return replacement.capitalize()

    return replacement.lower()


def deterministic_choice(values: list[str], key: str) -> str:
    values = sorted(set(values))
    digest = hashlib.sha256(key.encode("utf-8")).hexdigest()
    index = int(digest[:12], 16) % len(values)
    return values[index]


# ------------------------------------------------------------
# STAGE 1: VULNERABILITY ESTIMATION
# ------------------------------------------------------------

def estimate_vulnerability(profiles: pd.DataFrame):
    """
    Estimate lexical cross-platform recurrence using TRAIN only.

    V(w) = R(w) * IDF(w)

    R(w): fraction of training identities where the token occurs
          on at least two platforms.

    IDF(w): normalised inverse identity frequency.
    """

    train = profiles[
        profiles[SPLIT_COLUMN].astype(str).str.lower() == "train"
    ]

    if train.empty:
        raise ValueError("No training profiles found.")

    token_platforms = defaultdict(lambda: defaultdict(set))

    for _, row in train.iterrows():
        identity = str(row[IDENTITY_COLUMN])
        platform = str(row[PLATFORM_COLUMN])
        bio = row[TEXT_COLUMN]

        if not isinstance(bio, str):
            continue

        tokens = {
            normalise(match.group())
            for match in TOKEN_PATTERN.finditer(bio)
            if len(match.group()) >= MIN_WORD_LENGTH
        }

        for token in tokens:
            token_platforms[token][identity].add(platform)

    train_identities = train[IDENTITY_COLUMN].dropna().astype(str).unique()
    identity_count = len(train_identities)

    if identity_count == 0:
        raise ValueError("No training identities found.")

    denominator = math.log(identity_count + 1)
    scores = {}

    rows = []

    for token, identity_map in token_platforms.items():
        identity_frequency = len(identity_map)

        cross_platform_support = sum(
            len(platforms) >= 2
            for platforms in identity_map.values()
        )

        recurrence = cross_platform_support / identity_count

        inverse_frequency = (
            math.log(
                (identity_count + 1) / (identity_frequency + 1)
            ) / denominator
        )

        score = recurrence * inverse_frequency

        scores[token] = score

        rows.append({
            "token": token,
            "identity_frequency": identity_frequency,
            "cross_platform_support": cross_platform_support,
            "recurrence": recurrence,
            "inverse_identity_frequency": inverse_frequency,
            "vulnerability": score,
            "eligible_by_threshold": (
                cross_platform_support >= MIN_TOKEN_SUPPORT
                and score >= MIN_VULNERABILITY
            ),
        })

    score_frame = pd.DataFrame(rows)

    if not score_frame.empty:
        score_frame = score_frame.sort_values(
            "vulnerability",
            ascending=False,
        )

    return scores, score_frame, identity_count


# ------------------------------------------------------------
# STAGE 2: CONTEXTUAL ELIGIBILITY
# ------------------------------------------------------------

def suggest_wordnet_candidates(
    token: str,
    context_tokens: list[str],
    penn_tag: str,
) -> list[str]:
    """
    WordNet is used only to suggest alternatives.
    Suggestions are never automatically applied.
    """

    wn_pos = penn_to_wordnet(penn_tag)

    if wn_pos is None:
        return []

    sense = lesk(
        context_tokens,
        token.casefold(),
        pos=wn_pos,
    )

    if sense is None:
        return []

    candidates = set()

    for lemma in sense.lemmas():
        candidate = lemma.name().replace("_", " ").casefold()

        # No phrases, hyphens, punctuation or multiword lemmas.
        if not candidate.isalpha():
            continue

        if len(candidate) < MIN_WORD_LENGTH:
            continue

        if candidate == normalise(token):
            continue

        if candidate in STOPWORDS:
            continue

        candidates.add(candidate)

    return sorted(candidates)


def build_contextual_review(
    profiles: pd.DataFrame,
    vulnerability_scores: dict[str, float],
) -> pd.DataFrame:
    """
    Examine TRAIN occurrences and aggregate eligible token/POS pairs.

    Capitalised tokens, proper nouns, protected spans, unsupported
    POS categories and stopwords are excluded.

    The output contains an empty approved_replacement column.
    A human must explicitly fill it before transformations occur.
    """

    train = profiles[
        profiles[SPLIT_COLUMN].astype(str).str.lower() == "train"
    ]

    observations = defaultdict(list)
    rejection_counts = defaultdict(int)

    for _, row in train.iterrows():
        bio = row[TEXT_COLUMN]

        if not isinstance(bio, str) or not bio.strip():
            continue

        matches = list(TOKEN_PATTERN.finditer(bio))
        surfaces = [match.group() for match in matches]

        if not surfaces:
            continue

        tagged = pos_tag(surfaces)
        context_tokens = [normalise(word) for word in surfaces]

        for match, (token, tag) in zip(matches, tagged):
            key = normalise(token)

            if key not in vulnerability_scores:
                continue

            if vulnerability_scores[key] < MIN_VULNERABILITY:
                continue

            if not is_protected_token(token):
                pass
            else:
                rejection_counts[(key, "protected_token")] += 1
                continue

            if protected_span_overlap(
                bio,
                match.start(),
                match.end(),
            ):
                rejection_counts[(key, "protected_span")] += 1
                continue

            # Do not transform proper nouns.
            if tag in {"NNP", "NNPS"}:
                rejection_counts[(key, "proper_noun")] += 1
                continue

            category = penn_to_category(tag)

            if category is None:
                rejection_counts[(key, "unsupported_pos")] += 1
                continue

            context = " ".join(
                surfaces[max(0, matches.index(match) - 5):
                         min(len(surfaces), matches.index(match) + 6)]
            )

            suggestions = suggest_wordnet_candidates(
                token,
                context_tokens,
                tag,
            )

            observations[(key, category, tag)].append({
                "surface": token,
                "context": context,
                "suggestions": suggestions,
            })

    rows = []

    for (token, category, tag), examples in observations.items():
        unique_suggestions = sorted({
            suggestion
            for example in examples
            for suggestion in example["suggestions"]
        })

        contexts = []
        for example in examples:
            if example["context"] not in contexts:
                contexts.append(example["context"])
            if len(contexts) >= MAX_CONTEXT_EXAMPLES:
                break

        rows.append({
            "token": token,
            "pos_category": category,
            "penn_pos": tag,
            "vulnerability": vulnerability_scores[token],
            "training_occurrences": len(examples),
            "wordnet_suggestions": "; ".join(unique_suggestions),
            "example_contexts": " || ".join(contexts),
            "approved_replacement": "",
            "approval_notes": "",
        })

    review = pd.DataFrame(rows)

    if not review.empty:
        review = review.sort_values(
            ["vulnerability", "training_occurrences"],
            ascending=False,
        ).reset_index(drop=True)

    return review


# ------------------------------------------------------------
# STAGE 3: CONSERVATIVE TRANSFORMATION
# ------------------------------------------------------------

def load_approved_replacements(
    review: pd.DataFrame,
) -> dict[tuple[str, str], str]:
    """
    Only explicit human-approved replacements are loaded.

    Replacements are exact-token substitutions. No automatic
    pluralisation, tense conversion or morphological guessing.
    """

    approved = {}

    for _, row in review.iterrows():
        original = normalise(str(row["token"]))
        category = str(row["pos_category"]).strip().lower()
        replacement = str(row["approved_replacement"]).strip()

        if not replacement or replacement.lower() == "nan":
            continue

        replacement = replacement.casefold()

        if not replacement.isalpha():
            raise ValueError(
                f"Invalid replacement for {original}: {replacement}"
            )

        if len(replacement) < MIN_WORD_LENGTH:
            raise ValueError(
                f"Replacement too short for {original}: {replacement}"
            )

        if replacement == original:
            continue

        if category not in {"noun", "verb", "adjective", "adverb"}:
            raise ValueError(
                f"Unsupported POS category for {original}: {category}"
            )

        key = (original, category)

        if key in approved and approved[key] != replacement:
            raise ValueError(
                f"Conflicting replacements for {key}"
            )

        approved[key] = replacement

    return approved


def apply_protection(
    profiles: pd.DataFrame,
    vulnerability_scores: dict[str, float],
    approved: dict[tuple[str, str], str],
):
    """
    Apply approved transformations independently to each bio.

    No identity IDs or counterpart profiles are used during
    transformation.
    """

    protected = profiles.copy(deep=True)
    audit_rows = []

    for position, (index, row) in enumerate(profiles.iterrows()):
        bio = row[TEXT_COLUMN]

        if not isinstance(bio, str):
            continue

        if len(bio.strip()) < MIN_BIO_LENGTH:
            continue

        matches = list(TOKEN_PATTERN.finditer(bio))

        if not matches:
            continue

        surfaces = [match.group() for match in matches]
        tagged = pos_tag(surfaces)
        context_tokens = [normalise(word) for word in surfaces]

        max_allowed = min(
            MAX_REPLACEMENTS_PER_PROFILE,
            max(
                1,
                int(len(matches) * MAX_REPLACEMENT_FRACTION),
            ),
        )

        changes = []

        for match, (token, tag) in zip(matches, tagged):
            key = normalise(token)

            if key not in vulnerability_scores:
                continue

            if vulnerability_scores[key] < MIN_VULNERABILITY:
                continue

            if is_protected_token(token):
                continue

            if protected_span_overlap(
                bio,
                match.start(),
                match.end(),
            ):
                continue

            if tag in {"NNP", "NNPS"}:
                continue

            category = penn_to_category(tag)

            if category is None:
                continue

            replacement = approved.get((key, category))

            if replacement is None:
                continue

            # Conservative exact-form policy:
            # do not infer plural, tense or other inflections.
            if token.casefold() != key:
                continue

            replacement_surface = preserve_case(
                token,
                replacement,
            )

            changes.append({
                "start": match.start(),
                "end": match.end(),
                "original": token,
                "replacement": replacement_surface,
                "pos": tag,
                "category": category,
                "vulnerability": vulnerability_scores[key],
            })

            if len(changes) >= max_allowed:
                break

        if not changes:
            continue

        updated_bio = bio

        for change in reversed(changes):
            updated_bio = (
                updated_bio[:change["start"]]
                + change["replacement"]
                + updated_bio[change["end"]:]
            )

        protected.at[index, TEXT_COLUMN] = updated_bio

        for change in changes:
            audit_rows.append({
                "row_index": index,
                "row_position": position,
                "platform": row.get(PLATFORM_COLUMN, ""),
                "original_bio": bio,
                "protected_bio": updated_bio,
                **change,
            })

    return protected, pd.DataFrame(audit_rows)


# ------------------------------------------------------------
# MAIN PIPELINE
# ------------------------------------------------------------

def main():
    global INPUT, OUTPUT_DIR, REVIEW_FILE, AUDIT_FILE, SCORES_FILE
    global OUTPUT_FILE, MANIFEST_FILE, SEED, TEXT_COLUMN
    parser = argparse.ArgumentParser(description="Run FA-SP v3 with explicit source/config.")
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--text-column", default=TEXT_COLUMN)
    parser.add_argument("--input", default=str(INPUT))
    args = parser.parse_args()
    SEED = args.seed
    TEXT_COLUMN = args.text_column
    INPUT = Path(args.input)
    if not INPUT.is_absolute():
        INPUT = ROOT / INPUT
    OUTPUT_DIR = ROOT / "results/protectors/research/fasp_v3"
    REVIEW_FILE = OUTPUT_DIR / "candidate_review.csv"
    AUDIT_FILE = OUTPUT_DIR / "transformation_audit.csv"
    SCORES_FILE = OUTPUT_DIR / "vulnerability_scores.csv"
    OUTPUT_FILE = OUTPUT_DIR / "linksocial_profiles_protected.parquet"
    MANIFEST_FILE = OUTPUT_DIR / "run_manifest.json"
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    if not INPUT.exists():
        raise FileNotFoundError(INPUT)

    profiles = pd.read_parquet(INPUT)

    required = {
        TEXT_COLUMN,
        IDENTITY_COLUMN,
        PLATFORM_COLUMN,
        SPLIT_COLUMN,
    }

    missing = required - set(profiles.columns)

    if missing:
        raise ValueError(f"Missing dataset columns: {sorted(missing)}")

    # STAGE 1
    print("\n[STAGE 1] Estimating lexical vulnerability...")

    vulnerability_scores, score_frame, train_identity_count = (
        estimate_vulnerability(profiles)
    )

    eligible_count = int(
        (
            (score_frame["cross_platform_support"] >= MIN_TOKEN_SUPPORT)
            & (score_frame["vulnerability"] >= MIN_VULNERABILITY)
        ).sum()
    )

    score_frame.to_csv(SCORES_FILE, index=False)

    print("Training identities:", train_identity_count)
    print("Unique tokens:", len(score_frame))
    print("Threshold-eligible tokens:", eligible_count)

    # STAGE 2
    print("\n[STAGE 2] Building contextual candidate review...")

    fresh_review = build_contextual_review(
        profiles,
        vulnerability_scores,
    )

    # Preserve existing human approvals across repeated runs.
    if REVIEW_FILE.exists():
        previous = pd.read_csv(REVIEW_FILE).fillna("")

        if {
            "token",
            "pos_category",
            "approved_replacement",
            "approval_notes",
        }.issubset(previous.columns):
            previous_approvals = previous[
                [
                    "token",
                    "pos_category",
                    "approved_replacement",
                    "approval_notes",
                ]
            ].drop_duplicates(["token", "pos_category"])

            fresh_review = fresh_review.drop(
                columns=["approved_replacement", "approval_notes"]
            ).merge(
                previous_approvals,
                on=["token", "pos_category"],
                how="left",
            )

            fresh_review["approved_replacement"] = (
                fresh_review["approved_replacement"].fillna("")
            )
            fresh_review["approval_notes"] = (
                fresh_review["approval_notes"].fillna("")
            )

    fresh_review.to_csv(REVIEW_FILE, index=False)

    print("Contextually eligible token/POS combinations:", len(fresh_review))
    print("Review file:", REVIEW_FILE)

    # STAGE 3
    print("\n[STAGE 3] Applying explicitly approved substitutions...")

    approved = load_approved_replacements(fresh_review)

    protected, audit = apply_protection(
        profiles,
        vulnerability_scores,
        approved,
    )

    non_text_columns = [
        column for column in profiles.columns
        if column != TEXT_COLUMN
    ]

    assert_frame_equal(
        profiles[non_text_columns],
        protected[non_text_columns],
        check_dtype=True,
        check_like=False,
    )

    original_bios = profiles[TEXT_COLUMN].fillna("").astype(str)
    protected_bios = protected[TEXT_COLUMN].fillna("").astype(str)

    changed = original_bios != protected_bios

    protected.to_parquet(OUTPUT_FILE, index=False)
    audit.to_csv(AUDIT_FILE, index=False)

    manifest = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "version": "fasp_v3",
        "input": str(INPUT.relative_to(ROOT)),
        "output": str(OUTPUT_FILE.relative_to(ROOT)),
        "rows": len(profiles),
        "training_identities": train_identity_count,
        "unique_training_tokens": len(score_frame),
        "threshold_eligible_tokens": eligible_count,
        "contextually_eligible_token_pos_pairs": len(fresh_review),
        "approved_replacements": len(approved),
        "changed_profiles": int(changed.sum()),
        "unchanged_profiles": int((~changed).sum()),
        "changed_profile_rate": float(changed.mean()),
        "replacement_count": len(audit),
        "vulnerability_threshold": MIN_VULNERABILITY,
        "non_bio_columns_unchanged": True,
        "original_bigrams_preserved": True,
        "wordnet_used_for_suggestions_only": True,
        "human_approval_required": True,
    }

    MANIFEST_FILE.write_text(
        json.dumps(manifest, indent=2),
        encoding="utf-8",
    )

    print("\n[COMPLETE]")
    print(json.dumps(manifest, indent=2))
    print("\nArtifacts:", OUTPUT_DIR)


if __name__ == "__main__":
    main()

