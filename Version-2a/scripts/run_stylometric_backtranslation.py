
#!/usr/bin/env python3
"""
AMIPO: Stylometric Back-Translation Protector (Pilot)

Pipeline:
    English bio -> German -> English

Design:
    1. Select training identities only.
    2. Keep all non-empty profiles belonging to selected identities.
    3. Conservatively identify English-language bios.
    4. Back-translate eligible bios using locally cached models.
    5. Select candidates using content-word overlap.
    6. Preserve empty bios, non-English bios, validation/test rows,
       and all non-bio columns.
    7. Save protected data, candidate audit, and run manifest.

IMPORTANT:
    Content overlap is only a lexical preservation proxy.
    It is NOT semantic similarity or a privacy metric.
    Privacy improvement must be established separately using attackers.
"""

from __future__ import annotations

import argparse
import json
import logging
import random
import re
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from transformers import (
    AutoModelForSeq2SeqLM,
    AutoTokenizer,
)


# ---------------------------------------------------------
# PATHS AND CONFIGURATION
# ---------------------------------------------------------

ROOT = Path(__file__).resolve().parents[1]

INPUT_PATH = (
    ROOT / "data/cross_platform/linksocial/profiles.parquet"
)

OUTPUT_DIR = (
    ROOT / "results/protectors/research/stylometric_backtranslation"
)

CACHE_DIR = Path.home() / ".cache/huggingface/hub"

EN_DE_MODEL = (
    CACHE_DIR
    / "models--Helsinki-NLP--opus-mt-en-de"
    / "snapshots"
    / "6183067f769a302e3861815543b9f312c71b0ca4"
)

DE_EN_MODEL = (
    CACHE_DIR
    / "models--Helsinki-NLP--opus-mt-de-en"
    / "snapshots"
    / "1a922f3b32a8e809e17a47d4b32142d8105924e5"
)

LOG = logging.getLogger("amipo.backtranslation")


# ---------------------------------------------------------
# LANGUAGE HEURISTIC
# ---------------------------------------------------------

ENGLISH_MARKERS = {
    "the", "and", "is", "are", "was", "were",
    "with", "for", "from", "of", "to", "in",
    "on", "at", "my", "your", "our", "you",
    "we", "i", "he", "she", "they", "it",
    "this", "that", "have", "has", "had",
    "love", "work", "working", "based",
    "professional", "consultant", "designer",
    "developer", "father", "mother", "coach",
    "writer", "founder", "photographer",
    "business", "marketing", "technology",
    "engineer", "artist", "creative",
}

NON_ENGLISH_MARKERS = {
    # French
    "je", "suis", "mon", "ma", "mes", "chez",
    "avec", "pour", "dans", "une", "des",
    "les", "est", "et", "le", "la", "du",

    # Spanish
    "ella", "ellos", "ellas", "los", "las",
    "una", "con", "para", "soy", "trabajo",

    # German
    "der", "die", "das", "und", "ist",
    "mit", "ein", "eine", "ich",
}


def clean_text(text) -> str:
    if text is None:
        return ""

    if not isinstance(text, str):
        text = str(text)

    return re.sub(r"\s+", " ", text).strip()


def is_english_bio(text: str) -> bool:
    """
    Conservative heuristic for short social-media bios.

    This is not a general-purpose language detector.
    Ambiguous and non-English bios are left unchanged.
    """

    text = clean_text(text)

    if not text:
        return False

    words = re.findall(
        r"[a-zA-ZÀ-ÿ']+",
        text.lower(),
    )

    if len(words) < 5:
        return False

    english_count = sum(
        word in ENGLISH_MARKERS for word in words
    )

    foreign_count = sum(
        word in NON_ENGLISH_MARKERS for word in words
    )

    return (
        english_count >= 2
        and english_count > foreign_count
    )


# ---------------------------------------------------------
# CONTENT PRESERVATION PROXY
# ---------------------------------------------------------

STOPWORDS = {
    "the", "a", "an", "and", "or",
    "is", "are", "was", "were",
    "to", "of", "in", "on", "at",
    "for", "with", "my", "your",
    "i", "we", "you", "he", "she",
    "they", "it", "this", "that",
    "from", "by", "as", "be",
    "am", "me", "our", "their",
}


def extract_content_words(text: str) -> set[str]:
    words = re.findall(
        r"[a-zA-Z0-9]+",
        clean_text(text).lower(),
    )

    return {
        word
        for word in words
        if len(word) > 2 and word not in STOPWORDS
    }


def content_overlap(original: str, candidate: str) -> float:
    """
    Fraction of original content words retained in candidate.

    This is a lexical overlap proxy, not semantic similarity.
    """

    original_words = extract_content_words(original)
    candidate_words = extract_content_words(candidate)

    if not original_words:
        return 0.0

    return (
        len(original_words & candidate_words)
        / len(original_words)
    )


def lexical_similarity(a: str, b: str) -> float:
    from difflib import SequenceMatcher

    return SequenceMatcher(
        None,
        clean_text(a).lower(),
        clean_text(b).lower(),
    ).ratio()


# ---------------------------------------------------------
# MODEL LOADING
# ---------------------------------------------------------

def validate_model_cache(model_path: Path):
    if not model_path.exists():
        raise FileNotFoundError(
            f"Cached model directory not found: {model_path}"
        )

    config = model_path / "config.json"

    if not config.exists():
        raise FileNotFoundError(
            f"Missing model config: {config}"
        )

    weights = [
        model_path / "pytorch_model.bin",
        model_path / "model.safetensors",
    ]

    if not any(
        file.exists() and file.stat().st_size > 1_000_000
        for file in weights
    ):
        raise FileNotFoundError(
            f"No complete model weights found in {model_path}"
        )


def load_translation_model(model_path: Path):
    validate_model_cache(model_path)

    LOG.info("Loading cached model: %s", model_path)

    tokenizer = AutoTokenizer.from_pretrained(
        str(model_path),
        local_files_only=True,
    )

    model = AutoModelForSeq2SeqLM.from_pretrained(
        str(model_path),
        local_files_only=True,
    )

    model.to("cpu")
    model.eval()

    return tokenizer, model


# ---------------------------------------------------------
# TRANSLATION
# ---------------------------------------------------------

def translate(
    texts: list[str],
    tokenizer,
    model,
    batch_size: int = 8,
    max_length: int = 256,
) -> list[str]:

    results = []

    total = len(texts)

    for start in range(0, total, batch_size):
        batch = texts[start:start + batch_size]

        encoded = tokenizer(
            batch,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=max_length,
        )

        with torch.inference_mode():
            generated = model.generate(
                **encoded,
                max_length=max_length,
                num_beams=2,
                do_sample=False,
                early_stopping=True,
            )

        decoded = tokenizer.batch_decode(
            generated,
            skip_special_tokens=True,
        )

        results.extend(
            clean_text(text) for text in decoded
        )

        completed = min(start + batch_size, total)

        LOG.info(
            "Translation progress: %d/%d",
            completed,
            total,
        )

    return results


# ---------------------------------------------------------
# ARGUMENTS
# ---------------------------------------------------------

def parse_args():
    parser = argparse.ArgumentParser(
        description="Run AMIPO back-translation pilot."
    )

    parser.add_argument(
        "--identities",
        type=int,
        default=100,
        help="Number of training identities to sample.",
    )

    parser.add_argument(
        "--batch-size",
        type=int,
        default=8,
    )

    parser.add_argument(
        "--content-threshold",
        type=float,
        default=0.50,
        help="Minimum original content-word overlap.",
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=42,
    )

    return parser.parse_args()


# ---------------------------------------------------------
# MAIN PIPELINE
# ---------------------------------------------------------

def main():

    args = parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
    )

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    torch.set_num_threads(
        min(8, torch.get_num_threads())
    )

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    # -----------------------------------------------------
    # 1. LOAD DATA
    # -----------------------------------------------------

    if not INPUT_PATH.exists():
        raise FileNotFoundError(
            f"Input dataset not found: {INPUT_PATH}"
        )

    df = pd.read_parquet(INPUT_PATH)

    required_columns = {
        "identity_id",
        "platform",
        "bio",
        "split",
    }

    missing = required_columns - set(df.columns)

    if missing:
        raise ValueError(
            f"Missing columns: {sorted(missing)}"
        )

    original_columns = df.columns.tolist()

    df["bio"] = df["bio"].fillna("").astype(str)

    LOG.info("Loaded profiles: %d", len(df))

    train = df[df["split"] == "train"].copy()

    nonempty_train = train[
        train["bio"].str.strip().ne("")
    ].copy()

    LOG.info(
        "Training profiles: %d",
        len(train),
    )

    LOG.info(
        "Training identities: %d",
        train["identity_id"].nunique(),
    )

    LOG.info(
        "Non-empty training bios: %d",
        len(nonempty_train),
    )

    # -----------------------------------------------------
    # 2. SAMPLE TRAINING IDENTITIES
    # -----------------------------------------------------

    available_ids = (
        nonempty_train["identity_id"]
        .dropna()
        .unique()
        .tolist()
    )

    rng = random.Random(args.seed)
    rng.shuffle(available_ids)

    selected_ids = set(
        available_ids[:args.identities]
    )

    # Preserve every non-empty profile belonging to the
    # selected identities.
    pilot = nonempty_train[
        nonempty_train["identity_id"].isin(selected_ids)
    ].copy()

    # Keep the original dataframe index for safe replacement.
    pilot = pilot.reset_index(names="source_index")

    LOG.info(
        "Selected identities: %d",
        len(selected_ids),
    )

    LOG.info(
        "Selected profiles: %d",
        len(pilot),
    )

    if pilot.empty:
        raise RuntimeError(
            "No profiles selected for the pilot."
        )

    originals = [
        clean_text(text)
        for text in pilot["bio"].tolist()
    ]

    # -----------------------------------------------------
    # 3. IDENTIFY ELIGIBLE ENGLISH BIOS
    # -----------------------------------------------------

    english_indices = [
        i
        for i, text in enumerate(originals)
        if is_english_bio(text)
    ]

    non_english_indices = [
        i
        for i in range(len(originals))
        if i not in set(english_indices)
    ]

    LOG.info(
        "English bios eligible for translation: %d",
        len(english_indices),
    )

    LOG.info(
        "Ambiguous/non-English bios left unchanged: %d",
        len(non_english_indices),
    )

    if not english_indices:
        raise RuntimeError(
            "No English bios passed the language heuristic."
        )

    english_texts = [
        originals[i]
        for i in english_indices
    ]

    # -----------------------------------------------------
    # 4. ENGLISH -> GERMAN
    # -----------------------------------------------------

    en_de_tokenizer, en_de_model = load_translation_model(
        EN_DE_MODEL
    )

    german_texts = translate(
        english_texts,
        en_de_tokenizer,
        en_de_model,
        batch_size=args.batch_size,
    )

    del en_de_tokenizer
    del en_de_model

    # -----------------------------------------------------
    # 5. GERMAN -> ENGLISH
    # -----------------------------------------------------

    de_en_tokenizer, de_en_model = load_translation_model(
        DE_EN_MODEL
    )

    backtranslated_texts = translate(
        german_texts,
        de_en_tokenizer,
        de_en_model,
        batch_size=args.batch_size,
    )

    del de_en_tokenizer
    del de_en_model

    # -----------------------------------------------------
    # 6. MAP RESULTS BACK TO ORIGINAL PROFILE POSITIONS
    # -----------------------------------------------------

    german = originals.copy()
    backtranslated = originals.copy()

    for idx, german_text, back_text in zip(
        english_indices,
        german_texts,
        backtranslated_texts,
    ):
        german[idx] = clean_text(german_text)
        backtranslated[idx] = clean_text(back_text)

    # -----------------------------------------------------
    # 7. CANDIDATE EVALUATION AND SELECTION
    # -----------------------------------------------------

    records = []
    selected_texts = []

    for i, row in pilot.iterrows():

        original = originals[i]
        candidate = backtranslated[i]

        eligible = i in english_indices

        overlap = content_overlap(
            original,
            candidate,
        )

        lexical_score = lexical_similarity(
            original,
            candidate,
        )

        changed = (
            bool(candidate)
            and candidate.lower() != original.lower()
        )

        accepted = (
            eligible
            and changed
            and overlap >= args.content_threshold
        )

        chosen = (
            candidate if accepted else original
        )

        selected_texts.append(chosen)

        records.append({
            "source_index": int(row["source_index"]),
            "identity_id": row["identity_id"],
            "platform": row["platform"],
            "language_eligible": eligible,
            "original_bio": original,
            "german_pivot": german[i],
            "backtranslated_bio": candidate,
            "content_overlap": float(overlap),
            "lexical_similarity": float(lexical_score),
            "changed": bool(changed),
            "accepted": bool(accepted),
            "selected_bio": chosen,
        })

    audit = pd.DataFrame(records)

    # -----------------------------------------------------
    # 8. APPLY SELECTED BIOS
    # -----------------------------------------------------

    protected = df.copy()

    changed_count = 0

    for i, row in pilot.iterrows():

        source_index = int(row["source_index"])
        chosen = selected_texts[i]
        original = originals[i]

        if chosen != original:
            protected.at[source_index, "bio"] = chosen
            changed_count += 1

    # -----------------------------------------------------
    # 9. INTEGRITY CHECKS
    # -----------------------------------------------------

    if protected.columns.tolist() != original_columns:
        raise RuntimeError(
            "Column structure changed unexpectedly."
        )

    # Non-bio columns must remain unchanged.
    non_bio_columns = [
        column
        for column in original_columns
        if column != "bio"
    ]

    for column in non_bio_columns:
        if not protected[column].equals(df[column]):
            raise RuntimeError(
                f"Non-bio column modified: {column}"
            )

    # Validation and test bios must remain unchanged.
    untouched_mask = df["split"].isin(
        ["validation", "test"]
    )

    if not protected.loc[untouched_mask, "bio"].equals(
        df.loc[untouched_mask, "bio"]
    ):
        raise RuntimeError(
            "Validation/test bios were modified."
        )

    # Empty bios must remain unchanged.
    empty_mask = df["bio"].str.strip().eq("")

    if not protected.loc[empty_mask, "bio"].equals(
        df.loc[empty_mask, "bio"]
    ):
        raise RuntimeError(
            "Empty bios were modified."
        )

    # -----------------------------------------------------
    # 10. SAVE ARTIFACTS
    # -----------------------------------------------------

    protected_path = (
        OUTPUT_DIR
        / "linksocial_profiles_backtranslated.parquet"
    )

    audit_path = (
        OUTPUT_DIR
        / "backtranslation_candidates.csv"
    )

    manifest_path = (
        OUTPUT_DIR
        / "run_manifest.json"
    )

    protected.to_parquet(
        protected_path,
        index=False,
    )

    audit.to_csv(
        audit_path,
        index=False,
    )

    accepted_count = int(
        audit["accepted"].sum()
    )

    mean_overlap = float(
        audit.loc[
            audit["language_eligible"],
            "content_overlap",
        ].mean()
    )

    mean_lexical_similarity = float(
        audit.loc[
            audit["language_eligible"],
            "lexical_similarity",
        ].mean()
    )

    manifest = {
        "protector": "stylometric_backtranslation_pilot",
        "input": str(INPUT_PATH),
        "output": str(protected_path),
        "audit": str(audit_path),

        "seed": args.seed,

        "selected_identity_count": len(selected_ids),
        "selected_profile_count": len(pilot),

        "english_eligible_count": len(english_indices),
        "non_english_or_ambiguous_count": len(
            non_english_indices
        ),

        "accepted_candidate_count": accepted_count,
        "changed_profile_count": changed_count,

        "content_overlap_threshold": args.content_threshold,

        "mean_content_overlap": (
            mean_overlap
            if np.isfinite(mean_overlap)
            else None
        ),

        "mean_lexical_similarity": (
            mean_lexical_similarity
            if np.isfinite(mean_lexical_similarity)
            else None
        ),

        "translation_models": {
            "english_to_german": str(EN_DE_MODEL),
            "german_to_english": str(DE_EN_MODEL),
        },

        "selection_method": (
            "content-word overlap with conservative "
            "English-language eligibility"
        ),

        "training_split_only": True,
        "validation_modified": False,
        "test_modified": False,
        "empty_bios_modified": False,
        "non_bio_columns_modified": False,

        "semantic_similarity_measured": False,
        "fluency_measured": False,
        "privacy_improvement_established": False,

        "device": "cpu",
    }

    manifest_path.write_text(
        json.dumps(manifest, indent=2),
        encoding="utf-8",
    )

    # -----------------------------------------------------
    # 11. SUMMARY
    # -----------------------------------------------------

    print("\n" + "=" * 55)
    print("STYLOMETRIC BACK-TRANSLATION PILOT COMPLETE")
    print("=" * 55)

    print(f"Training identities:       {train['identity_id'].nunique()}")
    print(f"Selected identities:       {len(selected_ids)}")
    print(f"Selected profiles:         {len(pilot)}")
    print(f"English eligible:          {len(english_indices)}")
    print(f"Non-English/ambiguous:     {len(non_english_indices)}")
    print(f"Accepted candidates:       {accepted_count}")
    print(f"Changed profiles:          {changed_count}")

    if np.isfinite(mean_overlap):
        print(f"Mean content overlap:      {mean_overlap:.4f}")
    else:
        print("Mean content overlap:      N/A")

    if np.isfinite(mean_lexical_similarity):
        print(
            f"Mean lexical similarity:   "
            f"{mean_lexical_similarity:.4f}"
        )
    else:
        print("Mean lexical similarity:   N/A")

    print("\nIntegrity checks:")
    print("  Non-bio columns unchanged: YES")
    print("  Validation/test unchanged: YES")
    print("  Empty bios unchanged:      YES")

    print("\nArtifacts:")
    print(f"  Protected data: {protected_path}")
    print(f"  Candidate audit: {audit_path}")
    print(f"  Manifest: {manifest_path}")

    print("=" * 55)


if __name__ == "__main__":
    main()

