from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass
import json
import re
from typing import Iterable

import numpy as np
import pandas as pd


WORD_RE = re.compile(r"[A-Za-z]+(?:['’][A-Za-z]+)?")
SENTENCE_RE = re.compile(r"(?<=[.!?])\s+")
REPEATED_PUNCT_RE = re.compile(r"([!?.,;:])\1{1,}")

FUNCTION_WORDS = {
    "a", "an", "the", "and", "but", "or", "nor", "so", "yet",
    "if", "then", "because", "although", "though", "while", "when",
    "where", "who", "whom", "which", "that", "what", "this", "these",
    "those", "i", "me", "my", "mine", "we", "us", "our", "ours",
    "you", "your", "yours", "he", "him", "his", "she", "her", "hers",
    "it", "its", "they", "them", "their", "theirs", "am", "is", "are",
    "was", "were", "be", "been", "being", "do", "does", "did", "have",
    "has", "had", "can", "could", "will", "would", "shall", "should",
    "may", "might", "must", "of", "in", "on", "at", "by", "for", "from",
    "with", "about", "into", "over", "under", "to", "as", "than",
}

# Only unambiguous contractions are used. Ambiguous forms such as "it's",
# "he's", "I'd", and "they'd" are deliberately excluded.
EXPAND = {
    "can't": "cannot", "won't": "will not", "don't": "do not",
    "doesn't": "does not", "didn't": "did not", "isn't": "is not",
    "aren't": "are not", "wasn't": "was not", "weren't": "were not",
    "haven't": "have not", "hasn't": "has not", "hadn't": "had not",
    "couldn't": "could not", "shouldn't": "should not",
    "wouldn't": "would not", "mustn't": "must not",
    "cannot": "cannot",
}
CONTRACT = {
    "can not": "cannot", "will not": "won't", "do not": "don't",
    "does not": "doesn't", "did not": "didn't", "is not": "isn't",
    "are not": "aren't", "was not": "wasn't", "were not": "weren't",
    "have not": "haven't", "has not": "hasn't", "had not": "hadn't",
    "could not": "couldn't", "should not": "shouldn't",
    "would not": "wouldn't", "must not": "mustn't",
}


@dataclass
class StylometricAverageConfig:
    text_column: str = "bio"
    identity_column: str = "identity_id"
    platform_column: str = "platform"
    split_column: str = "split"
    seed: int = 42
    max_edits_per_bio: int = 3
    min_words_for_edit: int = 4
    objective_tolerance: float = 1e-9


def _words(text: str) -> list[str]:
    return WORD_RE.findall(text or "")


def _sentences(text: str) -> list[str]:
    return [s.strip() for s in SENTENCE_RE.split(text or "") if s.strip()]


def stylometric_features(value: str) -> dict[str, float]:
    text = value if isinstance(value, str) else ""
    words = _words(text)
    lower = [w.casefold().replace("’", "'") for w in words]
    n = max(1, len(words))
    sentences = _sentences(text)
    sent_lengths = [len(_words(s)) for s in sentences]
    punct = re.findall(r"[^\w\s]", text)
    contractions = sum("'" in w or "’" in w for w in words)
    uppercase = sum(1 for c in text if c.isupper())
    alpha = sum(1 for c in text if c.isalpha())
    return {
        "avg_sentence_length": float(np.mean(sent_lengths)) if sent_lengths else 0.0,
        "type_token_ratio": len(set(lower)) / n if words else 0.0,
        "function_word_ratio": sum(w in FUNCTION_WORDS for w in lower) / n,
        "punctuation_per_token": len(punct) / n if words else 0.0,
        "uppercase_ratio": uppercase / max(1, alpha),
        "contraction_ratio": contractions / n,
        "avg_word_length": float(np.mean([len(w) for w in words])) if words else 0.0,
        "first_person_ratio": sum(w in {"i", "me", "my", "mine", "we", "us", "our", "ours"} for w in lower) / n,
        "exclamation_ratio": text.count("!") / n,
        "semicolon_ratio": text.count(";") / n,
        "comma_ratio": text.count(",") / n,
        "repeated_punctuation_ratio": len(re.findall(r"[!?.,;:]{2,}", text)) / n,
        "word_count": float(len(words)),
    }


def _icc_like_weights(frame: pd.DataFrame, identity_col: str, feature_cols: list[str]) -> dict[str, float]:
    """Estimate identity-discriminativeness from training-only between/total variance."""
    weights = {}
    for col in feature_cols:
        x = pd.to_numeric(frame[col], errors="coerce").dropna()
        if len(x) < 3:
            weights[col] = 0.25
            continue
        grouped = frame[[identity_col, col]].dropna().groupby(identity_col)[col]
        means = grouped.mean()
        within = grouped.var().fillna(0.0).mean() if len(grouped) else 0.0
        between = means.var() if len(means) > 1 else 0.0
        total = x.var()
        score = float(between / total) if total > 1e-12 else 0.0
        weights[col] = float(np.clip(score, 0.05, 1.0))
    return weights


def _replace_case(original: str, replacement: str) -> str:
    if original.isupper():
        return replacement.upper()
    if original[:1].isupper():
        return replacement[:1].upper() + replacement[1:]
    return replacement


def _candidate_edits(text: str, target_contraction_ratio: float) -> list[tuple[str, str]]:
    candidates: list[tuple[str, str]] = []

    # Repeated punctuation is collapsed without changing the punctuation class.
    collapsed = REPEATED_PUNCT_RE.sub(r"\1", text)
    if collapsed != text:
        candidates.append(("collapse_repeated_punctuation", collapsed))

    words = _words(text)
    n = max(1, len(words))
    current_contractions = sum("'" in w or "’" in w for w in words) / n

    if current_contractions > target_contraction_ratio + 1e-9:
        def expand_match(match):
            token = match.group(0)
            key = token.casefold().replace("’", "'")
            repl = EXPAND.get(key)
            return _replace_case(token, repl) if repl else token
        expanded = re.sub(r"[A-Za-z]+(?:['’][A-Za-z]+)?", expand_match, text)
        if expanded != text:
            candidates.append(("expand_unambiguous_contractions", expanded))

    elif current_contractions < target_contraction_ratio - 1e-9:
        contracted = text
        for phrase, repl in CONTRACT.items():
            contracted = re.sub(
                rf"\b{re.escape(phrase)}\b",
                lambda m: _replace_case(m.group(0), repl),
                contracted,
                flags=re.IGNORECASE,
            )
        if contracted != text:
            candidates.append(("contract_unambiguous_phrases", contracted))

    # Final full stop is a low-impact style cue. Add/remove at most one.
    stripped = text.rstrip()
    if stripped and len(words) >= 1:
        if stripped.endswith(".") and target_contraction_ratio >= 0:
            # Do not remove terminal punctuation; retain sentence semantics.
            pass
        elif not re.search(r"[.!?]$", stripped):
            candidates.append(("standardize_terminal_period", stripped + "."))

    # Deduplicate candidates while preserving operation labels.
    seen = set()
    result = []
    for name, candidate in candidates:
        if candidate not in seen:
            seen.add(candidate)
            result.append((name, candidate))
    return result


class StylometricAverageProtector:
    """
    Conservative, non-LLM adaptation of feature-driven style averaging.

    Training-only corpus statistics define target style values and feature-risk
    weights. The transformer only applies reversible/low-semantic-impact
    punctuation and unambiguous contraction operations; it does not use
    unconstrained synonym replacement.
    """

    FEATURE_NAMES = [
        "avg_sentence_length", "type_token_ratio", "function_word_ratio",
        "punctuation_per_token", "uppercase_ratio", "contraction_ratio",
        "avg_word_length", "first_person_ratio", "exclamation_ratio",
        "semicolon_ratio", "comma_ratio", "repeated_punctuation_ratio",
    ]

    def __init__(self, config: StylometricAverageConfig | None = None):
        self.config = config or StylometricAverageConfig()
        self.target_: dict[str, float] = {}
        self.scale_: dict[str, float] = {}
        self.weights_: dict[str, float] = {}
        self.fitted_ = False

    def fit(self, training_profiles: pd.DataFrame):
        c = self.config
        required = {c.text_column, c.identity_column}
        missing = required - set(training_profiles.columns)
        if missing:
            raise KeyError(f"Training profiles missing columns: {sorted(missing)}")

        texts = training_profiles[c.text_column].fillna("").astype(str)
        features = pd.DataFrame([stylometric_features(t) for t in texts])
        self.target_ = {
            name: float(features[name].median())
            for name in self.FEATURE_NAMES
        }
        self.scale_ = {}
        for name in self.FEATURE_NAMES:
            mad = float((features[name] - features[name].median()).abs().median())
            std = float(features[name].std())
            self.scale_[name] = max(mad, std * 0.1, 1e-3)

        feature_frame = pd.concat(
            [training_profiles[[c.identity_column]].reset_index(drop=True),
             features[self.FEATURE_NAMES].reset_index(drop=True)],
            axis=1,
        )
        self.weights_ = _icc_like_weights(
            feature_frame, c.identity_column, self.FEATURE_NAMES
        )
        self.fitted_ = True
        return self

    def _objective(self, text: str) -> float:
        f = stylometric_features(text)
        return float(sum(
            self.weights_[name] *
            abs(f[name] - self.target_[name]) / self.scale_[name]
            for name in self.FEATURE_NAMES
        ))

    def transform_one(self, value: str) -> tuple[str, list[dict]]:
        if not self.fitted_:
            raise RuntimeError("Call fit() before transform().")
        original = value if isinstance(value, str) else ""
        if len(_words(original)) < self.config.min_words_for_edit:
            return original, []

        current = original
        audit = []
        for _ in range(self.config.max_edits_per_bio):
            before = self._objective(current)
            options = []
            for operation, candidate in _candidate_edits(
                current, self.target_["contraction_ratio"]
            ):
                after = self._objective(candidate)
                if after + self.config.objective_tolerance < before:
                    options.append((after, operation, candidate))
            if not options:
                break
            after, operation, candidate = min(options, key=lambda x: x[0])
            audit.append({
                "operation": operation,
                "objective_before": before,
                "objective_after": after,
                "objective_delta": before - after,
            })
            current = candidate
        return current, audit

    def transform_frame(self, profiles: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
        if not self.fitted_:
            raise RuntimeError("Call fit() before transform_frame().")
        c = self.config
        if c.text_column not in profiles:
            raise KeyError(f"Text column {c.text_column!r} not found.")
        output = profiles.copy(deep=True)
        audit_rows = []
        changed = 0
        for idx, value in output[c.text_column].items():
            original = value if isinstance(value, str) else ""
            protected, edits = self.transform_one(original)
            if protected != original:
                changed += 1
            output.at[idx, c.text_column] = protected
            for edit_no, edit in enumerate(edits, start=1):
                audit_rows.append({
                    "row_index": idx,
                    c.identity_column: profiles.at[idx, c.identity_column] if c.identity_column in profiles else None,
                    c.platform_column: profiles.at[idx, c.platform_column] if c.platform_column in profiles else None,
                    "original_bio": original,
                    "protected_bio": protected,
                    "edit_number": edit_no,
                    **edit,
                })
        self.last_summary_ = {
            "rows": int(len(profiles)),
            "changed_profiles": int(changed),
            "unchanged_profiles": int(len(profiles) - changed),
            "changed_profile_rate": float(changed / len(profiles)) if len(profiles) else 0.0,
            "edit_count": int(len(audit_rows)),
        }
        return output, pd.DataFrame(audit_rows)

    def state_dict(self) -> dict:
        if not self.fitted_:
            raise RuntimeError("Protector has not been fitted.")
        return {
            "method": "feature_guided_stylometric_average_conservative",
            "target_training_medians": self.target_,
            "training_mad_scales": self.scale_,
            "identity_discriminativeness_weights": self.weights_,
            "config": self.config.__dict__,
        }
