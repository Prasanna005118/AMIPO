
from __future__ import annotations

import hashlib
import json
import math
import re
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass, field
from typing import Mapping

import pandas as pd

from protectors.base import Protector


@dataclass
class FASPConfig:
    seed: int = 42
    text_column: str = "bio"
    identity_column: str = "identity_id"
    split_column: str = "split"

    min_word_length: int = 4
    min_token_support: int = 3
    min_vulnerability: float = 0.05

    max_replacements: int = 2
    max_replacement_fraction: float = 0.15
    min_bio_length: int = 20

    # Explicitly reviewed substitutions. Extend this dictionary
    # after examining the review output.
    synonyms: dict[str, list[str]] = field(default_factory=lambda: {
        "love": ["enjoy"],
        "enjoy": ["appreciate"],
        "help": ["assist"],
        "helping": ["assisting"],
        "working": ["building"],
        "work": ["projects"],
        "passionate": ["enthusiastic"],
        "passion": ["interest"],
        "learning": ["studying"],
        "creating": ["building"],
        "creative": ["imaginative"],
        "developer": ["programmer"],
        "designing": ["crafting"],
        "focused": ["dedicated"],
        "interested": ["keen"],
        "exploring": ["discovering"],
    })


class FeatureAwareStylometricProtector(Protector):
    """
    FA-SP v1: feature-aware lexical perturbation.

    Fit vulnerability scores on training profiles only.
    Transform bios independently without identity information.
    """

    name = "fasp"

    TOKEN_RE = re.compile(r"(?<![\w])([A-Za-z][A-Za-z'-]*)(?![\w])")

    PROTECTED_RE = re.compile(
        r"https?://\S+|www\.\S+|"
        r"[\w.+-]+@[\w.-]+\.[A-Za-z]{2,}|"
        r"(?<![\w@])@[\w.]+|"
        r"(?<!\w)#[\w]+",
        re.IGNORECASE,
    )

    def __init__(self, config: FASPConfig | None = None):
        self.config = config or FASPConfig()
        super().__init__(seed=self.config.seed)

        self.vulnerability: dict[str, float] = {}
        self.support: dict[str, int] = {}
        self.fitted = False
        self.stats = Counter()
        self.review: list[dict] = []

        self.synonyms = {
            str(k).lower(): [
                str(x).lower() for x in values
                if isinstance(x, str) and x.strip()
            ]
            for k, values in self.config.synonyms.items()
        }

    @staticmethod
    def _missing(value) -> bool:
        return value is None or (
            not isinstance(value, str) and pd.isna(value)
        )

    @staticmethod
    def _stable_seed(seed: int, row_id) -> int:
        payload = f"{seed}:{row_id}".encode("utf-8")
        digest = hashlib.sha256(payload).digest()
        return int.from_bytes(digest[:8], "big")

    def fit(self, profiles: pd.DataFrame):
        """
        Learn token vulnerability from training profiles.

        A token receives a higher score when it recurs across
        multiple platforms for the same identity.

        Validation/test profiles are never used for fitting.
        """
        required = {
            self.config.identity_column,
            self.config.split_column,
            self.config.text_column,
            "platform",
        }
        missing = required - set(profiles.columns)
        if missing:
            raise KeyError(f"Missing fitting columns: {sorted(missing)}")

        train = profiles.loc[
            profiles[self.config.split_column].astype(str).eq("train")
        ].copy()

        if train.empty:
            raise ValueError("No training profiles available for FA-SP.")

        identity_platforms = defaultdict(lambda: defaultdict(set))
        token_identities = defaultdict(set)

        for row in train.itertuples(index=False):
            record = row._asdict()
            identity = str(record[self.config.identity_column])
            platform = str(record["platform"])
            text = record[self.config.text_column]

            if self._missing(text) or not isinstance(text, str):
                continue

            tokens = {
                m.group(1).lower()
                for m in self.TOKEN_RE.finditer(text)
                if len(m.group(1)) >= self.config.min_word_length
            }

            for token in tokens:
                identity_platforms[token][identity].add(platform)
                token_identities[token].add(identity)

        vulnerability = {}
        support = {}

        for token, identities in token_identities.items():
            identity_count = len(identities)
            support[token] = identity_count

            if identity_count < self.config.min_token_support:
                continue

            # Fraction of identities in which this token appears
            # on at least two platforms.
            repeated = sum(
                len(identity_platforms[token][identity]) >= 2
                for identity in identities
            )

            recurrence = repeated / identity_count

            # Support factor prevents tiny samples from receiving
            # disproportionately strong scores.
            support_factor = min(
                1.0,
                math.log1p(identity_count) /
                math.log1p(self.config.min_token_support * 10),
            )

            score = recurrence * support_factor

            if score >= self.config.min_vulnerability:
                vulnerability[token] = float(score)

        self.vulnerability = vulnerability
        self.support = support
        self.fitted = True
        return self

    def _protected_spans(self, text: str):
        return [
            match.span()
            for match in self.PROTECTED_RE.finditer(text)
        ]

    @staticmethod
    def _overlaps(span, protected_spans):
        start, end = span
        return any(start < b and end > a for a, b in protected_spans)

    @staticmethod
    def _match_case(original: str, replacement: str) -> str:
        if original.isupper():
            return replacement.upper()
        if original.istitle():
            return replacement.capitalize()
        return replacement.lower()

    def _candidate(self, token: str):
        candidates = self.synonyms.get(token.lower(), [])

        # Only use explicitly configured candidates.
        # Avoid identity transformations and malformed tokens.
        return [
            candidate for candidate in candidates
            if candidate != token.lower()
            and re.fullmatch(r"[a-z][a-z'-]*", candidate)
        ]

    def transform_one(self, text, row_id=0):
        if not self.fitted:
            raise RuntimeError("Call fit(training_profiles) before transform.")

        if self._missing(text):
            self.stats["skipped_missing"] += 1
            return text, "skipped", "missing"

        if not isinstance(text, str):
            self.stats["skipped_non_string"] += 1
            return text, "skipped", "non_string"

        if not text.strip():
            self.stats["skipped_empty"] += 1
            return text, "skipped", "empty"

        if len(text.strip()) < self.config.min_bio_length:
            self.stats["skipped_short"] += 1
            return text, "skipped", "too_short"

        protected = self._protected_spans(text)
        matches = list(self.TOKEN_RE.finditer(text))

        eligible = []
        for match in matches:
            token = match.group(1)
            lower = token.lower()

            if len(token) < self.config.min_word_length:
                continue
            if self._overlaps(match.span(), protected):
                continue

            score = self.vulnerability.get(lower, 0.0)
            candidates = self._candidate(lower)

            if score < self.config.min_vulnerability or not candidates:
                continue

            eligible.append((score, match, candidates))

        if not eligible:
            self.stats["unchanged_no_candidates"] += 1
            return text, "unchanged", "no_vulnerable_candidates"

        eligible.sort(
            key=lambda item: (
                -item[0],
                item[1].start(),
            )
        )

        max_by_fraction = max(
            1,
            int(len(matches) * self.config.max_replacement_fraction),
        )
        limit = min(
            self.config.max_replacements,
            max_by_fraction,
        )

        selected = eligible[:limit]
        rng_seed = self._stable_seed(self.seed, row_id)

        # Deterministic choice, independent of processing order.
        import random
        rng = random.Random(rng_seed)

        replacements = []
        for score, match, candidates in selected:
            original = match.group(1)
            replacement = rng.choice(sorted(set(candidates)))
            replacement = self._match_case(original, replacement)

            replacements.append({
                "start": match.start(1),
                "end": match.end(1),
                "original": original,
                "replacement": replacement,
                "vulnerability": score,
            })

        output = text
        for item in sorted(
            replacements,
            key=lambda x: x["start"],
            reverse=True,
        ):
            output = (
                output[:item["start"]]
                + item["replacement"]
                + output[item["end"]:]
            )

        if output == text:
            self.stats["unchanged"] += 1
            return text, "unchanged", "no_effective_change"

        # Ensure protected strings are exactly preserved.
        if self.PROTECTED_RE.findall(text) != self.PROTECTED_RE.findall(output):
            self.stats["rejected"] += 1
            return text, "rejected", "protected_token_mismatch"

        self.stats["transformed"] += 1
        self.review.append({
            "row_id": row_id,
            "original_bio": text,
            "protected_bio": output,
            "replacements": json.dumps(replacements),
        })

        return output, "transformed", None

    def transform(self, frame: pd.DataFrame,
                  feature_columns: list[str] | None = None) -> pd.DataFrame:
        """
        Protector interface. Returns a copy and changes only text_column.
        """
        if not self.fitted:
            raise RuntimeError("Call fit(training_profiles) before transform.")

        if self.config.text_column not in frame.columns:
            raise KeyError(self.config.text_column)

        output = frame.copy(deep=True)
        results = []

        for row_id, text in enumerate(frame[self.config.text_column].tolist()):
            protected, _, _ = self.transform_one(text, row_id=row_id)
            results.append(protected)

        output[self.config.text_column] = results
        return output

    def transform_with_audit(self, frame: pd.DataFrame):
        if not self.fitted:
            raise RuntimeError("Call fit(training_profiles) before transform.")

        output = frame.copy(deep=True)
        statuses, reasons, protected = [], [], []

        for row_id, text in enumerate(frame[self.config.text_column].tolist()):
            result, status, reason = self.transform_one(text, row_id)
            protected.append(result)
            statuses.append(status)
            reasons.append(reason or "")

        output[self.config.text_column] = protected
        audit = pd.DataFrame({
            "row_id": range(len(frame)),
            "status": statuses,
            "reason": reasons,
            "original_bio": frame[self.config.text_column].tolist(),
            "protected_bio": protected,
        })
        return output, audit

    def vulnerability_report(self):
        return pd.DataFrame([
            {
                "token": token,
                "vulnerability": score,
                "training_identity_support": self.support.get(token, 0),
                "candidate_count": len(self._candidate(token)),
            }
            for token, score in sorted(
                self.vulnerability.items(),
                key=lambda x: -x[1],
            )
        ])

    def get_statistics(self):
        return dict(self.stats)

