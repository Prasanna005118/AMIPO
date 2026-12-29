from __future__ import annotations

import hashlib
import json
import math
import re
from collections import defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import nltk
import pandas as pd
from nltk.corpus import stopwords


@dataclass
class FASPConfig:
    seed: int = 42
    text_column: str = "bio"
    identity_column: str = "identity_id"
    platform_column: str = "platform"
    split_column: str = "split"

    min_word_length: int = 4
    min_token_support: int = 3
    vulnerability_quantile: float = 0.80

    max_replacements: int = 2
    max_replacement_fraction: float = 0.10
    min_bio_length: int = 20

    protect_capitalized_words: bool = True
    lexical_pairs_path: str = "data/resources/lexpanded_ppdb/lexical_pairs.tsv"
    require_pos_match: bool = True


class FeatureAwareStylometricProtector:
    """
    FA-SP v2.2: train-only lexical vulnerability scoring with conservative,
    Lexpanded-PPDB substitutions and contextual POS compatibility.

    PPDB pairs are candidate paraphrases, not certified synonyms. The
    implementation checks grammatical-category compatibility in sentence
    context, but does not guarantee semantic equivalence or privacy.
    """

    name = "fasp_v2_2_lexpanded_ppdb"

    TOKEN_RE = re.compile(r"[A-Za-z]+(?:['’-][A-Za-z]+)?")
    PROTECTED_SPAN_RE = re.compile(
        r"(?i)(?:https?://\S+|www\.\S+|[\w.+-]+@[\w.-]+\.[A-Za-z]{2,}|"
        r"(?<!\w)@[\w.-]+|(?<!\w)#[\w.-]+)"
    )

    TITLE_CONTEXT_WORDS = {
        "director", "manager", "president", "founder", "cofounder",
        "ceo", "cto", "cfo", "engineer", "developer", "designer",
        "journalist", "professor", "teacher", "lecturer", "doctor",
        "writer", "editor", "artist", "musician", "photographer",
        "consultant", "specialist", "analyst", "administrator",
        "researcher", "student", "graduate", "undergraduate",
        "university", "college", "school", "institute", "academy",
        "company", "corporation", "inc", "ltd", "llc",
    }

    def __init__(self, config: FASPConfig | None = None):
        self.config = config or FASPConfig()
        if not 0.0 < self.config.vulnerability_quantile < 1.0:
            raise ValueError("vulnerability_quantile must be between 0 and 1.")
        self.vulnerability_scores: dict[str, float] = {}
        self.token_support: dict[str, int] = {}
        self.token_recurrence: dict[str, float] = {}
        self.training_identity_count = 0
        self.score_threshold = 0.0
        self.fitted = False
        self._stopwords: set[str] = set()
        self._ppdb: dict[str, set[str]] = defaultdict(set)
        self._load_nltk()

    @staticmethod
    def _normalise(token: str) -> str:
        return token.casefold().replace("’", "'")

    def _load_nltk(self) -> None:
        try:
            self._stopwords = set(stopwords.words("english"))
            nltk.pos_tag(["example"])
        except LookupError as exc:
            raise RuntimeError(
                "Missing NLTK resources. Run:\n"
                "python -c 'import nltk; "
                "[(print(x, nltk.download(x))) for x in "
                "[''averaged_perceptron_tagger_eng'',''stopwords'']]'"
            ) from exc

    def _tokens(self, text: Any) -> list[str]:
        if not isinstance(text, str):
            return []
        return [
            self._normalise(m.group())
            for m in self.TOKEN_RE.finditer(text)
            if len(m.group()) >= self.config.min_word_length
        ]

    def fit(self, profiles: pd.DataFrame) -> "FeatureAwareStylometricProtector":
        required = {
            self.config.text_column,
            self.config.identity_column,
            self.config.platform_column,
            self.config.split_column,
        }
        missing = required - set(profiles.columns)
        if missing:
            raise ValueError(f"Missing required columns: {sorted(missing)}")

        train = profiles[
            profiles[self.config.split_column].astype(str).str.lower() == "train"
        ].copy()
        if train.empty:
            raise ValueError("No training rows found.")

        pair_path = Path(self.config.lexical_pairs_path)
        if not pair_path.is_absolute():
            pair_path = Path(__file__).resolve().parents[2] / pair_path
        if not pair_path.is_file():
            raise FileNotFoundError(f"Lexpanded-PPDB lexical dictionary not found: {pair_path}")
        self._ppdb.clear()
        with pair_path.open("r", encoding="utf-8") as pair_file:
            for line in pair_file:
                fields = line.rstrip("\r\n").split("\t")
                if len(fields) != 2:
                    continue
                source, target = (self._normalise(x.strip()) for x in fields)
                if (source.isalpha() and target.isalpha()
                    and len(source) >= self.config.min_word_length
                    and len(target) >= self.config.min_word_length
                    and source != target and target not in self._stopwords):
                    self._ppdb[source].add(target)
        if not self._ppdb:
            raise RuntimeError(f"No usable lexical pairs loaded from {pair_path}")

        train = train.dropna(subset=[self.config.identity_column])
        self.training_identity_count = int(
            train[self.config.identity_column].astype(str).nunique()
        )
        if self.training_identity_count == 0:
            raise ValueError("No training identities found.")

        # token -> identity -> platforms; each identity contributes once
        token_platforms: dict[str, dict[str, set[str]]] = defaultdict(
            lambda: defaultdict(set)
        )
        for row in train.itertuples(index=False):
            record = row._asdict()
            identity = str(record[self.config.identity_column])
            platform = str(record[self.config.platform_column])
            for token in set(self._tokens(record[self.config.text_column])):
                token_platforms[token][identity].add(platform)

        denom = math.log(self.training_identity_count + 1)
        positive_scores: list[float] = []
        for token, identity_map in token_platforms.items():
            identity_frequency = len(identity_map)
            cross_platform_support = sum(
                len(platforms) >= 2 for platforms in identity_map.values()
            )
            if cross_platform_support < self.config.min_token_support:
                continue

            recurrence = cross_platform_support / self.training_identity_count
            inverse_frequency = math.log(
                (self.training_identity_count + 1) / (identity_frequency + 1)
            ) / denom
            score = recurrence * inverse_frequency

            self.vulnerability_scores[token] = float(score)
            self.token_support[token] = int(cross_platform_support)
            self.token_recurrence[token] = float(recurrence)
            if score > 0:
                positive_scores.append(float(score))

        if not positive_scores:
            raise RuntimeError(
                "No tokens passed minimum cross-platform support. "
                "Do not transform: inspect the training data and support threshold."
            )

        # Data-derived cutoff. This avoids the previous fixed 0.05 cutoff
        # silently removing every candidate. It remains a heuristic.
        self.score_threshold = float(
            pd.Series(positive_scores).quantile(self.config.vulnerability_quantile)
        )
        self.vulnerability_scores = {
            token: score for token, score in self.vulnerability_scores.items()
            if score >= self.score_threshold
        }
        self.fitted = True
        return self

    @staticmethod
    def _pos_family(tag: str) -> str | None:
        if tag.startswith("NN"):
            return "noun"
        if tag.startswith("VB"):
            return "verb"
        if tag.startswith("JJ"):
            return "adjective"
        if tag.startswith("RB"):
            return "adverb"
        return None

    def _protected_span(self, text: str, start: int, end: int) -> bool:
        return any(
            start < match.end() and end > match.start()
            for match in self.PROTECTED_SPAN_RE.finditer(text)
        )

    def _candidate(
        self, token: str, token_strings: list[str], index: int, original_tag: str
    ) -> str | None:
        candidates = sorted(self._ppdb.get(token, ()))
        if not candidates:
            return None
        if not self.config.require_pos_match:
            return candidates[0]
        original_family = self._pos_family(original_tag)
        if original_family is None:
            return None
        for candidate in candidates:
            trial = list(token_strings)
            trial[index] = candidate
            replacement_tag = nltk.pos_tag(trial)[index][1]
            if self._pos_family(replacement_tag) == original_family:
                return candidate
        return None

    @staticmethod
    def _stable_index(key: str, count: int) -> int:
        digest = hashlib.sha256(key.encode("utf-8")).hexdigest()
        return int(digest[:16], 16) % count

    def transform_one(self, text: Any, row_key: str = "") -> tuple[Any, list[dict]]:
        if not self.fitted:
            raise RuntimeError("Call fit() before transform().")
        if not isinstance(text, str) or len(text.strip()) < self.config.min_bio_length:
            return text, []

        matches = list(self.TOKEN_RE.finditer(text))
        if not matches:
            return text, []

        token_strings = [m.group() for m in matches]
        tagged = nltk.pos_tag(token_strings)
        context_tokens = [self._normalise(t) for t in token_strings]
        candidates = []

        for index, (match, (token, tag)) in enumerate(zip(matches, tagged)):
            normal = self._normalise(token)
            score = self.vulnerability_scores.get(normal)
            if score is None:
                continue
            if len(normal) < self.config.min_word_length or normal in self._stopwords:
                continue
            if self.config.protect_capitalized_words and token.istitle():
                continue
            if token.isupper() or any(ch.isdigit() for ch in token):
                continue
            if self._protected_span(text, match.start(), match.end()):
                continue

            # Avoid likely job-title / organization contexts.
            left = context_tokens[max(0, index - 2):index]
            right = context_tokens[index + 1:index + 3]
            if any(w in self.TITLE_CONTEXT_WORDS for w in left + right):
                continue

            if self._pos_family(tag) is None:
                continue
            replacement = self._candidate(normal, token_strings, index, tag)
            if not replacement:
                continue

            # Keep the original surface form lowercase; capitalized tokens
            # are already protected above.
            candidates.append({
                "start": match.start(),
                "end": match.end(),
                "original": token,
                "token": normal,
                "replacement": replacement,
                "vulnerability": score,
                "pos": tag,
            })

        if not candidates:
            return text, []

        candidates.sort(key=lambda x: (-x["vulnerability"], x["start"]))
        max_by_fraction = max(
            1, int(len(matches) * self.config.max_replacement_fraction)
        )
        limit = min(self.config.max_replacements, max_by_fraction)
        selected = candidates[:limit]

        protected = text
        for item in reversed(selected):
            protected = (
                protected[:item["start"]]
                + item["replacement"]
                + protected[item["end"]:]
            )

        audit = [
            {
                "original": x["original"],
                "replacement": x["replacement"],
                "token": x["token"],
                "vulnerability": round(float(x["vulnerability"]), 8),
                "pos": x["pos"],
                "start": x["start"],
                "end": x["end"],
            }
            for x in selected
        ]
        return protected, audit

    def transform_with_audit(
        self, profiles: pd.DataFrame
    ) -> tuple[pd.DataFrame, pd.DataFrame]:
        if not self.fitted:
            raise RuntimeError("Call fit() before transform().")
        if self.config.text_column not in profiles.columns:
            raise ValueError(f"Missing text column: {self.config.text_column}")

        output = profiles.copy(deep=True)
        audit_rows = []
        for index, row in profiles.iterrows():
            original = row[self.config.text_column]
            protected, replacements = self.transform_one(
                original, row_key=str(index)
            )
            output.at[index, self.config.text_column] = protected
            if replacements:
                audit_rows.append({
                    "row_index": index,
                    "original_bio": original,
                    "protected_bio": protected,
                    "replacement_count": len(replacements),
                    "replacements": json.dumps(replacements, ensure_ascii=False),
                })
        return output, pd.DataFrame(audit_rows)

    def vulnerability_report(self) -> pd.DataFrame:
        rows = [
            {
                "token": token,
                "vulnerability": score,
                "cross_platform_support": self.token_support[token],
                "recurrence": self.token_recurrence[token],
                "selected_for_protection": True,
            }
            for token, score in self.vulnerability_scores.items()
        ]
        return pd.DataFrame(rows).sort_values(
            "vulnerability", ascending=False
        ).reset_index(drop=True) if rows else pd.DataFrame(
            columns=[
                "token", "vulnerability", "cross_platform_support",
                "recurrence", "selected_for_protection"
            ]
        )

    def get_statistics(self) -> dict:
        return {
            "protector": self.name,
            "fitted": self.fitted,
            "training_identity_count": self.training_identity_count,
            "selected_vulnerable_token_count": len(self.vulnerability_scores),
            "score_threshold": self.score_threshold,
            "vulnerability_quantile": self.config.vulnerability_quantile,
            "lexical_candidate_source": "Lexpanded-PPDB 1.0 S",
            "lexical_source_word_count": len(self._ppdb),
            "lexical_directed_pair_count": sum(len(v) for v in self._ppdb.values()),
            "config": asdict(self.config),
        }
