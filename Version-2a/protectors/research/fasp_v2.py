
from __future__ import annotations

import hashlib
import math
import re
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from typing import Optional

import pandas as pd
from nltk import pos_tag
from nltk.corpus import stopwords, wordnet
from nltk.wsd import lesk

from protectors.base import Protector


TOKEN_PATTERN = re.compile(r"[^\W\d_]+(?:['’-][^\W\d_]+)*", re.UNICODE)

PROTECTED_PATTERN = re.compile(
    r"^(?:"
    r"https?://\S+|"
    r"www\.\S+|"
    r"\S+@\S+\.\S+|"
    r"[@#]\w+|"
    r")$",
    re.IGNORECASE,
)


@dataclass
class FASPConfig:
    seed: int = 42
    text_column: str = "bio"
    identity_column: str = "identity_id"
    split_column: str = "split"
    platform_column: str = "platform"

    min_word_length: int = 4
    min_token_support: int = 3
    min_vulnerability: float = 0.05

    max_replacements: int = 2
    max_replacement_fraction: float = 0.15
    min_bio_length: int = 20

    # Conservative mode: only replace when WordNet Lesk finds a sense.
    require_word_sense: bool = True


class FeatureAwareStylometricProtector(Protector):
    """
    FA-SP v2: train-only vulnerability estimation and conservative,
    context-aware lexical substitution.

    Transform-time decisions use only the current profile's bio and
    non-identity profile metadata. Identity IDs are used only during fit.
    """

    name = "fasp_v2"

    def __init__(self, config: Optional[FASPConfig] = None, seed: int = 42):
        self.config = config or FASPConfig(seed=seed)
        super().__init__(seed=self.config.seed)

        self.vulnerability_scores: dict[str, float] = {}
        self.token_support: dict[str, int] = {}
        self.train_identity_count = 0
        self.fitted = False

        self._stopwords = set(stopwords.words("english"))

    @staticmethod
    def _normalise(token: str) -> str:
        return token.casefold().replace("’", "'")

    @staticmethod
    def _wordnet_pos(tag: str):
        if tag.startswith("NN"):
            return wordnet.NOUN
        if tag.startswith("VB"):
            return wordnet.VERB
        if tag.startswith("JJ"):
            return wordnet.ADJ
        if tag.startswith("RB"):
            return wordnet.ADV
        return None
    
    
    @staticmethod
    def _overlaps_protected_span(bio: str, start: int, end: int) -> bool:
        pattern = re.compile(
            r"https?://\S+|www\.\S+|"
            r"[\w.+-]+@[\w.-]+\.[A-Za-z]{2,}|"
            r"[@#][\w]+",
            re.IGNORECASE,
        )
        return any(
            start < match.end() and end > match.start()
            for match in pattern.finditer(bio)
        )


    @staticmethod
    def _is_protected(token: str) -> bool:
        if not token or PROTECTED_PATTERN.match(token):
            return True

        # Acronyms, mixed alphanumeric strings, and tokens containing
        # unusual punctuation are left alone.
        if any(char.isdigit() for char in token):
            return True
        if token.isupper() and len(token) > 1:
            return True
        if not token.isalpha():
            return True
        return False

    @staticmethod
    def _capitalise_like(source: str, replacement: str) -> str:
        if source.isupper():
            return replacement.upper()
        if source.istitle():
            return replacement.capitalize()
        if source.islower():
            return replacement.lower()
        return replacement

    @staticmethod
    def _inflect_like(source: str, lemma: str, pos: str) -> Optional[str]:
        """
        Apply a conservative surface-form transformation.
        Return None when the requested inflection cannot be formed safely.
        """
        source_lower = source.casefold()
        lemma_lower = lemma.casefold()

        if source_lower == lemma_lower:
            return lemma

        if pos == wordnet.NOUN:
            if source_lower.endswith("ies") and len(source_lower) > 4:
                return lemma_lower[:-1] + "ies" if lemma_lower.endswith("y") else lemma_lower + "s"
            if source_lower.endswith("es") and len(source_lower) > 3:
                return lemma_lower + "es"
            if source_lower.endswith("s") and not source_lower.endswith("ss"):
                return lemma_lower + "s"

        elif pos == wordnet.VERB:
            if source_lower.endswith("ing"):
                if lemma_lower.endswith("e"):
                    return lemma_lower[:-1] + "ing"
                return lemma_lower + "ing"

            if source_lower.endswith("ied"):
                return lemma_lower[:-1] + "ied" if lemma_lower.endswith("y") else lemma_lower + "ed"

            if source_lower.endswith("ed"):
                if lemma_lower.endswith("e"):
                    return lemma_lower + "d"
                return lemma_lower + "ed"

            if source_lower.endswith("ies"):
                return lemma_lower[:-1] + "ies" if lemma_lower.endswith("y") else lemma_lower + "ies"

            if source_lower.endswith("s"):
                return lemma_lower + "s"

        elif pos == wordnet.ADJ:
            if source_lower.endswith("iest"):
                return lemma_lower[:-1] + "iest" if lemma_lower.endswith("y") else lemma_lower + "est"
            if source_lower.endswith("ier"):
                return lemma_lower[:-1] + "ier" if lemma_lower.endswith("y") else lemma_lower + "er"
            if source_lower.endswith("est"):
                return lemma_lower + "est"
            if source_lower.endswith("er"):
                return lemma_lower + "er"

        # Do not guess irregular or ambiguous inflections.
        return None

    def fit(self, profiles: pd.DataFrame):
        required = {
            self.config.identity_column,
            self.config.platform_column,
            self.config.split_column,
            self.config.text_column,
        }
        missing = required - set(profiles.columns)
        if missing:
            raise ValueError(f"Missing required columns: {sorted(missing)}")

        train = profiles[
            profiles[self.config.split_column].astype(str).str.lower() == "train"
        ].copy()

        if train.empty:
            raise ValueError("No training profiles found.")

        # token -> identity -> set(platforms)
        token_platforms = defaultdict(lambda: defaultdict(set))

        for _, row in train.iterrows():
            identity = str(row[self.config.identity_column])
            platform = str(row[self.config.platform_column])
            bio = row[self.config.text_column]

            if not isinstance(bio, str):
                continue

            tokens = {
                self._normalise(match.group())
                for match in TOKEN_PATTERN.finditer(bio)
                if len(match.group()) >= self.config.min_word_length
            }

            for token in tokens:
                token_platforms[token][identity].add(platform)

        identities = train[self.config.identity_column].dropna().astype(str).unique()
        self.train_identity_count = len(identities)

        if self.train_identity_count == 0:
            raise ValueError("No training identities found.")

        self.vulnerability_scores.clear()
        self.token_support.clear()

        denominator = math.log(self.train_identity_count + 1)

        for token, identity_map in token_platforms.items():
            df = len(identity_map)
            support = sum(len(platforms) >= 2 for platforms in identity_map.values())

            self.token_support[token] = support

            if support < self.config.min_token_support:
                continue

            recurrence = support / self.train_identity_count
            inverse_identity_frequency = (
                math.log((self.train_identity_count + 1) / (df + 1))
                / denominator
                if denominator > 0
                else 0.0
            )

            score = recurrence * inverse_identity_frequency

            if score >= self.config.min_vulnerability:
                self.vulnerability_scores[token] = score

        self.fitted = True
        return self

    def _candidate_replacements(
        self,
        token: str,
        pos: str,
        context_tokens: list[str],
    ) -> list[str]:
        wn_pos = self._wordnet_pos(pos)
        if wn_pos is None:
            return []

        # Ask Lesk to select a sense using the surrounding sentence.
        sense = lesk(context_tokens, token.casefold(), pos=wn_pos)

        if sense is None:
            if self.config.require_word_sense:
                return []
            senses = wordnet.synsets(token.casefold(), pos=wn_pos)
            sense = senses[0] if senses else None

        if sense is None or sense.pos() != wn_pos:
            return []

        candidates = set()

        for lemma in sense.lemmas():
            candidate = lemma.name().replace("_", " ").casefold()

            # No phrases, hyphenated forms, or unusual characters.
            if not candidate.isalpha():
                continue
            if len(candidate) < self.config.min_word_length:
                continue
            if candidate == token.casefold():
                continue
            if candidate in self._stopwords:
                continue

            inflected = self._inflect_like(token, candidate, wn_pos)
            if inflected is None or not inflected.isalpha():
                continue

            candidates.add(self._capitalise_like(token, inflected))

        return sorted(candidates)

    def _profile_seed(self, row_position: int, platform: str) -> int:
        # Do not use identity_id, profile_file, or counterpart information.
        raw = f"{self.config.seed}|{row_position}|{platform}".encode("utf-8")
        return int(hashlib.sha256(raw).hexdigest()[:16], 16)

    def transform_one(
        self,
        bio: str,
        row_position: int = 0,
        platform: str = "",
    ) -> tuple[str, list[dict]]:
        if not self.fitted:
            raise RuntimeError("Call fit() before transform().")

        if not isinstance(bio, str) or len(bio.strip()) < self.config.min_bio_length:
            return bio if isinstance(bio, str) else "", []

        matches = list(TOKEN_PATTERN.finditer(bio))
        if not matches:
            return bio, []

        words = [match.group() for match in matches]
        tagged = pos_tag(words)
        context_tokens = [word.casefold() for word in words]

        max_allowed = min(
            self.config.max_replacements,
            max(1, int(len(matches) * self.config.max_replacement_fraction)),
        )

        rng_seed = self._profile_seed(row_position, platform)
        replacements = []
        audit = []

        for index, (match, (token, tag)) in enumerate(zip(matches, tagged)):
            normalised = self._normalise(token)

            if len(replacements) >= max_allowed:
                break
            if len(token) < self.config.min_word_length:
                continue
            if self._is_protected(token):
                continue
            if normalised in self._stopwords:
                continue
            if normalised not in self.vulnerability_scores:
                continue

            # NLTK marks proper nouns as NNP/NNPS. Protect them.
            if tag in {"NNP", "NNPS"}:
                continue

            candidates = self._candidate_replacements(
                token,
                tag,
                context_tokens,
            )
            if not candidates:
                continue

            if self._overlaps_protected_span(bio, match.start(), match.end()): 
                continue

            # Deterministic, profile-specific candidate selection.
            choice_material = f"{rng_seed}|{index}|{normalised}".encode("utf-8")
            choice_hash = hashlib.sha256(choice_material).hexdigest()
            candidate_index = int(choice_hash[:8], 16) % len(candidates)
            replacement = candidates[candidate_index]

            replacements.append((match.start(), match.end(), replacement))
            audit.append({
                "token": token,
                "replacement": replacement,
                "pos": tag,
                "vulnerability": self.vulnerability_scores[normalised],
                "candidates": candidates,
            })

        if not replacements:
            return bio, []

        protected = bio
        for start, end, replacement in reversed(replacements):
            protected = protected[:start] + replacement + protected[end:]

        return protected, audit

    def transform_with_audit(
        self,
        frame: pd.DataFrame,
    ) -> tuple[pd.DataFrame, pd.DataFrame]:
        if not self.fitted:
            raise RuntimeError("Call fit() before transform().")

        if self.config.text_column not in frame.columns:
            raise ValueError(f"Missing text column: {self.config.text_column}")

        result = frame.copy(deep=True)
        audit_rows = []

        for position, (index, row) in enumerate(frame.iterrows()):
            bio = row[self.config.text_column]
            platform = str(row.get(self.config.platform_column, ""))

            protected_bio, changes = self.transform_one(
                bio,
                row_position=position,
                platform=platform,
            )
            result.at[index, self.config.text_column] = protected_bio

            for change in changes:
                audit_rows.append({
                    "row_index": index,
                    "row_position": position,
                    "platform": platform,
                    **change,
                })

        return result, pd.DataFrame(audit_rows)

    def transform(
        self,
        frame: pd.DataFrame,
        feature_columns: Optional[list[str]] = None,
    ) -> pd.DataFrame:
        protected, _ = self.transform_with_audit(frame)
        return protected

    def vulnerability_report(self) -> pd.DataFrame:
        rows = [
            {
                "token": token,
                "vulnerability": score,
                "train_identity_support": self.token_support.get(token, 0),
            }
            for token, score in self.vulnerability_scores.items()
        ]
        return (
            pd.DataFrame(rows)
            .sort_values("vulnerability", ascending=False)
            .reset_index(drop=True)
            if rows
            else pd.DataFrame(
                columns=["token", "vulnerability", "train_identity_support"]
            )
        )

    def get_statistics(self) -> dict:
        return {
            "name": self.name,
            "fitted": self.fitted,
            "train_identity_count": self.train_identity_count,
            "vulnerable_token_count": len(self.vulnerability_scores),
            "config": asdict(self.config),
        }

