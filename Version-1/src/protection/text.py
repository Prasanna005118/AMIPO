"""AMIPO text protection for Phase 7.

The offline backend is a deterministic local fallback for testing and is
NOT claimed to be equivalent to the original Privacy by Translation method.

The optional Hugging Face backend performs configurable round-trip
translation (source -> pivot -> source).
"""

from __future__ import annotations

import math
import re
from dataclasses import asdict, dataclass
from typing import Any, Dict, Iterable, List, Optional, Sequence


@dataclass
class TextProtectionResult:
    """Result of one text transformation."""

    original_text: str
    protected_text: str
    backend: str
    changed: bool
    original_length: int
    protected_length: int
    length_ratio: float
    token_overlap: float
    cosine_similarity: float

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class OfflineTextBackend:
    """Deterministic local fallback for Phase 7 testing.

    This is not an implementation-equivalent reproduction of the original
    PbT translation pipeline.
    """

    _CONTRACTIONS = {
        "can't": "cannot",
        "won't": "will not",
        "don't": "do not",
        "doesn't": "does not",
        "didn't": "did not",
        "isn't": "is not",
        "aren't": "are not",
        "wasn't": "was not",
        "weren't": "were not",
        "i'm": "i am",
        "i've": "i have",
        "i'll": "i will",
        "i'd": "i would",
        "it's": "it is",
        "that's": "that is",
        "there's": "there is",
        "we're": "we are",
        "they're": "they are",
        "you're": "you are",
        "you've": "you have",
        "we've": "we have",
        "they've": "they have",
    }

    _SYNONYMS = {
        "really": "quite",
        "very": "highly",
        "good": "useful",
        "bad": "poor",
        "big": "large",
        "small": "limited",
        "start": "begin",
        "started": "began",
        "help": "assist",
        "helps": "assists",
        "use": "utilize",
        "uses": "utilizes",
        "important": "significant",
        "idea": "concept",
        "show": "demonstrate",
        "shows": "demonstrates",
        "make": "create",
        "makes": "creates",
    }

    def transform(self, text: str) -> str:
        if not isinstance(text, str):
            raise TypeError("text must be a string")

        text = text.strip()
        if not text:
            return ""

        text = self._normalize_whitespace(text)
        text = self._expand_contractions(text)
        text = self._normalize_punctuation(text)
        text = self._replace_synonyms(text)

        return self._normalize_whitespace(text).strip()

    @staticmethod
    def _normalize_whitespace(text: str) -> str:
        return re.sub(r"\s+", " ", text)

    def _expand_contractions(self, text: str) -> str:
        pattern = re.compile(
            r"(?<![A-Za-z])("
            + "|".join(
                re.escape(key)
                for key in sorted(
                    self._CONTRACTIONS,
                    key=len,
                    reverse=True,
                )
            )
            + r")(?![A-Za-z])",
            flags=re.IGNORECASE,
        )

        def replace(match: re.Match[str]) -> str:
            token = match.group(0)
            replacement = self._CONTRACTIONS[token.lower()]

            if token.isupper():
                return replacement.upper()
            if token[0].isupper():
                return replacement[0].upper() + replacement[1:]
            return replacement

        return pattern.sub(replace, text)

    @staticmethod
    def _normalize_punctuation(text: str) -> str:
        text = re.sub(r"!{2,}", "!", text)
        text = re.sub(r"\?{2,}", "?", text)
        text = re.sub(r",{2,}", ",", text)
        text = re.sub(r"\.{4,}", "...", text)
        text = re.sub(r"\s+([,.!?;:])", r"\1", text)
        text = re.sub(r"([,.!?;:])(?=[A-Za-z])", r"\1 ", text)
        return text

    def _replace_synonyms(self, text: str) -> str:
        tokens = re.findall(
            r"[A-Za-z]+(?:'[A-Za-z]+)?|[^A-Za-z\s]+|\s+",
            text,
        )

        output: List[str] = []

        for token in tokens:
            if not token.isalpha():
                output.append(token)
                continue

            replacement = self._SYNONYMS.get(token.lower())
            if replacement is None:
                output.append(token)
                continue

            if token.isupper():
                output.append(replacement.upper())
            elif token[0].isupper():
                output.append(replacement[0].upper() + replacement[1:])
            else:
                output.append(replacement)

        return "".join(output)


class HuggingFaceTranslationBackend:
    """Optional Hugging Face round-trip translation backend."""

    def __init__(
        self,
        source_language: str = "en",
        pivot_language: str = "de",
        source_to_pivot_model: Optional[str] = None,
        pivot_to_source_model: Optional[str] = None,
        max_length: int = 256,
    ) -> None:
        self.source_language = source_language
        self.pivot_language = pivot_language
        self.max_length = max_length
        self.source_to_pivot_model = (
            source_to_pivot_model
            or f"Helsinki-NLP/opus-mt-{source_language}-{pivot_language}"
        )
        self.pivot_to_source_model = (
            pivot_to_source_model
            or f"Helsinki-NLP/opus-mt-{pivot_language}-{source_language}"
        )
        self._source_to_pivot = None
        self._pivot_to_source = None

    def _load(self) -> None:
        if self._source_to_pivot is not None:
            return

        try:
            from transformers import pipeline
        except ImportError as exc:
            raise ImportError(
                "Hugging Face backend requires transformers and sentencepiece. "
                "Install with: pip install transformers sentencepiece"
            ) from exc

        self._source_to_pivot = pipeline(
            "translation",
            model=self.source_to_pivot_model,
        )
        self._pivot_to_source = pipeline(
            "translation",
            model=self.pivot_to_source_model,
        )

    def transform(self, text: str) -> str:
        if not isinstance(text, str):
            raise TypeError("text must be a string")
        if not text.strip():
            return ""

        self._load()

        first = self._source_to_pivot(
            text,
            max_length=self.max_length,
        )[0]["translation_text"]

        second = self._pivot_to_source(
            first,
            max_length=self.max_length,
        )[0]["translation_text"]

        return second.strip()


class TextProtector:
    """Public Phase 7 text-protection interface."""

    SUPPORTED_BACKENDS = {"offline", "huggingface"}

    def __init__(
        self,
        backend: str = "offline",
        source_language: str = "en",
        pivot_language: str = "de",
        source_to_pivot_model: Optional[str] = None,
        pivot_to_source_model: Optional[str] = None,
        max_length: int = 256,
    ) -> None:
        backend = backend.lower().strip()

        if backend not in self.SUPPORTED_BACKENDS:
            raise ValueError(
                f"Unsupported backend '{backend}'. "
                f"Expected one of {sorted(self.SUPPORTED_BACKENDS)}."
            )

        self.backend_name = backend

        if backend == "offline":
            self.backend = OfflineTextBackend()
        else:
            self.backend = HuggingFaceTranslationBackend(
                source_language=source_language,
                pivot_language=pivot_language,
                source_to_pivot_model=source_to_pivot_model,
                pivot_to_source_model=pivot_to_source_model,
                max_length=max_length,
            )

    def transform(self, text: str) -> str:
        return self.backend.transform(text)

    def transform_batch(self, texts: Iterable[str]) -> List[str]:
        return [self.transform(text) for text in texts]

    def protect(self, text: str) -> TextProtectionResult:
        if not isinstance(text, str):
            raise TypeError("text must be a string")

        protected = self.transform(text)
        original_tokens = self._tokenize(text)
        protected_tokens = self._tokenize(protected)

        overlap = self._token_overlap(
            original_tokens,
            protected_tokens,
        )
        cosine = self._tfidf_cosine_similarity(
            text,
            protected,
        )

        original_length = len(text)
        protected_length = len(protected)

        if original_length == 0:
            length_ratio = 1.0 if protected_length == 0 else math.inf
        else:
            length_ratio = protected_length / original_length

        return TextProtectionResult(
            original_text=text,
            protected_text=protected,
            backend=self.backend_name,
            changed=text != protected,
            original_length=original_length,
            protected_length=protected_length,
            length_ratio=float(length_ratio),
            token_overlap=float(overlap),
            cosine_similarity=float(cosine),
        )

    def protect_batch(
        self,
        texts: Iterable[str],
    ) -> List[TextProtectionResult]:
        return [self.protect(text) for text in texts]

    @staticmethod
    def _tokenize(text: str) -> List[str]:
        return re.findall(
            r"\b[A-Za-z0-9]+(?:'[A-Za-z0-9]+)?\b",
            text.lower(),
        )

    @staticmethod
    def _token_overlap(
        original: Sequence[str],
        protected: Sequence[str],
    ) -> float:
        if not original and not protected:
            return 1.0
        if not original or not protected:
            return 0.0

        original_set = set(original)
        protected_set = set(protected)
        union = original_set | protected_set

        if not union:
            return 1.0

        return len(original_set & protected_set) / len(union)

    @staticmethod
    def _tfidf_cosine_similarity(
        original: str,
        protected: str,
    ) -> float:
        if original == protected:
            return 1.0
        if not original.strip() or not protected.strip():
            return 0.0

        try:
            from sklearn.feature_extraction.text import TfidfVectorizer
            from sklearn.metrics.pairwise import cosine_similarity

            vectorizer = TfidfVectorizer(
                lowercase=True,
                ngram_range=(1, 2),
            )
            matrix = vectorizer.fit_transform(
                [original, protected]
            )

            return float(
                cosine_similarity(
                    matrix[0:1],
                    matrix[1:2],
                )[0, 0]
            )
        except ValueError:
            return 0.0


def protect_text(
    text: str,
    backend: str = "offline",
    **kwargs: Any,
) -> TextProtectionResult:
    """Convenience function for protecting one text."""
    protector = TextProtector(
        backend=backend,
        **kwargs,
    )
    return protector.protect(text)
