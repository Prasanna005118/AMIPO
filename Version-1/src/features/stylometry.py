from __future__ import annotations
import re
from typing import Iterable
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import StandardScaler
from scipy.sparse import csr_matrix, hstack

_WORD_RE = re.compile(r"\b\w+\b", flags=re.UNICODE)


def _numeric_stylometric_features(texts: Iterable[str]) -> tuple[np.ndarray, list[str]]:
    rows = []
    for raw in texts:
        text = str(raw)
        words = _WORD_RE.findall(text)
        chars = len(text)
        word_count = len(words)
        alpha_count = sum(ch.isalpha() for ch in text)
        digit_count = sum(ch.isdigit() for ch in text)
        whitespace_count = sum(ch.isspace() for ch in text)
        punctuation_count = sum(not ch.isalnum() and not ch.isspace() for ch in text)
        sentence_count = max(1, len(re.findall(r"[.!?]+", text)))
        unique_words = len({w.lower() for w in words})
        avg_word_len = float(np.mean([len(w) for w in words])) if words else 0.0
        rows.append([
            chars,
            word_count,
            avg_word_len,
            unique_words / max(1, word_count),
            alpha_count / max(1, chars),
            digit_count / max(1, chars),
            whitespace_count / max(1, chars),
            punctuation_count / max(1, chars),
            text.count(",") / max(1, chars),
            text.count(";") / max(1, chars),
            text.count(":") / max(1, chars),
            text.count("!") / max(1, chars),
            text.count("?") / max(1, chars),
            text.count("'") / max(1, chars),
            text.count('"') / max(1, chars),
            text.count("-") / max(1, chars),
            text.count("(") / max(1, chars),
            text.count(")") / max(1, chars),
            sentence_count,
        ])
    names = [
        "char_count", "word_count", "avg_word_length", "type_token_ratio",
        "alpha_ratio", "digit_ratio", "whitespace_ratio", "punctuation_ratio",
        "comma_ratio", "semicolon_ratio", "colon_ratio", "exclamation_ratio",
        "question_ratio", "apostrophe_ratio", "quote_ratio", "hyphen_ratio",
        "open_paren_ratio", "close_paren_ratio", "sentence_count",
    ]
    return np.asarray(rows, dtype=np.float64), names


class StylometricFeatureExtractor:
    """Hybrid stylometry + character n-gram text representation."""

    def __init__(self, mode: str = "hybrid", max_features: int = 5000):
        if mode not in {"stylometric", "char_tfidf", "hybrid"}:
            raise ValueError("mode must be 'stylometric', 'char_tfidf', or 'hybrid'.")
        self.mode = mode
        self.max_features = max_features
        self.vectorizer = None
        self.scaler = StandardScaler()
        self.feature_names_: list[str] = []

    def fit(self, texts: Iterable[str]) -> "StylometricFeatureExtractor":
        texts = pd.Series(list(texts), dtype="string").fillna("").tolist()
        names: list[str] = []
        matrices = []
        if self.mode in {"char_tfidf", "hybrid"}:
            self.vectorizer = TfidfVectorizer(analyzer="char", ngram_range=(3, 5), min_df=1, max_features=self.max_features, sublinear_tf=True)
            char_matrix = self.vectorizer.fit_transform(texts)
            matrices.append(char_matrix)
            names.extend([f"char_ngram:{x}" for x in self.vectorizer.get_feature_names_out()])
        if self.mode in {"stylometric", "hybrid"}:
            numeric, numeric_names = _numeric_stylometric_features(texts)
            scaled = self.scaler.fit_transform(numeric)
            matrices.append(csr_matrix(scaled))
            names.extend(numeric_names)
        self.feature_names_ = names
        return self

    def transform(self, texts: Iterable[str]):
        texts = pd.Series(list(texts), dtype="string").fillna("").tolist()
        matrices = []
        if self.mode in {"char_tfidf", "hybrid"}:
            if self.vectorizer is None:
                raise RuntimeError("Feature extractor has not been fitted.")
            matrices.append(self.vectorizer.transform(texts))
        if self.mode in {"stylometric", "hybrid"}:
            numeric, _ = _numeric_stylometric_features(texts)
            matrices.append(csr_matrix(self.scaler.transform(numeric)))
        return hstack(matrices, format="csr") if len(matrices) > 1 else matrices[0]

    def fit_transform(self, texts: Iterable[str]):
        return self.fit(texts).transform(texts)
