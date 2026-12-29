
import json
import random
import re
import threading
import urllib.request
import urllib.error

from collections import Counter
from dataclasses import dataclass
from typing import Iterable

import pandas as pd


@dataclass
class TextAnonymizerConfig:
    seed: int = 42

    endpoint: str = "http://127.0.0.1:8080/v1/chat/completions"
    model: str = "Qwen3-4B"

    temperature: float = 0.2
    max_tokens: int = 128
    timeout: int = 120

    rewrite_probability: float = 1.0
    min_length: int = 20

    min_length_ratio: float = 0.65
    max_length_ratio: float = 1.35


class StylometricTextAnonymizer:
    """
    AMIPO Stylometric Protector v2.

    Local LLM-based stylometric rewriting using llama-server.

    Invalid generations fall back to original text.
    Per-row statuses are returned for auditability.
    """

    # Markdown links are matched before standalone URLs.
    PROTECTED_RE = re.compile(
        r"\[[^\]]*\]\((?:https?://|www\.)[^)\s]+\)"
        r"|(?:https?://|www\.)[^\s<>()]+"
        r"|\b[\w.+-]+@[\w.-]+\.[A-Za-z]{2,}\b"
        r"|(?<![\w@])@[\w.]+"
        r"|(?<!\w)#[\w]+",
        re.IGNORECASE,
    )

    PLACEHOLDER_RE = re.compile(r"\[[^\]]{1,100}\]")

    PROMPT_LEAKAGE_RE = re.compile(
        r"</?BIO>|REWRITTEN BIO:",
        re.IGNORECASE,
    )

    def __init__(self, config=None):
        self.config = config or TextAnonymizerConfig()

        if not 0 <= self.config.rewrite_probability <= 1:
            raise ValueError("rewrite_probability must be in [0, 1]")

        if not 0 <= self.config.temperature <= 2:
            raise ValueError("Invalid temperature")

        if self.config.min_length_ratio <= 0:
            raise ValueError("min_length_ratio must be positive")

        if self.config.max_length_ratio < self.config.min_length_ratio:
            raise ValueError("Invalid length ratio range")

        self._lock = threading.Lock()
        self.stats = Counter()
        self.rejection_reasons = Counter()

    def _record(self, status, reason=None):
        with self._lock:
            self.stats[status] += 1
            if reason:
                self.rejection_reasons[reason] += 1

    def _protected_tokens(self, text):
        return Counter(
            match.group(0)
            for match in self.PROTECTED_RE.finditer(text)
        )

    def _prompt(self, text):
        return f"""/no_think

You are a conservative text transformation engine.

Rewrite ONLY the supplied social media biography.

STRICT REQUIREMENTS:
1. Preserve every factual claim.
2. Preserve occupations, titles, names, organizations,
   locations, usernames, URLs, emails and hashtags exactly.
3. Preserve the original language.
4. Do not change the person's role or expertise.
5. Do not add, remove or infer personal information.
6. Do not replace specific occupations with broader interests.
7. Change phrasing and sentence structure where possible.
8. Keep approximately the same length.
9. If a safe rewrite is not possible, return the original.
10. Do not create a generic biography or template.
11. Return ONLY the rewritten biography.

<BIO>
{text}
</BIO>

REWRITTEN BIO:
"""

    def _generate(self, text):
        payload = {
            "model": self.config.model,
            "messages": [
                {
                    "role": "user",
                    "content": self._prompt(text),
                }
            ],
            "temperature": self.config.temperature,
            "max_tokens": self.config.max_tokens,
            "stream": False,
        }

        request = urllib.request.Request(
            self.config.endpoint,
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )

        with urllib.request.urlopen(
            request,
            timeout=self.config.timeout,
        ) as response:
            result = json.loads(
                response.read().decode("utf-8")
            )

        output = result["choices"][0]["message"]["content"]

        if not isinstance(output, str):
            raise ValueError("Non-string model output")

        return output.strip()

    def _validate(self, original, candidate):
        if not candidate:
            return False, "empty_output"

        if self.PLACEHOLDER_RE.search(candidate):
            return False, "placeholder_detected"

        if self.PROMPT_LEAKAGE_RE.search(candidate):
            return False, "prompt_leakage"

        if candidate.startswith(
            ("Here is", "Sure,", "Certainly,", "Rewritten bio:")
        ):
            return False, "non_bio_response"

        if self._protected_tokens(original) != self._protected_tokens(candidate):
            return False, "protected_token_mismatch"

        ratio = len(candidate) / max(len(original), 1)

        if not (
            self.config.min_length_ratio
            <= ratio
            <= self.config.max_length_ratio
        ):
            return False, "length_out_of_range"

        if candidate == original:
            return True, "unchanged"

        return True, "accepted"

    def transform_one(self, text, row_id=None):
        """
        Transform one bio.

        Returns:
            (protected_text, status, reason)
        """

        if text is None or (
            not isinstance(text, str) and pd.isna(text)
        ):
            self._record("skipped", "missing")
            return text, "skipped", "missing"

        if not isinstance(text, str):
            self._record("skipped", "non_string")
            return text, "skipped", "non_string"

        if not text.strip():
            self._record("skipped", "empty")
            return text, "skipped", "empty"

        if len(text.strip()) < self.config.min_length:
            self._record("skipped", "too_short")
            return text, "skipped", "too_short"

        # Deterministic selection independent of worker scheduling.
        deterministic_id = 0 if row_id is None else int(row_id)
        rng = random.Random(self.config.seed + deterministic_id)

        if rng.random() >= self.config.rewrite_probability:
            self._record("unchanged", "rewrite_not_selected")
            return text, "unchanged", "rewrite_not_selected"

        try:
            candidate = self._generate(text)

            valid, reason = self._validate(text, candidate)

            if not valid:
                self._record("rejected", reason)
                return text, "rejected", reason

            if reason == "unchanged":
                self._record("unchanged", reason)
                return text, "unchanged", reason

            self._record("rewritten")
            return candidate, "rewritten", None

        except urllib.error.HTTPError as exc:
            reason = f"http_{exc.code}"
            self._record("error", reason)
            return text, "error", reason

        except (urllib.error.URLError, TimeoutError):
            reason = "connection_or_timeout"
            self._record("error", reason)
            return text, "error", reason

        except (
            ValueError,
            KeyError,
            IndexError,
            TypeError,
            json.JSONDecodeError,
        ):
            reason = "invalid_model_response"
            self._record("error", reason)
            return text, "error", reason

        except Exception as exc:
            reason = f"unexpected_{type(exc).__name__}"
            self._record("error", reason)
            return text, "error", reason

    def transform(self, texts: Iterable[str]):
        return [
            self.transform_one(text, row_id=i)[0]
            for i, text in enumerate(texts)
        ]

    def transform_frame(self, frame, text_column):
        if text_column not in frame.columns:
            raise KeyError(text_column)

        output = frame.copy(deep=True)

        output[text_column] = self.transform(
            output[text_column].tolist()
        )

        return output

    def get_statistics(self):
        with self._lock:
            total = sum(self.stats.values())

            return {
                "total": total,
                "rewritten": self.stats["rewritten"],
                "unchanged": self.stats["unchanged"],
                "skipped": self.stats["skipped"],
                "rejected": self.stats["rejected"],
                "error": self.stats["error"],
                "rewrite_rate": (
                    self.stats["rewritten"] / max(total, 1)
                ),
                "rejection_reasons": dict(self.rejection_reasons),
            }
