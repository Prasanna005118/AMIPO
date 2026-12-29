#!/usr/bin/env python3
"""DeLink-inspired character-level username/full-name protector for AMIPO LINKSOCIAL.

This is an adaptation, not a faithful reproduction of the full DeLink paper.

Default input:
  data/cross_platform/linksocial/profiles.parquet

Outputs:
  results/protectors/delink/profiles_delink_<fields>.parquet
  results/protectors/delink/delink_audit_<fields>.csv
  results/protectors/delink/delink_summary_<fields>.json

Bigram modes:
  rebuild (default): regenerate bigrams only for profiles whose selected name
    fields changed; unchanged profiles retain their original bigram arrays.
  preserve: retain all original bigrams (can leak original names).
  drop: empty all bigrams (a separate feature-suppression ablation).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import random
import re
import unicodedata
from collections import Counter
from pathlib import Path
from typing import Optional

import pandas as pd

LOG = logging.getLogger("delink")
TOKEN_RE = re.compile(r"[^\W_]+|_+|[^\w\s]+|\s+", flags=re.UNICODE)


def clean(value: object) -> str:
    """Case-fold, collapse whitespace, and strip one bigram window."""
    if value is None:
        value = ""
    return re.sub(r"\s+", " ", str(value).casefold()).strip()


def generate_bigrams(username: object, full_name: object) -> list[str]:
    """Overlapping character bigrams, independently per field, in field order."""
    result: list[str] = []
    for value in (username, full_name):
        value = "" if value is None else str(value)
        for i in range(len(value) - 1):
            result.append(clean(value[i:i + 2]))
    return result


def stable_rng(seed: int, row_key: str, field: str) -> random.Random:
    payload = f"{seed}|{row_key}|{field}".encode("utf-8", errors="replace")
    digest = hashlib.blake2b(payload, digest_size=8).digest()
    return random.Random(int.from_bytes(digest, "big"))


def is_letter_or_digit(ch: str) -> bool:
    return ch.isalnum()


def keyboard_neighbor(ch: str, rng: random.Random) -> str:
    rows = ["qwertyuiop", "asdfghjkl", "zxcvbnm", "1234567890"]
    lower = ch.lower()
    for row in rows:
        if lower in row:
            idx = row.index(lower)
            neighbors = [row[j] for j in (idx - 1, idx + 1) if 0 <= j < len(row)]
            if neighbors:
                replacement = rng.choice(neighbors)
                return replacement.upper() if ch.isupper() else replacement

    # Perturb accented Latin characters via their ASCII base. Leave other
    # scripts unchanged rather than replacing them with unrelated Latin text.
    normalized = unicodedata.normalize("NFKD", ch)
    ascii_part = "".join(c for c in normalized if c.isascii() and c.isalnum())
    if ascii_part:
        return keyboard_neighbor(ascii_part[0], rng)
    return ch


def perturb_token(token: str, rng: random.Random, max_edits: int = 1) -> str:
    if len(token) < 4 or max_edits <= 0:
        return token

    chars = list(token)
    for _ in range(rng.randint(1, max_edits)):
        if len(chars) < 3:
            break
        candidates = [
            i for i, char in enumerate(chars)
            if i > 0 and is_letter_or_digit(char)
        ]
        if not candidates:
            break

        operation = rng.choices(
            ["substitute", "transpose", "delete"],
            weights=[0.60, 0.30, 0.10],
            k=1,
        )[0]
        i = rng.choice(candidates)

        if operation == "substitute":
            replacement = keyboard_neighbor(chars[i], rng)
            if replacement != chars[i]:
                chars[i] = replacement
        elif operation == "transpose":
            if i + 1 < len(chars) and is_letter_or_digit(chars[i + 1]):
                chars[i], chars[i + 1] = chars[i + 1], chars[i]
        elif operation == "delete" and len(chars) > 3:
            del chars[i]

    return "".join(chars)


def perturb_name(
    value: object,
    rng: random.Random,
    edit_rate: float,
    max_edits_per_token: int,
) -> tuple[object, int, int]:
    if not isinstance(value, str) or not value.strip():
        return value, 0, 0

    output: list[str] = []
    changed_tokens = 0
    eligible_tokens = 0

    for piece in TOKEN_RE.findall(value):
        if piece and all(is_letter_or_digit(c) for c in piece):
            if len(piece) >= 4:
                eligible_tokens += 1
                if rng.random() < edit_rate:
                    changed = perturb_token(piece, rng, max_edits_per_token)
                    changed_tokens += int(changed != piece)
                    output.append(changed)
                else:
                    output.append(piece)
            else:
                output.append(piece)
        else:
            output.append(piece)

    return "".join(output), changed_tokens, eligible_tokens


def resolve_input(root: Path, supplied: Optional[str]) -> Path:
    if supplied:
        path = Path(supplied).expanduser()
        return path if path.is_absolute() else root / path
    return root / "data/cross_platform/linksocial/profiles.parquet"


def main() -> int:
    parser = argparse.ArgumentParser(
        description="DeLink-inspired character-level name obfuscation."
    )
    parser.add_argument("--root", default=".")
    parser.add_argument("--input", default=None)
    parser.add_argument(
        "--fields", choices=["username", "full_name", "both"], default="both"
    )
    parser.add_argument("--edit-rate", type=float, default=0.35)
    parser.add_argument(
        "--max-edits-per-token", type=int, choices=[1, 2], default=1
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--bigrams-mode",
        choices=["preserve", "rebuild", "drop"],
        default="rebuild",
        help="Rebuild changed profiles (default), preserve originals, or drop all.",
    )
    parser.add_argument(
        "--output-dir", default="results/protectors/delink"
    )
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(levelname)s: %(message)s",
    )
    if not 0.0 <= args.edit_rate <= 1.0:
        parser.error("--edit-rate must be between 0 and 1.")

    root = Path(args.root).expanduser().resolve()
    input_path = resolve_input(root, args.input)
    if not input_path.exists():
        LOG.error("Input not found: %s", input_path)
        return 2

    output_dir = Path(args.output_dir).expanduser()
    if not output_dir.is_absolute():
        output_dir = root / output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    fields = ["username", "full_name"] if args.fields == "both" else [args.fields]
    suffix = args.fields
    output_path = output_dir / f"profiles_delink_{suffix}.parquet"
    audit_path = output_dir / f"delink_audit_{suffix}.csv"
    summary_path = output_dir / f"delink_summary_{suffix}.json"

    existing = [p for p in (output_path, audit_path, summary_path) if p.exists()]
    if existing and not args.force:
        LOG.error("Refusing to overwrite existing outputs:")
        for path in existing:
            LOG.error("  %s", path)
        LOG.error("Use --force to overwrite.")
        return 2

    LOG.info("Reading %s", input_path)
    df = pd.read_parquet(input_path)
    required = {"username", "full_name", "platform"}
    missing = required - set(df.columns)
    if missing:
        LOG.error("Missing required columns: %s", sorted(missing))
        return 2
    if args.bigrams_mode in {"rebuild", "drop"} and "bigrams" not in df.columns:
        LOG.error("Selected bigram mode requires a 'bigrams' column.")
        return 2

    if "profile_file" in df.columns:
        row_keys = df["profile_file"].fillna("").astype(str).tolist()
    else:
        row_keys = [str(i) for i in range(len(df))]

    audit_rows: list[dict] = []
    stats = Counter()
    changed_row_indices: set[object] = set()

    for position, row_index in enumerate(df.index):
        row_key = row_keys[position]
        platform = str(df.at[row_index, "platform"])

        for field in fields:
            original = df.at[row_index, field]
            rng = stable_rng(args.seed, f"{row_key}|{platform}", field)
            transformed, changed_tokens, eligible_tokens = perturb_name(
                original,
                rng,
                args.edit_rate,
                args.max_edits_per_token,
            )
            stats[f"{field}_eligible_tokens"] += eligible_tokens
            stats[f"{field}_changed_tokens"] += changed_tokens

            if transformed != original:
                df.at[row_index, field] = transformed
                changed_row_indices.add(row_index)
                stats[f"{field}_changed_profiles"] += 1
                audit_rows.append({
                    "row_position": position,
                    "profile_file": row_key,
                    "platform": platform,
                    "field": field,
                    "original": original,
                    "protected": transformed,
                    "changed_tokens": changed_tokens,
                    "eligible_tokens": eligible_tokens,
                })

    bigrams_rebuilt = 0
    if "bigrams" in df.columns:
        if args.bigrams_mode == "rebuild":
            for row_index in changed_row_indices:
                df.at[row_index, "bigrams"] = generate_bigrams(
                    df.at[row_index, "username"],
                    df.at[row_index, "full_name"],
                )
                bigrams_rebuilt += 1
        elif args.bigrams_mode == "drop":
            df["bigrams"] = [[] for _ in range(len(df))]

    LOG.info("Writing protected profiles.")
    df.to_parquet(output_path, index=False)

    audit_columns = [
        "row_position", "profile_file", "platform", "field",
        "original", "protected", "changed_tokens", "eligible_tokens",
    ]
    pd.DataFrame(audit_rows, columns=audit_columns).to_csv(audit_path, index=False)

    summary = {
        "protector": "DeLink-inspired character-level name obfuscation",
        "implementation_status": "adaptation_not_faithful_reproduction",
        "input": str(input_path),
        "output": str(output_path),
        "audit": str(audit_path),
        "fields": fields,
        "seed": args.seed,
        "edit_rate": args.edit_rate,
        "max_edits_per_token": args.max_edits_per_token,
        "bigrams_mode": args.bigrams_mode,
        "total_profiles": int(len(df)),
        "changed_profiles_any_field": int(len(changed_row_indices)),
        "changed_profiles_by_field": {
            f: int(stats[f"{f}_changed_profiles"]) for f in fields
        },
        "eligible_tokens_by_field": {
            f: int(stats[f"{f}_eligible_tokens"]) for f in fields
        },
        "changed_tokens_by_field": {
            f: int(stats[f"{f}_changed_tokens"]) for f in fields
        },
        "bigrams_rebuilt_profiles": int(bigrams_rebuilt),
        "total_audit_rows": int(len(audit_rows)),
        "notes": [
            "Deterministic for a fixed seed and profile key.",
            "No identity_id or cross-platform counterpart is used.",
            "Only selected username/full_name fields are modified.",
            "Changed profiles have bigrams regenerated in rebuild mode.",
            "Unchanged profiles retain original source bigrams.",
            "Bigrams are overlapping two-character windows generated separately for username and full_name.",
            "Each window is case-folded, whitespace-collapsed, and stripped.",
            "Bigrams are concatenated username first, then full_name, without deduplication.",
            "This is a DeLink-inspired adaptation, not a faithful reproduction.",
        ],
    }
    summary_path.write_text(
        json.dumps(summary, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    LOG.info("Completed.")
    LOG.info("Profiles: %d", len(df))
    LOG.info("Changed profiles: %d", len(changed_row_indices))
    for field in fields:
        LOG.info(
            "%s: %d changed profiles / %d eligible tokens / %d changed tokens",
            field,
            stats[f"{field}_changed_profiles"],
            stats[f"{field}_eligible_tokens"],
            stats[f"{field}_changed_tokens"],
        )
    if args.bigrams_mode == "rebuild":
        LOG.info("Bigrams rebuilt for changed profiles: %d", bigrams_rebuilt)
    elif args.bigrams_mode == "drop":
        LOG.warning("All bigrams dropped (feature-suppression ablation).")
    else:
        LOG.warning("Original bigrams preserved; they may leak original names.")

    LOG.info("Protected Parquet: %s", output_path)
    LOG.info("Audit CSV: %s", audit_path)
    LOG.info("Summary JSON: %s", summary_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
