#!/usr/bin/env python3

import argparse
import csv
import gzip
import json
import re
import tarfile
import time
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path


OBJECT_ID_RE = re.compile(
    r'ObjectId\s*\(\s*["\']([^"\']+)["\']\s*\)'
)


def parse_record(line):
    """Parse a WWW13 MongoDB-style JSON record."""
    line = OBJECT_ID_RE.sub(lambda m: json.dumps(m.group(1)), line)
    return json.loads(line)


def load_links(path):
    links = []
    flickr_ids = set()
    yelp_ids = set()

    with open(path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)

        for row in reader:
            flickr_id = (row.get("flickr.id") or "").strip()
            yelp_id = (row.get("yelp.id") or "").strip()

            if flickr_id:
                flickr_ids.add(flickr_id)

            if yelp_id:
                yelp_ids.add(yelp_id)

            if flickr_id and yelp_id:
                links.append((flickr_id, yelp_id))

    return links, flickr_ids, yelp_ids


def timestamp_date(value):
    try:
        timestamp = int(value)
        return datetime.fromtimestamp(
            timestamp, tz=timezone.utc
        ).date().isoformat()
    except (TypeError, ValueError, OverflowError, OSError):
        return None


def scan_archive(archive_path, output_path, platform, target_ids):
    counts = Counter()
    active_days = defaultdict(set)
    parse_errors = 0
    records_seen = 0
    matched_records = 0
    started = time.time()

    print(f"\nScanning {platform}: {archive_path}", flush=True)

    with tarfile.open(archive_path, mode="r|gz") as archive:
        for member in archive:
            if not member.isfile():
                continue

            source = archive.extractfile(member)
            if source is None:
                continue

            with gzip.open(output_path, "wt", encoding="utf-8") as output:
                for raw_line in source:
                    records_seen += 1

                    try:
                        record = parse_record(
                            raw_line.decode("utf-8", errors="replace")
                        )
                    except Exception:
                        parse_errors += 1
                        continue

                    if platform == "flickr":
                        account_id = str(record.get("owner", "")).strip()
                        event_id = record.get("id")
                        timestamp = record.get("timestamp")
                        dateupload = record.get("dateupload")
                        datetaken = record.get("datetaken")
                    else:
                        account_id = str(record.get("user_id", "")).strip()
                        event_id = record.get("_id")
                        timestamp = record.get("timestamp")
                        dateupload = None
                        datetaken = record.get("date")

                    if account_id not in target_ids:
                        continue

                    matched_records += 1
                    counts[account_id] += 1

                    event_date = timestamp_date(timestamp)
                    if event_date:
                        active_days[account_id].add(event_date)

                    output_record = {
                        "account_id": account_id,
                        "event_id": event_id,
                        "timestamp": timestamp,
                        "event_date_utc": event_date,
                    }

                    if platform == "flickr":
                        output_record.update({
                            "dateupload": dateupload,
                            "datetaken": datetaken,
                        })
                    else:
                        output_record["date"] = datetaken

                    output.write(json.dumps(output_record) + "\n")

                    if records_seen % 1_000_000 == 0:
                        elapsed = time.time() - started
                        print(
                            f"  {records_seen:,} scanned | "
                            f"{matched_records:,} matched | "
                            f"{elapsed:.1f}s",
                            flush=True,
                        )

            # The archive's relevant data is stored in one member.
            break

    elapsed = time.time() - started

    print(
        f"{platform}: scanned={records_seen:,}, "
        f"matched={matched_records:,}, "
        f"accounts={len(counts):,}, "
        f"parse_errors={parse_errors:,}, "
        f"elapsed={elapsed / 60:.2f} min",
        flush=True,
    )

    return counts, active_days, {
        "records_scanned": records_seen,
        "matched_records": matched_records,
        "matched_accounts": len(counts),
        "parse_errors": parse_errors,
        "elapsed_seconds": round(elapsed, 2),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--flickr", required=True)
    parser.add_argument("--yelp", required=True)
    parser.add_argument("--mapping", required=True)
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    links, flickr_ids, yelp_ids = load_links(args.mapping)

    unique_pairs = set(links)

    print("WWW13 targeted extraction")
    print(f"Mapping rows: {len(links):,}")
    print(f"Unique Flickr-Yelp pairs: {len(unique_pairs):,}")
    print(f"Target Flickr accounts: {len(flickr_ids):,}")
    print(f"Target Yelp accounts: {len(yelp_ids):,}")

    flickr_counts, flickr_days, flickr_stats = scan_archive(
        args.flickr,
        output_dir / "flickr_events.jsonl.gz",
        "flickr",
        flickr_ids,
    )

    yelp_counts, yelp_days, yelp_stats = scan_archive(
        args.yelp,
        output_dir / "yelp_events.jsonl.gz",
        "yelp",
        yelp_ids,
    )

    pair_output = output_dir / "flickr_yelp_account_pairs.csv"

    with open(pair_output, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow([
            "flickr_id",
            "yelp_id",
            "flickr_records",
            "flickr_active_days",
            "yelp_records",
            "yelp_active_days",
            "both_accounts_found",
        ])

        for flickr_id, yelp_id in sorted(unique_pairs):
            flickr_count = flickr_counts.get(flickr_id, 0)
            yelp_count = yelp_counts.get(yelp_id, 0)

            writer.writerow([
                flickr_id,
                yelp_id,
                flickr_count,
                len(flickr_days.get(flickr_id, set())),
                yelp_count,
                len(yelp_days.get(yelp_id, set())),
                bool(flickr_count and yelp_count),
            ])

    both_found = sum(
        1 for flickr_id, yelp_id in unique_pairs
        if flickr_counts.get(flickr_id, 0) > 0
        and yelp_counts.get(yelp_id, 0) > 0
    )

    thresholds = {}
    for minimum in (1, 5, 10, 20):
        thresholds[str(minimum)] = sum(
            1 for flickr_id, yelp_id in unique_pairs
            if flickr_counts.get(flickr_id, 0) >= minimum
            and yelp_counts.get(yelp_id, 0) >= minimum
        )

    summary = {
        "mapping_rows": len(links),
        "unique_flickr_yelp_pairs": len(unique_pairs),
        "target_flickr_accounts": len(flickr_ids),
        "target_yelp_accounts": len(yelp_ids),
        "flickr": flickr_stats,
        "yelp": yelp_stats,
        "pairs_with_records_on_both_platforms": both_found,
        "pairs_with_minimum_records_on_each_platform": thresholds,
    }

    with open(output_dir / "extraction_summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    print("\n=== LINKED DATASET SUMMARY ===")
    print(f"Unique mapped pairs: {len(unique_pairs):,}")
    print(f"Pairs with records on both platforms: {both_found:,}")
    print("Pairs meeting minimum record counts on BOTH platforms:")

    for minimum, count in thresholds.items():
        print(f"  At least {minimum} records each: {count:,}")

    print(f"\nOutput directory: {output_dir}")
    print("Files:")
    print("  flickr_events.jsonl.gz")
    print("  yelp_events.jsonl.gz")
    print("  flickr_yelp_account_pairs.csv")
    print("  extraction_summary.json")


if __name__ == "__main__":
    main()
