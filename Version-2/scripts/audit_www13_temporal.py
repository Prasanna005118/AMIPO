import csv
import gzip
import json
from collections import defaultdict
from datetime import datetime
from pathlib import Path

ROOT = Path("data/external/www13")

activity = {
    "flickr": defaultdict(lambda: {"records": 0, "days": set()}),
    "yelp": defaultdict(lambda: {"records": 0, "days": set()}),
}


def parse_yelp_date(value):
    if not value:
        return None

    value = str(value).strip()

    formats = (
        "%Y-%m-%d",
        "%Y-%m-%d %H:%M:%S",
        "%m/%d/%Y",
        "%m/%d/%Y %H:%M:%S",
    )

    for fmt in formats:
        try:
            return datetime.strptime(value, fmt).date().isoformat()
        except ValueError:
            continue

    return None

def process_file(platform):
    path = ROOT / f"{platform}_events.jsonl.gz"

    with gzip.open(path, "rt", encoding="utf-8") as f:
        for line in f:
            record = json.loads(line)
            account = record["account_id"]

            if platform == "yelp":
                day = parse_yelp_date(record.get("date"))
            else:
                day = record.get("event_date_utc")

            activity[platform][account]["records"] += 1

            if day:
                activity[platform][account]["days"].add(day)


def main():
    process_file("flickr")
    process_file("yelp")

    pairs = []

    with open(ROOT / "flickr_yelp_account_pairs.csv",
              newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            flickr_id = row["flickr_id"]
            yelp_id = row["yelp_id"]

            flickr = activity["flickr"].get(
                flickr_id, {"records": 0, "days": set()}
            )
            yelp = activity["yelp"].get(
                yelp_id, {"records": 0, "days": set()}
            )

            pairs.append({
                "flickr_id": flickr_id,
                "yelp_id": yelp_id,
                "flickr_records": flickr["records"],
                "flickr_days": len(flickr["days"]),
                "yelp_records": yelp["records"],
                "yelp_days": len(yelp["days"]),
                "both_present": (
                    flickr["records"] > 0 and yelp["records"] > 0
                ),
            })

    print("\n=== TEMPORAL ACTIVITY AUDIT ===")
    print(f"Mapped pairs: {len(pairs):,}")

    both = [p for p in pairs if p["both_present"]]
    print(f"Pairs with activity on both platforms: {len(both):,}")

    for minimum in (1, 3, 5, 10, 20):
        eligible = [
            p for p in both
            if p["flickr_records"] >= minimum
            and p["yelp_records"] >= minimum
        ]

        print(
            f"\nAt least {minimum} records per platform: "
            f"{len(eligible):,}"
        )

        for day_minimum in (1, 3, 5, 10):
            count = sum(
                p["flickr_days"] >= day_minimum
                and p["yelp_days"] >= day_minimum
                for p in eligible
            )
            print(
                f"  At least {day_minimum} active days "
                f"on BOTH platforms: {count:,}"
            )

    output = ROOT / "temporal_activity_audit.csv"

    with open(output, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "flickr_id",
                "yelp_id",
                "flickr_records",
                "flickr_days",
                "yelp_records",
                "yelp_days",
                "both_present",
            ],
        )
        writer.writeheader()
        writer.writerows(pairs)

    print(f"\nDetailed audit saved to: {output}")


if __name__ == "__main__":
    main()
