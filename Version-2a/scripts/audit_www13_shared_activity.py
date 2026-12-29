import csv
import gzip
import json
from collections import defaultdict
from datetime import datetime

ROOT = "data/external/www13"

activity = {
    "flickr": defaultdict(set),
    "yelp": defaultdict(set),
}


def parse_date(value, platform):
    if not value:
        return None

    formats = (
        ("%Y-%m-%d",) if platform == "flickr"
        else ("%m/%d/%Y", "%Y-%m-%d", "%m/%d/%Y %H:%M:%S")
    )

    for fmt in formats:
        try:
            return datetime.strptime(value.strip(), fmt).date()
        except ValueError:
            pass

    return None


def load_activity(platform):
    path = f"{ROOT}/{platform}_events.jsonl.gz"

    with gzip.open(path, "rt", encoding="utf-8") as f:
        for line in f:
            record = json.loads(line)
            account = record["account_id"]

            if platform == "flickr":
                day = parse_date(
                    record.get("event_date_utc"), platform
                )
            else:
                day = parse_date(record.get("date"), platform)

            if day:
                activity[platform][account].add(day)


def main():
    print("Loading Flickr...")
    load_activity("flickr")

    print("Loading Yelp...")
    load_activity("yelp")

    results = []

    with open(
        f"{ROOT}/temporal_overlap_audit.csv",
        newline="",
        encoding="utf-8",
    ) as f:
        for row in csv.DictReader(f):
            flickr_id = row["flickr_id"]
            yelp_id = row["yelp_id"]

            fd = activity["flickr"].get(flickr_id, set())
            yd = activity["yelp"].get(yelp_id, set())

            if not fd or not yd:
                continue

            start = max(min(fd), min(yd))
            end = min(max(fd), max(yd))

            if start > end:
                continue

            flickr_shared = {
                d for d in fd if start <= d <= end
            }
            yelp_shared = {
                d for d in yd if start <= d <= end
            }

            window_days = (end - start).days + 1

            results.append({
                "flickr_id": flickr_id,
                "yelp_id": yelp_id,
                "window_days": window_days,
                "flickr_active_days": len(flickr_shared),
                "yelp_active_days": len(yelp_shared),
                "common_active_days": len(
                    flickr_shared & yelp_shared
                ),
                "flickr_density": (
                    len(flickr_shared) / window_days
                ),
                "yelp_density": (
                    len(yelp_shared) / window_days
                ),
            })

    output = f"{ROOT}/shared_activity_audit.csv"

    fields = list(results[0].keys())

    with open(output, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(results)

    print("\n=== SHARED-WINDOW ACTIVITY ===")
    print(f"Pairs with overlapping windows: {len(results):,}")

    for min_window in (10, 30, 90, 180):
        eligible = [
            r for r in results
            if r["window_days"] >= min_window
        ]

        print(f"\nWindow >= {min_window} days: {len(eligible):,}")

        for min_active in (1, 3, 5, 10):
            count = sum(
                r["flickr_active_days"] >= min_active
                and r["yelp_active_days"] >= min_active
                for r in eligible
            )

            print(
                f"  Both platforms have >= {min_active} "
                f"active days: {count:,}"
            )

    print(f"\nSaved: {output}")


if __name__ == "__main__":
    main()
