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


def parse_yelp_date(value):
    if not value:
        return None

    for fmt in ("%m/%d/%Y", "%Y-%m-%d", "%m/%d/%Y %H:%M:%S"):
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
                value = record.get("event_date_utc")
                if value:
                    try:
                        day = datetime.strptime(value, "%Y-%m-%d").date()
                    except ValueError:
                        continue
                else:
                    continue
            else:
                day = parse_yelp_date(record.get("date"))
                if day is None:
                    continue

            activity[platform][account].add(day)


def main():
    print("Loading Flickr activity...")
    load_activity("flickr")

    print("Loading Yelp activity...")
    load_activity("yelp")

    results = []

    with open(
        f"{ROOT}/temporal_activity_audit.csv",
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

            overlap_days = (end - start).days + 1

            common_active_days = len(fd & yd)

            results.append({
                "flickr_id": flickr_id,
                "yelp_id": yelp_id,
                "flickr_days": len(fd),
                "yelp_days": len(yd),
                "flickr_start": min(fd),
                "flickr_end": max(fd),
                "yelp_start": min(yd),
                "yelp_end": max(yd),
                "overlap_start": start if start <= end else None,
                "overlap_end": end if start <= end else None,
                "overlap_calendar_days": max(0, overlap_days),
                "common_active_days": common_active_days,
            })

    output = f"{ROOT}/temporal_overlap_audit.csv"

    with open(output, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=results[0].keys())
        writer.writeheader()
        writer.writerows(results)

    print("\n=== TEMPORAL OVERLAP RESULTS ===")
    print(f"Pairs with activity on both platforms: {len(results):,}")

    for minimum in (1, 3, 5, 10):
        eligible = [
            r for r in results
            if r["flickr_days"] >= 5
            and r["yelp_days"] >= 5
        ]

        count = sum(
            r["overlap_calendar_days"] >= minimum
            for r in eligible
        )

        print(
            f"Primary cohort with at least {minimum} "
            f"overlap calendar days: {count:,}"
        )

    for minimum in (1, 3, 5):
        count = sum(
            r["common_active_days"] >= minimum
            for r in results
            if r["flickr_days"] >= 5
            and r["yelp_days"] >= 5
        )

        print(
            f"Primary cohort with at least {minimum} "
            f"identical active dates: {count:,}"
        )

    print(f"\nSaved: {output}")


if __name__ == "__main__":
    main()
