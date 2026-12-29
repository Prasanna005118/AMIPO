
import pickle
from pathlib import Path
from collections import Counter, defaultdict

ROOT = Path.home() / "Downloads" / "dataset"


def load_pickle(path):
    with open(path, "rb") as f:
        return pickle.load(f, encoding="latin1")


def inspect(name):
    folder = ROOT / name

    x_train = load_pickle(folder / "x_train")
    y_train = load_pickle(folder / "y_train")
    x_test = load_pickle(folder / "x_test")
    y_test = load_pickle(folder / "y_test")

    print("\n" + "=" * 75)
    print(name.upper())
    print("=" * 75)

    train = list(zip(x_train, y_train))
    test = list(zip(x_test, y_test))

    train_first = {pair[0] for pair, label in train}
    train_second = {pair[1] for pair, label in train}
    test_first = {pair[0] for pair, label in test}
    test_second = {pair[1] for pair, label in test}

    print("\nPAIR COUNTS")
    print("Train pairs:", len(train))
    print("Test pairs:", len(test))
    print("Train labels:", Counter(y_train))
    print("Test labels:", Counter(y_test))

    print("\nENDPOINT COUNTS")
    print("Unique train first-platform accounts:", len(train_first))
    print("Unique train second-platform accounts:", len(train_second))
    print("Unique test first-platform accounts:", len(test_first))
    print("Unique test second-platform accounts:", len(test_second))

    print("\nTRAIN/TEST ID OVERLAP")
    print("First-platform overlap:", len(train_first & test_first))
    print("Second-platform overlap:", len(train_second & test_second))

    print("\nPAIR DUPLICATES")
    print("Duplicate train pairs:", len(train) - len(set(x for x, y in train)))
    print("Duplicate test pairs:", len(test) - len(set(x for x, y in test)))

    # Build query-level label information.
    query_data = defaultdict(lambda: {"positive": [], "negative": []})

    for (first, second), label in test:
        if label == 1:
            query_data[first]["positive"].append(second)
        elif label == 0:
            query_data[first]["negative"].append(second)

    positive_counts = Counter(
        len(data["positive"]) for data in query_data.values()
    )
    negative_counts = Counter(
        len(data["negative"]) for data in query_data.values()
    )

    print("\nQUERY-LEVEL LABEL COVERAGE")
    print("Unique test queries:", len(query_data))
    print("Positive pairs per query:", dict(sorted(positive_counts.items())))
    print("Negative pairs per query:", dict(sorted(negative_counts.items())))

    queries_with_positive = sum(
        bool(data["positive"]) for data in query_data.values()
    )
    queries_with_negative = sum(
        bool(data["negative"]) for data in query_data.values()
    )

    print("Queries with at least one positive:", queries_with_positive)
    print("Queries with at least one negative:", queries_with_negative)

    # Check whether positive labels form a one-to-one identity mapping.
    positive_pairs = [
        (first, second)
        for (first, second), label in test
        if label == 1
    ]

    positive_first = [first for first, second in positive_pairs]
    positive_second = [second for first, second in positive_pairs]

    print("\nPOSITIVE IDENTITY MAPPING")
    print("Positive pairs:", len(positive_pairs))
    print("Unique positive first IDs:", len(set(positive_first)))
    print("Unique positive second IDs:", len(set(positive_second)))
    print("First IDs with multiple positive matches:",
          sum(n > 1 for n in Counter(positive_first).values()))
    print("Second IDs mapped to multiple first IDs:",
          sum(n > 1 for n in Counter(positive_second).values()))

    # Check whether every second-side test candidate has a known positive
    # identity somewhere in the test labels.
    known_positive_second = set(positive_second)
    test_gallery = test_second
    covered = test_gallery & known_positive_second

    print("\nTEST GALLERY POSITIVE-LABEL COVERAGE")
    print("Unique second-side test candidates:", len(test_gallery))
    print("Candidates appearing in a positive test pair:", len(covered))
    print("Candidates without a positive test label:",
          len(test_gallery - known_positive_second))
    print("Coverage ratio:",
          round(len(covered) / len(test_gallery), 4)
          if test_gallery else 0)

    # Check whether positive test mappings use IDs also present in training.
    print("\nPOSITIVE TEST MAPPING SPLIT CHECK")
    print("Positive first IDs also in train:",
          len(set(positive_first) & train_first))
    print("Positive second IDs also in train:",
          len(set(positive_second) & train_second))

    # Show a few query examples.
    print("\nSAMPLE QUERY LABELS")
    for first, data in list(query_data.items())[:5]:
        print(
            first,
            "| positives:", data["positive"][:3],
            "| negatives:", data["negative"][:3],
        )


for dataset in ["flickr_yelp", "foursquare_twitter"]:
    inspect(dataset)

