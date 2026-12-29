
import pickle
from pathlib import Path
from collections import Counter

ROOT = Path.home() / "Downloads" / "dataset"

FILES = [
    "x_train",
    "y_train",
    "x_test",
    "y_test",
    "anchors_all",
    "train_anchors",
    "test_anchors",
    "test_candidates",
    "null_pair",
]


def load_pickle(path):
    with open(path, "rb") as f:
        return pickle.load(f, encoding="latin1")


def describe(name, obj):
    print(f"\n  {name}")
    print(f"    Type: {type(obj).__name__}")

    try:
        print(f"    Length: {len(obj)}")
    except TypeError:
        print("    Length: unavailable")

    if isinstance(obj, dict):
        keys = list(obj.keys())
        print(f"    First keys: {keys[:5]}")

        for key in keys[:2]:
            value = obj[key]
            print(
                f"    Example [{key!r}]: "
                f"type={type(value).__name__}, "
                f"length={len(value) if hasattr(value, '__len__') else 'N/A'}, "
                f"value={str(value)[:250]}"
            )

    elif isinstance(obj, (list, tuple)):
        print(f"    First 5 entries: {str(obj[:5])[:1000]}")

        if name.startswith("y_"):
            print(f"    Label distribution: {Counter(obj)}")


def inspect_dataset(dataset_name):
    folder = ROOT / dataset_name

    print("\n" + "=" * 75)
    print(f"DATASET: {dataset_name}")
    print("=" * 75)

    for filename in FILES:
        path = folder / filename

        if not path.exists():
            print(f"\n  {filename}: NOT PRESENT")
            continue

        try:
            obj = load_pickle(path)
            describe(filename, obj)
        except Exception as exc:
            print(f"\n  {filename}: ERROR: {exc}")


for dataset in ["flickr_yelp", "foursquare_twitter"]:
    inspect_dataset(dataset)

