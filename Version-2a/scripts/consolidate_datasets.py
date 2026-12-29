
from pathlib import Path
import csv
import json
import os

import pyarrow.parquet as pq


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SOURCE_ROOT = PROJECT_ROOT.parent / "RealWorldData"
DATA_ROOT = PROJECT_ROOT / "data"

# Each destination points to an existing prepared dataset.
DATASETS = {
    "stylometric": [
        (
            "pan20.parquet",
            "processed/features/pan20_stylometric_pair_features.parquet",
            "PAN20 stylometric pair features",
        ),
        (
            "discord.parquet",
            "processed/features/discord_stylometric_pair_features.parquet",
            "Discord stylometric and conversational pair features",
        ),
        (
            "pan20_schema.json",
            "metadata/pan20_feature_schema.json",
            "PAN20 feature schema",
        ),
        (
            "discord_schema.json",
            "metadata/discord_feature_schema.json",
            "Discord feature schema",
        ),
    ],
    "metadata": [
        (
            "metadata_v2.csv",
            "account_metadata/processed/metadata_pair_dataset_v2_model.csv",
            "Metadata V2 model-ready dataset",
        ),
        (
            "metadata_v2_manifest.csv",
            "account_metadata/evidence/metadata_pair_dataset_v2_manifest.csv",
            "Metadata V2 evidence manifest",
        ),
    ],
    "temporal": [
        (
            "xsitetraj_features.parquet",
            "processed/features/xsitetraj_attacker_features.parquet",
            "XSiteTraj temporal and spatial attacker features",
        ),
    ],
    "behavioural": [
        (
            "xsitetraj_features.parquet",
            "processed/features/xsitetraj_attacker_features.parquet",
            "XSiteTraj behavioural attacker features",
        ),
    ],
    "cross_platform": [
        (
            "xsitetraj_pairs.parquet",
            "processed/pairs/xsitetraj_cross_platform_pairs.parquet",
            "XSiteTraj cross-platform identity pairs",
        ),
        (
            "xsitetraj_schema.json",
            "metadata/xsitetraj_feature_schema.json",
            "XSiteTraj feature schema",
        ),
    ],
    "multimodal": [
        (
            "xsitetraj_features.parquet",
            "processed/features/xsitetraj_attacker_features.parquet",
            "XSiteTraj multimodal feature source",
        ),
        (
            "modality_masks.parquet",
            "processed/modality_masks/xsitetraj_modality_masks.parquet",
            "XSiteTraj modality availability masks",
        ),
        (
            "identity_links.parquet",
            "processed/identity_links/xsitetraj_identity_links.parquet",
            "XSiteTraj identity evidence links",
        ),
    ],
}


def create_link(source: Path, destination: Path) -> str:
    source = source.resolve(strict=True)
    destination.parent.mkdir(parents=True, exist_ok=True)

    if destination.is_symlink():
        existing = destination.resolve(strict=False)
        if existing == source:
            return "already linked"
        raise FileExistsError(
            f"Destination has a different symlink: {destination}"
        )

    if destination.exists():
        raise FileExistsError(
            f"Destination already exists; refusing to overwrite: {destination}"
        )

    relative_source = os.path.relpath(
        source,
        start=destination.parent.resolve(),
    )

    destination.symlink_to(relative_source)
    return "linked"


def inspect_file(path: Path) -> dict:
    result = {
        "path": str(path.relative_to(DATA_ROOT)),
        "size_bytes": path.stat().st_size,
        "format": path.suffix.lower().lstrip("."),
    }

    if path.suffix == ".parquet":
        parquet = pq.ParquetFile(path)
        result["rows"] = parquet.metadata.num_rows
        result["columns"] = parquet.schema_arrow.names
        result["schema"] = str(parquet.schema_arrow)

    elif path.suffix == ".csv":
        with path.open("r", encoding="utf-8", newline="") as f:
            reader = csv.reader(f)
            result["columns"] = next(reader, [])
        result["rows"] = None

    elif path.suffix == ".json":
        with path.open("r", encoding="utf-8") as f:
            result["json_valid"] = isinstance(json.load(f), dict)

    return result


def main():
    if not SOURCE_ROOT.is_dir():
        raise FileNotFoundError(SOURCE_ROOT)

    manifest = []
    errors = []

    for category, files in DATASETS.items():
        print(f"\n[{category}]")

        for filename, source_relative, description in files:
            source = SOURCE_ROOT / source_relative
            destination = DATA_ROOT / category / filename

            try:
                status = create_link(source, destination)
                metadata = inspect_file(destination)

                entry = {
                    "category": category,
                    "filename": filename,
                    "description": description,
                    "source": str(source),
                    "status": status,
                    **metadata,
                }
                manifest.append(entry)

                print(
                    f"  {status:15} {filename}"
                    f" ({metadata['size_bytes']:,} bytes)"
                )

            except Exception as exc:
                errors.append({
                    "category": category,
                    "filename": filename,
                    "error": str(exc),
                })
                print(f"  ERROR           {filename}: {exc}")

    manifest_path = DATA_ROOT / "dataset_manifest.json"
    manifest_path.write_text(
        json.dumps(manifest, indent=2),
        encoding="utf-8",
    )

    csv_path = DATA_ROOT / "dataset_manifest.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        fields = [
            "category", "filename", "description",
            "source", "path", "format", "size_bytes",
            "rows", "status",
        ]
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()

        for entry in manifest:
            writer.writerow({
                key: entry.get(key)
                for key in fields
            })

    print("\n" + "=" * 55)
    print(f"Linked files: {len(manifest)}")
    print(f"Errors:       {len(errors)}")
    print(f"JSON manifest: {manifest_path}")
    print(f"CSV manifest:  {csv_path}")

    if errors:
        print("\nErrors:")
        for error in errors:
            print(error)
        raise SystemExit(1)

    print("\nConsolidation completed successfully.")


if __name__ == "__main__":
    main()

