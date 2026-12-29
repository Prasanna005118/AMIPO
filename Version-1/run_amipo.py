from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from src.data.loader import load_dataset
from src.data.synthetic import save_synthetic_dataset
from src.data.validator import validation_report
from src.utils.config import load_config, ensure_project_directories
from src.utils.reproducibility import set_seed, save_environment
from src.attackers.stylometric import StylometricAttacker
from src.attackers.metadata import MetadataAttacker
from src.attackers.temporal import TemporalBehaviorAttacker
from src.attackers.behavior import BehaviorAttacker
from src.attackers.cross_platform import CrossPlatformLinkabilityAttacker


def runtime(path: Path):
    root = Path(os.environ.get("AMIPO_ROOT", path.parent.parent)).resolve()
    os.environ["AMIPO_ROOT"] = str(root)
    config = load_config(path)
    ensure_project_directories(config)
    set_seed(int(config["project"]["seed"]))
    return config


def split_data(df, test_size: float, seed: int):
    from sklearn.model_selection import train_test_split

    n_classes = df["user_id"].nunique()
    min_test_fraction = n_classes / len(df)
    actual_test_size = max(float(test_size), min_test_fraction)
    return train_test_split(
        df,
        test_size=actual_test_size,
        random_state=seed,
        stratify=df["user_id"],
    )


def main():
    parser = argparse.ArgumentParser(description="AMIPO research pipeline")
    parser.add_argument("--config", default="configs/config.yaml")
    sub = parser.add_subparsers(dest="cmd", required=True)

    q = sub.add_parser("synthetic")
    q.add_argument("--users", type=int)
    q.add_argument("--posts-per-user", type=int)

    q = sub.add_parser("validate")
    q.add_argument("dataset")

    q = sub.add_parser("inspect")
    q.add_argument("dataset")
    q.add_argument("--rows", type=int, default=5)

    q = sub.add_parser("attack")
    q.add_argument("dataset")
    q.add_argument("--mode", choices=["stylometric", "char_tfidf", "hybrid"], default=None)
    q.add_argument("--test-size", type=float, default=0.25)

    q = sub.add_parser("attack-metadata")
    q.add_argument("dataset")
    q.add_argument("--test-size", type=float, default=None)

    q = sub.add_parser("attack-temporal")
    q.add_argument("dataset")
    q.add_argument("--test-size", type=float, default=None)

    q = sub.add_parser("attack-behavior")
    q.add_argument("dataset")
    q.add_argument("--test-size", type=float, default=None)

    q = sub.add_parser("attack-cross-platform")
    q.add_argument("dataset")
    q.add_argument("--source-platform", default=None)
    q.add_argument("--target-platform", default=None)

    args = parser.parse_args()
    config = runtime(Path(args.config))

    if args.cmd == "synthetic":
        out = save_synthetic_dataset(
            config["paths"]["synthetic_dir"],
            args.users or config["synthetic"]["users"],
            args.posts_per_user or config["synthetic"]["posts_per_user"],
            config["project"]["seed"],
            config["synthetic"]["start_timestamp"],
            tuple(config["synthetic"]["platforms"]),
        )
        env = save_environment(
            Path(config["paths"]["logs_dir"]) / "phase1_environment.json",
            config["project"]["seed"],
        )
        print("AMIPO — SYNTHETIC TEST DATA ONLY")
        for key, value in out.items():
            print(f"{key.upper()}: {value}")
        print("GPU:", env["gpu_available"], env.get("gpu_name") or "")
        return

    if args.cmd == "validate":
        report = validation_report(load_dataset(args.dataset))
        print(json.dumps(report, indent=2, default=str))
        print("Validation: PASS" if report["valid"] else "Validation: FAIL")
        raise SystemExit(0 if report["valid"] else 1)

    if args.cmd == "inspect":
        df = load_dataset(args.dataset)
        print(f"Rows: {len(df)}\nUsers: {df.user_id.nunique()}\nPlatforms: {sorted(df.platform.unique())}")
        print(df.head(args.rows).to_string(index=False))
        return

    df = load_dataset(args.dataset)
    phase3 = config.get("phase3", {})
    test_size = float(args.test_size if args.test_size is not None else phase3.get("test_size", 0.25))
    top_k = int(phase3.get("top_k", 3))
    C = float(phase3.get("C", 2.0))
    max_iter = int(phase3.get("max_iter", 2000))
    train_df, test_df = split_data(df, test_size, int(config["project"]["seed"]))

    if args.cmd == "attack":
        attacker = StylometricAttacker(
            mode=args.mode or config.get("attacker", {}).get("mode", "hybrid"),
            max_features=int(config.get("attacker", {}).get("max_features", 5000)),
            C=float(config.get("attacker", {}).get("C", 2.0)),
            max_iter=int(config.get("attacker", {}).get("max_iter", 2000)),
        )
        attacker.fit(train_df["text"], train_df["user_id"])
        metrics = attacker.evaluate(test_df["text"], test_df["user_id"], top_k=top_k)
        print("AMIPO PHASE 2 — BASELINE TEXT/STYLOMETRIC ATTACKER — TEST DATA ONLY")
        print(json.dumps(metrics, indent=2))
        return

    if args.cmd == "attack-metadata":
        attacker = MetadataAttacker(C=C, max_iter=max_iter)
        attacker.fit(train_df["metadata"], train_df["user_id"])
        metrics = attacker.evaluate(test_df["metadata"], test_df["user_id"], top_k=top_k)
        print("AMIPO PHASE 3 — METADATA ATTACKER — TEST DATA ONLY")
        print(json.dumps(metrics, indent=2))
        return

    if args.cmd == "attack-behavior":
        attacker = BehaviorAttacker(C=C, max_iter=max_iter)
        X_train = train_df[["behavior", "interaction"]]
        X_test = test_df[["behavior", "interaction"]]
        attacker.fit(X_train, train_df["user_id"])
        metrics = attacker.evaluate(X_test, test_df["user_id"], top_k=top_k)
        print("AMIPO PHASE 4 — BEHAVIOR ATTACKER — TEST DATA ONLY")
        print(json.dumps(metrics, indent=2))
        return

    if args.cmd == "attack-cross-platform":
        phase4 = config.get("phase4", {})
        source_platform = args.source_platform or phase4.get("source_platform", "platform_a")
        target_platform = args.target_platform or phase4.get("target_platform", "platform_b")
        attacker = CrossPlatformLinkabilityAttacker(source_platform=source_platform, C=C, max_iter=max_iter)
        attacker.fit(df, df["user_id"])
        metrics = attacker.evaluate_cross_platform(df, df["user_id"], target_platform=target_platform, top_k=top_k)
        print("AMIPO PHASE 4 — CROSS-PLATFORM LINKABILITY ATTACKER — TEST DATA ONLY")
        print(json.dumps(metrics, indent=2))
        return

    if args.cmd == "attack-temporal":
        attacker = TemporalBehaviorAttacker(C=C, max_iter=max_iter)
        X_train = train_df[["timestamp", "behavior"]]
        X_test = test_df[["timestamp", "behavior"]]
        attacker.fit(X_train, train_df["user_id"])
        metrics = attacker.evaluate(X_test, test_df["user_id"], top_k=top_k)
        print("AMIPO PHASE 3 — TEMPORAL/BEHAVIOR ATTACKER — TEST DATA ONLY")
        print(json.dumps(metrics, indent=2))
        return


if __name__ == "__main__":
    main()
