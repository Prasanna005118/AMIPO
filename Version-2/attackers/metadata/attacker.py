import joblib
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from attackers.common import ROOT, MODELS, save_result

class MetadataAttacker:
    """CatBoost primary model with LR and RF comparison baselines."""
    def __init__(self, iterations=500, depth=6, seed=42):
        self.iterations, self.depth, self.seed = iterations, depth, seed

    def run(self):
        path = ROOT / "data/metadata/metadata_v2.csv"
        df = pd.read_csv(path)
        excluded = {"pair_id", "split", "label"}
        features = [c for c in df.select_dtypes(include=[np.number]).columns if c not in excluded]
        if not features:
            raise ValueError("No numeric metadata features found.")
        parts = {s: df[df.split == s] for s in ("train", "validation", "test")}
        X = {s: parts[s][features].replace([np.inf, -np.inf], np.nan) for s in parts}
        y = {s: parts[s]["label"].astype(int).to_numpy() for s in parts}
        models = {
            "catboost": CatBoostClassifier(
                iterations=self.iterations, depth=self.depth, learning_rate=0.04,
                loss_function="Logloss", eval_metric="F1", verbose=False,
                random_seed=self.seed, thread_count=4, auto_class_weights="Balanced", allow_writing_files=False
            ),
            "logistic": make_pipeline(
                SimpleImputer(strategy="median"), StandardScaler(),
                LogisticRegression(max_iter=1500, class_weight="balanced", random_state=self.seed)
            ),
            "random_forest": make_pipeline(
                SimpleImputer(strategy="median"),
                RandomForestClassifier(
                    n_estimators=300, max_depth=12, min_samples_leaf=2,
                    class_weight="balanced_subsample", n_jobs=4, random_state=self.seed
                )
            )
        }
        for name, model in models.items():
            model.fit(X["train"], y["train"])
            joblib.dump(model, MODELS / f"metadata_{name}.joblib")
            for split in ("validation", "test"):
                score = model.predict_proba(X[split])[:, 1]
                pred = (score >= 0.5).astype(int)
                save_result(f"metadata_{name}", split, y[split], pred, score,
                            parts[split][["pair_id"]].reset_index(drop=True))
