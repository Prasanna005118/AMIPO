import json
import numpy as np
import pyarrow.parquet as pq
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import SGDClassifier
from attackers.common import ROOT, MODELS, METRICS, PREDICTIONS, save_result

EXCLUDE = {
    "pair_id", "record_id", "split", "same_author", "label",
    "comparison_type", "source_shard", "source_row",
    "author_a", "author_b"
}

class StylometricAttacker:
    """Streaming linear SVM (hinge-loss SGD) for PAN20 and Discord."""
    def __init__(self, epochs=3, batch_size=4096, alpha=1e-5, seed=42):
        self.epochs = epochs
        self.batch_size = batch_size
        self.alpha = alpha
        self.seed = seed
        self.models = {}

    def _path(self, dataset):
        return ROOT / "data" / "stylometric" / f"{dataset}.parquet"

    def _columns(self, parquet):
        schema = parquet.schema_arrow
        features = [
            f.name for f in schema
            if f.name not in EXCLUDE and (
                str(f.type).startswith(("double", "float", "int", "uint"))
            )
        ]
        label = "same_author" if "same_author" in schema.names else "label"
        return features, label

    def _batches(self, parquet, columns, label, split):
        for batch in parquet.iter_batches(
            batch_size=self.batch_size,
            columns=columns + [label, "split"],
            use_threads=True
        ):
            df = batch.to_pandas()
            df = df[df["split"] == split]
            if df.empty:
                continue
            x = df[columns].to_numpy(dtype=np.float32, copy=False)
            x = np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)
            y = df[label].astype(np.int8).to_numpy()
            yield x, y

    def fit_dataset(self, dataset):
        path = self._path(dataset)
        parquet = pq.ParquetFile(path)
        features, label = self._columns(parquet)
        if not features:
            raise ValueError(f"No numeric features found in {path}")
        scaler = StandardScaler()
        for x, _ in self._batches(parquet, features, label, "train"):
            scaler.partial_fit(x)
        clf = SGDClassifier(
            loss="hinge", alpha=self.alpha, random_state=self.seed,
            class_weight=None, average=True
        )
        first = True
        for epoch in range(self.epochs):
            for x, y in self._batches(parquet, features, label, "train"):
                x = scaler.transform(x).astype(np.float32, copy=False)
                if first:
                    clf.partial_fit(x, y, classes=np.array([0, 1]))
                    first = False
                else:
                    clf.partial_fit(x, y)
            print(f"Stylometric/{dataset}: completed epoch {epoch + 1}/{self.epochs}")
        self.models[dataset] = (scaler, clf, features, label)
        import joblib
        joblib.dump(self.models[dataset], MODELS / f"stylometric_{dataset}.joblib")
        for split in ("validation", "test"):
            ys, preds, scores = [], [], []
            for x, y in self._batches(parquet, features, label, split):
                x = scaler.transform(x).astype(np.float32, copy=False)
                score = clf.decision_function(x)
                ys.append(y)
                preds.append((score >= 0).astype(np.int8))
                scores.append(score)
            if ys:
                save_result(
                    f"stylometric_{dataset}", split,
                    np.concatenate(ys), np.concatenate(preds),
                    np.concatenate(scores)
                )

    def run(self):
        for dataset in ("pan20", "discord"):
            self.fit_dataset(dataset)
