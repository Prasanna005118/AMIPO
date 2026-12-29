
import numpy as np
import pandas as pd
import torch
from torch.utils.data import TensorDataset, DataLoader

from attackers.common import ROOT, MODELS, save_result
from attackers.cross_platform.attacker import SiamesePairNet

torch.set_num_threads(4)

BASELINE = ROOT / "data/cross_platform/xsitetraj_pairs.parquet"
PROTECTED = ROOT / "results/protectors/research/cross_platform/xsitetraj_pairs_protected.parquet"

def evaluate_dataset(df, a_cols, b_cols, name, seed=42, epochs=20, batch_size=256):
    torch.manual_seed(seed)
    np.random.seed(seed)

    A = df[a_cols].to_numpy(dtype=np.float32)
    B = df[b_cols].to_numpy(dtype=np.float32)
    A = np.nan_to_num(A, nan=0, posinf=0, neginf=0)
    B = np.nan_to_num(B, nan=0, posinf=0, neginf=0)

    train_mask = df["split"].to_numpy() == "train"
    combined = np.concatenate([A[train_mask], B[train_mask]])
    mean = combined.mean(axis=0)
    std = combined.std(axis=0)
    std[std < 1e-6] = 1.0
    A = (A - mean) / std
    B = (B - mean) / std

    model = SiamesePairNet(A.shape[1])
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    loss_fn = torch.nn.BCEWithLogitsLoss()

    def loader(split, shuffle):
        ix = np.flatnonzero(df["split"].to_numpy() == split)
        ds = TensorDataset(
            torch.tensor(A[ix]),
            torch.tensor(B[ix]),
            torch.tensor(df["label"].to_numpy()[ix], dtype=torch.float32)
        )
        generator = torch.Generator().manual_seed(seed)
        return DataLoader(ds, batch_size=batch_size, shuffle=shuffle,
                          generator=generator), ix

    train, _ = loader("train", True)
    val, _ = loader("validation", False)

    best_loss = float("inf")
    best_state = None

    for epoch in range(epochs):
        model.train()
        for a, b, y in train:
            optimizer.zero_grad()
            loss = loss_fn(model(a, b), y)
            loss.backward()
            optimizer.step()

        model.eval()
        losses = []
        with torch.no_grad():
            for a, b, y in val:
                losses.append(loss_fn(model(a, b), y).item())

        current = float(np.mean(losses))
        print(f"{name}: epoch {epoch+1}/{epochs}, val_loss={current:.4f}")

        if current < best_loss:
            best_loss = current
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict(best_state)

    MODELS.mkdir(parents=True, exist_ok=True)
    torch.save(
        {"state_dict": model.state_dict(), "mean": mean, "std": std,
         "features_a": a_cols, "features_b": b_cols},
        MODELS / f"{name}.pt"
    )

    model.eval()
    for split in ("validation", "test"):
        _, ix = loader(split, False)
        scores = []
        with torch.no_grad():
            for start in range(0, len(ix), batch_size):
                ids = ix[start:start + batch_size]
                logits = model(torch.tensor(A[ids]), torch.tensor(B[ids]))
                scores.extend(torch.sigmoid(logits).numpy())

        scores = np.asarray(scores)
        y = df["label"].to_numpy()[ix].astype(int)
        metadata_cols = [
            c for c in ("identity_a", "identity_b", "platform_pair")
            if c in df.columns
        ]
        metadata = df.iloc[ix][metadata_cols].reset_index(drop=True)
        save_result(name, split, y, (scores >= 0.5).astype(int),
                    scores, metadata)

def main():
    baseline = pd.read_parquet(BASELINE)
    protected = pd.read_parquet(PROTECTED)

    keys = ["identity_a", "identity_b", "platform_pair", "split", "label"]
    for col in keys:
        if col not in baseline or col not in protected:
            raise ValueError(f"Missing alignment column: {col}")
        if not baseline[col].equals(protected[col]):
            raise ValueError(f"Baseline/protected mismatch in {col}")

    print("Verified exact row alignment.")

    a_base = [
        c for c in baseline.columns
        if c.startswith("a_")
        and "b_" + c[2:] in baseline.columns
        and pd.api.types.is_numeric_dtype(baseline[c])
        and pd.api.types.is_numeric_dtype(baseline["b_" + c[2:]])
    ]
    b_base = ["b_" + c[2:] for c in a_base]

    a_prot = sorted(
        c for c in protected.columns
        if c.startswith("a_repr_")
    )
    b_prot = ["b_" + c[2:] for c in a_prot]

    if not a_base or not a_prot or len(a_prot) != len(b_prot):
        raise ValueError("Could not identify compatible feature pairs.")

    print(f"Baseline features: {len(a_base)}")
    print(f"Protected features: {len(a_prot)}")

    evaluate_dataset(
        baseline, a_base, b_base,
        "xsitetraj_siamese_matched_baseline"
    )
    evaluate_dataset(
        protected, a_prot, b_prot,
        "xsitetraj_siamese_matched_protected"
    )

if __name__ == "__main__":
    main()
