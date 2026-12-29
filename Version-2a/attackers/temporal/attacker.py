import joblib
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader
from attackers.common import ROOT, MODELS, save_result, make_identity_pairs

torch.set_num_threads(4)

class PairSequenceDataset(Dataset):
    def __init__(self, sequences, pairs):
        self.sequences, self.pairs = sequences, pairs
    def __len__(self):
        return len(self.pairs)
    def __getitem__(self, i):
        a, b, y = self.pairs[i]
        return self.sequences[a], self.sequences[b], y

def collate_sequences(batch):
    max_len = max(max(len(x[0]), len(x[1])) for x in batch)
    max_len = min(max_len, 128)
    feat = batch[0][0].shape[-1]
    a = np.zeros((len(batch), max_len, feat), dtype=np.float32)
    b = np.zeros_like(a)
    la, lb, y = [], [], []
    for i, (xa, xb, label) in enumerate(batch):
        xa, xb = xa[:max_len], xb[:max_len]
        a[i, :len(xa)] = xa
        b[i, :len(xb)] = xb
        la.append(len(xa)); lb.append(len(xb)); y.append(label)
    return (torch.tensor(a), torch.tensor(la), torch.tensor(b),
            torch.tensor(lb), torch.tensor(y, dtype=torch.float32))

class SiameseGRU(nn.Module):
    def __init__(self, input_size=8, hidden=48):
        super().__init__()
        self.encoder = nn.GRU(input_size, hidden, batch_first=True)
        self.head = nn.Sequential(
            nn.Linear(hidden * 2, 64), nn.ReLU(), nn.Dropout(.2),
            nn.Linear(64, 1)
        )
    def encode(self, x, lengths):
        packed = nn.utils.rnn.pack_padded_sequence(
            x, lengths.cpu(), batch_first=True, enforce_sorted=False
        )
        _, h = self.encoder(packed)
        return h[-1]
    def forward(self, a, la, b, lb):
        ea, eb = self.encode(a, la), self.encode(b, lb)
        return self.head(torch.cat([torch.abs(ea-eb), ea*eb], dim=1)).squeeze(1)

class TemporalAttacker:
    def __init__(self, epochs=12, batch_size=64, lr=1e-3, seed=42):
        self.epochs, self.batch_size, self.lr, self.seed = epochs, batch_size, lr, seed

    def run(self):
        torch.manual_seed(self.seed)
        path = ROOT / "data/sequences/xsitetraj_gru.parquet"
        frame = pd.read_parquet(path)
        if not {"unified_user_id","platform","split","features"} <= set(frame.columns):
            raise ValueError("Unexpected GRU sequence schema.")
        seqs, index_rows = [], []
        for row in frame.itertuples(index=False):
            arr = np.stack([np.asarray(step, dtype=np.float32) for step in row.features])
            if arr.ndim != 2 or arr.shape[1] != 8:
                raise ValueError(f"Expected 8 GRU features, got {arr.shape}")
            seqs.append(arr)
            index_rows.append((row.unified_user_id, row.platform, row.split, len(seqs)-1))
        index = pd.DataFrame(index_rows, columns=["unified_user_id","platform","split","idx"])
        pair_records = make_identity_pairs(
            index.assign(features=None), "features", seed=self.seed
        ) if False else None
        # Pair creation from identity/platform index; no cross-split identity mixing.
        pair_indices = {}
        rng = np.random.default_rng(self.seed)
        for split in ("train","validation","test"):
            part = index[index.split == split]
            users = {}
            for r in part.itertuples(index=False):
                users.setdefault(r.unified_user_id, {})[r.platform] = r.idx
            pos = []
            for uid, platforms in users.items():
                ps = sorted(platforms)
                for i in range(len(ps)):
                    for j in range(i+1, len(ps)):
                        pos.append((platforms[ps[i]], platforms[ps[j]], 1))
            neg = []
            for uid, platforms in users.items():
                ps = sorted(platforms)
                for i in range(len(ps)):
                    for j in range(i+1, len(ps)):
                        candidates = [u for u in users if u != uid and ps[j] in users[u]]
                        if candidates:
                            other = candidates[int(rng.integers(len(candidates)))]
                            neg.append((platforms[ps[i]], users[other][ps[j]], 0))
            rng.shuffle(neg)
            pair_indices[split] = pos + neg[:len(pos)]
            rng.shuffle(pair_indices[split])
        model = SiameseGRU()
        optimizer = torch.optim.Adam(model.parameters(), lr=self.lr)
        loss_fn = nn.BCEWithLogitsLoss()
        train_ds = PairSequenceDataset(seqs, pair_indices["train"])
        val_ds = PairSequenceDataset(seqs, pair_indices["validation"])
        train_loader = DataLoader(train_ds, batch_size=self.batch_size, shuffle=True,
                                  collate_fn=collate_sequences)
        val_loader = DataLoader(val_ds, batch_size=self.batch_size, shuffle=False,
                                collate_fn=collate_sequences)
        best, best_state = float("inf"), None
        for epoch in range(self.epochs):
            model.train()
            for a, la, b, lb, y in train_loader:
                optimizer.zero_grad()
                loss = loss_fn(model(a,la,b,lb), y)
                loss.backward()
                optimizer.step()
            model.eval()
            losses = []
            with torch.no_grad():
                for a,la,b,lb,y in val_loader:
                    losses.append(loss_fn(model(a,la,b,lb),y).item())
            val_loss = float(np.mean(losses)) if losses else 0
            print(f"Temporal GRU epoch {epoch+1}/{self.epochs}: val_loss={val_loss:.4f}")
            if val_loss < best:
                best, best_state = val_loss, {k:v.cpu().clone() for k,v in model.state_dict().items()}
        if best_state:
            model.load_state_dict(best_state)
        torch.save(model.state_dict(), MODELS / "temporal_gru.pt")
        model.eval()
        for split in ("validation","test"):
            ds = PairSequenceDataset(seqs, pair_indices[split])
            loader = DataLoader(ds, batch_size=self.batch_size, shuffle=False, collate_fn=collate_sequences)
            ys, scores = [], []
            with torch.no_grad():
                for a,la,b,lb,y in loader:
                    scores.extend(torch.sigmoid(model(a,la,b,lb)).numpy())
                    ys.extend(y.numpy())
            scores = np.asarray(scores); ys = np.asarray(ys).astype(int)
            save_result("temporal_gru", split, ys, (scores>=.5).astype(int), scores)
