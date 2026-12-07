# %%
# Step 6 (check): show that model_inputs.py gives every model type usable, leak-free input.
# Input : processed/windows.npz (step 5)
# Output: processed/window_features.parquet (feature cache), printed checks only otherwise
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config
import model_inputs as mi

FOLD = 0


def check(condition, message: str) -> None:
    if not bool(condition):
        raise ValueError(f"check failed: {message}")
    print(f"   ok: {message}")


# %%
# ---- 1. Split: subjects never in two sets, HAR70+ untouched ------------------
w = mi.load_windows()
for fold in list(range(config.N_FOLDS)) + ["all"]:
    idx = mi.split_indices(w, fold)
    subj = {k: set(w["subject"][v]) for k, v in idx.items()}
    print(f"fold {fold}: " + ", ".join(f"{k} {len(v):,} windows / {len(subj[k])} people"
                                       for k, v in idx.items()))
    parts = list(subj)
    no_overlap = all(not (subj[a] & subj[b]) for i, a in enumerate(parts) for b in parts[i + 1:])
    check(no_overlap, f"fold {fold}: no person in two of train / val / heldout / har70")
    check(set(w["dataset"][idx["har70"]]) == {"har70plus"} and len(idx["har70"]) == 34_901,
          f"fold {fold}: har70 = all 34,901 HAR70+ windows and nothing else")
    check(sum(len(v) for v in idx.values()) == len(w["y"]),
          f"fold {fold}: every window is used exactly once")
print("Early-stopping subjects, fold 0:", sorted(set(w["subject"][mi.split_indices(w, 0)["val"]])))


# %%
# ---- 2. Sequence models: shapes and scaling ---------------------------------
for model, layout in mi.SEQUENCE_LAYOUTS.items():
    d = mi.prepare(model, fold=FOLD)
    print(f"{model:<12} X_train {str(d['X_train'].shape):<20} X_har70 {str(d['X_har70'].shape):<20}"
          f" expected {layout}")
    check(d["X_train"].dtype == np.float32 and np.isfinite(d["X_train"]).all(),
          f"{model}: X_train is finite float32")

d = mi.prepare("lstm", fold=FOLD)
# float64 for the check: a float32 sum over 13 million values is off by about 1 %.
print("\nAfter scaling, per channel (train should be mean 0, std 1):")
print("   train mean", d["X_train"].mean(axis=(0, 1), dtype=np.float64).round(3))
print("   train std ", d["X_train"].std(axis=(0, 1), dtype=np.float64).round(3))
print("   har70 mean", d["X_har70"].mean(axis=(0, 1), dtype=np.float64).round(3), " <- may differ: other people")
check(np.allclose(d["X_train"].mean(axis=(0, 1), dtype=np.float64), 0, atol=1e-3), "train channels have mean 0")
check(np.allclose(d["X_train"].std(axis=(0, 1), dtype=np.float64), 1, atol=1e-3), "train channels have std 1")
print("Class weights:", dict(zip(config.CLASSES, d["class_weights"].round(2))))


# %%
# ---- 3. Rotation augmentation keeps what it should --------------------------
rng = np.random.default_rng(0)
raw = d["X_train_raw"][:2000]
rot = mi.rotate_about_x(raw, rng)
for start, name in [(0, "back"), (3, "thigh")]:
    check(np.array_equal(rot[:, :, start], raw[:, :, start]), f"{name}_x unchanged by rotation")
    yz_raw = np.hypot(raw[:, :, start + 1], raw[:, :, start + 2])
    yz_rot = np.hypot(rot[:, :, start + 1], rot[:, :, start + 2])
    check(np.allclose(yz_raw, yz_rot, atol=1e-5), f"{name} sqrt(y^2+z^2) unchanged by rotation")
check(not np.allclose(rot, raw), "y and z do change")
xb, yb = next(mi.train_batches(d, batch_size=256, seed=0))
print(f"One training batch: xb {xb.shape} {xb.dtype}, yb {yb.shape} {yb.dtype}")


# %%
# ---- 4. Feature models: table, rotation-free, scaled where needed -----------
t0 = time.time()
d_rf = mi.prepare("random_forest", fold=FOLD)
print(f"random_forest X_train {d_rf['X_train'].shape} ({time.time() - t0:.0f} s incl. features)")
print("First features:", d_rf["feature_names"][:10], "...")
check(np.isfinite(d_rf["X_train"]).all(), "features are finite")
f_raw = mi.extract_features(raw[:500])
f_rot = mi.extract_features(rot[:500])
check(np.allclose(f_raw.to_numpy(), f_rot.to_numpy(), atol=1e-3),
      "features are the same after a random rotation about x")
d_svm = mi.prepare("svm", fold=FOLD)
check(np.allclose(d_svm["X_train"].mean(axis=0), 0, atol=1e-3), "svm features: train mean 0")
check(np.array_equal(d_rf["y_har70"], d_svm["y_har70"]) and np.array_equal(d_rf["y_har70"], d["y_har70"]),
      "every model is scored on the same HAR70+ windows")


# %%
# ---- 5. Proof it trains: quick random forest on fold 0 ----------------------
# Not a tuned model, only a check that prepare() output goes straight into sklearn.
from sklearn.ensemble import RandomForestClassifier

t0 = time.time()
rf = RandomForestClassifier(n_estimators=100, min_samples_leaf=5, n_jobs=-1, random_state=0,
                            class_weight=dict(enumerate(d_rf["class_weights"])))
rf.fit(d_rf["X_train"], d_rf["y_train"])
print(f"Random forest trained in {time.time() - t0:.0f} s")
for part in ["val", "heldout", "har70"]:
    s = mi.score(d_rf[f"y_{part}"], rf.predict(d_rf[f"X_{part}"]))
    print(f"   {part:<8} accuracy {s['accuracy']:.3f}  macro F1 {s['macro_f1']:.3f}")
print("\nHAR70+ F1 per class:", s["f1_per_class"])
print(s["confusion"].to_string())


# %%
# ---- 6. Proof it trains: one LSTM batch in PyTorch --------------------------
import torch
from torch import nn


class TinyLSTM(nn.Module):
    def __init__(self):
        super().__init__()
        self.lstm = nn.LSTM(input_size=6, hidden_size=32, batch_first=True)
        self.head = nn.Linear(32, mi.N_CLASSES)

    def forward(self, x):
        out, _ = self.lstm(x)
        return self.head(out[:, -1])     # last time step -> class scores


net = TinyLSTM()
loss_fn = nn.CrossEntropyLoss(weight=torch.tensor(d["class_weights"]))
optimiser = torch.optim.Adam(net.parameters(), lr=1e-3)
losses = []
for i, (xb, yb) in enumerate(mi.train_batches(d, batch_size=256, seed=0)):
    loss = loss_fn(net(torch.from_numpy(xb)), torch.from_numpy(yb))
    optimiser.zero_grad()
    loss.backward()
    optimiser.step()
    losses.append(loss.item())
    if i == 49:
        break
print(f"LSTM loss, first 5 batches {np.mean(losses[:5]):.3f} -> batches 46-50 {np.mean(losses[-5:]):.3f}")
check(np.mean(losses[-5:]) < np.mean(losses[:5]), "LSTM loss goes down on prepare() batches")
