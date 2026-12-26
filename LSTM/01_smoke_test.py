# %%
# Step 1 of the LSTM: smoke test. Does the training loop actually learn?
# Nothing here is a result; it only checks the wiring before the long 5-fold run.
#
#   Test A  Overfit one fixed batch (no augmentation). A working model + loss + optimiser
#           must be able to memorise 256 windows, so the loss should drop close to 0.
#           If it does not, something is broken (labels, shapes, learning rate...).
#   Test B  3 short epochs on a random 20,000-window subset of fold 0's training set.
#           Training loss should fall and val macro-F1 should rise above chance.
#           Also measures the time per epoch, to estimate the full run.
import numpy as np
import torch
import matplotlib.pyplot as plt

import lstm_config as cfg
import config
import model_inputs as mi
from lstm_model import LSTMClassifier, get_device
from lstm_training import make_loss, train_one_epoch, predict

SMOKE_FOLD = 0
SUBSET_SIZE = 20_000
SMOKE_EPOCHS = 3
OVERFIT_STEPS = 150

device = get_device()
cfg.FIGURE_DIR.mkdir(parents=True, exist_ok=True)
print("Device:", device)

# %%
# ---- Load fold 0 -------------------------------------------------------------
d = mi.prepare("lstm", fold=SMOKE_FOLD)
for part in ("train", "val", "heldout", "har70"):
    print(f"{part:8s} X {d[f'X_{part}'].shape}  subjects {len(np.unique(d[f'subject_{part}']))}")
print("Class weights:", dict(zip(config.CLASSES, d["class_weights"].round(2).tolist())))

# %%
# ---- Test A: overfit one batch -------------------------------------------------
torch.manual_seed(cfg.SEED)
model = LSTMClassifier().to(device)
optimizer = torch.optim.Adam(model.parameters(), lr=cfg.LEARNING_RATE)
loss_fn = make_loss(d, device)

# One fixed batch, scaled but NOT rotated, so the task stays the same every step.
xb = torch.from_numpy(d["X_train"][:cfg.BATCH_SIZE]).to(device)
yb = torch.from_numpy(d["y_train"][:cfg.BATCH_SIZE]).long().to(device)
model.train()
overfit_losses = []
for step in range(OVERFIT_STEPS):
    optimizer.zero_grad()
    loss = loss_fn(model(xb), yb)
    loss.backward()
    optimizer.step()
    overfit_losses.append(loss.item())
model.eval()
with torch.no_grad():
    batch_acc = (model(xb).argmax(1) == yb).float().mean().item()
print(f"\nTest A: loss {overfit_losses[0]:.3f} -> {overfit_losses[-1]:.3f} after "
      f"{OVERFIT_STEPS} steps, accuracy on that batch {batch_acc:.1%}")

# %%
# ---- Test B: 3 short epochs on a subset ----------------------------------------
# A copy of d whose training set is a random 20,000 windows; val stays complete.
rng = np.random.default_rng(cfg.SEED)
keep = np.sort(rng.choice(len(d["y_train"]), size=SUBSET_SIZE, replace=False))
d_small = dict(d, X_train_raw=d["X_train_raw"][keep], y_train=d["y_train"][keep])
print("\nSubset label counts:",
      dict(zip(config.CLASSES, np.bincount(d_small["y_train"], minlength=len(config.CLASSES)).tolist())))

torch.manual_seed(cfg.SEED)
model = LSTMClassifier().to(device)
optimizer = torch.optim.Adam(model.parameters(), lr=cfg.LEARNING_RATE)

history = []
y_pred = predict(model, d["X_val"], device)
print(f"epoch 0 (untrained): val macro-F1 {mi.score(d['y_val'], y_pred)['macro_f1']:.3f}")
for epoch in range(1, SMOKE_EPOCHS + 1):
    info = train_one_epoch(model, d_small, optimizer, loss_fn, device, seed=cfg.SEED + epoch)
    y_pred = predict(model, d["X_val"], device)
    s = mi.score(d["y_val"], y_pred)
    history.append({"epoch": epoch, **info, "val_macro_f1": s["macro_f1"]})
    print(f"epoch {epoch}: train loss {info['train_loss']:.3f}, val macro-F1 {s['macro_f1']:.3f}, "
          f"val acc {s['accuracy']:.3f}, {info['seconds']:.1f} s")

# Rough time for the real run: scale the subset epoch time up to the full training set.
sec_full = np.mean([h["seconds"] for h in history]) * len(d["y_train"]) / SUBSET_SIZE
print(f"\nEstimated full epoch: {sec_full:.0f} s; 5 folds x up to {cfg.MAX_EPOCHS} epochs "
      f"= at most {5 * cfg.MAX_EPOCHS * sec_full / 60:.0f} min (early stopping usually ends sooner)")
print("Val predictions per class (last epoch):",
      dict(zip(config.CLASSES, np.bincount(y_pred, minlength=len(config.CLASSES)).tolist())))

# %%
# ---- Plot ------------------------------------------------------------------
fig, ax = plt.subplots(1, 2, figsize=(10, 3.5))
ax[0].plot(overfit_losses)
ax[0].set(title="Test A: overfit one batch", xlabel="step", ylabel="loss")
ax[1].plot([h["epoch"] for h in history], [h["train_loss"] for h in history], "o-", label="train loss")
ax[1].plot([h["epoch"] for h in history], [h["val_macro_f1"] for h in history], "s-", label="val macro-F1")
ax[1].set(title="Test B: 3 epochs on 20k windows", xlabel="epoch")
ax[1].legend()
fig.tight_layout()
out = cfg.FIGURE_DIR / "smoke_test.png"
fig.savefig(out, dpi=120)
print("Saved", out.relative_to(cfg.PROJECT_DIR))
if plt.get_backend().lower() != "agg":
    plt.show()
