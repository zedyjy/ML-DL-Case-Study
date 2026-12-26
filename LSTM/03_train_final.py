# %%
# Step 3 of the LSTM: the final model, trained on ALL 37 younger-adult training people.
#
# Why a separate final model: each CV model in step 2 saw only ~4/5 of the people. The CV
# models give an honest estimate with a spread (mean +- std); the final model uses every
# person and is the one we would hand over / deploy.
#
# How many epochs: there is no early-stopping group here (everyone trains), so we train for
# the median of the epochs that early stopping kept in the CV folds of the same run. The
# median is not pulled around by one odd fold the way a mean would be.
#
# HAR70+ is still only predicted, never used for training or any decision.
#   python 03_train_final.py                  -> the main run (lstm_config.MAIN_RUN)
#   python 03_train_final.py --run lstm       -> another run from lstm_config.RUNS
import sys
import time

import numpy as np
import pandas as pd
import torch
import matplotlib.pyplot as plt

import lstm_config as cfg
import config
import model_inputs as mi
from lstm_model import LSTMClassifier, get_device
from lstm_training import evaluate, loss_weights, make_loss, train_one_epoch

RUN_NAME = cfg.MAIN_RUN
if "--run" in sys.argv:
    RUN_NAME = sys.argv[sys.argv.index("--run") + 1]
cfg.use_run(RUN_NAME)

device = get_device()
for folder in (cfg.CHECKPOINT_DIR, cfg.PREDICTION_DIR, cfg.HISTORY_DIR, cfg.FIGURE_DIR):
    folder.mkdir(parents=True, exist_ok=True)

# %%
# ---- Number of epochs from the CV run ----------------------------------------------
cv_epochs = []
for fold in range(config.N_FOLDS):
    path = cfg.CHECKPOINT_DIR / f"{RUN_NAME}_fold{fold}.pt"
    if not path.exists():
        raise FileNotFoundError(f"{path.name} missing: run 02_train_cv.py --run {RUN_NAME} first")
    cv_epochs.append(torch.load(path, weights_only=False)["best_epoch"])
N_EPOCHS = int(np.median(cv_epochs))
print(f"Run {RUN_NAME!r}: CV kept epochs {cv_epochs} -> final model trains {N_EPOCHS} epochs")

# %%
# ---- Data: every training person, no early-stopping group, no held-out fold ---------
d = mi.prepare("lstm", fold="all", early_stop_subjects=0)
print(f"Train {len(d['y_train']):,} windows from {len(np.unique(d['subject_train']))} people "
      f"| HAR70+ {len(d['y_har70']):,} windows from {len(np.unique(d['subject_har70']))} people")
print("Label counts:", dict(zip(config.CLASSES,
                                np.bincount(d["y_train"], minlength=len(config.CLASSES)).tolist())))

# %%
# ---- Train for a fixed number of epochs ---------------------------------------------
torch.manual_seed(cfg.SEED)
model = LSTMClassifier().to(device)
optimizer = torch.optim.Adam(model.parameters(), lr=cfg.LEARNING_RATE)
loss_fn = make_loss(d, device)
print("Loss weights:", dict(zip(d["classes"], loss_weights(d).round(2).tolist())))

history, start = [], time.time()
for epoch in range(1, N_EPOCHS + 1):
    # Seed offset 9000 = a batch order not used by any CV fold.
    info = train_one_epoch(model, d, optimizer, loss_fn, device, seed=cfg.SEED + 9000 + epoch)
    history.append({"epoch": epoch, **info})
    print(f"  epoch {epoch:2d}: train loss {info['train_loss']:.3f}  ({info['seconds']:.0f} s)")
print(f"Training time: {(time.time() - start) / 60:.1f} min")

# %%
# ---- Predict HAR70+ once and save everything -------------------------------------------
y_pred = evaluate(model, d["X_har70"], d["y_har70"], loss_fn, device)["y_pred"]
tag = f"{RUN_NAME}_final"
torch.save({"state_dict": {k: v.cpu() for k, v in model.state_dict().items()},
            "fold": "all", "epochs": N_EPOCHS, "cv_epochs": cv_epochs,
            "scaler": d["scaler"], "classes": d["classes"], "run": RUN_NAME,
            "settings": {k: getattr(cfg, k) for k in ("HIDDEN_SIZE", "NUM_LAYERS", "DROPOUT",
                         "BATCH_SIZE", "LEARNING_RATE", "AUGMENT_ROTATION", "SEED",
                         "CLASS_WEIGHT_POWER", "POOLING")}},
           cfg.CHECKPOINT_DIR / f"{tag}.pt")
np.savez(cfg.PREDICTION_DIR / f"{tag}.npz", y_true_har70=d["y_har70"], y_pred_har70=y_pred,
         subject_har70=d["subject_har70"])
pd.DataFrame(history).to_csv(cfg.HISTORY_DIR / f"{tag}.csv", index=False)

s = mi.score(d["y_har70"], y_pred)
print(f"\nFinal model on HAR70+: macro-F1 {s['macro_f1']:.3f}, accuracy {s['accuracy']:.3f}")
print("F1 per class:", s["f1_per_class"])
print("Saved", (cfg.CHECKPOINT_DIR / f"{tag}.pt").relative_to(cfg.PROJECT_DIR), "and predictions")

# %%
# ---- Training curve ------------------------------------------------------------------
fig, ax = plt.subplots(figsize=(5, 3.5))
h = pd.DataFrame(history)
ax.plot(h.epoch, h.train_loss, "o-")
ax.set(title=f"{tag}: training loss", xlabel="epoch", ylabel="weighted cross-entropy")
fig.tight_layout()
fig.savefig(cfg.FIGURE_DIR / f"{tag}_loss.png", dpi=120)
if plt.get_backend().lower() != "agg":
    plt.show()
