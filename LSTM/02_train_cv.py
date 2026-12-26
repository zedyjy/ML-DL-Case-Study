# %%
# Step 2 of the LSTM: train one model per fold (5-fold cross-validation over the 37 training
# people). For fold k:
#   train    people of the other 4 folds, minus 1 early-stopping person per dataset
#   val      those 2 early-stopping people: decides when to stop and which epoch to keep
#   heldout  the people of fold k: younger adults the model never saw
#   har70    all 18 HAR70+ people: zero-shot test, never used for any decision
#
# Each fold saves its own files, so folds can be run one at a time and a crash only costs
# the fold that was running. A fold whose files already exist is skipped.
#   python 02_train_cv.py                    -> the main run, all folds not done yet
#   python 02_train_cv.py 2 3                -> only folds 2 and 3
#   python 02_train_cv.py --run lstm_sqrtw   -> a named run from lstm_config.RUNS
#   set RETRAIN = True                       -> train again even if the files exist
import sys
import time

import numpy as np
import pandas as pd
import torch
import matplotlib.pyplot as plt

import lstm_config as cfg
import config
import model_inputs as mi
from lstm_model import LSTMClassifier, count_parameters, get_device
from lstm_training import evaluate, loss_weights, make_loss, train_one_epoch

# Which run (see lstm_config.RUNS). In VS Code's interactive window just edit this line.
RUN_NAME = cfg.MAIN_RUN
if "--run" in sys.argv:
    RUN_NAME = sys.argv[sys.argv.index("--run") + 1]
cfg.use_run(RUN_NAME)          # applies the run's changed settings
RETRAIN = False

# Fold numbers from the command line, otherwise all of them. In VS Code's interactive window
# sys.argv holds kernel arguments, so only plain numbers are taken.
FOLDS = [int(a) for a in sys.argv[1:] if a.isdigit()] or list(range(config.N_FOLDS))

device = get_device()
for folder in (cfg.CHECKPOINT_DIR, cfg.PREDICTION_DIR, cfg.HISTORY_DIR, cfg.FIGURE_DIR):
    folder.mkdir(parents=True, exist_ok=True)
print(f"Run {RUN_NAME!r}: changes {cfg.RUNS[RUN_NAME] or 'none (defaults)'}")
print(f"Device: {device} | folds {FOLDS} | max {cfg.MAX_EPOCHS} epochs, patience {cfg.PATIENCE}, "
      f"early stop on val {cfg.EARLY_STOP_METRIC}, class-weight power {cfg.CLASS_WEIGHT_POWER}, "
      f"pooling {cfg.POOLING}")


def fold_paths(fold) -> dict:
    return {
        "checkpoint": cfg.CHECKPOINT_DIR / f"{RUN_NAME}_fold{fold}.pt",
        "predictions": cfg.PREDICTION_DIR / f"{RUN_NAME}_fold{fold}.npz",
        "history": cfg.HISTORY_DIR / f"{RUN_NAME}_fold{fold}.csv",
    }


# %%
# ---- Train one fold with early stopping -----------------------------------------
def run_fold(fold: int) -> dict:
    paths = fold_paths(fold)
    d = mi.prepare("lstm", fold=fold)
    print(f"\n=== Fold {fold}: train {len(d['y_train']):,} windows "
          f"({len(np.unique(d['subject_train']))} people), val {len(d['y_val']):,} "
          f"({', '.join(np.unique(d['subject_val']))}), heldout {len(d['y_heldout']):,}, "
          f"HAR70+ {len(d['y_har70']):,}")

    # Same seed per fold -> same starting weights; the fold number changes the batch order.
    torch.manual_seed(cfg.SEED)
    model = LSTMClassifier().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.LEARNING_RATE)
    loss_fn = make_loss(d, device)
    print("  loss weights:", dict(zip(d["classes"], loss_weights(d).round(2).tolist())))

    # Early stopping: keep the weights of the epoch with the best early-stopping score, and
    # stop once PATIENCE epochs in a row have not beaten it. The score is val macro-F1 (higher
    # is better) or val loss (lower is better; written as -loss so "higher is better" for both).
    # The held-out fold and HAR70+ play no part.
    best_score, best_epoch, best_state, history = -np.inf, 0, None, []
    for epoch in range(1, cfg.MAX_EPOCHS + 1):
        info = train_one_epoch(model, d, optimizer, loss_fn, device,
                               seed=cfg.SEED + 1000 * fold + epoch)
        ev = evaluate(model, d["X_val"], d["y_val"], loss_fn, device)
        val = mi.score(d["y_val"], ev["y_pred"])
        score_now = val["macro_f1"] if cfg.EARLY_STOP_METRIC == "f1" else -ev["loss"]
        improved = score_now > best_score
        if improved:
            best_score, best_epoch, best_f1 = score_now, epoch, val["macro_f1"]
            # A copy on the CPU: the model keeps changing in later epochs.
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        history.append({"epoch": epoch, "train_loss": info["train_loss"],
                        "val_loss": ev["loss"],
                        "val_macro_f1": val["macro_f1"], "val_accuracy": val["accuracy"],
                        "seconds": info["seconds"]})
        print(f"  epoch {epoch:2d}: loss {info['train_loss']:.3f}, val loss {ev['loss']:.3f}, "
              f"val F1 {val['macro_f1']:.3f}"
              f"{' *' if improved else ''}  ({info['seconds']:.0f} s)")
        if epoch - best_epoch >= cfg.PATIENCE:
            print(f"  early stop: no improvement for {cfg.PATIENCE} epochs")
            break

    # Back to the best epoch, then predict every set once and save.
    model.load_state_dict(best_state)
    preds = {part: evaluate(model, d[f"X_{part}"], d[f"y_{part}"], loss_fn, device)["y_pred"]
             for part in ("val", "heldout", "har70")}

    torch.save({"state_dict": best_state, "fold": fold, "best_epoch": best_epoch,
                "best_val_f1": best_f1, "scaler": d["scaler"], "classes": d["classes"],
                "settings": {k: getattr(cfg, k) for k in ("HIDDEN_SIZE", "NUM_LAYERS", "DROPOUT",
                             "BATCH_SIZE", "LEARNING_RATE", "AUGMENT_ROTATION", "SEED",
                             "PATIENCE", "EARLY_STOP_METRIC", "CLASS_WEIGHT_POWER",
                             "POOLING")},
                "run": RUN_NAME},
               paths["checkpoint"])
    # Truth, prediction and person per window: 04_evaluate.py works from this file alone.
    np.savez(paths["predictions"], **{f"{k}_{part}": v for part in preds
             for k, v in (("y_true", d[f"y_{part}"]), ("y_pred", preds[part]),
                          ("subject", d[f"subject_{part}"]))})
    pd.DataFrame(history).to_csv(paths["history"], index=False)

    s_held, s_har = mi.score(d["y_heldout"], preds["heldout"]), mi.score(d["y_har70"], preds["har70"])
    print(f"  best epoch {best_epoch}: val F1 {best_f1:.3f} | heldout F1 {s_held['macro_f1']:.3f} "
          f"| HAR70+ F1 {s_har['macro_f1']:.3f}")
    return {"fold": fold, "best_epoch": best_epoch, "val_f1": best_f1,
            "heldout_f1": s_held["macro_f1"], "har70_f1": s_har["macro_f1"]}


# %%
# ---- Run the folds ---------------------------------------------------------------
print(f"Model: {count_parameters(LSTMClassifier()):,} trainable parameters")
start = time.time()
for fold in FOLDS:
    paths = fold_paths(fold)
    if not RETRAIN and paths["checkpoint"].exists() and paths["predictions"].exists():
        print(f"\nFold {fold}: already done, skipped (set RETRAIN = True to redo it)")
        continue
    run_fold(fold)
print(f"\nTraining time this run: {(time.time() - start) / 60:.1f} min")

# %%
# ---- Quick summary of every finished fold (full report: 04_evaluate.py) ---------
rows = []
for fold in range(config.N_FOLDS):
    paths = fold_paths(fold)
    if not paths["predictions"].exists():
        continue
    p = np.load(paths["predictions"])
    ckpt = torch.load(paths["checkpoint"], weights_only=False)
    rows.append({"fold": fold, "best_epoch": ckpt["best_epoch"],
                 "val_f1": ckpt["best_val_f1"],
                 "heldout_f1": mi.score(p["y_true_heldout"], p["y_pred_heldout"])["macro_f1"],
                 "har70_f1": mi.score(p["y_true_har70"], p["y_pred_har70"])["macro_f1"]})
summary = pd.DataFrame(rows).set_index("fold")
print("\n", summary.round(3))
if len(summary) > 1:
    print(f"\nmean +- std over {len(summary)} folds: "
          f"heldout {summary.heldout_f1.mean():.3f} +- {summary.heldout_f1.std():.3f}, "
          f"HAR70+ {summary.har70_f1.mean():.3f} +- {summary.har70_f1.std():.3f}")

# %%
# ---- Training curves: did early stopping pick a sensible epoch? ------------------
fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
for fold in summary.index:
    h = pd.read_csv(fold_paths(fold)["history"])
    line, = ax[0].plot(h.epoch, h.train_loss, label=f"fold {fold}")
    ax[1].plot(h.epoch, h.val_macro_f1, color=line.get_color())
    best = summary.loc[fold, "best_epoch"]
    ax[1].plot(best, h.val_macro_f1[h.epoch == best].iloc[0], "o", color=line.get_color())
ax[0].set(title=f"{RUN_NAME}: training loss", xlabel="epoch", ylabel="weighted cross-entropy")
ax[1].set(title="Early-stopping macro-F1 (dot = kept epoch)", xlabel="epoch", ylabel="macro-F1")
ax[0].legend()
fig.tight_layout()
out = cfg.FIGURE_DIR / f"{RUN_NAME}_cv_curves.png"
fig.savefig(out, dpi=120)
print("Saved", out.relative_to(cfg.PROJECT_DIR))
if plt.get_backend().lower() != "agg":
    plt.show()
