# %%
# Step 4 of the LSTM: the report. Reads only the saved predictions of steps 2 and 3, so it
# never retrains and runs in seconds. Every score comes from model_inputs.score(), the same
# function every team model uses, so the numbers are directly comparable.
#
# What it reports for one run (default: lstm_config.MAIN_RUN):
#   1. Macro-F1 per fold: held-out younger adults vs HAR70+, mean +- std, and the age gap
#   2. F1 per class (where does the model fail?)
#   3. Confusion matrices (which class is mistaken for which?)
#   4. The final model (step 3) on HAR70+, overall and per HAR70+ person
#   5. All runs side by side (the ablations)
# Tables and figures go to LSTM/results/ (small, kept in git for the team).
#   python 04_evaluate.py               -> the main run
#   python 04_evaluate.py --run lstm    -> another run
import json
import sys

import numpy as np
import pandas as pd
import torch
import matplotlib.pyplot as plt

import lstm_config as cfg
import config
import model_inputs as mi

RUN_NAME = cfg.MAIN_RUN
if "--run" in sys.argv:
    RUN_NAME = sys.argv[sys.argv.index("--run") + 1]
cfg.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
C = config.CLASSES
pd.set_option("display.width", 140)


def load_cv(run: str):
    # The 5 fold prediction files of a run, or None if any fold is missing.
    folds = []
    for fold in range(config.N_FOLDS):
        p = cfg.PREDICTION_DIR / f"{run}_fold{fold}.npz"
        ckpt = cfg.CHECKPOINT_DIR / f"{run}_fold{fold}.pt"
        if not (p.exists() and ckpt.exists()):
            return None
        folds.append({"pred": dict(np.load(p)), "ckpt": torch.load(ckpt, weights_only=False)})
    return folds


folds = load_cv(RUN_NAME)
if folds is None:
    raise FileNotFoundError(f"run {RUN_NAME!r} is incomplete: run 02_train_cv.py --run {RUN_NAME}")
print(f"Run {RUN_NAME!r}, settings changed from defaults: {cfg.RUNS[RUN_NAME] or 'none'}")

# %%
# ---- 1. Macro-F1 per fold --------------------------------------------------------------
# The held-out fold mixes HARTH and RealWorld people; both are also scored on their own,
# because RealWorld (phones, waist instead of lower back) behaves differently.
rows = []
for k, f in enumerate(folds):
    p = f["pred"]
    is_harth = np.char.startswith(p["subject_heldout"].astype(str), "harth")
    held = mi.score(p["y_true_heldout"], p["y_pred_heldout"])
    har = mi.score(p["y_true_har70"], p["y_pred_har70"])
    rows.append({
        "fold": k,
        "kept_epoch": f["ckpt"]["best_epoch"],
        "heldout_f1": held["macro_f1"],
        "heldout_harth_f1": mi.score(p["y_true_heldout"][is_harth], p["y_pred_heldout"][is_harth])["macro_f1"],
        "heldout_rw_f1": mi.score(p["y_true_heldout"][~is_harth], p["y_pred_heldout"][~is_harth])["macro_f1"],
        "har70_f1": har["macro_f1"],
        "heldout_acc": held["accuracy"],
        "har70_acc": har["accuracy"],
    })
per_fold = pd.DataFrame(rows).set_index("fold")
summary = per_fold.drop(columns="kept_epoch").agg(["mean", "std"])
print("\n1. Macro-F1 per fold (heldout = younger adults never seen; har70 = zero-shot)")
print(pd.concat([per_fold, summary]).round(3).to_string())
gap = summary.loc["mean", "heldout_f1"] - summary.loc["mean", "har70_f1"]
print(f"\nAge gap (heldout - HAR70+ macro-F1): {gap:.3f}")
per_fold.to_csv(cfg.RESULTS_DIR / f"{RUN_NAME}_folds.csv")

# %%
# ---- 2. F1 per class, mean over the 5 folds ----------------------------------------------
per_class = pd.DataFrame({
    part: pd.DataFrame([mi.score(f["pred"][f"y_true_{part}"], f["pred"][f"y_pred_{part}"])["f1_per_class"]
                        for f in folds]).mean()
    for part in ("heldout", "har70")})
# Windows per class in HAR70+, to show how much (or little) data each F1 rests on.
per_class["har70_windows"] = np.bincount(folds[0]["pred"]["y_true_har70"], minlength=len(C))
print("\n2. F1 per class (mean over folds)")
print(per_class.round(2).to_string())
print("Note: shuffling has no RealWorld people, so heldout shuffling F1 comes from HARTH only.")
per_class.to_csv(cfg.RESULTS_DIR / f"{RUN_NAME}_per_class_f1.csv")


# %%
# ---- 3. Confusion matrices, summed over the 5 folds -----------------------------------------
# Each row is normalised to 100 % (= recall): row "walking", column "shuffling" = share of the
# true walking windows that the model called shuffling.
def plot_confusion(ax, cm: pd.DataFrame, title: str):
    pct = cm.div(cm.sum(axis=1).replace(0, 1), axis=0) * 100
    ax.imshow(pct.to_numpy(), cmap="Blues", vmin=0, vmax=100)
    for i in range(len(C)):
        for j in range(len(C)):
            if cm.iloc[i, j] > 0:
                ax.text(j, i, f"{pct.iloc[i, j]:.0f}", ha="center", va="center", fontsize=8,
                        color="white" if pct.iloc[i, j] > 60 else "black")
    ax.set_xticks(range(len(C)), C, rotation=45, ha="right")
    ax.set_yticks(range(len(C)), C)
    ax.set(title=title, xlabel="predicted", ylabel="true")


cms = {part: sum(mi.score(f["pred"][f"y_true_{part}"], f["pred"][f"y_pred_{part}"])["confusion"]
                 for f in folds) for part in ("heldout", "har70")}
print("\n3. HAR70+ confusion matrix, summed over folds (rows = true class, windows)")
print(cms["har70"].to_string())

final_path = cfg.PREDICTION_DIR / f"{RUN_NAME}_final.npz"
final = dict(np.load(final_path)) if final_path.exists() else None

n_plots = 3 if final else 2
fig, axes = plt.subplots(1, n_plots, figsize=(5.2 * n_plots, 4.8))
plot_confusion(axes[0], cms["heldout"], "CV: held-out younger adults (% of row)")
plot_confusion(axes[1], cms["har70"], "CV: HAR70+ (% of row)")
if final:
    s_final = mi.score(final["y_true_har70"], final["y_pred_har70"])
    plot_confusion(axes[2], s_final["confusion"], "Final model: HAR70+ (% of row)")
fig.suptitle(f"LSTM run {RUN_NAME}")
fig.tight_layout()
fig.savefig(cfg.RESULTS_DIR / f"{RUN_NAME}_confusion.png", dpi=130)
if plt.get_backend().lower() != "agg":
    plt.show()

# %%
# ---- 4. Final model on HAR70+ ---------------------------------------------------------------
if final:
    print(f"\n4. Final model (all 37 people) on HAR70+: macro-F1 {s_final['macro_f1']:.3f}, "
          f"accuracy {s_final['accuracy']:.3f}")
    # Per HAR70+ person: is the score low for everyone, or a few people?
    subj = final["subject_har70"]
    person = pd.DataFrame([
        {"subject": s, "windows": int((subj == s).sum()),
         "macro_f1": mi.score(final["y_true_har70"][subj == s], final["y_pred_har70"][subj == s])["macro_f1"],
         "accuracy": mi.score(final["y_true_har70"][subj == s], final["y_pred_har70"][subj == s])["accuracy"]}
        for s in np.unique(subj)]).set_index("subject")
    print("Per HAR70+ person (macro-F1 over the classes that person did):")
    print(person.round(3).T.to_string())
    print(f"median {person.macro_f1.median():.3f}, min {person.macro_f1.min():.3f}, "
          f"max {person.macro_f1.max():.3f}")
    person.to_csv(cfg.RESULTS_DIR / f"{RUN_NAME}_final_har70_per_person.csv")
else:
    print(f"\n4. No final model yet for {RUN_NAME!r} (run 03_train_final.py)")

# %%
# ---- 5. All runs side by side ------------------------------------------------------------------
comp = []
for run in cfg.RUNS:
    fr = load_cv(run)
    if fr is None:
        continue
    held = [mi.score(f["pred"]["y_true_heldout"], f["pred"]["y_pred_heldout"])["macro_f1"] for f in fr]
    har = [mi.score(f["pred"]["y_true_har70"], f["pred"]["y_pred_har70"])["macro_f1"] for f in fr]
    walk = np.concatenate([f["pred"]["y_true_har70"] == 0 for f in fr])
    pred = np.concatenate([f["pred"]["y_pred_har70"] for f in fr])
    comp.append({"run": run, "changes": json.dumps(cfg.RUNS[run]),
                 "heldout_f1": f"{np.mean(held):.3f} ± {np.std(held, ddof=1):.3f}",
                 "har70_f1": f"{np.mean(har):.3f} ± {np.std(har, ddof=1):.3f}",
                 "age_gap": round(np.mean(held) - np.mean(har), 3),
                 "har70_walking_as_shuffling": f"{(pred[walk] == 6).mean():.0%}"})
comp = pd.DataFrame(comp).set_index("run")
print("\n5. All runs (CV mean ± std over 5 folds)")
print(comp.to_string())
comp.to_csv(cfg.RESULTS_DIR / "runs_comparison.csv")

# %%
# ---- Summary file: the numbers for the team comparison ----------------------------------------
result = {
    "model": "LSTM", "run": RUN_NAME, "settings_changed": cfg.RUNS[RUN_NAME],
    "cv_heldout_macro_f1_mean": round(summary.loc["mean", "heldout_f1"], 4),
    "cv_heldout_macro_f1_std": round(summary.loc["std", "heldout_f1"], 4),
    "cv_har70_macro_f1_mean": round(summary.loc["mean", "har70_f1"], 4),
    "cv_har70_macro_f1_std": round(summary.loc["std", "har70_f1"], 4),
    "age_gap": round(gap, 4),
    "final_har70_macro_f1": round(s_final["macro_f1"], 4) if final else None,
    "final_har70_accuracy": round(s_final["accuracy"], 4) if final else None,
}
with open(cfg.RESULTS_DIR / f"{RUN_NAME}_summary.json", "w") as fh:
    json.dump(result, fh, indent=2)
print("\nSaved tables and figures to", cfg.RESULTS_DIR.relative_to(cfg.PROJECT_DIR))
