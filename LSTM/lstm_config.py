# %%
# Settings for the LSTM model only. Data settings (window size, folds, classes) stay in the
# preprocessing config; this file just finds that folder and adds the model's own knobs.
import sys
from pathlib import Path

# ---- Folders ----------------------------------------------------------------
# LSTM/ sits at the project root, so the root is one level up.
LSTM_DIR = Path(__file__).resolve().parent
PROJECT_DIR = LSTM_DIR.parent

# The shared data pipeline lives in preprocessing/ in the team repo and in src2/ locally.
# Look for whichever exists, so the same LSTM code runs in both places without edits.
for name in ("preprocessing", "src2"):
    if (PROJECT_DIR / name / "model_inputs.py").is_file():
        PREPROCESSING_DIR = PROJECT_DIR / name
        break
else:
    raise FileNotFoundError("No preprocessing/ or src2/ folder with model_inputs.py found "
                            f"next to {LSTM_DIR}")

# Put it on the import path once, so every LSTM script can simply do
#     import lstm_config as cfg
#     import model_inputs as mi
sys.path.insert(0, str(PREPROCESSING_DIR))

# Everything the LSTM produces. Kept out of git (see .gitignore): checkpoints are large and
# can be rebuilt. Separate from processed/ so new 7-class results never mix with the old
# 6-class files in processed/models/.
OUTPUT_DIR = LSTM_DIR / "outputs"
CHECKPOINT_DIR = OUTPUT_DIR / "checkpoints"   # one .pt file per fold + the final model
PREDICTION_DIR = OUTPUT_DIR / "predictions"   # saved predictions, so evaluation never retrains
HISTORY_DIR = OUTPUT_DIR / "history"          # loss / F1 per epoch
FIGURE_DIR = OUTPUT_DIR / "figures"

# Final result tables and figures from 04_evaluate.py. Small files, NOT git-ignored, so the
# team can see the LSTM's numbers in the repo without retraining.
RESULTS_DIR = LSTM_DIR / "results"

# ---- Model size --------------------------------------------------------------
# Starting values for a small LSTM. 64 hidden units x 2 layers is about 55k weights: small enough to train in minutes on a
# laptop and hard to overfit with ~100k training windows.
N_CHANNELS = 6          # back_x, back_y, back_z, thigh_x, thigh_y, thigh_z
HIDDEN_SIZE = 64        # size of the LSTM memory (hidden state) at each time step
NUM_LAYERS = 2          # two stacked LSTMs: the second reads the outputs of the first
DROPOUT = 0.3           # randomly zero 30 % of the values during training, against overfitting
# How the 128 memory states of a window become one summary for the classifier:
#   "last": the memory after the final time step (depends most on the end of the window)
#   "mean": the average memory over all 128 steps (every part of the window counts equally)
# "mean" since 26 Dec 2026: in the ablation it cut HAR70+ shuffling -> standing from 71 % to
# 51 % and raised held-out macro-F1 from 0.718 to 0.743, at no extra cost.
POOLING = "mean"

# ---- Training ------------------------------------------------------------------
BATCH_SIZE = 256        # windows per gradient step
LEARNING_RATE = 1e-3    # Adam's usual default
MAX_EPOCHS = 30         # upper limit; early stopping normally ends training sooner
PATIENCE = 5            # stop when the early-stopping score has not improved for 5 epochs
EARLY_STOP_METRIC = "f1"  # "f1": keep the epoch with the best val macro-F1
                          # "loss": keep the epoch with the lowest val loss (changes more smoothly)
AUGMENT_ROTATION = True # random rotation about the body axis (decision 2), training only
SEED = 0                # weight init + batch order; same seed -> same result

# Class weights in the loss = (inverse class frequency) ** CLASS_WEIGHT_POWER.
#   1.0: full inverse frequency (shuffling counts ~6x walking)
#   0.5: square root, softer (shuffling counts ~2.5x walking)
#   0.0: no weighting
# 0.5 since 26 Dec 2026: in the ablation it fixed most walking -> shuffling mistakes
# (HAR70+ walking F1 0.39 -> 0.65) compared with 1.0.
CLASS_WEIGHT_POWER = 0.5

# ---- Named runs ------------------------------------------------------------------
# Each run = the defaults above + a few changes. Every run writes its own files
# (outputs/*/<run>_fold<k>.*), so runs never overwrite each other and can be compared.
# Ablation rule: change ONE thing per run, so its effect can be measured on its own.
# The defaults changed after the first ablation, so the older runs spell out every setting
# they used: their saved results stay reproducible with the same name.
RUNS = {
    "lstm": {"CLASS_WEIGHT_POWER": 1.0, "POOLING": "last"},   # first run (full class weights)
    "lstm_sqrtw": {"POOLING": "last"},                        # + softer class weights
    "lstm_es": {"CLASS_WEIGHT_POWER": 1.0, "POOLING": "last", # first run + steadier early stop
                "EARLY_STOP_METRIC": "loss", "PATIENCE": 8},
    "lstm_meanpool": {},                                      # + mean pooling = the defaults
    "lstm_meanpool_fullw": {"CLASS_WEIGHT_POWER": 1.0},       # mean pooling, full class weights
}

# The run that 03_train_final.py trains on all people and 04_evaluate.py reports in detail.
MAIN_RUN = "lstm_meanpool"


def use_run(name: str) -> str:
    # Overwrites the settings above with the run's changes, for this Python session.
    if name not in RUNS:
        raise ValueError(f"unknown run {name!r}; defined runs: {list(RUNS)}")
    for key, value in RUNS[name].items():
        if key not in globals():
            raise KeyError(f"run {name!r} changes {key!r}, which is not a setting in this file")
        globals()[key] = value
    return name


# %%
# Sanity check when this file is run on its own.
if __name__ == "__main__":
    import config
    print("Preprocessing folder:", PREPROCESSING_DIR.relative_to(PROJECT_DIR))
    print("Windows file:        ", (config.PROCESSED_DIR / "windows.npz").relative_to(PROJECT_DIR),
          "exists" if (config.PROCESSED_DIR / "windows.npz").exists() else "MISSING")
    print("LSTM outputs go to:  ", OUTPUT_DIR.relative_to(PROJECT_DIR))
    print("Classes:", config.CLASSES)
