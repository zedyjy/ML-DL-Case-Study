# %%
# Model inputs: turn processed/windows.npz (step 5) into arrays each model type can use directly.
#
# Usage from a model folder (e.g. CNN/train.py), with preprocessing/ on the import path:
#     import sys; from pathlib import Path
#     sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "preprocessing"))
#     import model_inputs as mi
#     d = mi.prepare("lstm", fold=0)          # or "cnn1d", "random_forest", "svm", ... (see MODELS)
#     d["X_train"], d["y_train"]              # ready for the model
#     d["X_val"],   d["y_val"]                # early stopping / tuning (training subjects only)
#     d["X_heldout"], d["y_heldout"]          # fold k: younger adults the model never saw
#     d["X_har70"], d["y_har70"]              # HAR70+: zero-shot test, NEVER train or tune on it
#     mi.score(d["y_har70"], predictions)     # macro F1 + confusion matrix, same for every model
#
# Why one shared module: every model then uses the same folds, the same scaler rule and the
# same scoring, so the HAR70+ macro F1 of different models can be compared fairly.
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config

W = config.WINDOW_SIZE                # 128 rows = 2.56 s
N_CLASSES = len(config.CLASSES)       # 7
TRAIN_DATASETS = ["harth", "realworld"]

# ---- Which model gets which input -------------------------------------------
# Sequence models get the raw signal (standardised); feature models get a table of
# hand-made numbers per window (they cannot read a 128 x 6 sequence directly).
SEQUENCE_LAYOUTS = {
    "lstm": "(N, 128, 6)  time first, as nn.LSTM(batch_first=True) expects",
    "gru": "(N, 128, 6)  same as LSTM",
    "transformer": "(N, 128, 6)  one token per time step",
    "cnn1d": "(N, 6, 128)  channels first, as nn.Conv1d expects",
    "cnn2d": "(N, 1, 6, 128)  one-channel 'image', as nn.Conv2d expects",
    "mlp": "(N, 768)  window flattened into one row",
}
FEATURE_MODELS = {
    # Trees do not care about the scale of a feature, so their features stay unscaled.
    "random_forest": False,
    "xgboost": False,
    "lightgbm": False,
    # Distance / gradient based models need every feature on the same scale.
    "svm": True,
    "knn": True,
    "logreg": True,
}
MODELS = list(SEQUENCE_LAYOUTS) + list(FEATURE_MODELS)

# Subjects per training dataset kept apart for early stopping (the "val" set). They come from
# the training folds, never from the held-out fold or HAR70+, so the scores stay honest.
EARLY_STOP_SUBJECTS = 1

# A channel with std below this is constant: its std is stored as 1.0 (no division by zero).
MIN_STD = 1e-6

FEATURE_CACHE = config.PROCESSED_DIR / "window_features.parquet"


# %%
# ---- 1. Load the windows -----------------------------------------------------
_windows_cache = {}


def load_windows(path: Path | None = None) -> dict:
    # Reads windows.npz once per Python session (500 MB), later calls reuse it.
    path = Path(path or config.PROCESSED_DIR / "windows.npz")
    if path not in _windows_cache:
        if not path.exists():
            raise FileNotFoundError(f"{path} not found: run preprocessing/05_windows.py first")
        with np.load(path) as f:
            _windows_cache[path] = {k: f[k] for k in f.files}
        classes = list(_windows_cache[path]["classes"])
        if classes != config.CLASSES:
            raise ValueError(f"windows.npz classes {classes} differ from config.CLASSES")
    return _windows_cache[path]


# %%
# ---- 2. Which windows go where (by person, never by window) -----------------
def split_indices(w: dict, fold=0, early_stop_subjects: int = EARLY_STOP_SUBJECTS,
                  min_purity: float = 0.0) -> dict:
    # fold = 0..4: fold k is held out (younger adults never seen), the other 4 folds train.
    # fold = "all": every training subject trains (final model), no held-out fold.
    # min_purity filters only train/val: the test sets stay identical for every model.
    f, subject, dataset = w["fold"], w["subject"], w["dataset"]
    pool = f != config.TEST_FOLD
    if fold == "all":
        heldout = np.zeros(len(f), dtype=bool)
        seed_offset = config.N_FOLDS
    elif fold in range(config.N_FOLDS):
        heldout = f == fold
        seed_offset = fold
    else:
        raise ValueError(f"fold must be 0..{config.N_FOLDS - 1} or 'all', got {fold!r}")
    train = pool & ~heldout

    # Early-stopping subjects: a fixed random pick (team seed + fold) per training dataset.
    rng = np.random.default_rng(config.SPLIT_SEED + seed_offset)
    val_subjects = []
    for ds in TRAIN_DATASETS:
        candidates = np.unique(subject[train & (dataset == ds)])
        val_subjects += list(rng.choice(candidates, size=early_stop_subjects, replace=False))
    val = train & np.isin(subject, val_subjects)
    train = train & ~val

    if min_purity > 0:
        clean = w["purity"] >= min_purity
        train, val = train & clean, val & clean

    missing = set(range(N_CLASSES)) - set(np.unique(w["y"][train]))
    if missing:
        raise ValueError(f"fold {fold}: training set misses {[config.CLASSES[c] for c in missing]}")
    return {
        "train": np.flatnonzero(train),
        "val": np.flatnonzero(val),
        "heldout": np.flatnonzero(heldout),
        "har70": np.flatnonzero(f == config.TEST_FOLD),
    }


# %%
# ---- 3. Standardise (statistics from the training windows only) -------------
def fit_scaler(X: np.ndarray) -> dict:
    # Mean and std per channel over all windows and time steps. Fitted on the "train" set of
    # this round only, so neither val, the held-out fold nor HAR70+ leak into it.
    mean = X.mean(axis=(0, 1), dtype=np.float64)
    std = X.std(axis=(0, 1), dtype=np.float64)
    std = np.where(std < MIN_STD, 1.0, std)
    return {"mean": mean.astype(np.float32), "std": std.astype(np.float32)}


def apply_scaler(X: np.ndarray, scaler: dict) -> np.ndarray:
    # Works for windows (N, 128, 6) and feature tables (N, F): broadcasting over the last axis.
    return ((X - scaler["mean"]) / scaler["std"]).astype(np.float32)


# %%
# ---- 4. Rotation augmentation (training batches only, BEFORE scaling) -------
def rotate_about_x(X: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    # x points down (along the body), so a sensor turned around the body axis only mixes y and z.
    # A random angle per window and per sensor teaches the model to ignore how a sensor was
    # strapped on (thigh_z while sitting is +1 for some people and -1 for others).
    #     y' = y cos(a) - z sin(a),   z' = y sin(a) + z cos(a)
    out = X.copy()
    for start in (0, 3):                                    # back = cols 0-2, thigh = cols 3-5
        angle = rng.uniform(0, 2 * np.pi, size=(len(X), 1)).astype(np.float32)
        cos, sin = np.cos(angle), np.sin(angle)
        y, z = X[:, :, start + 1], X[:, :, start + 2]
        out[:, :, start + 1] = y * cos - z * sin
        out[:, :, start + 2] = y * sin + z * cos
    return out


# %%
# ---- 5. Sequence layouts (LSTM, GRU, Transformer, CNN, MLP) -----------------
def to_layout(X: np.ndarray, model: str) -> np.ndarray:
    # X is (N, 128, 6); only the order of the axes changes, never the numbers.
    if model in ("lstm", "gru", "transformer"):
        return X
    if model == "cnn1d":
        return np.ascontiguousarray(X.transpose(0, 2, 1))
    if model == "cnn2d":
        return np.ascontiguousarray(X.transpose(0, 2, 1)[:, None, :, :])
    if model == "mlp":
        return X.reshape(len(X), -1)
    raise ValueError(f"{model!r} is not a sequence model: {list(SEQUENCE_LAYOUTS)}")


def train_batches(d: dict, batch_size: int = 256, augment: bool = True, seed=None):
    # Shuffled training batches for sequence models, one pass = one epoch:
    #     for xb, yb in mi.train_batches(d, 256):
    #         xb, yb = torch.from_numpy(xb), torch.from_numpy(yb).long()
    # Each batch: raw g -> random rotation (if augment) -> scaler -> model layout.
    # Rotation must come before scaling, so it works on d["X_train_raw"], not d["X_train"].
    rng = np.random.default_rng(seed)
    X, y = d["X_train_raw"], d["y_train"]
    order = rng.permutation(len(X))
    for start in range(0, len(X), batch_size):
        b = order[start:start + batch_size]
        xb = rotate_about_x(X[b], rng) if augment else X[b]
        yield to_layout(apply_scaler(xb, d["scaler"]), d["model"]), y[b]


# %%
# ---- 6. Features for classic ML (random forest, SVM, kNN, ...) --------------
# A tree or SVM sees one row of numbers per window, so each window is summarised.
# All features are built from signals that do NOT change when a sensor is turned around the
# body axis (x, sqrt(y^2 + z^2) and the total magnitude), so these models need no rotation
# augmentation and do not care about the thigh_z mounting difference.
FEATURE_SIGNALS = ["back_x", "back_yz", "back_mag", "thigh_x", "thigh_yz", "thigh_mag"]


def rotation_free_signals(X: np.ndarray) -> np.ndarray:
    # (N, 128, 6) -> (N, 128, 6) in FEATURE_SIGNALS order.
    out = np.empty(X.shape, dtype=np.float32)
    for i, start in enumerate((0, 3)):
        x, y, z = X[:, :, start], X[:, :, start + 1], X[:, :, start + 2]
        out[:, :, 3 * i] = x
        out[:, :, 3 * i + 1] = np.sqrt(y * y + z * z)
        out[:, :, 3 * i + 2] = np.sqrt(x * x + y * y + z * z)
    return out


def row_correlation(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    # Pearson correlation per window (row); 0 if one of the two signals is flat.
    a = a - a.mean(axis=1, keepdims=True)
    b = b - b.mean(axis=1, keepdims=True)
    denom = np.sqrt((a * a).sum(axis=1) * (b * b).sum(axis=1))
    return np.where(denom > 1e-12, (a * b).sum(axis=1) / np.maximum(denom, 1e-12), 0.0)


def _features_chunk(X: np.ndarray) -> pd.DataFrame:
    S = rotation_free_signals(X).astype(np.float64)
    freqs = np.fft.rfftfreq(W, d=1 / config.SAMPLE_RATE_HZ)    # 0 .. 25 Hz in 0.39 Hz steps
    step_band = (freqs >= 0.5) & (freqs <= 3.0)                 # walking / stairs step rhythm
    cols = {}
    for i, name in enumerate(FEATURE_SIGNALS):
        s = S[:, :, i]
        cols[f"{name}_mean"] = s.mean(axis=1)         # posture: where gravity points
        cols[f"{name}_std"] = s.std(axis=1)           # how much movement
        cols[f"{name}_min"] = s.min(axis=1)
        cols[f"{name}_max"] = s.max(axis=1)
        p10, p50, p90 = np.percentile(s, [10, 50, 90], axis=1)
        cols[f"{name}_p10"], cols[f"{name}_p50"], cols[f"{name}_p90"] = p10, p50, p90
        cols[f"{name}_jerk"] = np.abs(np.diff(s, axis=1)).mean(axis=1)   # how abrupt
        power = np.abs(np.fft.rfft(s - s.mean(axis=1, keepdims=True), axis=1)) ** 2
        total = power.sum(axis=1) + 1e-12
        cols[f"{name}_dom_freq"] = freqs[power.argmax(axis=1)]           # step frequency
        cols[f"{name}_step_band"] = power[:, step_band].sum(axis=1) / total
    cols["corr_back_thigh_x"] = row_correlation(S[:, :, 0], S[:, :, 3])
    cols["corr_back_thigh_mag"] = row_correlation(S[:, :, 2], S[:, :, 5])
    return pd.DataFrame(cols).astype(np.float32)


def extract_features(X: np.ndarray, chunk: int = 20_000) -> pd.DataFrame:
    # (N, 128, 6) -> (N, 62) table. Done in chunks so memory stays small.
    return pd.concat([_features_chunk(X[i:i + chunk]) for i in range(0, len(X), chunk)],
                     ignore_index=True)


def all_window_features(w: dict, windows_path: Path | None = None) -> pd.DataFrame:
    # Features of every window, cached in processed/window_features.parquet (takes ~30 s once).
    # The cache is rebuilt when windows.npz is newer or has a different number of windows.
    windows_path = Path(windows_path or config.PROCESSED_DIR / "windows.npz")
    if FEATURE_CACHE.exists() and FEATURE_CACHE.stat().st_mtime > windows_path.stat().st_mtime:
        feats = pd.read_parquet(FEATURE_CACHE)
        if len(feats) == len(w["y"]):
            return feats
    print("Computing window features (once, then cached) ...")
    feats = extract_features(w["X"])
    feats.to_parquet(FEATURE_CACHE, index=False)
    return feats


# %%
# ---- 7. One call per model: everything it needs -------------------------------
def class_weights(y: np.ndarray) -> np.ndarray:
    # Inverse class frequency, averaging 1: rare classes (stairs) count more in the loss.
    # PyTorch: nn.CrossEntropyLoss(weight=torch.tensor(w)); sklearn: class_weight=dict(enumerate(w)).
    counts = np.bincount(y, minlength=N_CLASSES).astype(float)
    w = counts.sum() / np.maximum(counts, 1) / N_CLASSES
    return (w / w.mean()).astype(np.float32)


def prepare(model: str, fold=0, min_purity: float = 0.0,
            early_stop_subjects: int = EARLY_STOP_SUBJECTS, windows_path: Path | None = None) -> dict:
    # Returns a dict with X_/y_/subject_ for train, val, heldout and har70, plus:
    #   sequence models: scaler, X_train_raw (for train_batches with rotation augmentation)
    #   feature models : feature_names, scaler (only svm / knn / logreg)
    #   all models     : class_weights, classes, idx (window positions in windows.npz)
    model = model.lower()
    if model not in MODELS:
        raise ValueError(f"unknown model {model!r}; choose one of {MODELS}")
    w = load_windows(windows_path)
    idx = split_indices(w, fold, early_stop_subjects, min_purity)
    d = {"model": model, "fold": fold, "classes": list(config.CLASSES), "idx": idx,
         "class_weights": class_weights(w["y"][idx["train"]])}
    for part, rows in idx.items():
        d[f"y_{part}"] = w["y"][rows].astype(np.int64)   # int64 = what torch's loss expects
        d[f"subject_{part}"] = w["subject"][rows]

    if model in SEQUENCE_LAYOUTS:
        d["X_train_raw"] = w["X"][idx["train"]]
        d["scaler"] = fit_scaler(d["X_train_raw"])
        for part, rows in idx.items():
            d[f"X_{part}"] = to_layout(apply_scaler(w["X"][rows], d["scaler"]), model)
    else:
        feats = all_window_features(w, windows_path)
        d["feature_names"] = list(feats.columns)
        F = feats.to_numpy()
        if FEATURE_MODELS[model]:
            d["scaler"] = fit_scaler(F[idx["train"]][:, None, :])   # same rule, (N, 1, F)
        for part, rows in idx.items():
            d[f"X_{part}"] = apply_scaler(F[rows], d["scaler"]) if "scaler" in d else F[rows]
    return d


# %%
# ---- 8. Scoring: identical for every model ----------------------------------
def score(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    # Macro F1 over the classes that occur in y_true (the held-out RealWorld subjects have no
    # shuffling, so it would otherwise count as F1 = 0 there). Confusion matrix rows = truth.
    from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
    present = np.unique(y_true)
    labels = list(range(N_CLASSES))
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, labels=present, average="macro", zero_division=0)),
        "f1_per_class": dict(zip(config.CLASSES, f1_score(y_true, y_pred, labels=labels, average=None,
                                                          zero_division=0).round(3).tolist())),
        "confusion": pd.DataFrame(cm, index=config.CLASSES, columns=config.CLASSES),
    }
