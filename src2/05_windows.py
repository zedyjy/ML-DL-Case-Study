# %%
# Step 5: cut every gap-free segment into overlapping windows and give every subject a fold.
# Input : processed/all_labelled.parquet (step 4)
# Output: processed/windows.npz  (X unscaled in g, y, purity, subject, dataset, segment, fold, classes)
#         processed/folds.csv    (subject -> fold; HAR70+ = -1)
#         processed/scalers.json (old per-fold mean / std, kept only because LSTM/06 still reads it)
import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib

if "ipykernel" not in sys.modules:
    matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config

W = config.WINDOW_SIZE            # 128 rows = 2.56 s
STEP = config.WINDOW_STEP         # 64 rows = 50 % overlap
N_CLASSES = len(config.CLASSES)   # 7
N_CHANNELS = len(config.SENSOR_COLS)

# Training pool vs. zero-shot test set. The order of TRAIN_DATASETS matters: the fold shuffle
# draws HARTH first, then RealWorld, from one random generator (keeps the existing folds).
TRAIN_DATASETS = ["harth", "realworld"]
TEST_DATASET = "har70plus"

# Rows inside a segment must be 0.02 s apart; 5 ms is the same limit common.py uses for drift.
SAMPLE_PERIOD_S = 1 / config.SAMPLE_RATE_HZ
TIME_TOLERANCE_S = 0.005

# Purity levels reported per dataset (reported only, no window is dropped).
PURITY_LEVELS = [0.9, 0.8, 0.5]

# scalers.json is old shared output; LSTM/06 still reads it. Set False once every model fits
# its own scaler on its own training subjects (team decision, see the report).
WRITE_LEGACY_SCALERS = True

# A channel whose std is below this is "constant": its std is stored as 1.0, so standardising
# only subtracts the mean instead of dividing by zero.
MIN_STD = 1e-6

ID_COLUMNS = ["dataset", "subject", "segment"]

REQUIRED_COLUMNS = ["dataset", "subject", "segment", "t"] + config.SENSOR_COLS + ["label", "label_id"]


# %%
# ---- Helper: stop with a clear message instead of a printed warning ----------
def check(condition, message: str, detail: str = "") -> None:
    # Raises ValueError (message + detail) if the condition is False, otherwise prints "ok".
    if not bool(condition):
        raise ValueError(f"Step 5 check failed: {message}. {detail}")
    print(f"   ok: {message}")


# ---- Task 1: load and validate the input table ------------------------------
def load_input(path: Path) -> pd.DataFrame:
    # Reads step 4's table; stops if it is missing or has the wrong columns.
    if not path.exists():
        raise FileNotFoundError(f"{path} not found: run steps 01-04 first")
    data = pd.read_parquet(path)
    missing = set(REQUIRED_COLUMNS) - set(data.columns)
    check(not missing, "input has all required columns", f"missing: {sorted(missing)}")
    check(len(data) > 0, "input table is not empty", f"{path.name} has 0 rows")
    print(f"Loaded {len(data):,} rows from {path.name}")
    return data


def validate_input(data: pd.DataFrame) -> None:
    # Values, labels and ids that later steps rely on: finite sensors, ids 0-6 that match
    # the class names, known datasets, one subject and one dataset per segment.
    print("\nInput checks:")
    check_ids(data)
    check_timestamps(data)
    sensors = data[config.SENSOR_COLS].to_numpy()
    check(np.isfinite(sensors).all(), "no NaN or infinite acceleration values")
    check(data["label_id"].between(0, N_CLASSES - 1).all(), f"label_id within 0..{N_CLASSES - 1}")
    names = np.asarray(config.CLASSES)[data["label_id"].to_numpy()]
    check((names == data["label"].astype(str).to_numpy()).all(), "label_id matches config.CLASSES order")
    known = set(TRAIN_DATASETS) | {TEST_DATASET}
    check(set(data["dataset"].unique()) <= known, f"datasets are within {sorted(known)}")
    check((data.groupby("segment")["subject"].nunique() == 1).all(), "each segment has one subject")
    check((data.groupby("subject")["dataset"].nunique() == 1).all(), "each subject has one dataset")


def check_ids(data: pd.DataFrame) -> None:
    # dataset, subject and segment must never be missing or empty: groupby() would silently
    # drop such rows, so they would vanish from the windows without any message.
    for col in ID_COLUMNS:
        values = data[col]
        bad = values.isna() | (values.astype(str).str.strip() == "")
        check(not bad.any(), f"no missing or empty {col} ids",
              f"{int(bad.sum()):,} rows, first at table rows {list(np.flatnonzero(bad)[:5])}")


def check_timestamps(data: pd.DataFrame) -> None:
    # t must be a number and finite in every row, before the 0.02 s step check uses it.
    check(pd.api.types.is_numeric_dtype(data["t"]), "t is numeric", f"dtype is {data['t'].dtype}")
    bad = ~np.isfinite(data["t"].to_numpy(dtype=np.float64))
    check(not bad.any(), "no NaN or infinite timestamps in t",
          f"{int(bad.sum()):,} rows, first at table rows {list(np.flatnonzero(bad)[:5])}")


def segment_rows(data: pd.DataFrame) -> dict:
    # segment id -> its actual row positions in the table (they do not need to be neighbours).
    # dropna=False: a missing id is never dropped silently (check_ids already stops on it).
    return data.groupby("segment", sort=False, dropna=False).indices


def check_segment_timing(data: pd.DataFrame, seg_rows: dict) -> None:
    # Inside every segment, t must go up by 0.02 s (+-5 ms) from row to row: right order, no hole.
    t = data["t"].to_numpy(dtype=np.float64)
    bad = []
    for seg_id, rows in seg_rows.items():
        dt = np.diff(t[rows])
        if len(dt) and np.abs(dt - SAMPLE_PERIOD_S).max() > TIME_TOLERANCE_S:
            bad.append(seg_id)
    check(not bad, f"rows of every segment are in time order, {SAMPLE_PERIOD_S:.2f} s apart",
          f"{len(bad)} bad segments, e.g. {bad[:5]}")


# %%
# ---- Task 2: subject folds (decided before any window exists) ---------------
def assign_folds(data: pd.DataFrame) -> dict:
    # Per training dataset: sort subjects, shuffle with the team seed, deal round-robin into
    # N_FOLDS folds. HAR70+ subjects all get TEST_FOLD (-1). Same recipe as the original step 5.
    rng = np.random.default_rng(config.SPLIT_SEED)
    fold_of_subject = {}
    for ds in TRAIN_DATASETS:
        subjects = sorted(data.loc[data["dataset"] == ds, "subject"].unique())
        rng.shuffle(subjects)
        for i, s in enumerate(subjects):
            fold_of_subject[s] = i % config.N_FOLDS
    for s in sorted(data.loc[data["dataset"] == TEST_DATASET, "subject"].unique()):
        fold_of_subject[s] = config.TEST_FOLD
    return fold_of_subject


def folds_table(fold_of_subject: dict) -> pd.DataFrame:
    # One row per subject for folds.csv. `dataset` is the subject prefix (harth / rw / har70),
    # exactly as before, so do not join on that column.
    folds = pd.Series(fold_of_subject, name="fold").rename_axis("subject").reset_index()
    folds["dataset"] = folds["subject"].str.split("_").str[0]
    return folds.sort_values(["fold", "subject"]).reset_index(drop=True)


def check_folds(data: pd.DataFrame, fold_of_subject: dict) -> None:
    # Every subject has exactly one fold; HAR70+ only -1; training subjects only 0..N_FOLDS-1.
    print("\nFold checks:")
    subject_dataset = data.groupby("subject")["dataset"].first()
    check(set(fold_of_subject) == set(subject_dataset.index), "every subject has exactly one fold")
    folds = pd.Series(fold_of_subject).reindex(subject_dataset.index)
    is_test = subject_dataset == TEST_DATASET
    check((folds[is_test] == config.TEST_FOLD).all(), "all HAR70+ subjects are in fold -1")
    check(folds[~is_test].between(0, config.N_FOLDS - 1).all(),
          f"all training subjects are in folds 0..{config.N_FOLDS - 1}")


# %%
# ---- Task 3: window indices --------------------------------------------------
def window_starts(n_rows: int) -> np.ndarray:
    # Start positions 0, 64, 128 ... inside a segment of n_rows rows; empty if n_rows < 128.
    return np.arange(0, n_rows - W + 1, STEP)


def expected_window_count(n_rows: int) -> int:
    # Same number written as a formula, used to check window_starts().
    return 0 if n_rows < W else (n_rows - W) // STEP + 1


def build_window_index(seg_rows: dict, data: pd.DataFrame):
    # Table row positions of every window, shape (N, 128), taken from the segment's own row
    # list, so it also works if a segment's rows are not neighbours in the table.
    # Returns the index and one meta row (dataset, subject, segment) per window.
    idx_parts, meta_parts = [], []
    dataset, subject = data["dataset"].to_numpy(), data["subject"].to_numpy()
    for seg_id, rows in seg_rows.items():
        starts = window_starts(len(rows))
        if len(starts) == 0:
            continue
        idx_parts.append(rows[starts[:, None] + np.arange(W)[None, :]])
        meta_parts.append(pd.DataFrame({"dataset": dataset[rows[0]], "subject": subject[rows[0]],
                                        "segment": seg_id}, index=range(len(starts))))
    check(len(idx_parts) > 0, "at least one window can be cut",
          f"all {len(seg_rows)} segments are shorter than {W} rows")
    return np.concatenate(idx_parts), pd.concat(meta_parts, ignore_index=True)


# ---- Task 4: acceleration windows --------------------------------------------
def extract_windows(data: pd.DataFrame, idx: np.ndarray) -> np.ndarray:
    # (N, 128, 6) float32 in g, channels in config.SENSOR_COLS order, NOT scaled.
    sensors = data[config.SENSOR_COLS].to_numpy(dtype=np.float32)
    return sensors[idx]


# ---- Tasks 5-7: label counts, window label, purity ---------------------------
def count_labels(data: pd.DataFrame, idx: np.ndarray) -> np.ndarray:
    # (N, 7): how many of the window's 128 rows carry each class.
    labels = data["label_id"].to_numpy()[idx]
    return np.stack([(labels == c).sum(axis=1) for c in range(N_CLASSES)], axis=1)


def assign_labels(counts: np.ndarray):
    # Majority vote. Tie rule: np.argmax returns the first maximum, so a tie goes to the class
    # with the LOWER index in config.CLASSES (e.g. 64 walking + 64 standing -> walking).
    y = counts.argmax(axis=1).astype(np.int8)
    is_tie = (counts == counts.max(axis=1, keepdims=True)).sum(axis=1) > 1
    return y, is_tie


def compute_purity(counts: np.ndarray) -> np.ndarray:
    # Share of the window's rows that carry the winning class (1.0 = one label only).
    return (counts.max(axis=1) / W).astype(np.float32)


# %%
# ---- Task 8: sanity checks ---------------------------------------------------
def check_window_arrays(X, y, purity, counts, meta) -> None:
    # Shape, dtypes, finite values, label range, purity values and equal array lengths.
    print("\nWindow checks:")
    n = len(X)
    check(X.shape == (n, W, N_CHANNELS), f"X has shape (N, {W}, {N_CHANNELS}), N = {n:,}")
    check(X.dtype == np.float32 and y.dtype == np.int8 and purity.dtype == np.float32,
          "dtypes: X float32, y int8, purity float32")
    check(np.isfinite(X).all(), "no NaN or infinite values in X")
    check(((y >= 0) & (y < N_CLASSES)).all(), f"labels within 0..{N_CLASSES - 1}")
    check((counts.sum(axis=1) == W).all(), f"label counts of every window add up to {W}")
    check(np.allclose(purity, counts[np.arange(n), y] / W), "purity = share of the winning class")
    check(((purity > 0) & (purity <= 1)).all(), "purity within (0, 1]")
    check(len(y) == len(purity) == len(meta) == n, "X, y, purity and meta have the same length")


def check_window_rows(data: pd.DataFrame, idx: np.ndarray) -> None:
    # Looks at the actual rows of each window: one segment, one subject, one dataset, and
    # t steps of 0.02 s from the first to the last row (no hole, no reordering).
    for col in ["segment", "subject", "dataset"]:
        codes = pd.factorize(data[col])[0][idx]
        check((codes == codes[:, :1]).all(), f"no window mixes rows of different {col}s")
    dt = np.diff(data["t"].to_numpy(dtype=np.float64)[idx], axis=1)
    check((np.abs(dt - SAMPLE_PERIOD_S) <= TIME_TOLERANCE_S).all(),
          f"time inside every window steps {SAMPLE_PERIOD_S:.2f} s (+-{TIME_TOLERANCE_S * 1000:.0f} ms)")


def check_window_counts(seg_rows: dict, meta: pd.DataFrame) -> None:
    # Windows per segment = formula (n - 128) // 64 + 1; short segments give none.
    actual = meta["segment"].value_counts()
    wrong = [s for s, rows in seg_rows.items() if actual.get(s, 0) != expected_window_count(len(rows))]
    check(not wrong, "windows per segment match the formula", f"wrong segments: {wrong[:5]}")
    n_short = sum(len(r) < W for r in seg_rows.values())
    print(f"   {n_short} of {len(seg_rows)} segments are shorter than {W} rows and give no window")


def training_rounds(fold: np.ndarray) -> dict:
    # Round name -> mask of the windows it trains on: "fold_k" = pool minus fold k, "all" = pool.
    pool = fold != config.TEST_FOLD
    rounds = {f"fold_{k}": pool & (fold != k) for k in range(config.N_FOLDS)}
    rounds["all"] = pool
    return rounds


def check_class_coverage(y: np.ndarray, meta: pd.DataFrame) -> None:
    # Every training round must contain all 7 classes; HAR70+ may only use trained classes.
    print("\nClass coverage:")
    fold = meta["fold"].to_numpy()
    for name, mask in training_rounds(fold).items():
        missing = set(range(N_CLASSES)) - set(np.unique(y[mask]))
        check(not missing, f"round {name} trains on all {N_CLASSES} classes",
              f"missing: {[config.CLASSES[c] for c in sorted(missing)]}")
    test_classes = set(np.unique(y[fold == config.TEST_FOLD]))
    check(test_classes <= set(np.unique(y[fold != config.TEST_FOLD])),
          "HAR70+ only contains classes that the training pool has")


def check_no_subject_leak(meta: pd.DataFrame) -> None:
    # A subject's windows must all sit in one fold, and HAR70+ windows only in fold -1.
    print("\nParticipant separation:")
    check((meta.groupby("subject")["fold"].nunique() == 1).all(), "no subject appears in two folds")
    is_test = meta["dataset"] == TEST_DATASET
    check((meta.loc[is_test, "fold"] == config.TEST_FOLD).all()
          and (meta.loc[~is_test, "fold"] != config.TEST_FOLD).all(),
          "HAR70+ windows are exactly the fold -1 windows")


# %%
# ---- Reports (printed only, nothing is dropped) -----------------------------
def class_table(y: np.ndarray, groups: pd.Series) -> pd.DataFrame:
    # Window counts per group (rows) and class (columns, in config.CLASSES order, 0 if absent).
    names = pd.Categorical.from_codes(y, categories=config.CLASSES)
    table = pd.crosstab(groups.to_numpy(), names, dropna=False)
    return table.rename_axis(index=groups.name, columns=None)


def report_purity(meta: pd.DataFrame, y, purity, is_tie) -> None:
    # Per dataset: % of pure windows, % below 90 / 80 / 50 % purity, tied windows, class counts.
    rows = {}
    for ds, g in meta.groupby("dataset").groups.items():
        p = purity[g]
        row = {"windows": len(g), "pure_100%": round(np.mean(p == 1) * 100, 2)}
        row.update({f"<{int(lv * 100)}%": round(np.mean(p < lv) * 100, 2) for lv in PURITY_LEVELS})
        row["ties"] = int(is_tie[g].sum())
        rows[ds] = row
    print("\nWindow purity per dataset (% of windows; ties = windows with two equal top classes):")
    print(pd.DataFrame(rows).T.astype({"windows": int, "ties": int}).to_string())
    print("\nWindows per class and dataset:")
    print(class_table(y, meta["dataset"]).to_string())


def report_folds(meta: pd.DataFrame, y) -> None:
    # Per fold: subjects per dataset and windows per class.
    print("\nSubjects per fold and dataset:")
    print(meta.groupby(["fold", "dataset"])["subject"].nunique().unstack(fill_value=0).to_string())
    print("\nWindows per fold and class:")
    print(class_table(y, meta["fold"]).to_string())


# %%
# ---- Old shared scaler (kept for LSTM/06 until the team decides) ------------
def fit_legacy_scalers(X: np.ndarray, fold: np.ndarray) -> dict:
    # Per-channel mean / std of every training round, from training-pool windows only
    # (never HAR70+, never the held-out fold). NOTE: includes subjects that a model may later
    # keep apart for validation, see the report.
    scalers = {"channels": config.SENSOR_COLS}
    for name, mask in training_rounds(fold).items():
        sub = X[mask]
        mean, std = sub.mean(axis=(0, 1)), sub.std(axis=(0, 1))
        check(np.isfinite(mean).all() and np.isfinite(std).all(), f"scaler {name} is finite",
              f"mean {mean.tolist()}, std {std.tolist()}")
        std = replace_constant_std(std, name)
        scalers[name] = {"mean": mean.tolist(), "std": std.tolist()}
    # Same key order as the old file: channels, all, fold_0 ... fold_4.
    return {k: scalers[k] for k in ["channels", "all"] + [f"fold_{k}" for k in range(config.N_FOLDS)]}


def replace_constant_std(std: np.ndarray, name: str) -> np.ndarray:
    # Constant channel (std < MIN_STD): store std = 1.0 and say which channel, so that
    # (x - mean) / std never divides by zero. Real data has no constant channel.
    constant = std < MIN_STD
    for c in np.flatnonzero(constant):
        warnings.warn(f"scaler {name}: channel {config.SENSOR_COLS[c]} is constant "
                      f"(std {std[c]:.2e}); its std is stored as 1.0")
    return np.where(constant, 1.0, std)


def warn_if_old_scalers(out_dir: Path) -> None:
    # With WRITE_LEGACY_SCALERS = False an older scalers.json may still lie in the folder:
    # it is NOT deleted, only flagged, because it may no longer match windows.npz.
    old = out_dir / "scalers.json"
    if old.exists():
        warnings.warn(f"{old} was not rewritten by this run and may be outdated "
                      f"(WRITE_LEGACY_SCALERS = False); delete it by hand once no model reads it")


# ---- Task 10: save (only after every check has passed) ----------------------
def save_outputs(X, y, purity, meta, folds, scalers) -> None:
    # Same file names, array names and dtypes as before.
    out_dir = config.PROCESSED_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    np.savez(
        out_dir / "windows.npz",
        X=X,                                            # (N, 128, 6) float32, in g, NOT scaled
        y=y,                                            # (N,) int8, index into config.CLASSES
        purity=purity,                                  # (N,) float32, share of the winning class
        subject=meta["subject"].to_numpy().astype(str),
        dataset=meta["dataset"].to_numpy().astype(str),
        segment=meta["segment"].to_numpy().astype(str),
        fold=meta["fold"].to_numpy(),                   # (N,) int8, -1 = HAR70+ test
        classes=np.array(config.CLASSES),
    )
    folds.to_csv(out_dir / "folds.csv", index=False)
    if scalers is not None:
        with open(out_dir / "scalers.json", "w") as fh:
            json.dump(scalers, fh, indent=2)
    else:
        warn_if_old_scalers(out_dir)
    for name in ["windows.npz", "folds.csv"] + (["scalers.json"] if scalers else []):
        print(f"Saved {out_dir / name} ({(out_dir / name).stat().st_size / 1e6:.1f} MB)")


# ---- Task 9: plot (optional, after saving) ----------------------------------
def pick_example(meta: pd.DataFrame, y, purity, ds: str, c: int):
    # Middle window among the purest windows of class c in dataset ds; None if there is none.
    cand = np.where((meta["dataset"].to_numpy() == ds) & (y == c))[0]
    if len(cand) == 0:
        return None
    best = cand[purity[cand] == purity[cand].max()]
    return best[len(best) // 2]


def plot_example_windows(X, y, purity, meta) -> None:
    # One window per class (columns) and dataset (rows): thigh_x and back_x in g.
    datasets = TRAIN_DATASETS + [TEST_DATASET]
    fig, axes = plt.subplots(len(datasets), N_CLASSES, figsize=(18, 2.5 * len(datasets)),
                             sharex=True, sharey=True, squeeze=False)
    t = np.arange(W) / config.SAMPLE_RATE_HZ
    thigh_x, back_x = config.SENSOR_COLS.index("thigh_x"), config.SENSOR_COLS.index("back_x")
    for r, ds in enumerate(datasets):
        for c, cls in enumerate(config.CLASSES):
            ax, i = axes[r, c], pick_example(meta, y, purity, ds, c)
            if i is None:
                ax.text(0.5, 0.5, "no window", ha="center", va="center", transform=ax.transAxes)
            else:
                ax.plot(t, X[i, :, thigh_x], label="thigh_x", lw=0.8)
                ax.plot(t, X[i, :, back_x], label="back_x", lw=0.8, alpha=0.7)
                cls = f"{cls} ({purity[i] * 100:.0f} %)" if purity[i] < 1 else cls
            ax.set_title(f"{ds}: {cls}", fontsize=8)
        axes[r, 0].set_ylabel("g")
    axes[0, 0].legend(fontsize=7)
    axes[-1, 0].set_xlabel("time [s]")
    fig.tight_layout()
    config.PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(config.PLOTS_DIR / "05_example_windows.png", dpi=110)
    if "ipykernel" in sys.modules:
        plt.show()
    plt.close(fig)


# %%
# ---- All tasks together -----------------------------------------------------
def main() -> None:
    data = load_input(config.PROCESSED_DIR / "all_labelled.parquet")
    validate_input(data)
    seg_rows = segment_rows(data)
    check_segment_timing(data, seg_rows)

    fold_of_subject = assign_folds(data)
    check_folds(data, fold_of_subject)

    idx, meta = build_window_index(seg_rows, data)
    meta["fold"] = meta["subject"].map(fold_of_subject).astype(np.int8)
    X = extract_windows(data, idx)
    counts = count_labels(data, idx)
    y, is_tie = assign_labels(counts)
    purity = compute_purity(counts)

    check_window_arrays(X, y, purity, counts, meta)
    check_window_rows(data, idx)
    check_window_counts(seg_rows, meta)
    check_no_subject_leak(meta)
    check_class_coverage(y, meta)
    report_purity(meta, y, purity, is_tie)
    report_folds(meta, y)

    scalers = fit_legacy_scalers(X, meta["fold"].to_numpy()) if WRITE_LEGACY_SCALERS else None
    print()
    save_outputs(X, y, purity, meta, folds_table(fold_of_subject), scalers)
    plot_example_windows(X, y, purity, meta)


if __name__ == "__main__":
    main()
