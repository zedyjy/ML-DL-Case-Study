# %%
# Step 4: translate the labels of all three datasets into the 7 common classes (config.py).
# Output: processed/all_labelled.parquet (one table, label = class name, label_id = 0-6)
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config

# Each dataset and its translation dictionary from config.py.
TABLES = {
    "harth": config.LABEL_MAP_HARTH,
    "har70plus": config.LABEL_MAP_HAR70,
    "realworld": config.LABEL_MAP_REALWORLD,
}

# Training sources vs. the zero-shot test set (used only for the class check).
TRAIN_DATASETS = ["harth", "realworld"]
TEST_DATASET = "har70plus"

# Sanity checks: numbers from a known-good run (update them if a label map changes on purpose).
EXPECTED_DROPPED = {"harth": 790_783, "har70plus": 0, "realworld": 588_067}
EXPECTED_SHUFFLING = {"harth": 254_839, "har70plus": 66_058, "realworld": 0}

# Problem 3: t steps exactly 0.02 s inside a segment, so a step > 1.5 rows (0.03 s) is a hole.
HOLE_THRESHOLD_S = 1.5 / config.SAMPLE_RATE_HZ


# %%
# ---- Problem 1: three datasets, three label languages -----------------------
def check_unknown_labels(df: pd.DataFrame, label_map: dict, name: str) -> None:
    # Stops if a label is missing from the dictionary (.map() would silently turn it into NaN).
    unknown = set(df["label"].unique()) - set(label_map)
    if unknown:
        raise ValueError(f"{name}: labels {unknown} are not in the mapping table")


# ---- Problem 2: activities we do not use (None in the dictionary) -----------
def apply_label_map(df: pd.DataFrame, label_map: dict, name: str) -> pd.DataFrame:
    # Translates the labels, drops rows that became None, prints and checks how many were dropped.
    df = df.copy()
    df["label_orig"] = df["label"]
    df["label"] = df["label"].map(label_map)
    dropped = df["label"].isna()
    print(f"{name}: {len(df):,} rows, dropping {dropped.sum():,} ({dropped.mean() * 100:.1f} %)")
    print("   dropped per original label:", df.loc[dropped, "label_orig"].value_counts().to_dict())
    ok = "ok" if dropped.sum() == EXPECTED_DROPPED[name] else "MISMATCH"
    print(f"   dropped rows match expected ({EXPECTED_DROPPED[name]:,}): {ok}")
    return df[~dropped].drop(columns="label_orig")


def load_and_map(name: str, label_map: dict) -> pd.DataFrame:
    # Problems 1 + 2 for one dataset: read its Parquet file, check, translate.
    df = pd.read_parquet(config.PROCESSED_DIR / f"{name}.parquet")
    check_unknown_labels(df, label_map, name)
    return apply_label_map(df, label_map, name)


# ---- Problem 3: dropped rows leave holes inside a segment -------------------
def split_at_holes(data: pd.DataFrame) -> pd.DataFrame:
    # New piece after every hole (suffix _00, _01 ...); t restarts at 0 in every piece.
    dt = data.groupby("segment")["t"].diff()
    hole = dt > HOLE_THRESHOLD_S
    sub_id = hole.groupby(data["segment"]).cumsum().astype(int)
    n_before = data["segment"].nunique()
    data["segment"] = data["segment"] + "_" + sub_id.astype(str).str.zfill(2)
    data["t"] = (data.groupby("segment").cumcount() / config.SAMPLE_RATE_HZ).astype("float32")
    print(f"\nHoles created by dropping rows: {int(hole.sum())} "
          f"-> segments {n_before} -> {data['segment'].nunique()}")
    print("   holes per dataset:", hole.groupby(data["dataset"]).sum().astype(int).to_dict())
    return data


# ---- Problem 4: models need numbers, in one fixed order ---------------------
def add_label_id(data: pd.DataFrame) -> pd.DataFrame:
    # label_id = position in config.CLASSES; label becomes a category in the same order.
    class_index = {c: i for i, c in enumerate(config.CLASSES)}
    data["label_id"] = data["label"].map(class_index).astype("int8")
    data["label"] = pd.Categorical(data["label"], categories=config.CLASSES)
    return data[["dataset", "subject", "segment", "t"] + config.SENSOR_COLS + ["label", "label_id"]]


# %%
# ---- All problems together --------------------------------------------------
data = pd.concat([load_and_map(name, m) for name, m in TABLES.items()], ignore_index=True)
data = split_at_holes(data)
data = add_label_id(data)


# %%
# ---- Sanity checks: classes, minutes, shuffling, short segments -------------
print("\nShape:", data.shape)
print("Subjects per dataset:", data.groupby("dataset")["subject"].nunique().to_dict())

print("\nClass ids:")
for i, c in enumerate(config.CLASSES):
    print(f"  {i} {c}")

print("\nMinutes per class and dataset:")
minutes = data.groupby(["label", "dataset"], observed=False).size().unstack("dataset")
minutes = (minutes / config.SAMPLE_RATE_HZ / 60).round(1)
minutes["total"] = minutes.sum(axis=1)
print(minutes.to_string())

print("\nShare of each class within a dataset (%):")
share = data.groupby(["dataset", "label"], observed=False).size().unstack("label")
print((share.div(share.sum(axis=1), axis=0) * 100).round(1).to_string())

print("\nShuffling rows per dataset:")
shuffling = (data["label"] == "shuffling").groupby(data["dataset"]).sum().to_dict()
for name, n in shuffling.items():
    ok = "ok" if n == EXPECTED_SHUFFLING[name] else "MISMATCH"
    print(f"  {name:<10} {n:>8,}  {ok}")

# Training must cover all 7 classes; HAR70+ may only ask for classes the model was trained on.
train_classes = set(data.loc[data["dataset"].isin(TRAIN_DATASETS), "label"].unique())
test_classes = set(data.loc[data["dataset"] == TEST_DATASET, "label"].unique())
print("\nTraining data covers all classes:", train_classes == set(config.CLASSES))
print("HAR70+ only uses trained classes:", test_classes <= train_classes)
print("label_id range:", int(data["label_id"].min()), "to", int(data["label_id"].max()))

seg_len = data.groupby("segment").size()
short = seg_len < config.WINDOW_SIZE
print(f"\nSegments shorter than one window ({config.WINDOW_SIZE} rows): "
      f"{short.sum()} of {len(seg_len)} "
      f"({seg_len[short].sum() / config.SAMPLE_RATE_HZ:.0f} s of data, skipped in step 5)")


# %%
# ---- Save -------------------------------------------------------------------
out_path = config.PROCESSED_DIR / "all_labelled.parquet"
data.to_parquet(out_path, index=False)
print(f"\nSaved {out_path} ({out_path.stat().st_size / 1e6:.1f} MB)")
print(data.head())
