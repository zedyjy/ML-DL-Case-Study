# %%
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config

TABLES = {
    "harth": config.LABEL_MAP_HARTH,
    "har70plus": config.LABEL_MAP_HAR70,
    "realworld": config.LABEL_MAP_REALWORLD,
}

TRAIN_DATASETS = ["harth", "realworld"]
TEST_DATASET = "har70plus"

EXPECTED_DROPPED = {"harth": 790_783, "har70plus": 0, "realworld": 605_867}
EXPECTED_SHUFFLING = {"harth": 254_839, "har70plus": 66_058, "realworld": 0}

HOLE_THRESHOLD_S = 1.5 / config.SAMPLE_RATE_HZ


# %%
def check_unknown_labels(df: pd.DataFrame, label_map: dict, name: str) -> None:
    unknown = set(df["label"].unique()) - set(label_map)
    if unknown:
        raise ValueError(f"{name}: labels {unknown} are not in the mapping table")


def apply_label_map(df: pd.DataFrame, label_map: dict, name: str) -> pd.DataFrame:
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
    df = pd.read_parquet(config.PROCESSED_DIR / f"{name}.parquet")
    check_unknown_labels(df, label_map, name)
    return apply_label_map(df, label_map, name)


def split_at_holes(data: pd.DataFrame) -> pd.DataFrame:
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


def add_label_id(data: pd.DataFrame) -> pd.DataFrame:
    class_index = {c: i for i, c in enumerate(config.CLASSES)}
    data["label_id"] = data["label"].map(class_index).astype("int8")
    data["label"] = pd.Categorical(data["label"], categories=config.CLASSES)
    return data[["dataset", "subject", "segment", "t"] + config.SENSOR_COLS + ["label", "label_id"]]


# %%
data = pd.concat([load_and_map(name, m) for name, m in TABLES.items()], ignore_index=True)
data = split_at_holes(data)
data = add_label_id(data)


# %%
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
out_path = config.PROCESSED_DIR / "all_labelled.parquet"
data.to_parquet(out_path, index=False)
print(f"\nSaved {out_path} ({out_path.stat().st_size / 1e6:.1f} MB)")
print(data.head())
