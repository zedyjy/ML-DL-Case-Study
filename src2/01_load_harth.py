# %% [markdown]
# # Step 1: load HARTH
# Read all 22 HARTH CSVs, fix their quirks, split each subject into gap-free
# segments and save one tidy Parquet table with the original label codes.

# %%
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib

# Outside VS Code's interactive window there is no screen to show plots on,
# so use a backend that only writes image files.
if "ipykernel" not in sys.modules:
    matplotlib.use("Agg")
import matplotlib.pyplot as plt

# config.py and common.py sit next to this file in src2/. Put this folder
# first on the import path so those copies are used, not the ones in src/.
sys.path.insert(0, str(Path(__file__).resolve().parent))
import config
from common import split_into_segments, print_segment_stats, first_long_run

# The 8 columns every HARTH file should end up with, in this order.
EXPECTED_COLS = ["timestamp"] + config.SENSOR_COLS + ["label"]

TIMESTAMP_FACTOR = {"S006": 2.0}

EXPECTED_ROWS = 6_461_328
EXPECTED_LABEL_COUNTS = {
    1: 1_197_155, 2: 291_356, 3: 254_839, 4: 76_217, 5: 67_253,
    6: 743_480, 7: 2_902_703, 8: 428_898, 13: 393_963, 14: 55_814,
    130: 41_785, 140: 7_865,
}

# %%
def drop_extra_columns(df: pd.DataFrame, file_name: str) -> pd.DataFrame:
    extra = [c for c in df.columns if c not in EXPECTED_COLS]
    if extra:
        print(f"  {file_name}: dropping extra column(s) {extra}")
    return df[EXPECTED_COLS]


def timestamps_to_elapsed(timestamps: pd.Series) -> np.ndarray:
    ts = pd.to_datetime(timestamps, format="ISO8601")
    return (ts - ts.iloc[0]).dt.total_seconds().to_numpy()


def fix_timestamp_spacing(elapsed: np.ndarray, subject: str) -> np.ndarray:
    return elapsed * TIMESTAMP_FACTOR.get(subject, 1.0)


def build_tidy_table(df: pd.DataFrame, subject: str, elapsed: np.ndarray) -> pd.DataFrame:
    out = pd.DataFrame({
        "subject": "harth_" + subject,
        "elapsed": elapsed,
        "label": df["label"].astype("int16"),
    })
    for c in config.SENSOR_COLS:
        out[c] = df[c].astype("float32")
    return out


def read_harth_file(path: Path) -> pd.DataFrame:
    subject = path.stem  # e.g. "S006"
    df = pd.read_csv(path)
    df = drop_extra_columns(df, path.name)                  # quirk 1
    elapsed = timestamps_to_elapsed(df["timestamp"])        # quirk 2
    elapsed = fix_timestamp_spacing(elapsed, subject)       # quirk 3
    return build_tidy_table(df, subject, elapsed)


# %%
files = sorted(config.HARTH_DIR.glob("S*.csv"))
print(f"Found {len(files)} HARTH files")

parts = []
for f in files:
    df = read_harth_file(f)
    df = split_into_segments(df)
    n_seg = df["segment"].nunique()
    print(f"  {f.name}: {len(df):>8,} rows, {df['elapsed'].iloc[-1] / 60:6.1f} min, "
          f"{n_seg:>3} segments")
    parts.append(df)

harth = pd.concat(parts, ignore_index=True)
harth.insert(0, "dataset", "harth")

# Keep only the target-format columns (CLAUDE.md section 4). `elapsed` was
# only needed to find gaps; `t` (seconds from segment start) replaces it.
harth = harth[["dataset", "subject", "segment", "t"] + config.SENSOR_COLS + ["label"]]


# %% [markdown]
# ## Sanity checks

# %%
print("\nShape:", harth.shape)
print(f"Row count matches ({EXPECTED_ROWS:,}):", len(harth) == EXPECTED_ROWS)
print("\nDtypes:\n", harth.dtypes.to_string())

print("\nLabel counts (original HARTH codes):")
counts = harth["label"].value_counts().sort_index()
for code, n in counts.items():
    ok = "ok" if EXPECTED_LABEL_COUNTS.get(code) == n else "MISMATCH"
    print(f"  {code:>4} {config.HARTH_LABEL_NAMES[code]:<24} {n:>10,}  {ok}")
print("Label counts match:", counts.to_dict() == EXPECTED_LABEL_COUNTS)

print_segment_stats(harth)

# This line is only reached if the assert inside split_into_segments passed
# for every subject, so it is safe to print "passed" here.
print("\nSampling rate check: passed for all subjects (see per-file output above)")


# %% [markdown]
# ## Plot: 10 s of walking for S008 (normal) and S006 (fixed timestamps)
# If the S006 fix is right, both subjects show a similar step rhythm
# (roughly 2 steps per second).

# %%
config.PLOTS_DIR.mkdir(parents=True, exist_ok=True)
fig, axes = plt.subplots(2, 1, figsize=(10, 6), sharex=True)
for ax, subj in zip(axes, ["harth_S008", "harth_S006"]):
    # first unbroken run of walking (label 1) that is at least 10 s long
    g = first_long_run(harth[harth["subject"] == subj], label=1, min_rows=500).iloc[:500]
    ax.plot(g["t"] - g["t"].iloc[0], g["thigh_x"], label="thigh_x")
    ax.plot(g["t"] - g["t"].iloc[0], g["back_x"], label="back_x", alpha=0.7)
    ax.set_title(f"{subj}: 10 s of walking (label 1), segment {g['segment'].iloc[0]}")
    ax.set_ylabel("acceleration [g]")
    ax.legend(loc="upper right")
axes[-1].set_xlabel("time [s]")
fig.tight_layout()
fig.savefig(config.PLOTS_DIR / "01_harth_walking.png", dpi=120)
if "ipykernel" in sys.modules:
    plt.show()


# %% [markdown]
# ## Save

# %%
config.PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
out_path = config.PROCESSED_DIR / "harth.parquet"
harth.to_parquet(out_path, index=False)
print(f"\nSaved {out_path} ({out_path.stat().st_size / 1e6:.1f} MB)")
print(harth.head())
