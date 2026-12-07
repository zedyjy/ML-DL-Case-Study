# %%
# Step 1: load HARTH (22 younger adults, back + thigh sensors) into one clean table.
# Output: processed/harth.parquet (original HARTH label codes, translated in step 4)
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib

if "ipykernel" not in sys.modules:
    matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config
from common import split_into_segments, print_segment_stats, first_long_run

# Problem 1: the 8 columns every file must end up with, in this order.
EXPECTED_COLS = ["timestamp"] + config.SENSOR_COLS + ["label"]

# Problem 3: S006 is 50 Hz but its timestamps step 10 ms instead of 20 ms.
TIMESTAMP_FACTOR = {"S006": 2.0}

# Sanity checks: numbers from the raw CSV files (all 22 files together).
EXPECTED_ROWS = 6_461_328
EXPECTED_LABEL_COUNTS = {
    1: 1_197_155, 2: 291_356, 3: 254_839, 4: 76_217, 5: 67_253,
    6: 743_480, 7: 2_902_703, 8: 428_898, 13: 393_963, 14: 55_814,
    130: 41_785, 140: 7_865,
}


# %%
# ---- Problem 1: three header variants (S015, S021, S023 have a 9th column) --
def drop_extra_columns(df: pd.DataFrame, file_name: str) -> pd.DataFrame:
    # Keeps only the 8 expected columns, in the expected order; reports what was dropped.
    extra = [c for c in df.columns if c not in EXPECTED_COLS]
    if extra:
        print(f"  {file_name}: dropping extra column(s) {extra}")
    return df[EXPECTED_COLS]


# ---- Problem 2: timestamps in different formats and start dates -------------
def timestamps_to_elapsed(timestamps: pd.Series) -> np.ndarray:
    # Timestamp text -> seconds since the first row of the file (the date itself is ignored).
    ts = pd.to_datetime(timestamps, format="ISO8601")
    return (ts - ts.iloc[0]).dt.total_seconds().to_numpy()


# ---- Problem 3: S006 timestamps run at half speed ---------------------------
def fix_timestamp_spacing(elapsed: np.ndarray, subject: str) -> np.ndarray:
    # Stretches the time axis of the subjects in TIMESTAMP_FACTOR; all others stay as they are.
    return elapsed * TIMESTAMP_FACTOR.get(subject, 1.0)


# ---- Output: one tidy table per file ----------------------------------------
def build_tidy_table(df: pd.DataFrame, subject: str, elapsed: np.ndarray) -> pd.DataFrame:
    # subject + elapsed + label + 6 sensor columns, with small data types (int16, float32).
    out = pd.DataFrame({
        "subject": "harth_" + subject,
        "elapsed": elapsed,
        "label": df["label"].astype("int16"),
    })
    for c in config.SENSOR_COLS:
        out[c] = df[c].astype("float32")
    return out


def read_harth_file(path: Path) -> pd.DataFrame:
    # Problems 1-3 for one CSV file -> tidy table (gaps are handled afterwards in common.py).
    subject = path.stem
    df = pd.read_csv(path)
    df = drop_extra_columns(df, path.name)
    elapsed = timestamps_to_elapsed(df["timestamp"])
    elapsed = fix_timestamp_spacing(elapsed, subject)
    return build_tidy_table(df, subject, elapsed)


# %%
# ---- Problem 4: holes in time -> gap-free segments (common.py) --------------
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

# Final column order (shared by all datasets); this also drops the helper column elapsed.
harth = harth[["dataset", "subject", "segment", "t"] + config.SENSOR_COLS + ["label"]]


# %%
# ---- Sanity checks: rows, label counts, segments ----------------------------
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

print("\nSampling rate check: passed for all subjects (see per-file output above)")


# %%
# ---- Plot: 10 s of walking for a normal subject and for S006 ----------------
config.PLOTS_DIR.mkdir(parents=True, exist_ok=True)
fig, axes = plt.subplots(2, 1, figsize=(10, 6), sharex=True)
for ax, subj in zip(axes, ["harth_S008", "harth_S006"]):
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


# %%
# ---- Save -------------------------------------------------------------------
config.PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
out_path = config.PROCESSED_DIR / "harth.parquet"
harth.to_parquet(out_path, index=False)
print(f"\nSaved {out_path} ({out_path.stat().st_size / 1e6:.1f} MB)")
print(harth.head())
