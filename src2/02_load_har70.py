# %%
# Step 2: load HAR70+ (18 adults aged 70-95, same sensors as HARTH) into the same table.
# Output: processed/har70plus.parquet (test set only: never used for training or scaling)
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

# Problem 1: the 8 columns every file must have, in this order.
EXPECTED_COLS = ["timestamp"] + config.SENSOR_COLS + ["label"]

# Sanity checks: numbers from the raw CSV files (all 18 files together).
EXPECTED_ROWS = 2_259_597
EXPECTED_LABEL_COUNTS = {
    1: 1_079_312, 3: 66_058, 4: 4_560, 5: 4_978,
    6: 418_055, 7: 483_452, 8: 203_182,
}


# %%
# ---- Problem 1: the header has to be checked, not repaired ------------------
def check_columns(df: pd.DataFrame, file_name: str) -> pd.DataFrame:
    # Stops if a file does not have exactly the 8 expected columns (safer than guessing).
    if list(df.columns) != EXPECTED_COLS:
        raise ValueError(f"{file_name}: unexpected columns {list(df.columns)}")
    return df


# ---- Problem 2: real dates, and the time steps wobble (19/20/21 ms) ---------
def timestamps_to_elapsed(timestamps: pd.Series) -> np.ndarray:
    # Timestamp text -> seconds since the first row of the file (the date itself is ignored).
    ts = pd.to_datetime(timestamps, format="ISO8601")
    return (ts - ts.iloc[0]).dt.total_seconds().to_numpy()


def check_timestamp_jitter(elapsed: np.ndarray, file_name: str) -> None:
    # Shares of 19/20/21 ms steps (gaps left out); stops if the mean step is not 20 ms.
    step_ms = np.round(np.diff(elapsed) * 1000)
    normal = step_ms[step_ms <= config.GAP_THRESHOLD_S * 1000]
    share_19 = np.mean(normal == 19) * 100
    share_20 = np.mean(normal == 20) * 100
    share_21 = np.mean(normal == 21) * 100
    mean_step = normal.mean()
    print(f"  {file_name}: steps 19 ms {share_19:4.1f} %, 20 ms {share_20:4.1f} %, "
          f"21 ms {share_21:4.1f} %, mean {mean_step:.3f} ms")
    if abs(mean_step - 20) > 0.1:
        raise ValueError(f"{file_name}: mean step {mean_step:.3f} ms is not 20 ms")


# ---- Output: one tidy table per file ----------------------------------------
def build_tidy_table(df: pd.DataFrame, subject: str, elapsed: np.ndarray) -> pd.DataFrame:
    # subject + elapsed + label + 6 sensor columns, with small data types (int16, float32).
    out = pd.DataFrame({
        "subject": "har70_" + subject,
        "elapsed": elapsed,
        "label": df["label"].astype("int16"),
    })
    for c in config.SENSOR_COLS:
        out[c] = df[c].astype("float32")
    return out


def read_har70_file(path: Path) -> pd.DataFrame:
    # Problems 1-2 for one CSV file -> tidy table (gaps are handled afterwards in common.py).
    subject = path.stem
    df = pd.read_csv(path)
    df = check_columns(df, path.name)
    elapsed = timestamps_to_elapsed(df["timestamp"])
    check_timestamp_jitter(elapsed, path.name)
    return build_tidy_table(df, subject, elapsed)


# %%
# ---- Problem 3: holes in time -> gap-free segments (common.py) --------------
files = sorted(config.HAR70_DIR.glob("5*.csv"))
print(f"Found {len(files)} HAR70+ files")

parts = []
for f in files:
    df = read_har70_file(f)
    df = split_into_segments(df)
    n_seg = df["segment"].nunique()
    print(f"  {f.name}: {len(df):>8,} rows, {df['elapsed'].iloc[-1] / 60:6.1f} min, "
          f"{n_seg:>3} segments")
    parts.append(df)

har70 = pd.concat(parts, ignore_index=True)
har70.insert(0, "dataset", "har70plus")
# Final column order, same as harth.parquet; this also drops the helper column elapsed.
har70 = har70[["dataset", "subject", "segment", "t"] + config.SENSOR_COLS + ["label"]]


# %%
# ---- Sanity checks: rows, label counts, segments ----------------------------
print("\nShape:", har70.shape)
print(f"Row count matches ({EXPECTED_ROWS:,}):", len(har70) == EXPECTED_ROWS)
print("\nDtypes:\n", har70.dtypes.to_string())

print("\nLabel counts (original HAR70+ codes):")
counts = har70["label"].value_counts().sort_index()
for code, n in counts.items():
    ok = "ok" if EXPECTED_LABEL_COUNTS.get(code) == n else "MISMATCH"
    print(f"  {code:>4} {config.HARTH_LABEL_NAMES[code]:<12} {n:>10,}  "
          f"({n / config.SAMPLE_RATE_HZ / 60:6.1f} min)  {ok}")
print("Label counts match:", counts.to_dict() == EXPECTED_LABEL_COUNTS)

print_segment_stats(har70)
print("\nSampling rate check: passed for all subjects (see per-file output above)")


# %%
# ---- Orientation check: gravity on -x while standing, as in HARTH -----------
print("\nMean acceleration while standing, per subject (expect back_x and thigh_x near -1):")
standing = har70[har70["label"] == 6].groupby("subject")[config.SENSOR_COLS].mean()
print(standing.round(2).to_string())


# %%
# ---- Plot: 10 s of walking, younger (HARTH S008) vs older (HAR70+ 501) ------
config.PLOTS_DIR.mkdir(parents=True, exist_ok=True)
# Needs step 1's output; only S008 is read.
harth = pd.read_parquet(config.PROCESSED_DIR / "harth.parquet",
                        filters=[("subject", "==", "harth_S008")])

fig, axes = plt.subplots(2, 1, figsize=(10, 6), sharex=True, sharey=True)
for ax, (name, df) in zip(axes, [("harth_S008", harth), ("har70_501", har70)]):
    g = first_long_run(df[df["subject"] == name], label=1, min_rows=500).iloc[:500]
    ax.plot(g["t"] - g["t"].iloc[0], g["thigh_x"], label="thigh_x")
    ax.plot(g["t"] - g["t"].iloc[0], g["back_x"], label="back_x", alpha=0.7)
    ax.set_title(f"{name}: 10 s of walking (label 1), segment {g['segment'].iloc[0]}")
    ax.set_ylabel("acceleration [g]")
    ax.legend(loc="upper right")
axes[-1].set_xlabel("time [s]")
fig.tight_layout()
fig.savefig(config.PLOTS_DIR / "02_har70_vs_harth_walking.png", dpi=120)
if "ipykernel" in sys.modules:
    plt.show()


# %%
# ---- Save -------------------------------------------------------------------
config.PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
out_path = config.PROCESSED_DIR / "har70plus.parquet"
har70.to_parquet(out_path, index=False)
print(f"\nSaved {out_path} ({out_path.stat().st_size / 1e6:.1f} MB)")
print(har70.head())
