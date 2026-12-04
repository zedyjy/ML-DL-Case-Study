# %%
import numpy as np
import pandas as pd

import config


def split_into_segments(df: pd.DataFrame) -> pd.DataFrame:
    dt = np.diff(df["elapsed"].to_numpy())
    is_gap = dt > config.GAP_THRESHOLD_S

    seg_num = np.concatenate([[0], np.cumsum(is_gap)])
    df = df.copy()
    df["segment"] = [f"{s}_{n:03d}" for s, n in zip(df["subject"], seg_num)]

    row_in_seg = df.groupby("segment").cumcount()
    df["t"] = (row_in_seg / config.SAMPLE_RATE_HZ).astype("float32")

    seg_start = df.groupby("segment")["elapsed"].transform("first")
    deviation = np.abs((df["elapsed"] - seg_start) - df["t"])
    worst_ms = deviation.max() * 1000
    assert worst_ms < 5, f"{df['subject'].iloc[0]}: timing drift of {worst_ms:.1f} ms"
    print(f"    max deviation from a perfect 50 Hz grid: {worst_ms:.2f} ms")
    return df


def print_segment_stats(df: pd.DataFrame) -> None:
    seg_len = df.groupby("segment").size()
    fs = config.SAMPLE_RATE_HZ
    print(f"\nSegments total: {len(seg_len)}")
    print(f"Segment length in seconds: min {seg_len.min() / fs:.2f}, "
          f"median {seg_len.median() / fs:.1f}, max {seg_len.max() / fs:.1f}")
    too_short = (seg_len < config.WINDOW_SIZE).sum()
    print(f"Segments shorter than one window ({config.WINDOW_SIZE} samples): "
          f"{too_short} (these will simply produce no windows in step 5)")


def first_long_run(df: pd.DataFrame, label, min_rows: int) -> pd.DataFrame:
    changed = (df["label"] != df["label"].shift()) | (df["segment"] != df["segment"].shift())
    run_id = changed.cumsum()
    run_len = run_id.map(run_id.value_counts())
    first = run_id[(df["label"] == label) & (run_len >= min_rows)].iloc[0]
    return df[run_id == first]
