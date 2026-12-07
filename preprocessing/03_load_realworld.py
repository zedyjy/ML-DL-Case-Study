# %%
# Step 3: load RealWorld HAR (thigh + waist phones) into the same table as HARTH.
# Output: processed/realworld.parquet and processed/realworld_recording_log.csv
import re
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import correlate, correlation_lags
import matplotlib

if "ipykernel" not in sys.modules:
    matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config
from common import print_segment_stats

FILE_PATTERN = re.compile(r"acc_([a-z]+)(?:_(\d))?_(thigh|waist)\.csv")
POSITIONS = ("thigh", "waist")
FS = config.SAMPLE_RATE_HZ
GRID_DT = 1.0 / FS

# Activities with the body upright (their mean acceleration points "down") and with footsteps.
UPRIGHT = {"standing", "walking", "running", "climbingup", "climbingdown", "jumping"}
DYNAMIC = {"walking", "running", "climbingup", "climbingdown", "jumping"}
SITTING_LYING = ("sitting", "lying")

# Problem 3: a permanent timestamp jump > 1 s (median over 10 s) is a real dropout.
CLOCK_STEP_MIN_S = 1.0
CLOCK_STEP_WIN = 500

# Problem 4: search window for the thigh/waist clock offset.
MAX_SYNC_LAG_S = 15.0

# Problem 6: edge trimming, checked in 2 s pieces.
EDGE_PIECE = 2 * FS
UPRIGHT_MAX_DEG = 25.0
STILL_MAX_SD_G = 0.05
STILL_REL_SD = 0.25
TRIM_MARGIN_S = 2.0
MAX_TRIM_S = 60.0

# Problem 7: hand-checked intervals to remove, in RECORDING time (seconds from the
# first sample of the shared grid, before trimming; = parquet t + trim_start_s).
MANUAL_EXCLUSIONS = {
    # s08 stairs up (checked 02.12.2026): ~6 min of standing still labelled stairs_up
    # (|a| std 0.002-0.012 g vs 0.30-0.36 g while climbing, no step rhythm).
    ("s08", "climbingup", "1"): [(506.0, 886.0)],
}


# %%
# ---- Problem 1: separate CSV files for thigh and waist ----------------------
def parse_filename(name: str):
    # "acc_climbingup_2_thigh.csv" -> ("climbingup", "2", "thigh"); no number means recording "1".
    activity, rec, pos = FILE_PATTERN.match(name).groups()
    return activity, rec or "1", pos


def find_recordings(subj_dir: Path) -> dict:
    # Groups the files of one participant: (activity, rec) -> {"thigh": path, "waist": path}.
    recordings = {}
    for f in sorted(subj_dir.glob("acc_*.csv")):
        activity, rec, pos = parse_filename(f.name)
        recordings.setdefault((activity, rec), {})[pos] = f
    return recordings


def complete_pairs(recordings: dict, subj: str) -> dict:
    # Keeps only recordings that have both phones; a recording with a missing file is skipped.
    pairs = {}
    for key, files in sorted(recordings.items()):
        if len(files) < 2:
            print(f"  {subj} {key[0]}_{key[1]}: missing {set(POSITIONS) - files.keys()} -> skipped")
            continue
        pairs[key] = files
    return pairs


# %%
# ---- Problem 2: m/s² instead of g, and bursty Android timestamps ------------
def read_raw_file(path: Path):
    # Reads one phone file: timestamps in seconds and acceleration in m/s².
    df = pd.read_csv(path)
    return df["attr_time"].to_numpy() / 1000.0, df[["attr_x", "attr_y", "attr_z"]].to_numpy()


def to_g(acc_ms2: np.ndarray) -> np.ndarray:
    # Converts m/s² to g, the unit HARTH uses.
    return acc_ms2 / config.G_MS2


def fit_clock(t_raw: np.ndarray) -> np.ndarray:
    # Replaces the bursty timestamps by a straight line: time = a + b * sample index.
    i = np.arange(len(t_raw))
    slope, intercept = np.polyfit(i, t_raw, 1)
    return intercept + slope * i


# %%
# ---- Problem 3: real dropouts (holes in time) -------------------------------
def find_clock_steps(t_raw: np.ndarray) -> list:
    # Sample indices where the timestamp residual jumps permanently (real dropout, not buffering).
    resid = t_raw - fit_clock(t_raw)
    win = CLOCK_STEP_WIN
    rolling_median = pd.Series(resid).rolling(win, center=True, min_periods=win // 2).median().to_numpy()
    jump = rolling_median[win:] - rolling_median[:-win]
    flagged = np.where(np.abs(jump) > CLOCK_STEP_MIN_S)[0]
    if len(flagged) == 0:
        return []
    groups = np.split(flagged, np.where(np.diff(flagged) > 1)[0] + 1)
    return [int(g[np.argmax(np.abs(jump[g]))] + win // 2) for g in groups]


def split_at_dropouts(t_raw: np.ndarray, acc: np.ndarray, cuts: list) -> list:
    # Splits a file at the dropouts, drops 250 samples on each side, repairs each piece's clock.
    bounds = [0] + cuts + [len(t_raw)]
    margin = CLOCK_STEP_WIN // 2
    pieces = []
    for k, (a, b) in enumerate(zip(bounds[:-1], bounds[1:])):
        if k > 0:
            a += margin
        if k < len(bounds) - 2:
            b -= margin
        if b - a < config.WINDOW_SIZE:
            continue
        pieces.append((fit_clock(t_raw[a:b]), acc[a:b]))
    return pieces


def load_phone(path: Path) -> list:
    # Problems 2 + 3 for one file: read, convert to g, split at dropouts -> [(t, acc), ...].
    t_raw, acc_ms2 = read_raw_file(path)
    cuts = find_clock_steps(t_raw)
    if cuts:
        print(f"    {path.parent.name}/{path.name}: real dropout(s) at sample {cuts}, splitting")
    return split_at_dropouts(t_raw, to_g(acc_ms2), cuts)


# %%
# ---- Problem 4: different timelines and phone clocks ------------------------
def interpolate_onto_grid(pieces: list, grid: np.ndarray) -> np.ndarray:
    # Linear interpolation of x, y, z onto the 50 Hz grid; NaN where the phone has no data.
    out = np.full((len(grid), 3), np.nan, dtype=np.float32)
    for t, acc in pieces:
        inside = (grid >= t[0]) & (grid <= t[-1])
        for ax in range(3):
            out[inside, ax] = np.interp(grid[inside], t, acc[:, ax])
    return out


def combine_on_grid(thigh_pieces: list, waist_pieces: list, waist_offset_s: float = 0.0):
    # Both phones on one shared 50 Hz grid (waist clock shifted); valid = both phones have data.
    waist_pieces = [(t + waist_offset_s, acc) for t, acc in waist_pieces]
    t0 = max(thigh_pieces[0][0][0], waist_pieces[0][0][0])
    t1 = min(thigh_pieces[-1][0][-1], waist_pieces[-1][0][-1])
    grid = np.arange(t0, t1, GRID_DT)
    thigh = interpolate_onto_grid(thigh_pieces, grid)
    waist = interpolate_onto_grid(waist_pieces, grid)
    valid = ~np.isnan(thigh).any(axis=1) & ~np.isnan(waist).any(axis=1)
    return grid, thigh, waist, valid


def best_lag(a: np.ndarray, b: np.ndarray) -> int:
    # Shift (in samples) at which signal a best matches signal b (cross-correlation).
    corr = correlate(a, b, mode="full", method="fft")
    lags = correlation_lags(len(a), len(b), mode="full")
    keep = np.abs(lags) <= int(MAX_SYNC_LAG_S / GRID_DT)
    return lags[keep][np.argmax(corr[keep])]


def sync_lag_seconds(thigh: np.ndarray, waist: np.ndarray):
    # Clock offset from matching the footsteps (|a|) of both phones, plus its spread over 4 quarters.
    a = np.nan_to_num(np.linalg.norm(thigh, axis=1)); a -= a.mean()
    b = np.nan_to_num(np.linalg.norm(waist, axis=1)); b -= b.mean()
    lag = best_lag(a, b) * GRID_DT
    n = len(a)
    quarters = [best_lag(a[q * n // 4:(q + 1) * n // 4], b[q * n // 4:(q + 1) * n // 4]) * GRID_DT
                for q in range(4)]
    return lag, max(quarters) - min(quarters)


def measure_lags(loaded: dict):
    # Lag + spread for every moving recording; static recordings later get the participant's median.
    lags, spreads = {}, {}
    for (activity, rec), (thigh_pieces, waist_pieces) in loaded.items():
        if activity in DYNAMIC:
            _, thigh, waist, _ = combine_on_grid(thigh_pieces, waist_pieces)
            lags[(activity, rec)], spreads[(activity, rec)] = sync_lag_seconds(thigh, waist)
    return lags, spreads, float(np.median(list(lags.values())))


# %%
# ---- Problem 5: different phone orientations --------------------------------
def rotation_to_minus_x(g: np.ndarray) -> np.ndarray:
    # Rodrigues formula: the smallest rotation that turns direction g into (-1, 0, 0).
    g = g / np.linalg.norm(g)
    target = np.array([-1.0, 0.0, 0.0])
    v = np.cross(g, target)
    s = np.linalg.norm(v)
    c = float(np.dot(g, target))
    if s < 1e-8:
        return np.eye(3) if c > 0 else np.diag([-1.0, -1.0, 1.0])
    vx = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    return np.eye(3) + vx + vx @ vx * ((1 - c) / s**2)


def standing_rotations(pairs: dict) -> dict:
    # Rotation per phone from the participant's standing recording; reused for sitting and lying.
    standing_key = next(k for k in pairs if k[0] == "standing")
    rotations = {}
    for pos in POSITIONS:
        pieces = load_phone(pairs[standing_key][pos])
        mean_g = np.concatenate([acc for _, acc in pieces]).mean(axis=0)
        rotations[pos] = rotation_to_minus_x(mean_g)
    return rotations


def choose_rotation(data: np.ndarray, activity: str, pos: str, standing_rot: dict) -> np.ndarray:
    # Upright activities use their own mean as "down"; sitting and lying use the standing rotation.
    if activity in UPRIGHT:
        return rotation_to_minus_x(np.nanmean(data, axis=0))
    return standing_rot[pos]


def apply_rotation(data: np.ndarray, R: np.ndarray) -> np.ndarray:
    # Rotates every valid sample; NaN rows (dropouts) are left as they are.
    ok = ~np.isnan(data).any(axis=1)
    with np.errstate(all="ignore"):   # spurious matmul warnings on Apple silicon
        data[ok] = (data[ok].astype(np.float64) @ R.T).astype(np.float32)
    return data


def fix_upside_down_waist(data: np.ndarray, subj: str, activity: str, rec: str) -> np.ndarray:
    # A sitting waist must still read "down" on -x; +x means the phone was turned over -> flip x, y.
    if activity == "sitting" and np.nanmean(data[:, 0]) > 0.3:
        print(f"    {subj} {activity}_{rec} waist: upside down vs standing, flipping")
        data[:, :2] *= -1
    return data


def align_axes(thigh, waist, subj, activity, rec, standing_rot):
    # Both phones rotated so that gravity while upright is on -x, like HARTH.
    thigh = apply_rotation(thigh, choose_rotation(thigh, activity, "thigh", standing_rot))
    waist = apply_rotation(waist, choose_rotation(waist, activity, "waist", standing_rot))
    waist = fix_upside_down_waist(waist, subj, activity, rec)
    return thigh, waist


# %%
# ---- Problem 6: wrong labels at the start and end of a recording ------------
def split_into_pieces(thigh: np.ndarray) -> np.ndarray:
    # Cuts the thigh signal into 2 s pieces, shape (n_pieces, 100, 3); leftover samples are ignored.
    n = len(thigh) // EDGE_PIECE
    return thigh[: n * EDGE_PIECE].reshape(n, EDGE_PIECE, 3)


def upright_pieces(pieces: np.ndarray) -> np.ndarray:
    # Sitting/lying files: True where the thigh is within 25° of "down", i.e. still standing.
    with np.errstate(all="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        mean = np.nanmean(pieces, axis=1)
        cos = -mean[:, 0] / np.linalg.norm(mean, axis=1)
    return cos > np.cos(np.radians(UPRIGHT_MAX_DEG))


def still_pieces(pieces: np.ndarray) -> np.ndarray:
    # Moving activities: True where |a| barely changes, i.e. the person stands still.
    with np.errstate(all="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        sd = np.nanstd(np.linalg.norm(pieces, axis=2), axis=1)
        limit = max(STILL_MAX_SD_G, STILL_REL_SD * np.nanmedian(sd))
    return sd < limit


def count_edge_pieces(inactive: np.ndarray) -> int:
    # Inactive pieces before the activity starts (= the first two active pieces in a row).
    active = ~inactive
    two_in_a_row = active[:-1] & active[1:]
    return int(np.argmax(two_in_a_row)) if two_in_a_row.any() else len(active)


def edge_lengths(thigh: np.ndarray, activity: str):
    # Samples to cut at the start and the end (edge pieces + 2 s margin); standing is never cut.
    if activity in SITTING_LYING:
        detector = upright_pieces
    elif activity in DYNAMIC:
        detector = still_pieces
    else:
        return 0, 0
    margin = int(TRIM_MARGIN_S * FS)
    cuts = []
    for signal in (thigh, thigh[::-1]):   # reversed, so the end pieces line up with the last sample
        k = count_edge_pieces(detector(split_into_pieces(signal)))
        cuts.append(k * EDGE_PIECE + margin if k > 0 else 0)
    return cuts[0], cuts[1]


def apply_trim(valid: np.ndarray, cut_start: int, cut_end: int, name: str) -> np.ndarray:
    # Marks the trimmed edges as invalid and warns about unusually long edges.
    for cut, where in ((cut_start, "start"), (cut_end, "end")):
        if cut > MAX_TRIM_S * FS:
            print(f"    {name}: {cut / FS:.0f} s still at the {where} - check this recording")
    valid[:cut_start] = False
    valid[len(valid) - cut_end:] = False
    return valid


# %%
# ---- Problem 7: hand-checked inactive periods inside a recording -----------
def apply_exclusions(valid: np.ndarray, grid: np.ndarray, key: tuple) -> int:
    # Marks MANUAL_EXCLUSIONS invalid for both phones (raw CSVs untouched); returns samples removed.
    rec_time = grid - grid[0]
    n_excluded = 0
    for a, b in MANUAL_EXCLUSIONS.get(key, []):
        drop = (rec_time >= a) & (rec_time < b)
        n_excluded += int((drop & valid).sum())
        valid[drop] = False
        print(f"    {key[0]} {key[1]}_{key[2]}: excluded {a:.0f}-{b:.0f} s (recording time) by hand")
    return n_excluded


# %%
# ---- Output: continuous segments in the HARTH table format ------------------
def build_segments(thigh, waist, valid, subj, activity, rec) -> list:
    # One table per continuous run of valid samples (at least one window long); t restarts at 0.
    change = np.diff(valid.astype(int), prepend=0)
    run_id = np.cumsum(change == 1)
    segments = []
    for r in np.unique(run_id[valid]):
        idx = np.where((run_id == r) & valid)[0]
        if len(idx) < config.WINDOW_SIZE:
            continue
        segments.append(pd.DataFrame({
            "dataset": "realworld",
            "subject": f"rw_{subj}",
            "segment": f"rw_{subj}_{activity}{rec}_{r:02d}",
            "t": (np.arange(len(idx)) * GRID_DT).astype("float32"),
            "back_x": waist[idx, 0], "back_y": waist[idx, 1], "back_z": waist[idx, 2],
            "thigh_x": thigh[idx, 0], "thigh_y": thigh[idx, 1], "thigh_z": thigh[idx, 2],
            "label": activity,
        }))
    return segments


def log_row(subj, activity, rec, n_rows, lag, spread, cut_start, cut_end, n_excluded, thigh, waist) -> dict:
    # One line of the recording log: size, sync, trimming, exclusions, mean orientation.
    return dict(subject=subj, activity=activity, rec=rec, rows=n_rows,
                minutes=round(n_rows / FS / 60, 1),
                sync_lag_s=round(lag, 2), lag_spread_s=spread,
                trim_start_s=cut_start / FS, trim_end_s=cut_end / FS, excluded_s=n_excluded / FS,
                **{f"thigh_{c}": v for c, v in zip("xyz", np.nanmean(thigh, axis=0).round(2))},
                **{f"waist_{c}": v for c, v in zip("xyz", np.nanmean(waist, axis=0).round(2))})


# %%
# ---- All problems together, per recording and per participant --------------
def process_recording(key, thigh_pieces, waist_pieces, lag, spread, subj, standing_rot):
    # Problems 4-7 for one recording -> (list of segment tables, log row).
    activity, rec = key
    grid, thigh, waist, valid = combine_on_grid(thigh_pieces, waist_pieces, lag)
    thigh, waist = align_axes(thigh, waist, subj, activity, rec, standing_rot)
    cut_start, cut_end = edge_lengths(thigh, activity)
    valid = apply_trim(valid, cut_start, cut_end, f"{subj} {activity}_{rec}")
    n_excluded = apply_exclusions(valid, grid, (subj, activity, rec))
    segments = build_segments(thigh, waist, valid, subj, activity, rec)
    n_rows = sum(len(s) for s in segments)
    row = log_row(subj, activity, rec, n_rows, lag, spread, cut_start, cut_end, n_excluded, thigh, waist)
    return segments, row


def process_subject(subj_dir: Path):
    # Pass 1 loads both phones and measures the clock offsets; pass 2 builds the clean segments.
    subj = subj_dir.name
    pairs = complete_pairs(find_recordings(subj_dir), subj)
    standing_rot = standing_rotations(pairs)
    loaded = {key: (load_phone(files["thigh"]), load_phone(files["waist"])) for key, files in pairs.items()}
    lags, spreads, median_lag = measure_lags(loaded)

    parts, rows = [], []
    for key, (thigh_pieces, waist_pieces) in loaded.items():
        segments, row = process_recording(key, thigh_pieces, waist_pieces, lags.get(key, median_lag),
                                          spreads.get(key, np.nan), subj, standing_rot)
        parts += segments
        rows.append(row)
    print(f"  {subj}: {len(pairs)} recordings")
    return parts, rows


# %%
subjects = sorted(p for p in config.REALWORLD_DIR.glob("s*") if p.is_dir())
print(f"Found {len(subjects)} RealWorld subjects")

parts, rows = [], []
for subj_dir in subjects:
    p, r = process_subject(subj_dir)
    parts += p
    rows += r

rw = pd.concat(parts, ignore_index=True)
for c in config.SENSOR_COLS:
    rw[c] = rw[c].astype("float32")
log = pd.DataFrame(rows)


# %%
# ---- Sanity checks -----------------------------------------------------------
def print_overview(rw: pd.DataFrame, log: pd.DataFrame) -> None:
    # Size of the table and minutes per activity.
    print("\nShape:", rw.shape)
    print("Subjects:", rw["subject"].nunique(), " recordings:", len(log))
    print("\nMinutes per activity:")
    print((rw.groupby("label").size() / FS / 60).round(1).to_string())
    print_segment_stats(rw)


def print_sync_report(log: pd.DataFrame) -> None:
    # Clock offset per moving recording, and recordings whose offset is uncertain (spread > 1 s).
    pd.set_option("display.width", 200)
    print("\nWaist clock shift applied (s), per moving recording:")
    print(log.pivot_table(index="subject", columns="activity", values="sync_lag_s", aggfunc="first")
          .drop(columns=["standing", "sitting", "lying"]).round(2).to_string())
    print("\nQuarter-to-quarter spread of that shift (s):")
    print(log.pivot_table(index="subject", columns="activity", values="lag_spread_s", aggfunc="first")
          .round(2).to_string())
    unreliable = log[log["lag_spread_s"] > 1.0]
    print(f"\nRecordings with spread > 1 s: {len(unreliable)}")
    if len(unreliable):
        print(unreliable[["subject", "activity", "rec", "sync_lag_s", "lag_spread_s"]].to_string(index=False))


def print_trim_report(log: pd.DataFrame) -> None:
    # Seconds removed at the edges (problem 6) per recording, and minutes per activity.
    log["trim_s"] = log["trim_start_s"] + log["trim_end_s"]
    print("\nSeconds trimmed per recording (start + end):")
    print(log.pivot_table(index="subject", columns="activity", values="trim_s", aggfunc="sum")
          .drop(columns=["standing"]).round(0).to_string())
    print("\nMinutes trimmed per activity:")
    print((log.groupby("activity")["trim_s"].sum() / 60).round(1).to_string())


def print_orientation_report(log: pd.DataFrame) -> None:
    # Mean acceleration after alignment: upright activities should read about -1 g on x.
    print("\nMean acceleration after alignment (g), per recording:")
    cols = ["subject", "activity", "rec", "thigh_x", "thigh_y", "thigh_z", "waist_x", "waist_y", "waist_z"]
    print(log[cols].to_string(index=False))


print_overview(rw, log)
print_sync_report(log)
print_trim_report(log)
print_orientation_report(log)


# %%
# ---- Save first, then the plot (a missing HARTH file cannot cost us the table) --
def save_outputs(rw: pd.DataFrame, log: pd.DataFrame) -> None:
    # Writes the table and the recording log to processed/.
    config.PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    out_path = config.PROCESSED_DIR / "realworld.parquet"
    rw.to_parquet(out_path, index=False)
    log.to_csv(config.PROCESSED_DIR / "realworld_recording_log.csv", index=False)
    print(f"\nSaved {out_path} ({out_path.stat().st_size / 1e6:.1f} MB)")
    print("Saved per-recording log to processed/realworld_recording_log.csv")
    print(rw.head())


def plot_vs_harth(rw: pd.DataFrame) -> None:
    # RealWorld walking next to HARTH walking (footsteps should line up); skipped without harth.parquet.
    harth_path = config.PROCESSED_DIR / "harth.parquet"
    if not harth_path.exists():
        print("\nharth.parquet not found (run 01_load_harth.py first) - comparison plot skipped")
        return
    config.PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    harth = pd.read_parquet(harth_path, filters=[("subject", "==", "harth_S008")])
    fig, axes = plt.subplots(2, 1, figsize=(10, 6), sharex=True, sharey=True)
    g = rw[rw["segment"].str.startswith("rw_s01_walking1")].iloc[5000:5500]
    h = harth[harth["label"] == 1].iloc[20000:20500]
    t = np.arange(500) / FS
    for ax, d, name in [(axes[0], g, "RealWorld s01 walking (aligned + synchronised)"),
                        (axes[1], h, "HARTH S008 walking")]:
        ax.plot(t, d["thigh_x"].to_numpy(), label="thigh_x")
        ax.plot(t, d["back_x"].to_numpy(), label="back_x / waist_x", alpha=0.7)
        ax.set_title(name); ax.set_ylabel("acceleration [g]"); ax.legend(loc="upper right")
    axes[-1].set_xlabel("time [s]")
    fig.tight_layout()
    fig.savefig(config.PLOTS_DIR / "03_realworld_vs_harth_walking.png", dpi=120)
    if "ipykernel" in sys.modules:
        plt.show()


save_outputs(rw, log)
plot_vs_harth(rw)
