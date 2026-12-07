# %%
# Settings shared by all data-preparation steps (1-5); model settings live in each model's folder.
from pathlib import Path

# ---- Folders ----------------------------------------------------------------
# Repo layout:  data/ (raw, read-only)   preprocessing/ (this file, steps 01-06)   <model>/ folders
# Project root = the folder above preprocessing/, so the folder name never appears in the code.
PREPROCESSING_DIR = Path(__file__).resolve().parent
PROJECT_DIR = PREPROCESSING_DIR.parent

# The team repo keeps the datasets in data/, a local copy may keep them in the project folder.
if (PROJECT_DIR / "data").is_dir():
    DATA_DIR = PROJECT_DIR / "data"
else:
    DATA_DIR = PROJECT_DIR

# Raw datasets: read-only, nothing is ever written here.
HARTH_DIR = DATA_DIR / "harth"
HAR70_DIR = DATA_DIR / "har70plus"
REALWORLD_DIR = DATA_DIR / "Real world HAR"

# Everything we produce (Parquet tables, windows, plots) goes here; git-ignored.
# Every model folder reads its input from here, so all models use the same windows.
PROCESSED_DIR = PREPROCESSING_DIR / "processed"
PLOTS_DIR = PROCESSED_DIR / "plots"

# ---- Signal and windows -----------------------------------------------------
# All three datasets are (about) 50 Hz: one row every 0.02 s.
SAMPLE_RATE_HZ = 50

# One window = 128 rows = 2.56 s (one or two full walking steps).
WINDOW_SIZE = 128

# Neighbouring windows share 50 %, so a new window starts every 64 rows.
WINDOW_OVERLAP = 0.5
WINDOW_STEP = int(WINDOW_SIZE * (1 - WINDOW_OVERLAP))

# A step > 0.1 s between rows is a gap: 5x the normal 20 ms, so 19/21 ms jitter is never a gap.
GAP_THRESHOLD_S = 0.1

# ---- Subject split ----------------------------------------------------------
# 5 folds over the 37 training people (by person, not by window); fixed seed for the team;
# every HAR70+ window gets fold -1 (test only).
N_FOLDS = 5
SPLIT_SEED = 42
TEST_FOLD = -1

# ---- Columns and units ------------------------------------------------------
# The 6 sensor columns, always in this order.
SENSOR_COLS = ["back_x", "back_y", "back_z", "thigh_x", "thigh_y", "thigh_z"]

# 1 g in m/s²: RealWorld is divided by this to match HARTH and HAR70+.
G_MS2 = 9.80665

# ---- Original labels --------------------------------------------------------
# HARTH and HAR70+ code book (HAR70+ only uses 1, 3, 4, 5, 6, 7, 8).
HARTH_LABEL_NAMES = {
    1: "walking",
    2: "running",
    3: "shuffling",
    4: "stairs_up",
    5: "stairs_down",
    6: "standing",
    7: "sitting",
    8: "lying",
    13: "cycling_sit",
    14: "cycling_stand",
    130: "cycling_sit_inactive",
    140: "cycling_stand_inactive",
}

# RealWorld has no label column: the activity is part of the file name.
REALWORLD_ACTIVITIES = [
    "walking", "running", "sitting", "standing", "lying",
    "climbingup", "climbingdown", "jumping",
]

# ---- Common label set (7 classes, used from step 4 on) ----------------------
# Position in the list = class number (0 = walking ... 6 = shuffling); never reorder it.
# shuffling was added at the end on 22 Nov 2026, so 0-5 kept their meaning.
CLASSES = ["walking", "stairs_up", "stairs_down", "standing", "sitting", "lying",
           "shuffling"]

# Original code -> class name; None = drop the row in step 4 (running, cycling: not in HAR70+).
LABEL_MAP_HARTH = {
    1: "walking",
    2: None,
    3: "shuffling",
    4: "stairs_up",
    5: "stairs_down",
    6: "standing",
    7: "sitting",
    8: "lying",
    13: None, 14: None, 130: None, 140: None,
}
# HAR70+ uses the same codes as HARTH (same dictionary, not a copy).
LABEL_MAP_HAR70 = LABEL_MAP_HARTH

# File-name activity -> class name; running and jumping are dropped, RealWorld has no shuffling.
LABEL_MAP_REALWORLD = {
    "walking": "walking",
    "climbingup": "stairs_up",
    "climbingdown": "stairs_down",
    "standing": "standing",
    "sitting": "sitting",
    "lying": "lying",
    "running": None,
    "jumping": None,
}
