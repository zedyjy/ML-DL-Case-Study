# %%
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent.parent

if (PROJECT_DIR / "data").is_dir():
    DATA_DIR = PROJECT_DIR / "data"
else:
    DATA_DIR = PROJECT_DIR

HARTH_DIR = DATA_DIR / "harth"
HAR70_DIR = DATA_DIR / "har70plus"
REALWORLD_DIR = DATA_DIR / "Real world HAR"

PROCESSED_DIR = PROJECT_DIR / "processed"
PLOTS_DIR = PROCESSED_DIR / "plots"

SAMPLE_RATE_HZ = 50

WINDOW_SIZE = 128

WINDOW_OVERLAP = 0.5
WINDOW_STEP = int(WINDOW_SIZE * (1 - WINDOW_OVERLAP))

GAP_THRESHOLD_S = 0.1

N_FOLDS = 5
SPLIT_SEED = 42
TEST_FOLD = -1

SENSOR_COLS = ["back_x", "back_y", "back_z", "thigh_x", "thigh_y", "thigh_z"]

G_MS2 = 9.80665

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

REALWORLD_ACTIVITIES = [
    "walking", "running", "sitting", "standing", "lying",
    "climbingup", "climbingdown", "jumping",
]

CLASSES = ["walking", "stairs_up", "stairs_down", "standing", "sitting", "lying",
           "shuffling"]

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
LABEL_MAP_HAR70 = LABEL_MAP_HARTH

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
