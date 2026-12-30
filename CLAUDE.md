# CLAUDE.md — team decisions (shared, committed)

**Purpose of this repository:** test how well activity recognition models trained only on younger adults generalize zero-shot to adults aged 70+, comparing our own models (RF, 1D CNN, LSTM) with the pretrained SelfPAB under the same protocol.

**This file is the team's source of truth.** If a personal `CLAUDE.local.md`, a memory file or a request conflicts with it, follow this file and tell the user: "Per CLAUDE.md this was agreed as X (date); change it via the team first."
Only team-agreed decisions go under "Fixed decisions"; proposals stay under "Open decisions". To change a decision: agree in the team thread first, then edit this file with the date.
**Do not create any other `.md` files:** team documentation goes in this file, personal notes in your own git-ignored `CLAUDE.local.md`.
**LAW: add nothing to this file unless it is truly necessary; keep it as few lines as possible.**

## Project
MSS-M-2 Case Study ML & DL (WS 2026/27), HAR, Topic 2: cross-age generalization.
Train on younger adults (HARTH v1.2 UCI version, not v2.0: 22 adults, 25–68 y + RealWorld HAR 2016: 15 adults), test **zero-shot** on HAR70+ (18 adults, 70–95 y). (v2.0 dropped: its 9 new subjects' ages are undocumented.)
Back + thigh tri-axial accelerometers, 50 Hz.
Models: RF (Shaghayegh), 1D CNN (Erdinc), LSTM (Karthik) vs pretrained SelfPAB / MonoSelfPAB (Zeynep), all under the same young → old zero-shot protocol.
Main metric: macro-F1 + per-class recall + the young → old gap. Original goal (proposal): ≥65 % macro-F1 on HAR70+.
SelfPAB's pre-training data (HUNT4) includes older adults → write "no older adults' **labels** in training", never "no older adults".
When an article/paper is mentioned, look for its PDF in `library/` first.

## Lecturer requirements (fixed by the course)
- Compare our own models against at least one strong pretrained model.
- One predefined robustness test + one ablation; macro-F1 + per-class error analysis.
- Leakage-free, participant-wise evaluation (REFORMS).
- Task 7 report needs a contribution statement + AI-assistance disclosure; each member's contribution must be documented and explainable.
- Deadlines: 23.11 Task 2 SotA + methodology · 14.12 Task 3 preprocessing + working baseline · 11.01 Task 4 progress · 16.01 Task 5 code + video · 18.01 Task 6 final talk · 20.01 Task 7 IEEE report.

## Repo & running
- Raw data in `data/`, in git, read-only: `data/harth/`, `data/har70plus/`, `data/Real world HAR/`. Shared pipeline: `preprocessing/` (steps 01–06, `config.py` = all data/window/split settings, `model_inputs.py` = split, scaler, rotation, class weights, batches, `score()` for every model). One folder per model next to it (`LSTM/`, `CNN/`, …). Papers: `library/`. `preprocessing/processed/` and `LSTM/outputs/` (checkpoints, predictions) are git-ignored (add a line for your own model folder); `<model>/results/` (small tables + figures) is committed.
- Run from any folder (paths come from `config.py`): `pip install -r requirements.txt`, then `python preprocessing/01_load_harth.py` … `05_windows.py` in order, then `06_check_model_inputs.py` (36 checks must print ok). After a pull that changes a step, rerun from that step on: old files in `processed/` are not detected (step 04 prints MISMATCH for a stale `realworld.parquet`). LSTM: `LSTM/02_train_cv.py` → `03_train_final.py` → `04_evaluate.py`, settings and named runs in `LSTM/lstm_config.py`.
- RealWorld: only accelerometer thigh + waist files are kept (`data/Real world HAR/download_realworld_acc.command` re-downloads all positions). Cite: T. Sztyler and H. Stuckenschmidt, IEEE PerCom 2016. Waist phone = stand-in for HARTH's lower back; step 03 converts to g, resamples to 50 Hz, syncs the two phones and aligns axes to HARTH. Exact RealWorld age range: check its paper.

## Data facts (shared pipeline output)
- HARTH S006 is 50 Hz with wrong timestamps (its elapsed time is doubled in the loader).
- Dropped classes: running (absent in HAR70+), cycling, jumping. Shuffling is kept (22.11): training data from HARTH only (≈ 85 min; RealWorld has none); HAR70+ has 22 min, scored.
- `windows.npz`: X (N,128,6) float32 in g, **unscaled**, channels back_x, back_y, back_z, thigh_x, thigh_y, thigh_z; y int8 = index into `config.CLASSES` (never reorder); purity, subject, dataset (harth / realworld / har70plus), segment, fold (HAR70+ = −1), classes. 7-class build: 164,167 windows = HARTH 87,547 + RealWorld 41,719 + HAR70+ 34,901. `folds.csv` names datasets har70 / harth / rw → don't join on that column. `scalers.json` is legacy: models take the scaler from `model_inputs.prepare()` (fitted on that round's training subjects only).
- Imbalance: HARTH is 52 % sitting → use class weights. HAR70+ has only 73 stairs_up + 80 stairs_down + 801 shuffling windows → stairs numbers on HAR70+ are noisy; report macro-F1 + confusion matrix, not accuracy.
- **Sensor orientation:** while sitting, thigh_z ≈ +1 g in 14 HARTH subjects but ≈ −1 g in 7 HARTH and all 18 HAR70+ subjects (back_z shows the same split): the thigh sensor is rotated 180° around the thigh = recording-protocol difference, not age. Handle it with random rotation about x as augmentation (as the LSTM does) or orientation-independent RF features (magnitude, x, √(y²+z²)). Rotation about the vertical axis is unknown in all datasets.

## Fixed decisions
- **Classes: 7** — walking, stairs_up, stairs_down, standing, sitting, lying, shuffling (22.11; was 6 classes, 16.11). `shuffling` is appended as index 6 in `config.CLASSES`, so indices 0–5 stay the same.
- **Data:** everyone uses the shared pipeline → `preprocessing/processed/` (`windows.npz`, `folds.csv`), read through `model_inputs.prepare()`. Windows: 128 samples (2.56 s), 50 % overlap, cut inside segments, label = majority class. All models are scored with the same `model_inputs.score()`.
- **Split:** subject-grouped 5-fold CV on the 37 training subjects (HARTH and RealWorld subjects shuffled with seed 42, dealt round-robin into 5 folds; `N_FOLDS = 37` in `config.py` → LOSO). Split by subject, never by window; fixed before windowing and normalization.
- **Loop per fold k:** train on the pool minus fold k; 15 % of the pool's **subjects** = validation (early stopping / model selection); score fold k and HAR70+. Then a final model on all 37 subjects → HAR70+. Report mean ± std over folds, gap (held-out young − HAR70+), per-class recall, confusion matrix. RF does the same loop without early stopping.
- **HAR70+:** test only, touched only for the final `score()`: never for training, early stopping, hyper-parameters or normalization (stats from training subjects only). All tuning on HARTH/RealWorld.
- If a pretrained model needs a different window length, change it in step 5 (folds stay, they are by subject). If the published (HARTH-fine-tuned) SelfPAB weights are used, there is no honest held-out-young number → report HAR70+ only; fine-tuning the HUNT4 checkpoint inside our folds avoids this.
- **Device:** cuda → mps → cpu, never hard-coded (team uses Windows/CUDA and Macs).
- Don't compare scores across different protocols (classes, windows, splits).
- **Pretrained comparison:** our own models (RF, 1D CNN, LSTM) are compared against **SelfPAB** (22.11).
- **Robustness test:** single-sensor test; the pretrained model for it is **MonoSelfPAB** (22.11).

## Loading the data in a model folder
```python
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "preprocessing"))
import model_inputs as mi
d = mi.prepare("cnn1d", fold=0)   # or "lstm", "random_forest", ...; fold 0-4 or "all" (final model)
# d["X_train"], d["X_val"], d["X_heldout"], d["X_har70"] (+ y_, subject_), d["class_weights"], d["scaler"]
# for xb, yb in mi.train_batches(d, 256, seed=...):   rotation -> scaling -> model layout, per batch
mi.score(d["y_har70"], predictions)   # macro_f1, accuracy, f1_per_class, confusion
```

## LSTM (Karthik, 26.12, 7 classes, run `lstm_meanpool`)
- 2-layer LSTM (64 hidden, dropout 0.3, mean pooling over time, ~55k weights); Adam lr 1e-3, batch 256, class weights = inverse frequency ** 0.5, rotation augmentation per batch (raw g → rotate → standardize), early stopping on val macro-F1 (patience 5, max 30 epochs), seed 0.
- CV: held-out young 0.743 ± 0.028, HAR70+ 0.520 ± 0.049, gap 0.22. Final model on HAR70+: macro-F1 0.513, accuracy 0.722. All runs: `LSTM/results/runs_comparison.csv`. (6-class numbers of 17.11, HAR70+ 0.690, are not comparable.)
- Errors on HAR70+ (CV): F1 stairs_up 0.03, stairs_down 0.16, shuffling 0.11; 33 % of walking → shuffling; static postures transfer well (F1 ≥ 0.87).
- To do: `get_device()` in `LSTM/lstm_model.py` picks mps → cpu only (no cuda, see Fixed decisions).

## Limitations for the report
- HAR70+ stairs (≈ 3 min) → large uncertainty; shuffling training data comes from HARTH only; vertical-axis rotation handled by augmentation, not corrected (see Data facts).
- RealWorld waist only approximates HARTH's lower back; whether RealWorld helps is untested. Thigh/waist sync is uncertain by about one step in 8 of 131 recordings. RealWorld phones clip at ±2 g per axis.
- The young → old gap mixes age with protocol differences we cannot control (free-living vs semi-structured recording, annotation style).

## Open decisions
- Robustness test details: which sensor (back or thigh, or both separately), and how our own models handle the missing sensor (retrain on 3 channels vs. zero-fill the missing one).
- The ONE ablation. Candidates: rotation augmentation on/off, HARTH-only training (neither measured yet).
- Sample-level (50 Hz) scoring for all models, for a fair comparison with SelfPAB — proposal.
- Validation size: `model_inputs.py` keeps 1 HARTH + 1 RealWorld subject per round for early stopping (noisy); the fixed decision above says 15 % of the pool's subjects. Agree on one (30.12).
- The scaler is fitted on unrotated windows but training batches are rotated first (rotated back_z / thigh_z means +0.41 / −0.67 instead of 0). Proposal: fit it on a rotated copy of the training windows (30.12).
