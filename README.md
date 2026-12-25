# Dynamic Hirschberg (DH)

Code and data for the manuscript:

> Suwannarat K., Kurdthongmee W., Phetkaew T., Wattanapanich C., Abd Aziz A.Z., Kurdthongmee P.
> *Dynamic Hirschberg: Camera-Based Temporal Sensing of Ocular Alignment Without Per-User Calibration.* Submitted to *Sensors* (MDPI), 2026.

In every video frame, DH measures the **signed horizontal displacement between the pupil centre and the corneal reflex** of each eye. The displacement is divided by the iris diameter, so no per-user calibration is needed. Failed frames are recorded in explicit **validity masks** rather than set to zero. A **quality gate** outputs "cannot assess" when too little of a window is valid. Accepted 10-s windows (300 frames at 30 frames/s) are classified as Healthy, Intermittent or Constant deviation by the recommended CNN-only network.

## Versions

- **`v2` is the version used in the current manuscript.** It is in `src/dh_measure.py`, `src/generate_synthetic_v2.py` and `experiments/v2/`.
  - The current results use **10-s windows**. The earlier 5-s results (models, predictions, figures, JSON) are archived in `experiments/v2/results_5s/`, with the 5-s generator (`generate_synthetic_v2_5s.py`) and data (`data/synthetic_v2/synthetic_v2_5s.npz`). The choice of 10 s comes from `window_length_v2.py`.
- `v1` is kept for transparency. It is in `src/generate_synthetic_dataset.py`, `src/dh_video_inference.py`, `experiments/*.py` and `data/synthetic_dataset_robust/`.
  - It used an **unsigned** distance and encoded failed frames as zeros.
  - Its results are superseded.

### v2 quick start

```bash
python src/generate_synthetic_v2.py                    # data/synthetic_v2/synthetic_v2.npz (1500 sequences of 300 frames)
cd experiments/v2
python run_synthetic_v2.py                             # Tables 3, 4, 6 and CNN-BiLSTM ablation (Table 5): models, baselines, robustness
python ablation_cnn_only.py                            # Table 5: input ablation of the CNN-only network
python make_figures_v2.py                              # Figures 2-5 and pooled per-class metrics
export DH_VIDEO_DIR=/path/to/videos                    # Dreamstime clips (not redistributed): Normal/ and Strabismus/
python verify_measurement.py                           # injected-reflex and mirror tests
python measure_videos.py                               # Tables 2 and 9: per-frame measurement, jitter estimate, rescaling test
DH_MIN_JOINT=0.7 DH_MAX_GAP=15 python classify_real_v2.py   # quality gate + classification of real windows
python gate_eval_v2.py                                 # Table 7: selective classification, CNN-only and CNN-BiLSTM, 5 seeds
python latency_e2e.py                                  # classifier and end-to-end processing time
python window_length_v2.py                             # Table 8: observation-window length (2.5, 5, 10 s), CNN-only, 5 seeds
python plot_fig1_v2.py                                 # Figure 1: workflow
python plot_fig3_v2.py                                 # Figure 3
```

All numbers in the manuscript are in `experiments/v2/results/`:
- `synthetic_v2.json`
- `pooled_per_class.json`
- `measurement_verification.json`
- `real_video/`

**This is a research prototype. It is not a clinically validated diagnostic tool.**

## Repository contents

```
data/synthetic_dataset_robust/      600 synthetic sequences (200 per class); columns L_ratio, R_ratio
src/
  generate_synthetic_dataset.py     synthetic temporal sequence generator (STSG) that produced data/
  dh_video_inference.py             video pipeline: MediaPipe Face Mesh -> pupil/glint -> ratio -> classifier
  train_model_original.py           original training script (kept for transparency; not used for reported results)
experiments/
  rerun_experiments.py              ALL synthetic experiments in the paper (Tables 2-6, Figures 4-5)
  run_real_videos.py                real-video feasibility check (Table 7)
  glint_diag.py                     peak grey level near the iris (Table 7)
  plot_fig2.py, plot_fig3.py        Figures 2 and 3
  plot_pooled_cm.py                 pooled confusion matrix (Figure 4) and Table 3
  results.json                      every number reported in Tables 2-6
  pooled_cnn_bilstm.json            Table 3
  predictions/                      saved test-set class probabilities for every model and seed
  figures/                          figures as used in the paper
  real_video/                       per-frame signals and per-window predictions for the 13 videos, the
                                    Dreamstime clip IDs, and the seed-0 CNN–BiLSTM weights (cnn_bilstm_seed0.keras)
```

## Installation

Python 3.11 is recommended (tested on macOS, Apple M4).

```bash
python -m venv dh_env
source dh_env/bin/activate
pip install -r requirements.txt
```

## Reproducing the results

```bash
cd experiments
python rerun_experiments.py      # ~10 min on a laptop CPU; writes results.json, predictions/, figures/
python plot_pooled_cm.py         # Table 3 and Figure 4
python plot_fig2.py              # Figure 2
python plot_fig3.py              # Figure 3
```

The split is stratified 70/15/15 (seed 42), so the test set has 90 sequences. Every network is trained with seeds 0–4, using Adam (learning rate 1e-3), batch size 32 and early stopping on validation loss (patience 10). The test set is never used for training or model selection.

### Real-video check

The 13 videos are Dreamstime stock clips licensed under the Dreamstime Standard Content License. They are **not** redistributed here. Their clip IDs are in `experiments/real_video/dreamstime_video_ids.csv`. Put the purchased clips in `Normal/` and `Strabismus/` sub-folders, then run:

```bash
export DH_VIDEO_DIR=/path/to/videos
python run_real_videos.py
python glint_diag.py
```

Only per-frame numerical values are saved. No images are written.

## Measurement pipeline (summary)

For each frame, MediaPipe Face Mesh is run with `refine_landmarks=True`.
- The pupil center is iris landmark 468 for one eye and 473 for the other.
- The iris diameter is the distance between landmarks 469 and 471 (and 474 and 476 for the other eye).
- The glint is the brightest pixel of a 3×3-Gaussian-blurred grey patch within ±5 px of the pupil center, accepted only if its value is at least 200.
- The ratio is |pupil − glint| / iris diameter. It is set to 0 when no face or no glint is found.

**Requirements and known limitations (see the paper):**
- A visible corneal reflex is required, so a light source near the camera must be used.
- An all-zero (failed) sequence is currently classified as Healthy. A quality gate is needed before any real use.
- The pipeline outputs an unsigned distance, whereas the generator produces signed values.

## Ethics

This work is part of the project "Intelligent System for Gaze Analysis and Ocular Abnormality Screening Using Deep Learning Techniques on Secondary Datasets". The project received a certificate of exemption from the Human Research Ethics Committee of Walailak University (project no. WU-EC-EN-4-461-68; certificate WUEC-26-020-01; approved 15 January 2026).

## Citation

Please cite the paper above. The citation will be updated after publication.

## Contact

Wattanapong Kurdthongmee, School of Engineering and Technology, Walailak University, Thailand.

## License

Code: MIT License (see `LICENSE`). The Dreamstime videos are not part of this repository and remain under the Dreamstime licence.

## Revision 1 (`experiments/revision1/`)

Experiments added in the first revision; all outputs are in `experiments/revision1/results/`. Run the scripts in this order:

| Script | Purpose |
|---|---|
| `generalization.py`, `heldout_factors.py`, `plot_generalization.py` | tests outside the training generator, detection by deviation size, signal ablation, figure |
| `geometry_error.py` | error of the uncalibrated index in degrees and prism diopters |
| `iris_model_measure.py`, `columbia_candidates.py`, `iris_centre_analysis.py` | consistency of the iris landmarks with known gaze, and reflex availability on Columbia Gaze (`DH_COLUMBIA_DIR`; dataset not included) |
| `video_failures.py`, `classify_adaptive.py` | adaptive reflex detector (`src/dh_adaptive.py`) and failure analysis of the stock clips (`DH_VIDEO_DIR`) |
| `video_fullres.py`, `classify_fullres.py`, `plot_real_signals.py`, `latency_fullres.py` | **real-video results of the revised paper**: both detectors on the full-resolution clips (`DH_FULLRES_DIR`), at native width, 1920 px and 580 px |

`video_failures.py` and `classify_adaptive.py` are the earlier run on 580-px versions of the clips; their output files (`video_*.csv`) are kept for comparison and are not the results reported in the revised paper.
