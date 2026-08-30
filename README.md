# Real-Time Grey-Fabric Defect Detection with YOLO11

Code, trained weights, and demo artifacts for *Real-Time Grey-Fabric Defect
Detection with YOLO11, Synthetic Copy-Paste Augmentation, and Edge
Quantization for Industrial Quality Assessment* (Mohiuddin Adnan, Nafis
Ahmad — Dept. of Industrial and Production Engineering, BUET). Derived from
the authors' BUET undergraduate thesis.

## What's here

| Path | Contents |
|---|---|
| `data/` | Dataset construction and augmentation: `build_dataset_v2.py` (ingest + split), `slim_dataset.py`, `augment_copy_paste.py` (training-split-only copy-paste augmentation) |
| `train/` | Training scripts for the ablation ladder and the two reference models (`phase2_ablation.py`, `rerun_phase1.py`, `phase1_followup.py`, `train_980ti.py`, `train_local.py`) |
| `eval/` | Accuracy and latency evaluation: `bench_isolated.py` (process-isolated cross-format CPU benchmark), `bench_formats.py`, `benchmark_vanilla_vs_sahi.py`, `compare_models.py`, `export_all.py`, `sahi_infer.py` |
| `deploy/` | End-to-end deployment pipeline: `tracker_v2.py` (detection + BoT-SORT tracking + Four-Point grading + SQLite logging), `realtime_pipeline.py`, `pi5_inference.py`, `dashboard.py`, `defect_db.py` |
| `weights/` | Trained checkpoints (see table below) |
| `demo/fabric_demo.db` | SQLite log from the 7,809-frame demo run reported in the paper |
| `notebooks/train_colab.ipynb` | Colab notebook for reproducing training on a free GPU runtime |
| `docs/` | Phase-by-phase development notes |
| `setup_local_env.ps1` | Local environment setup (PowerShell) |

## Trained weights

| File | Role | Params | mAP@0.5 (own protocol, see paper) |
|---|---|---|---|
| `yolo11s_proposed.pt` | Proposed model (YOLO11s, 640px, full recipe) | 9.41 M | 0.765 (4-class, n=121) |
| `yolov10m_baseline_R1.pt` | Retrained baseline (YOLOv10m, 320px, original recipe) | 15.31 M | 0.524 (matched 3-class, n=121) |
| `yolo26m.pt` | Comparison architecture (YOLO26m, same split/recipe as proposed) | 20.35 M | 0.723 (4-class, n=121) |

All three share the identical training/validation/test split of
`Fabric_Dataset_v2` (not redistributed here — see **Dataset** below). Full
per-class results, the four-rung ablation, and the CPU cross-format
benchmark are in the paper.

## Dataset

The training/validation/test images are **not included in this repository**.
They combine an original 466-image three-class corpus with a larger
DatasetNinja-sourced `stain`-class contribution; redistribution terms for the
DatasetNinja portion have not yet been confirmed, so no image data is
released pending that check. `data/build_dataset_v2.py` documents exactly
how the split was constructed once source imagery is obtained.

## Reproducing

1. `pip install -r requirements.txt` (or run `setup_local_env.ps1` on
   Windows).
2. Point `data/build_dataset_v2.py` at your own copy of the source corpus
   and run it to reproduce `Fabric_Dataset_v2`.
3. `train/phase2_ablation.py` reproduces the four-rung ablation ladder
   (R1–R4) reported in the paper; `train/rerun_phase1.py` reproduces the
   four-class proposed model and the YOLO26m comparison.
4. `eval/bench_isolated.py` reproduces the cross-format CPU latency table
   (each format benchmarked in its own subprocess to avoid thread-pool
   cross-contamination — see the paper for why that matters).
5. `deploy/tracker_v2.py` runs the full detection → tracking → Four-Point
   grading → SQLite logging pipeline on a video file.

Scripts currently contain absolute Windows paths from the original
development machine; update the path constants near the top of each file
before running.

## Environment

Developed and benchmarked with Python 3.12.6, `torch==2.4.1+cu118`,
`ultralytics==8.4.48`, on Windows. GPU benchmarks used an RTX 5060
(training also used a GTX 980Ti for some runs — see the paper for which).

## Citation

If you use this code or these weights, please cite the paper (full citation
to be added on publication).

## License

Code in this repository is released under the MIT License (see `LICENSE`).
This does not extend to any dataset imagery, which is not included here.
