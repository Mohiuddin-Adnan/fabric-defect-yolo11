# Real-Time Fabric Defect Detection with YOLO11

Code and trained weights for *Real-Time Fabric Defect Detection with YOLO11:
Provenance-Aware Splitting, Cross-Format Export and INT8 Quantization, and
Four-Point Grading* (Mohiuddin Adnan, Nafis Ahmad, Dept. of Industrial and
Production Engineering, BUET). Derived from the authors' BUET undergraduate
thesis.

## Correction to earlier results

An earlier version of this repository reported **0.765** mAP@0.5 for the
proposed model. That figure was inflated by data leakage: augmented copies of
the same photograph were in both training and test (38 of 121 test images).
After splitting by source photograph, the model scores **0.511**. The two test
sets differ in size and composition, so not all of the gap is due to leakage.
Please do not cite 0.765.

## Results (test split: 118 images, 162 instances)

| Measure | Value |
|---|---|
| mAP@0.5, four classes, seed 0 | 0.511 |
| mAP@0.5, mean of three seeds | 0.490 ± 0.034 |
| Matched three-class test, YOLOv10m @320 baseline | 0.357 |
| Matched three-class test, YOLO11s @640 proposed (seed 0) | 0.410 |
| OpenVINO INT8 on Ryzen 7 5800X, model inference only | 38.0 FPS |

At confidence 0.30 the detector finds 7 of 22 holes and 2 of 22 vertical lines.
**It is not ready for unsupervised use.** The gain over the baseline is not
established: it is smaller than the spread between training seeds.

## What's here

| Path | Contents |
|---|---|
| `data/build_dataset_v3.py` | Current split (by source photograph) and copy-paste synthesis |
| `data/splits/` | Split manifest and leakage audit |
| `train/phase3_pipeline.py` | Training and evaluation behind the reported results |
| `eval/` | Bootstrap intervals, threshold sweep, confusion matrix, SAHI, CPU benchmark |
| `eval/checks/` | Border and SAHI verification scripts |
| `results/` | Result files (JSON) |
| `weights/` | Final checkpoints |
| `deploy/` | Detection, BoT-SORT tracking, Four-Point grading, SQLite log, dashboard |
| `demo/fabric_demo.db` | Log from an earlier model; not a result of the current one |

`data/build_dataset_v2.py`, `data/augment_copy_paste.py`, `train/phase2_ablation.py`
and `train/rerun_phase1.py` belong to the earlier version. `build_dataset_v2.py`
is still needed, because the v3 script starts from its output.

## Weights

| File | Model | Params |
|---|---|---|
| `yolo11s_v3_seed0.pt` | Proposed (YOLO11s, 640 px, full recipe) | 9.41 M |
| `yolov10m_v3_baseline_R1.pt` | Baseline (YOLOv10m, 320 px) | 15.31 M |

## Data

No images are included. Terms differ by source:

- Fabric Stain Dataset (Pathirana, 2020): CC0 1.0
- Hole and line photographs (Ranathunga, 2020): licence listed as unknown
- AITEX backgrounds: no licence stated, citation requested
- Peng et al. (2020) backgrounds: no licence found

The manifests list source file names so the split can be rebuilt once you have
obtained the images.

## Running

`pip install -r requirements.txt`. Developed with Python 3.12.6,
`torch==2.4.1+cu118`, `ultralytics==8.4.48` on Windows. Scripts contain
absolute paths from the development machine; edit the path constants near the
top of each file first.

## Licence

Code is under the MIT Licence (see `LICENSE`). This does not cover any dataset
imagery.
