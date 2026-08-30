# Phase C — SAHI tiled inference + tracking + Four-Point grading

## Install

```powershell
pip install sahi opencv-python pyyaml ultralytics
```

## Files

| File | Purpose |
|---|---|
| `sahi_infer.py` | Single image / dir / video / webcam inference with SAHI tiling. Compares to `--no-sahi` baseline. |
| `benchmark_vanilla_vs_sahi.py` | Test-split benchmark: vanilla mAP vs SAHI mAP, latency, per-class. Writes `benchmark.json`. |
| `realtime_pipeline.py` | End-to-end: SAHI + IoU tracker + Four-Point grading + CSV log + annotated MP4. |

## Quick start (after Phase B produces `best.pt`)

```powershell
$W = "D:/Local Disk (B)/Thesis/runs_v2/fabric_v2/weights/best.pt"

# 1. Single image (SAHI)
python C:/Users/anik1/sahi_infer.py --weights $W --source sample.jpg --save

# 2. Compare vanilla vs SAHI on whole test split
python C:/Users/anik1/benchmark_vanilla_vs_sahi.py --weights $W --device 0

# 3. Real-time on the existing demo video
python C:/Users/anik1/realtime_pipeline.py --weights $W `
       --source "D:/Local Disk (B)/Thesis/runs/Fabric defect.mp4" `
       --fabric-width-in 60 --show

# 4. Webcam
python C:/Users/anik1/realtime_pipeline.py --weights $W --source 0 --show
```

## Tunable knobs

| Param | Default | Meaning |
|---|---|---|
| `--slice` | 640 | Tile size px. Smaller → finds tinier defects, slower. |
| `--overlap` | 0.20 | Tile overlap ratio. 0.20–0.30 standard. |
| `--conf` | 0.25–0.30 | Detection confidence floor. |
| `--iou` | 0.45 | NMS IoU. |
| `--imgsz` | 960 | Vanilla path inference size. |
| `--fabric-width-in` | 60 | Used for px→inch calibration. |
| `--no-sahi` | off | Disable tiling for speed comparison. |

## Expected gains

| Metric | Vanilla 960 | SAHI 640/0.20 |
|---|---|---|
| mAP@0.5 small defects | baseline | +15 to +25 |
| Hole recall | baseline | +20 to +35 |
| Latency per frame | ~30 ms (T4) | ~120–250 ms (T4) |

SAHI is for **accuracy**, not speed. For real-time on Pi or CPU, prefer vanilla 640 + INT8 export. Run SAHI offline on captured frames or every Nth frame.

## Four-Point grading logic

Implemented per `International 4 Point System` table from thesis §1.2:

```
defect ≤ 3 in   → 1 pt
3–6 in          → 2 pt
6–9 in          → 3 pt
> 9 in          → 4 pt
hole ≤ 1 in     → 2 pt
hole > 1 in     → 4 pt
```

Aggregated to `points / 100 yd`:
- ≤ 20 → A
- 21–30 → B
- 31–40 → C
- > 40 → Reject

Each tracked defect counted once at its peak size (avoids double-count across frames).

## Outputs

```
D:/Local Disk (B)/Thesis/runs_v2/
  ├─ sahi_out/            # sahi_infer.py images/video
  ├─ bench/
  │   ├─ benchmark.json   # vanilla vs SAHI numbers
  │   └─ vanilla/         # ultralytics validator artifacts
  └─ realtime/
      ├─ annotated.mp4    # video with HUD
      └─ defects.csv      # per-defect log
```

## Caveats

1. `--fabric-width-in` requires camera calibration. Measure: place ruler across full frame width, divide ruler inches by frame px.
2. Yard accumulator currently hardcoded to 0.01 yd/frame. For accurate grading, replace with encoder pulse / known fabric speed × frame interval.
3. IoU tracker is naive. For >10 simultaneous defects or fast motion, swap for Ultralytics built-in `model.track(...)` (BoT-SORT) — only works on vanilla path, not SAHI.
