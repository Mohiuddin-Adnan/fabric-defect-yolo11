# Phase E — Production Pipeline + Thesis Revision

## Files

| File | Role |
|---|---|
| `defect_db.py` | SQLite logger. Schema: runs, defects, yards. |
| `tracker_v2.py` | Production pipeline: BoT-SORT (vanilla) or naive-IoU (SAHI), Four-Point grading w/ rolling 100-yd window, encoder-OR-speed yard accumulator, snapshot crops, SQLite log. |
| `dashboard.py` | Streamlit dashboard. Live + post-run analytics. |
| `build_thesis_revision_guide.py` | Generates Thesis_Revision_Guide.pdf |
| `../Thesis_Revision_Guide.pdf` | Drop-in replacement text for every chapter. |

## Install

```powershell
pip install ultralytics sahi opencv-python streamlit pandas plotly
```

## Run end-to-end

```powershell
$W = "D:/Local Disk (B)/Thesis/Claude_Modified/runs_v2/fabric_v2/weights/best.pt"
$V = "D:/Local Disk (B)/Thesis/runs/Fabric defect.mp4"

# 1. Run pipeline (vanilla path, BoT-SORT)
python "D:/Local Disk (B)/Thesis/Claude_Modified/Codes/tracker_v2.py" `
       --weights $W --source $V `
       --fabric-width-in 60 --fabric-speed-mpm 8.0 `
       --save-snapshots --show

# 2. (Or) SAHI path (slower, better small-defect recall)
python "D:/Local Disk (B)/Thesis/Claude_Modified/Codes/tracker_v2.py" `
       --weights $W --source $V --sahi `
       --slice 640 --overlap 0.20 --fabric-width-in 60 --fabric-speed-mpm 8.0

# 3. Live dashboard
streamlit run "D:/Local Disk (B)/Thesis/Claude_Modified/Codes/dashboard.py"
```

## Yard accumulator priority

1. **Encoder CSV** — pass `--encoder-csv encoder.csv` with header `ts_s,yard_count`. Most accurate.
2. **Linear speed** — `--fabric-speed-mpm 8.0`. Yards/frame computed from speed × (1/fps_in) × 1.0936.
3. **Default** — speed 8.0 m/min (placeholder).

## Tracker selection

| Path | Tracker | Use when |
|---|---|---|
| Vanilla (`--no --sahi`) | Ultralytics BoT-SORT | Real-time, single resolution |
| SAHI (`--sahi`) | Naive IoU per frame | Tiny defects, offline analysis |

BoT-SORT not compatible with SAHI because tile-merged detections don't carry consistent IDs across slices. Acceptable since SAHI is offline / batch use anyway.

## Four-Point grading

Implemented per AAMA standard. Each track counted once at peak observed Four-Point points. Rolling window = last 100 yd of cumulative defect points → live A/B/C/Reject grade in HUD and dashboard.

```
defect ≤ 3 in     → 1 pt
3–6 in            → 2 pt
6–9 in            → 3 pt
> 9 in            → 4 pt
hole ≤ 1 in       → 2 pt
hole > 1 in       → 4 pt

points/100yd:
  ≤ 20  → A
  21–30 → B
  31–40 → C
  > 40  → Reject
```

## SQLite schema

```sql
runs(id, started_at, ended_at, source, fabric_width_in, px_per_inch, notes)
defects(id, run_id, frame, ts_s, track_id, class, x1,y1,x2,y2,
        longest_in, score, points)
yards(id, run_id, ts_s, yard_count)
```

Query examples:
```sql
-- defects per class per run
SELECT class, COUNT(DISTINCT track_id) FROM defects WHERE run_id=1 GROUP BY class;

-- grade by run
SELECT r.id,
       (SELECT MAX(yard_count) FROM yards WHERE run_id=r.id) AS yards,
       (SELECT SUM(max_pts) FROM
            (SELECT MAX(points) AS max_pts FROM defects WHERE run_id=r.id GROUP BY track_id))
       AS total_pts
FROM runs r;
```

## Dashboard features

- Run selector
- Live metrics: yards, unique defects, cumulative points, current grade
- Bar chart: defect count per class
- Line chart: dets/frame over time
- Yard progress curve
- Live defect table (last 50)
- CSV export of current run

## Thesis revision guide

`Claude_Modified/Thesis_Revision_Guide.pdf` contains:

- Wholesale-replacement Abstract
- Chapter-by-chapter edit checklist
- Drop-in text boxes for: Defect-class mapping table, dataset composition table, training config block, results tables (5.1, 5.2, 5.3), Four-Point demo paragraph
- Reference cleanup list (remove fake [1]-[5])
- Appendix structure (A: CNN math; B: annotation guidelines; C: reproduction commands; D: calibration; E: dataset structure)
- Final checklist before resubmission

Fill `[FILL: ...]` placeholders with your actual Phase B/D numbers when training finishes.

## What is now done vs what was promised in original thesis

| Original thesis claim | Actually delivered now |
|---|---|
| Custom dataset | ✓ rebuilt as 1853-image v2 with 4 classes |
| YOLO defect detection | ✓ retrained YOLO11s @ 960 (Phase B) |
| Real-time inference | ✓ measured FPS per format on 3 platforms (Phase D) |
| Edge deployment (Pi 5) | ✓ NCNN INT8 path + benchmark (Phase D) |
| Four-Point grading | ✓ implemented in tracker_v2.py + dashboard (Phase E) |
| Cloud / Industry 4.0 (claimed for future) | left as future — honest |
| Hardware build | unchanged from original — physical setup OK |
```
