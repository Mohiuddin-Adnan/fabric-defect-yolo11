"""Paired bootstrap of the R4 - R1 mAP@0.5 difference over test-image resampling.

Nothing is reimplemented. For each checkpoint, DetMetrics.update_stats is hooked so the per-image
tp / conf / pred_cls / target_cls arrays are exactly the ones model.val() accumulates, and AP for
every resample comes from ultralytics.utils.metrics.ap_per_class. The two models' per-image records
are aligned by image file name, so each resample draws the same images for both.

The full-sample AP of each model must reproduce that model's validator mAP@0.5 to within 0.0005 or
the script refuses to report an interval (this is the check the earlier paired-bootstrap attempt
failed: it read 0.302 / 0.263 where the validator reads 0.357 / 0.410).

Run:  python Codes/bootstrap_paired_v2.py
"""
import json
import os
import sys
from pathlib import Path

import numpy as np
from ultralytics import YOLO
from ultralytics.utils import metrics as M

ROOT = Path(__file__).resolve().parent.parent
ART = ROOT / "phase3_artifacts"
R1 = ROOT / "runs_v3" / "R1_v10m_320_base" / "weights" / "best.pt"
R4 = ROOT / "runs_v3" / "R4_v11s_640_full" / "weights" / "best.pt"
DATA = ART / "data_3class.yaml"
OUT = ART / "phase3_paired_bootstrap.json"
N_BOOT, SEED = 2000, 0


def collect(weights, imgsz):
    captured = []
    original = M.DetMetrics.update_stats

    def hook(self, stat):
        captured.append({k: (v if isinstance(v, str) else np.array(v).copy()) for k, v in stat.items()})
        return original(self, stat)

    M.DetMetrics.update_stats = hook
    model = YOLO(str(weights))
    res = model.val(data=str(DATA), split="test", imgsz=imgsz, device="cpu", conf=0.001, iou=0.7,
                    plots=False, verbose=False, project=str(ART / "val_runs"),
                    name="paired_" + Path(weights).parent.parent.name, exist_ok=True)
    M.DetMetrics.update_stats = original
    return {c["im_name"]: c for c in captured}, float(res.box.map50), model.names


def ap50_mean(records, names_order):
    tp = np.concatenate([r["tp"].reshape(-1, 10) for r in records], 0)
    conf = np.concatenate([r["conf"].reshape(-1) for r in records])
    pcls = np.concatenate([r["pred_cls"].reshape(-1) for r in records])
    tcls = np.concatenate([r["target_cls"].reshape(-1) for r in records])
    if tcls.size == 0:
        return None
    out = M.ap_per_class(tp, conf, pcls, tcls, plot=False, names=names_order)
    return float(np.mean(out[5][:, 0]))


rec1, val1, names1 = collect(R1, 320)
rec4, val4, names4 = collect(R4, 640)
common = sorted(set(rec1) & set(rec4))
print("images: R1 %d, R4 %d, aligned %d" % (len(rec1), len(rec4), len(common)))

full1 = ap50_mean([rec1[k] for k in common], names1)
full4 = ap50_mean([rec4[k] for k in common], names4)
check = {"R1_full_sample": round(full1, 4), "R1_validator": round(val1, 4),
         "R4_full_sample": round(full4, 4), "R4_validator": round(val4, 4),
         "max_abs_diff": round(max(abs(full1 - val1), abs(full4 - val4)), 6)}
print("verification:", check)
if check["max_abs_diff"] > 0.0005:
    print("REFUSING to report an interval: full-sample AP does not reproduce the validator.")
    OUT.write_text(json.dumps({"verification": check, "interval_reported": False}, indent=2), encoding="utf-8")
    sys.exit(1)

rng = np.random.default_rng(SEED)
n = len(common)
diffs = []
for _ in range(N_BOOT):
    idx = rng.integers(0, n, n)
    keys = [common[i] for i in idx]
    a = ap50_mean([rec1[k] for k in keys], names1)
    b = ap50_mean([rec4[k] for k in keys], names4)
    if a is not None and b is not None:
        diffs.append(b - a)
d = np.array(diffs)
payload = {"verification": check, "interval_reported": True, "n_images": n, "n_bootstrap": len(d), "seed": SEED,
           "point_difference": round(full4 - full1, 4),
           "bootstrap_mean": round(float(d.mean()), 4),
           "ci95": [round(float(np.percentile(d, 2.5)), 4), round(float(np.percentile(d, 97.5)), 4)],
           "p_R4_greater_than_R1": round(float((d > 0).mean()), 3),
           "note": "test-image resampling only; independent of the seed-to-seed training spread"}
OUT.write_text(json.dumps(payload, indent=2), encoding="utf-8")
print("difference %+.4f, 95%% interval [%+.4f, %+.4f], P(R4>R1) = %.3f"
      % (payload["point_difference"], payload["ci95"][0], payload["ci95"][1], payload["p_R4_greater_than_R1"]))
