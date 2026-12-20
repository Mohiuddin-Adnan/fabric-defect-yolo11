"""Per-class 95% bootstrap confidence intervals on mAP@0.5, resampling test images.

Nothing is reimplemented: DetMetrics.update_stats is hooked so the per-image tp / conf / pred_cls /
target_cls arrays are exactly the ones model.val() itself accumulates, and AP for each resample
comes from ultralytics.utils.metrics.ap_per_class. A sanity check requires the full-sample AP to
reproduce the validator's own per-class AP.

Run:  python Codes/bootstrap_ci_v3.py --weights best.pt --data data_4class.yaml --out ci.json
"""
import argparse
import json
import time

import numpy as np
from ultralytics import YOLO
from ultralytics.utils import metrics as M


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--n", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="0")
    ap.add_argument("--project", default=None)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    captured = []
    original = M.DetMetrics.update_stats

    def hook(self, stat):
        captured.append({k: (v if isinstance(v, str) else np.array(v).copy()) for k, v in stat.items()})
        return original(self, stat)

    M.DetMetrics.update_stats = hook
    model = YOLO(a.weights)
    names = model.names
    kw = dict(data=a.data, split="test", imgsz=a.imgsz, device=a.device, conf=0.001, iou=0.7,
              plots=False, verbose=False, exist_ok=True, name="bootstrap")
    if a.project:
        kw["project"] = a.project
    res = model.val(**kw)
    M.DetMetrics.update_stats = original

    n_img = len(captured)
    if n_img == 0:
        raise SystemExit("hook captured no images; ultralytics internals changed")

    def ap50(sel):
        tp = np.concatenate([captured[i]["tp"].reshape(-1, 10) for i in sel], 0)
        conf = np.concatenate([captured[i]["conf"].reshape(-1) for i in sel])
        pcls = np.concatenate([captured[i]["pred_cls"].reshape(-1) for i in sel])
        tcls = np.concatenate([captured[i]["target_cls"].reshape(-1) for i in sel])
        if tcls.size == 0:
            return {}
        out = M.ap_per_class(tp, conf, pcls, tcls, plot=False, names=names)
        ap, classes = out[5], out[6]
        return {int(c): float(ap[k, 0]) for k, c in enumerate(classes)}

    full = ap50(range(n_img))
    validator = {int(c): float(res.box.ap50[k]) for k, c in enumerate(res.box.ap_class_index)}
    diffs = {names[c]: round(abs(full.get(c, float("nan")) - v), 6) for c, v in validator.items()}

    rng = np.random.default_rng(a.seed)
    per_class = {c: [] for c in validator}
    overall = []
    t0 = time.time()
    for _ in range(a.n):
        sel = rng.integers(0, n_img, n_img)
        r = ap50(sel)
        for c in per_class:
            if c in r:
                per_class[c].append(r[c])
        if r:
            overall.append(float(np.mean([r[c] for c in r])))

    def summary(vals, full_value):
        v = np.array(vals)
        return {"full_sample_ap50": full_value, "bootstrap_mean": float(v.mean()),
                "ci95_lo": float(np.percentile(v, 2.5)), "ci95_hi": float(np.percentile(v, 97.5)),
                "n_replicates_used": int(v.size)}

    payload = {
        "n_bootstrap": a.n, "seed": a.seed, "n_images": n_img,
        "weights": a.weights, "data": a.data,
        "method": "validator-hook (DetMetrics.update_stats) + ultralytics ap_per_class per resample",
        "per_class": {names[c]: summary(per_class[c], full[c]) for c in per_class},
        "full_sample_ap50": {names[c]: full[c] for c in per_class},
        "overall_map50": {"full_sample": float(res.box.map50), "bootstrap_mean": float(np.mean(overall)),
                          "ci95_lo": float(np.percentile(overall, 2.5)), "ci95_hi": float(np.percentile(overall, 97.5))},
        "sanity": {"validator_ap50": {names[c]: v for c, v in validator.items()},
                   "abs_diff_full_sample_vs_validator": diffs,
                   "passes": all(d <= 0.0005 for d in diffs.values())},
        "bootstrap_seconds": round(time.time() - t0, 1),
        "generated": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    with open(a.out, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    print("sanity passes:", payload["sanity"]["passes"], diffs)
    for nm, s in payload["per_class"].items():
        print("%-16s %.3f  [%.3f, %.3f]" % (nm, s["full_sample_ap50"], s["ci95_lo"], s["ci95_hi"]))
    o = payload["overall_map50"]
    print("%-16s %.3f  [%.3f, %.3f]" % ("All", o["full_sample"], o["ci95_lo"], o["ci95_hi"]))


if __name__ == "__main__":
    main()
