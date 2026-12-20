"""Confusion matrix and failure-case candidates for the proposed YOLO11s checkpoint
on the four-class test split, at the deployed operating point.

Operating point: conf=0.30 (the tracker default), NMS IoU 0.7, imgsz 640, CPU.

Matching, per image: predictions are taken in descending confidence; each is
matched to the unmatched ground-truth box with the highest IoU, if that IoU is
>= 0.5, regardless of class.
  same class            -> true positive          (row = true, col = pred)
  different class       -> confusion              (row = true, col = pred)
  no GT box at IoU>=0.5 -> false positive         (row = background, col = pred)
  GT box never matched  -> missed                 (row = true, col = background)
A second box on an already-matched defect counts as a false positive, which is
the standard convention and is what the duplicate proposals in Figure 2 become.

Ultralytics' own ConfusionMatrix uses conf 0.25 and IoU 0.45; this script does
its own matching so the operating point and the rule are stated, not implied.

Writes phase1_artifacts/confusion_matrix_conf030.json. Draws nothing.
Run:  python Codes/confusion_matrix_conf030.py
"""
import json
import os
from pathlib import Path

import numpy as np
import yaml
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent.parent
WEIGHTS = Path(os.environ.get("CM_WEIGHTS", str(ROOT / "runs_v2" / "fabric_v2" / "weights" / "best.pt")))
DATA = Path(os.environ.get("CM_DATA", str(ROOT / "phase1_artifacts" / "data_4class.yaml")))
OUT = Path(os.environ.get("CM_OUT", str(ROOT / "phase1_artifacts" / "confusion_matrix_conf030.json")))

CONF = 0.30
NMS_IOU = 0.7
MATCH_IOU = 0.5
IMGSZ = 640
DEVICE = "cpu"
EXPECTED_GT = {"hole": 18, "horizontal_line": 14, "vertical_line": 24, "stain": 100}


def resolve_test_dirs(data_yaml):
    d = yaml.safe_load(Path(data_yaml).read_text(encoding="utf-8"))
    base = Path(d.get("path", Path(data_yaml).parent))
    img_dir = Path(d["test"])
    if not img_dir.is_absolute():
        img_dir = base / img_dir
    if not img_dir.is_dir():
        raise SystemExit("test entry is not a directory: " + str(img_dir))
    lbl_dir = img_dir.parent / "labels" if img_dir.name == "images" else img_dir
    return img_dir, lbl_dir


def iou_matrix(a, b):
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)))
    x1 = np.maximum(a[:, None, 0], b[None, :, 0])
    y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2])
    y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    area_a = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    area_b = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return inter / (area_a[:, None] + area_b[None, :] - inter + 1e-9)


def load_gt(lbl_path, w, h):
    boxes, cls = [], []
    if lbl_path.exists():
        for row in lbl_path.read_text().splitlines():
            parts = row.split()
            if len(parts) < 5:
                continue
            c = int(parts[0])
            xc, yc, bw, bh = (float(v) for v in parts[1:5])
            boxes.append([(xc - bw / 2) * w, (yc - bh / 2) * h, (xc + bw / 2) * w, (yc + bh / 2) * h])
            cls.append(c)
    return np.array(boxes, dtype=float).reshape(-1, 4), np.array(cls, dtype=int)


img_dir, lbl_dir = resolve_test_dirs(DATA)
model = YOLO(str(WEIGHTS))
names = [model.names[i] for i in range(len(model.names))]
nc = len(names)
BG = nc
cm = np.zeros((nc + 1, nc + 1), dtype=int)  # rows = true, cols = predicted, index nc = background
per_image = []

images = sorted(p for p in img_dir.iterdir() if p.suffix.lower() in (".jpg", ".jpeg", ".png"))
for p in images:
    res = model.predict(source=str(p), imgsz=IMGSZ, conf=CONF, iou=NMS_IOU, device=DEVICE, verbose=False)[0]
    h, w = res.orig_shape
    gt_b, gt_c = load_gt(lbl_dir / (p.stem + ".txt"), w, h)
    n = len(res.boxes)
    pb = res.boxes.xyxy.cpu().numpy().astype(float) if n else np.zeros((0, 4))
    pc = res.boxes.cls.cpu().numpy().astype(int) if n else np.zeros(0, dtype=int)
    ps = res.boxes.conf.cpu().numpy().astype(float) if n else np.zeros(0)
    ious = iou_matrix(pb, gt_b)
    gt_used = np.zeros(len(gt_b), dtype=bool)
    rec = {"image": p.name, "n_gt": int(len(gt_b)), "tp": [], "confused": [], "missed": [], "false_pos": []}

    for k in np.argsort(-ps):
        j = -1
        if len(gt_b):
            cand = np.where(~gt_used, ious[k], -1.0)
            j = int(np.argmax(cand))
            if cand[j] < MATCH_IOU:
                j = -1
        if j >= 0:
            gt_used[j] = True
            cm[gt_c[j], pc[k]] += 1
            item = {"true": names[gt_c[j]], "pred": names[pc[k]],
                    "conf": round(float(ps[k]), 3), "iou": round(float(ious[k, j]), 3)}
            (rec["tp"] if gt_c[j] == pc[k] else rec["confused"]).append(item)
        else:
            cm[BG, pc[k]] += 1
            rec["false_pos"].append({"pred": names[pc[k]], "conf": round(float(ps[k]), 3)})

    for j in np.where(~gt_used)[0]:
        cm[gt_c[j], BG] += 1
        rec["missed"].append({"true": names[gt_c[j]]})
    per_image.append(rec)

per_class = {}
for i, nm in enumerate(names):
    gt_i = int(cm[i, :].sum())
    pred_i = int(cm[:, i].sum())
    per_class[nm] = {
        "gt_instances": gt_i,
        "tp": int(cm[i, i]),
        "missed": int(cm[i, BG]),
        "confused_as_other_class": int(cm[i, :nc].sum() - cm[i, i]),
        "false_pos_on_background": int(cm[BG, i]),
        "other_class_predicted_as_this": int(cm[:nc, i].sum() - cm[i, i]),
        "recall_at_conf": round(cm[i, i] / gt_i, 4) if gt_i else None,
        "precision_at_conf": round(cm[i, i] / pred_i, 4) if pred_i else None,
    }

failure_candidates = {}
for nm in names:
    failure_candidates[nm] = {
        "missed": sorted({r["image"] for r in per_image if any(m["true"] == nm for m in r["missed"])}),
        "confused": sorted({r["image"] for r in per_image if any(c["true"] == nm for c in r["confused"])}),
        "false_pos_on_clean_image": sorted({r["image"] for r in per_image
                                            if r["n_gt"] == 0 and any(f["pred"] == nm for f in r["false_pos"])}),
    }

report = {
    "weights": str(WEIGHTS),
    "test_images_dir": str(img_dir),
    "n_images": len(images),
    "n_clean_images": sum(1 for r in per_image if r["n_gt"] == 0),
    "conf": CONF, "nms_iou": NMS_IOU, "match_iou": MATCH_IOU, "imgsz": IMGSZ, "device": DEVICE,
    "matching": "greedy by descending confidence, class-agnostic IoU>=0.5; duplicates on a matched defect count as false positives",
    "labels": names + ["background"],
    "matrix_rows_true_cols_pred": cm.tolist(),
    "per_class": per_class,
    "gt_check_against_table": {nm: [per_class[nm]["gt_instances"], EXPECTED_GT.get(nm)] for nm in names},
    "failure_candidates": failure_candidates,
    "per_image": per_image,
}
OUT.write_text(json.dumps(report, indent=2), encoding="utf-8")

w = max(len(x) for x in report["labels"]) + 2
print("rows = true, cols = predicted   (conf %.2f, match IoU %.2f, %d images, %d clean)"
      % (CONF, MATCH_IOU, len(images), report["n_clean_images"]))
print("".ljust(w) + "".join(x[:10].rjust(12) for x in report["labels"]))
for i, row in enumerate(cm):
    print(report["labels"][i].ljust(w) + "".join(str(v).rjust(12) for v in row))
print("")
for nm in names:
    pcx = per_class[nm]
    ok = ("OK" if pcx["gt_instances"] == EXPECTED_GT.get(nm) else "MISMATCH vs Table 1") if "CM_WEIGHTS" not in os.environ else "-"
    print("%-16s gt=%-4d tp=%-4d missed=%-3d confused=%-3d fp_bg=%-3d R=%s P=%s  [%s]"
          % (nm, pcx["gt_instances"], pcx["tp"], pcx["missed"], pcx["confused_as_other_class"],
             pcx["false_pos_on_background"], pcx["recall_at_conf"], pcx["precision_at_conf"], ok))
print("\nwrote " + str(OUT))
