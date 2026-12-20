"""Confidence-threshold sweep for deployment: how per-class recall and false alarms move as the
tracker's confidence threshold is lowered from 0.50 to 0.05.

Inference runs once per image at a low floor (conf=0.01); every threshold is then applied to the
same stored predictions, so the sweep is exact and costs one pass. Matching follows
confusion_matrix_conf030.py: greedy by descending confidence, class-agnostic, IoU >= 0.5, and a
second box on an already-matched defect counts as a false positive.

Writes phase3_artifacts/threshold_sweep.json.
Run:  python Codes/threshold_sweep.py
"""
import json
import os
from pathlib import Path

import numpy as np
import yaml
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent.parent
WEIGHTS = Path(os.environ.get("SWEEP_WEIGHTS", str(ROOT / "runs_v3" / "R4_v11s_640_full" / "weights" / "best.pt")))
DATA = Path(os.environ.get("SWEEP_DATA", str(ROOT / "phase3_artifacts" / "data_4class.yaml")))
OUT = Path(os.environ.get("SWEEP_OUT", str(ROOT / "phase3_artifacts" / "threshold_sweep.json")))
FLOOR, NMS_IOU, MATCH_IOU, IMGSZ, DEVICE = 0.01, 0.7, 0.5, 640, "cpu"
THRESHOLDS = [0.50, 0.40, 0.30, 0.25, 0.20, 0.15, 0.10, 0.05]


def iou_matrix(a, b):
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)))
    x1 = np.maximum(a[:, None, 0], b[None, :, 0])
    y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2])
    y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    aa = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    ab = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return inter / (aa[:, None] + ab[None, :] - inter + 1e-9)


def load_gt(p, w, h):
    boxes, cls = [], []
    if p.exists():
        for ln in p.read_text(encoding="utf-8").splitlines():
            f = ln.split()
            if len(f) >= 5:
                c = int(f[0])
                xc, yc, bw, bh = (float(v) for v in f[1:5])
                boxes.append([(xc - bw / 2) * w, (yc - bh / 2) * h, (xc + bw / 2) * w, (yc + bh / 2) * h])
                cls.append(c)
    return np.array(boxes, float).reshape(-1, 4), np.array(cls, int)


d = yaml.safe_load(DATA.read_text(encoding="utf-8"))
img_dir = Path(d["path"]) / d["test"]
lbl_dir = img_dir.parent / "labels"
model = YOLO(str(WEIGHTS))
names = [model.names[i] for i in range(len(model.names))]
nc = len(names)

per_image = []
for p in sorted(x for x in img_dir.iterdir() if x.suffix.lower() in (".jpg", ".jpeg", ".png")):
    r = model.predict(source=str(p), imgsz=IMGSZ, conf=FLOOR, iou=NMS_IOU, device=DEVICE, verbose=False)[0]
    h, w = r.orig_shape
    n = len(r.boxes)
    per_image.append({
        "gt_b": load_gt(lbl_dir / (p.stem + ".txt"), w, h)[0],
        "gt_c": load_gt(lbl_dir / (p.stem + ".txt"), w, h)[1],
        "pb": r.boxes.xyxy.cpu().numpy().astype(float) if n else np.zeros((0, 4)),
        "pc": r.boxes.cls.cpu().numpy().astype(int) if n else np.zeros(0, int),
        "ps": r.boxes.conf.cpu().numpy().astype(float) if n else np.zeros(0),
    })
print("scored %d images at conf floor %.2f" % (len(per_image), FLOOR), flush=True)

rows = []
for th in THRESHOLDS:
    tp = np.zeros(nc, int)
    fp = np.zeros(nc, int)
    gt = np.zeros(nc, int)
    fp_clean_images = 0
    for im in per_image:
        keep = im["ps"] >= th
        pb, pc, ps = im["pb"][keep], im["pc"][keep], im["ps"][keep]
        gt_b, gt_c = im["gt_b"], im["gt_c"]
        for c in gt_c:
            gt[c] += 1
        ious = iou_matrix(pb, gt_b)
        used = np.zeros(len(gt_b), bool)
        unmatched = 0
        for k in np.argsort(-ps):
            j = -1
            if len(gt_b):
                cand = np.where(~used, ious[k], -1.0)
                j = int(np.argmax(cand))
                if cand[j] < MATCH_IOU:
                    j = -1
            if j >= 0:
                used[j] = True
                if gt_c[j] == pc[k]:
                    tp[pc[k]] += 1
                else:
                    fp[pc[k]] += 1
            else:
                fp[pc[k]] += 1
                unmatched += 1
        if len(gt_b) == 0 and unmatched:
            fp_clean_images += 1
    rows.append({
        "conf": th,
        "per_class": {names[c]: {"recall": round(float(tp[c] / gt[c]), 4) if gt[c] else None,
                                 "precision": round(float(tp[c] / (tp[c] + fp[c])), 4) if (tp[c] + fp[c]) else None,
                                 "found": int(tp[c]), "instances": int(gt[c]), "false_boxes": int(fp[c])}
                      for c in range(nc)},
        "total_found": int(tp.sum()), "total_instances": int(gt.sum()), "total_false_boxes": int(fp.sum()),
        "defect_free_images_with_a_false_box": fp_clean_images,
    })
    print("conf %.2f  found %3d/%d  false boxes %3d  clean-image false alarms %d  | %s"
          % (th, tp.sum(), gt.sum(), fp.sum(), fp_clean_images,
             "  ".join("%s %d/%d" % (n[:6], tp[c], gt[c]) for c, n in enumerate(names))), flush=True)

OUT.write_text(json.dumps({"weights": str(WEIGHTS), "data": str(DATA), "conf_floor": FLOOR,
                           "nms_iou": NMS_IOU, "match_iou": MATCH_IOU, "imgsz": IMGSZ,
                           "n_images": len(per_image), "n_defect_free_images": sum(1 for x in per_image if len(x["gt_b"]) == 0),
                           "rows": rows}, indent=2), encoding="utf-8")
print("wrote", OUT)
