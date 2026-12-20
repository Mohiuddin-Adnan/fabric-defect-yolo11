import json, hashlib, os, glob, re
from pathlib import Path
import numpy as np, cv2
import sahi_pooled_nms as S
T = Path(r"D:/Local Disk (B)/Thesis")
# 1) byte-identity: captured/ vs the downloaded public dataset
h = lambda p: hashlib.md5(open(p, "rb").read()).hexdigest()
pub = {h(p) for p in glob.glob(str(T / "Fabric_Final_Dataset/*/*"))}
cap = glob.glob(str(T / "Fabric Defect/Data Set/captured/*/*"))
print("captured files byte-identical to downloaded public set:", sum(h(p) in pub for p in cap), "of", len(cap))
bg = glob.glob(str(S.ROOT / "Fabric_Dataset_v3/*/images/final_free_*"))
# 2) border effect on the 39 square custom test photos (CPU)
from ultralytics import YOLO
m = YOLO(str(S.ROOT / "runs_v3/R4_v11s_640_full/weights/best.pt"))
paths = sorted((S.ROOT / "Fabric_Dataset_v3/test/images").glob("v4_*"))
for border in (0, 16):
    D = []; found = {0: 0, 1: 0, 2: 0}; tot = {0: 0, 1: 0, 2: 0}
    for p in paths:
        im = cv2.resize(cv2.imread(str(p)), (640, 640), interpolation=cv2.INTER_LINEAR)
        gb, gc = S.load_gt(S.ROOT / "Fabric_Dataset_v3/test/labels" / (p.stem + ".txt"), 640, 640)
        if border:
            im = cv2.copyMakeBorder(im, border, border, border, border, cv2.BORDER_CONSTANT, value=(114, 114, 114)); gb = gb + border
        sz = 640 + 2 * border
        for conf, iou in ((0.001, 0.7), (0.30, 0.7)):
            r = m.predict(im, imgsz=sz, conf=conf, iou=iou, device="cpu", verbose=False)[0]
            b = r.boxes.xyxy.numpy(); s = r.boxes.conf.numpy(); c = r.boxes.cls.numpy().astype(int)
            tp = S.match(b, c, gb, gc)
            if conf < 0.01: D.append((tp, s, c, gc))
            else:
                for k in found: found[k] += int(tp[c == k, 0].sum()); tot[k] += int((gc == k).sum())
    sc = S.score(D)
    print(f"border={border}px mAP50={sc['mAP50']:.4f}", {k: round(v['mAP50'], 3) for k, v in sc['per_class'].items()}, "found@0.30", {S.NAMES[k]: f"{found[k]}/{tot[k]}" for k in found})
