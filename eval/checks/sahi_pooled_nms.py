"""Vanilla vs SAHI on the SAME metric (pooled dataset-level AP, Ultralytics ap_per_class).

Why: benchmark_vanilla_vs_sahi.py scored vanilla with the Ultralytics validator (pooled AP over the
whole test set) but SAHI with a per-image mean of per-class AP (11-point). The 0.528 vs 0.075 in the
paper therefore compares two different metrics. Here both go through one path:
  predict per image (conf 0.001, NMS IoU 0.6) -> class-aware greedy matching at IoU 0.50:0.95
  (same rule as the validator) -> ap_per_class over all images pooled.

Run:  python Codes/sahi_pooled.py
Out:  phase3_artifacts/sahi/benchmark_pooled.json   (nothing to paste back)
"""
import argparse, json, time
from pathlib import Path
import numpy as np
import torch

ROOT = Path(r"D:/Local Disk (B)/Thesis/Claude_Modified_YOLOv11s")


def parse():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", default=str(ROOT / "runs_v3/R4_v11s_640_full/weights/best.pt"))
    ap.add_argument("--images", default=str(ROOT / "Fabric_Dataset_v3/test/images"))
    ap.add_argument("--labels", default=str(ROOT / "Fabric_Dataset_v3/test/labels"))
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--slice", type=int, default=640)
    ap.add_argument("--overlap", type=float, default=0.20)
    ap.add_argument("--conf", type=float, default=0.001)
    ap.add_argument("--iou", type=float, default=0.6)
    ap.add_argument("--device", default="0")
    ap.add_argument("--out", default=str(ROOT / "phase3_artifacts/sahi/benchmark_pooled.json"))
    return ap.parse_args()


NAMES = {0: "hole", 1: "horizontal_line", 2: "vertical_line", 3: "stain"}
IOUV = np.linspace(0.5, 0.95, 10)


def load_gt(p, w, h):
    b, c = [], []
    if p.exists():
        for ln in p.read_text().splitlines():
            t = ln.split()
            if len(t) < 5:
                continue
            k, cx, cy, bw, bh = int(t[0]), *map(float, t[1:5])
            b.append([(cx - bw / 2) * w, (cy - bh / 2) * h, (cx + bw / 2) * w, (cy + bh / 2) * h])
            c.append(k)
    return np.array(b, dtype=float).reshape(-1, 4), np.array(c, dtype=int)


def match(pb, pc, gb, gc):
    """Validator-style: tp[n_pred, 10], class-aware greedy matching by IoU."""
    from ultralytics.utils.metrics import box_iou
    tp = np.zeros((len(pb), len(IOUV)), dtype=bool)
    if len(pb) == 0 or len(gb) == 0:
        return tp
    iou = box_iou(torch.tensor(gb, dtype=torch.float32), torch.tensor(pb, dtype=torch.float32)).numpy()
    iou = iou * (gc[:, None] == pc[None, :])
    for i, th in enumerate(IOUV):
        m = np.nonzero(iou >= th)
        if m[0].size:
            mm = np.concatenate((np.stack(m, 1), iou[m][:, None]), 1)
            if m[0].size > 1:
                mm = mm[mm[:, 2].argsort()[::-1]]
                mm = mm[np.unique(mm[:, 1], return_index=True)[1]]
                mm = mm[np.unique(mm[:, 0], return_index=True)[1]]
            tp[mm[:, 1].astype(int), i] = True
    return tp


def score(per_image):
    from ultralytics.utils import metrics as M
    tp = np.concatenate([x[0] for x in per_image])
    conf = np.concatenate([x[1] for x in per_image])
    pcls = np.concatenate([x[2] for x in per_image])
    tcls = np.concatenate([x[3] for x in per_image])
    out = M.ap_per_class(tp, conf, pcls, tcls, plot=False, names=NAMES)
    ap, classes = out[5], out[6]
    res = {NAMES[int(c)]: {"mAP50": float(ap[k, 0]), "mAP50_95": float(ap[k].mean())} for k, c in enumerate(classes)}
    return {"mAP50": float(ap[:, 0].mean()), "mAP50_95": float(ap.mean()), "per_class": res}


def main():
    import cv2
    a = parse()
    paths = sorted(p for p in Path(a.images).iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"})
    from ultralytics import YOLO
    from sahi import AutoDetectionModel
    from sahi.predict import get_sliced_prediction
    model = YOLO(a.weights)
    det = AutoDetectionModel.from_pretrained(
        model_type="ultralytics", model_path=a.weights, confidence_threshold=a.conf,
        device="cpu" if a.device == "cpu" else f"cuda:{a.device}")

    van, sah, n_tiles_note = [], [], []
    t_van = t_sah = 0.0
    for k, p in enumerate(paths):
        img = cv2.imread(str(p))
        h, w = img.shape[:2]
        gb, gc = load_gt(Path(a.labels) / (p.stem + ".txt"), w, h)

        t0 = time.time()
        r = model.predict(img, imgsz=a.imgsz, conf=a.conf, iou=a.iou, device=a.device, verbose=False)[0]
        t_van += time.time() - t0
        b = r.boxes.xyxy.cpu().numpy(); s = r.boxes.conf.cpu().numpy(); c = r.boxes.cls.cpu().numpy().astype(int)
        van.append((match(b, c, gb, gc), s, c, gc))

        t0 = time.time()
        rs = get_sliced_prediction(img, det, slice_height=a.slice, slice_width=a.slice,
                                   overlap_height_ratio=a.overlap, overlap_width_ratio=a.overlap,
                                   postprocess_type="NMS", postprocess_match_metric="IOU", postprocess_match_threshold=0.6, verbose=0)
        t_sah += time.time() - t0
        ops = rs.object_prediction_list
        b = np.array([[o.bbox.minx, o.bbox.miny, o.bbox.maxx, o.bbox.maxy] for o in ops], dtype=float).reshape(-1, 4)
        s = np.array([o.score.value for o in ops], dtype=float)
        c = np.array([o.category.id for o in ops], dtype=int)
        sah.append((match(b, c, gb, gc), s, c, gc))
        n_tiles_note.append({"image": p.name, "w": w, "h": h})
        if (k + 1) % 20 == 0:
            print(f"{k + 1}/{len(paths)}")

    out = {
        "metric": "pooled dataset-level AP via ultralytics ap_per_class, IoU 0.50:0.95 class-aware matching",
        "config": {"imgsz": a.imgsz, "slice": a.slice, "overlap": a.overlap, "conf": a.conf, "iou": a.iou,
                   "device": a.device, "weights": a.weights, "n_images": len(paths)},
        "vanilla": {**score(van), "ms_per_image": 1000 * t_van / len(paths)},
        "sahi": {**score(sah), "ms_per_image": 1000 * t_sah / len(paths)},
        "image_sizes": n_tiles_note,
    }
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(out, indent=2))
    print(json.dumps({k: out[k] for k in ("vanilla", "sahi")}, indent=2))


if __name__ == "__main__":
    main()
