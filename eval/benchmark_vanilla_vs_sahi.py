"""Phase C — Benchmark vanilla YOLO vs SAHI tiled inference on the test split.

Computes COCO-style mAP via Ultralytics evaluator for vanilla, and a custom
matching for SAHI predictions vs ground truth boxes.

Usage:
    python benchmark_vanilla_vs_sahi.py --weights best.pt
"""
import argparse, json, time
from pathlib import Path
import numpy as np

DATA_YAML = r"D:/Local Disk (B)/Thesis/Claude_Modified/Fabric_Dataset_v2/data.yaml"

def parse():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True)
    ap.add_argument("--data", default=DATA_YAML)
    ap.add_argument("--imgsz", type=int, default=960)
    ap.add_argument("--slice", type=int, default=640)
    ap.add_argument("--overlap", type=float, default=0.20)
    ap.add_argument("--conf", type=float, default=0.001)
    ap.add_argument("--iou", type=float, default=0.6)
    ap.add_argument("--device", default="0")
    ap.add_argument("--out", default=r"D:/Local Disk (B)/Thesis/runs_v2/bench")
    return ap.parse_args()

def iou_xyxy(a, b):
    inter_x1 = np.maximum(a[:, None, 0], b[None, :, 0])
    inter_y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    inter_x2 = np.minimum(a[:, None, 2], b[None, :, 2])
    inter_y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    iw = np.clip(inter_x2 - inter_x1, 0, None)
    ih = np.clip(inter_y2 - inter_y1, 0, None)
    inter = iw * ih
    area_a = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    area_b = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    union = area_a[:, None] + area_b[None, :] - inter + 1e-9
    return inter / union

def load_gt(label_path, img_w, img_h):
    boxes, classes = [], []
    if not label_path.exists():
        return np.zeros((0, 4)), np.zeros((0,), dtype=int)
    for ln in label_path.read_text().strip().splitlines():
        if not ln: continue
        c, cx, cy, bw, bh = map(float, ln.split()[:5])
        x1 = (cx - bw / 2) * img_w; y1 = (cy - bh / 2) * img_h
        x2 = (cx + bw / 2) * img_w; y2 = (cy + bh / 2) * img_h
        boxes.append([x1, y1, x2, y2]); classes.append(int(c))
    return np.array(boxes), np.array(classes, dtype=int)

def per_class_ap50(pred_boxes, pred_scores, pred_classes, gt_boxes, gt_classes, n_classes):
    aps = []
    for c in range(n_classes):
        pi = pred_classes == c
        gi = gt_classes == c
        n_gt = gi.sum()
        if n_gt == 0:
            aps.append(np.nan); continue
        pb = pred_boxes[pi]; ps = pred_scores[pi]
        gb = gt_boxes[gi]
        if len(pb) == 0:
            aps.append(0.0); continue
        # sort by score
        order = np.argsort(-ps)
        pb = pb[order]; ps = ps[order]
        matched = np.zeros(len(gb), dtype=bool)
        tp = np.zeros(len(pb)); fp = np.zeros(len(pb))
        ious = iou_xyxy(pb, gb)
        for i in range(len(pb)):
            if len(gb) == 0:
                fp[i] = 1; continue
            j = ious[i].argmax()
            if ious[i, j] >= 0.5 and not matched[j]:
                tp[i] = 1; matched[j] = True
            else:
                fp[i] = 1
        cum_tp = np.cumsum(tp); cum_fp = np.cumsum(fp)
        rec = cum_tp / n_gt
        prec = cum_tp / (cum_tp + cum_fp + 1e-9)
        # 11-point interp
        ap = 0
        for r in np.linspace(0, 1, 11):
            mask = rec >= r
            ap += (prec[mask].max() if mask.any() else 0) / 11
        aps.append(ap)
    return aps

def main():
    a = parse()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    import yaml, cv2
    cfg = yaml.safe_load(open(a.data))
    root = Path(cfg["path"])
    test_imgs = sorted((root / cfg.get("test", "test/images")).glob("*.jpg"))
    label_dir = root / cfg.get("test", "test/images").replace("images", "labels")
    names = cfg["names"]
    nc = len(names)
    print(f"test images: {len(test_imgs)}, classes: {names}")

    # ===== Vanilla via Ultralytics built-in =====
    from ultralytics import YOLO
    print("\n[VANILLA] Ultralytics evaluator")
    m = YOLO(a.weights)
    t0 = time.time()
    res = m.val(data=a.data, split="test", imgsz=a.imgsz, conf=a.conf, iou=a.iou,
                device=a.device, plots=False, project=str(out), name="vanilla", exist_ok=True)
    t_vanilla = time.time() - t0
    vanilla_summary = {
        "mAP50": float(res.box.map50),
        "mAP50-95": float(res.box.map),
        "mP": float(res.box.mp),
        "mR": float(res.box.mr),
        "per_class_mAP50": [float(x) for x in res.box.maps] if hasattr(res.box, "maps") else None,
        "wall_seconds": t_vanilla,
    }
    print(json.dumps(vanilla_summary, indent=2))

    # ===== SAHI =====
    print("\n[SAHI] sliced inference")
    from sahi import AutoDetectionModel
    from sahi.predict import get_sliced_prediction
    det = AutoDetectionModel.from_pretrained(
        model_type="ultralytics", model_path=a.weights,
        confidence_threshold=a.conf,
        device="cpu" if a.device == "cpu" else f"cuda:{a.device}",
    )

    all_pred_box = []; all_pred_score = []; all_pred_cls = []
    all_gt_box = []; all_gt_cls = []
    img_offsets = 0
    t0 = time.time()
    for ip in test_imgs:
        img = cv2.imread(str(ip))
        if img is None: continue
        H, W = img.shape[:2]
        lp = label_dir / (ip.stem + ".txt")
        gb, gc = load_gt(lp, W, H)
        all_gt_box.append(gb); all_gt_cls.append(gc)
        r = get_sliced_prediction(
            img, det,
            slice_height=a.slice, slice_width=a.slice,
            overlap_height_ratio=a.overlap, overlap_width_ratio=a.overlap,
            postprocess_type="GREEDYNMM", postprocess_match_threshold=0.5, verbose=0,
        )
        pb, ps, pc = [], [], []
        for op in r.object_prediction_list:
            b = op.bbox
            pb.append([b.minx, b.miny, b.maxx, b.maxy])
            ps.append(op.score.value)
            pc.append(op.category.id)
        all_pred_box.append(np.array(pb).reshape(-1, 4))
        all_pred_score.append(np.array(ps))
        all_pred_cls.append(np.array(pc, dtype=int))
    t_sahi = time.time() - t0

    # Concatenate per-image into global with image offsets to avoid GT match across images.
    # AP per class computed by stacking and tagging image idx.
    per_img_aps = []
    for pb, ps, pc, gb, gc in zip(all_pred_box, all_pred_score, all_pred_cls, all_gt_box, all_gt_cls):
        per_img_aps.append(per_class_ap50(pb, ps, pc, gb, gc, nc))
    arr = np.array(per_img_aps, dtype=float)  # (N_img, nc)
    # mean across images, ignoring NaN
    class_map = np.nanmean(arr, axis=0)
    map50 = float(np.nanmean(class_map))

    sahi_summary = {
        "mAP50_per_image_mean": map50,
        "per_class_mAP50": {names[c]: float(class_map[c]) for c in range(nc)},
        "wall_seconds": t_sahi,
        "n_images": len(test_imgs),
        "ms_per_image": (t_sahi / max(1, len(test_imgs))) * 1000,
    }
    print(json.dumps(sahi_summary, indent=2))

    summary = {"vanilla": vanilla_summary, "sahi": sahi_summary,
               "config": {"imgsz": a.imgsz, "slice": a.slice, "overlap": a.overlap,
                          "conf": a.conf, "iou": a.iou}}
    (out / "benchmark.json").write_text(json.dumps(summary, indent=2))
    print(f"\nbenchmark saved: {out / 'benchmark.json'}")

if __name__ == "__main__":
    main()
