import json, shutil, time, sys
from pathlib import Path
import numpy as np, torch
import sahi_pooled_nms as S

ROOT = S.ROOT
W = str(ROOT / "runs_v3/R4_v11s_640_full/weights/best.pt")
SCR = Path(__file__).resolve().parent / "evalcopy"
OUT = Path(__file__).resolve().parent / "verify_eval.json"
res = {}
def save(): OUT.write_text(json.dumps(res, indent=1))

def make(name, sel):
    d = SCR / name / "test"
    (d / "images").mkdir(parents=True, exist_ok=True); (d / "labels").mkdir(parents=True, exist_ok=True)
    for p in sel:
        shutil.copy2(p, d / "images" / p.name)
        l = ROOT / "Fabric_Dataset_v3/test/labels" / (p.stem + ".txt")
        shutil.copy2(l, d / "labels" / l.name)
    y = SCR / f"{name}.yaml"
    y.write_text(f"path: {(SCR/name).as_posix()}\ntrain: test/images\nval: test/images\ntest: test/images\nnc: 4\nnames: [hole, horizontal_line, vertical_line, stain]\n")
    return str(y)

def main():
    import cv2
    from ultralytics import YOLO
    paths = sorted((ROOT / "Fabric_Dataset_v3/test/images").iterdir())
    custom = [p for p in paths if p.name.startswith("v4_")]
    other = [p for p in paths if not p.name.startswith("v4_")]
    sizes = {}
    for p in paths:
        h, w = cv2.imread(str(p)).shape[:2]; sizes[p.name] = [w, h]
    res["sizes_custom"] = sorted({tuple(sizes[p.name]) for p in custom})
    res["sizes_other_examples"] = sorted({tuple(sizes[p.name]) for p in other})[:12]
    res["n"] = {"custom": len(custom), "other": len(other), "other_nonsquare": sum(sizes[p.name][0] != sizes[p.name][1] for p in other)}
    for name, sel in (("all", paths), ("custom", custom), ("other", other)):
        y = make(name, sel)
        for rect in (True, False):
            m = YOLO(W)
            r = m.val(data=y, split="test", imgsz=640, conf=0.001, iou=0.7, rect=rect, device=0, plots=False, verbose=False,
                      workers=0, project=str(SCR / "runs"), name=f"{name}_{int(rect)}", exist_ok=True)
            res[f"val_{name}_rect{int(rect)}"] = {"mAP50": round(float(r.box.map50), 4), "mAP50_95": round(float(r.box.map), 4),
                "per_class_ap50": {r.names[int(c)]: round(float(a), 4) for c, a in zip(r.box.ap_class_index, r.box.ap50)}}
            print(name, rect, res[f"val_{name}_rect{int(rect)}"], flush=True); save()

    # per-image vanilla vs SAHI, same pooled metric, correct colour order
    from sahi import AutoDetectionModel
    from sahi.predict import get_sliced_prediction
    model = YOLO(W)
    det = AutoDetectionModel.from_pretrained(model_type="ultralytics", model_path=W, confidence_threshold=0.001, device="cuda:0", image_size=640)
    def sliced(img_rgb):
        return get_sliced_prediction(img_rgb, det, slice_height=640, slice_width=640, overlap_height_ratio=0.2, overlap_width_ratio=0.2,
                                     postprocess_type="NMS", postprocess_match_metric="IOU", postprocess_match_threshold=0.6, verbose=0)
    warm = cv2.imread(str(paths[0]))
    for _ in range(10):
        model.predict(warm, imgsz=640, conf=0.001, iou=0.6, device=0, verbose=False); sliced(warm[:, :, ::-1].copy())
    V, X = {}, {}; tv, tx = [], []
    for k, p in enumerate(paths):
        img = cv2.imread(str(p)); h, w = img.shape[:2]; rgb = np.ascontiguousarray(img[:, :, ::-1])
        gb, gc = S.load_gt(ROOT / "Fabric_Dataset_v3/test/labels" / (p.stem + ".txt"), w, h)
        torch.cuda.synchronize(); t = time.perf_counter()
        r = model.predict(img, imgsz=640, conf=0.001, iou=0.6, device=0, verbose=False)[0]
        b = r.boxes.xyxy.cpu().numpy(); s = r.boxes.conf.cpu().numpy(); c = r.boxes.cls.cpu().numpy().astype(int)
        tv.append(time.perf_counter() - t); V[p.name] = (S.match(b, c, gb, gc), s, c, gc)
        t = time.perf_counter(); ops = sliced(rgb).object_prediction_list; tx.append(time.perf_counter() - t)
        b = np.array([[o.bbox.minx, o.bbox.miny, o.bbox.maxx, o.bbox.maxy] for o in ops], dtype=float).reshape(-1, 4)
        s = np.array([o.score.value for o in ops], dtype=float); c = np.array([o.category.id for o in ops], dtype=int)
        X[p.name] = (S.match(b, c, gb, gc), s, c, gc)
        if (k + 1) % 20 == 0: print(k + 1, flush=True)
    for tag, D, t in (("vanilla", V, tv), ("sahi", X, tx)):
        res[tag] = {"all": S.score([D[p.name] for p in paths]), "custom": S.score([D[p.name] for p in custom]), "other": S.score([D[p.name] for p in other]),
                    "mean_ms": round(1000 * float(np.mean(t)), 1), "median_ms": round(1000 * float(np.median(t)), 1)}
        save()
    print(json.dumps({k: {"all": res[k]["all"]["mAP50"], "custom": res[k]["custom"]["mAP50"], "other": res[k]["other"]["mAP50"], "mean_ms": res[k]["mean_ms"], "median_ms": res[k]["median_ms"]} for k in ("vanilla", "sahi")}))

if __name__ == "__main__":
    main()
