"""Phase C — SAHI sliced inference for fabric defects.

Tile each image into overlapping slices, detect per slice, merge with NMS.
Recovers small defects (pin-holes, hairline drops) lost at low resolution.

Usage:
    python sahi_infer.py --weights best.pt --source path/img_or_dir_or_video.mp4
    python sahi_infer.py --weights best.pt --source 0           # webcam
    python sahi_infer.py --weights best.pt --source img.jpg --no-sahi   # baseline
"""
import argparse, time, os, glob
from pathlib import Path

def parse():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True)
    ap.add_argument("--source", required=True, help="img / dir / video / 0 for webcam")
    ap.add_argument("--out", default=r"D:/Local Disk (B)/Thesis/runs_v2/sahi_out")
    ap.add_argument("--slice", type=int, default=640)
    ap.add_argument("--overlap", type=float, default=0.20)
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--iou", type=float, default=0.45)
    ap.add_argument("--imgsz", type=int, default=960, help="vanilla inference size")
    ap.add_argument("--device", default="0")
    ap.add_argument("--no-sahi", action="store_true", help="vanilla YOLO, no tiling")
    ap.add_argument("--save", action="store_true")
    ap.add_argument("--show", action="store_true")
    return ap.parse_args()

def load_sahi(weights, conf, device):
    from sahi import AutoDetectionModel
    return AutoDetectionModel.from_pretrained(
        model_type="ultralytics",
        model_path=weights,
        confidence_threshold=conf,
        device=device if device == "cpu" else f"cuda:{device}",
    )

def sahi_predict(det, img, slice_, overlap):
    from sahi.predict import get_sliced_prediction
    return get_sliced_prediction(
        img, det,
        slice_height=slice_, slice_width=slice_,
        overlap_height_ratio=overlap, overlap_width_ratio=overlap,
        postprocess_type="GREEDYNMM", postprocess_match_threshold=0.5,
        verbose=0,
    )

def draw_sahi(img_bgr, result, names):
    import cv2
    for op in result.object_prediction_list:
        bb = op.bbox
        x1, y1, x2, y2 = int(bb.minx), int(bb.miny), int(bb.maxx), int(bb.maxy)
        cls = op.category.name
        score = op.score.value
        cv2.rectangle(img_bgr, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv2.putText(img_bgr, f"{cls} {score:.2f}", (x1, max(15, y1 - 6)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1, cv2.LINE_AA)
    return img_bgr

def is_video(p):
    return Path(p).suffix.lower() in {".mp4", ".avi", ".mov", ".mkv"}

def main():
    a = parse()
    out_dir = Path(a.out); out_dir.mkdir(parents=True, exist_ok=True)
    import cv2

    if a.no_sahi:
        from ultralytics import YOLO
        model = YOLO(a.weights)
        names = model.names
    else:
        det = load_sahi(a.weights, a.conf, a.device)
        names = det.category_mapping

    # ---- webcam / video ----
    if a.source == "0" or is_video(a.source):
        src = 0 if a.source == "0" else a.source
        cap = cv2.VideoCapture(src)
        if not cap.isOpened():
            raise SystemExit(f"cannot open source {a.source}")
        writer = None
        if a.save:
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            fps = cap.get(cv2.CAP_PROP_FPS) or 25
            w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            writer = cv2.VideoWriter(str(out_dir / "out.mp4"), fourcc, fps, (w, h))
        n_frames = 0
        t0 = time.time()
        while True:
            ok, frame = cap.read()
            if not ok: break
            n_frames += 1
            if a.no_sahi:
                r = model.predict(frame, imgsz=a.imgsz, conf=a.conf, iou=a.iou, verbose=False, device=a.device)[0]
                annotated = r.plot()
            else:
                r = sahi_predict(det, frame, a.slice, a.overlap)
                annotated = draw_sahi(frame, r, names)
            elapsed = time.time() - t0
            fps_now = n_frames / max(1e-3, elapsed)
            cv2.putText(annotated, f"FPS {fps_now:.1f}", (10, 25),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
            if writer: writer.write(annotated)
            if a.show:
                cv2.imshow("fabric", annotated)
                if cv2.waitKey(1) & 0xFF == ord("q"): break
        cap.release()
        if writer: writer.release()
        if a.show: cv2.destroyAllWindows()
        print(f"frames={n_frames}  total={elapsed:.1f}s  avg_fps={fps_now:.2f}")
        return

    # ---- single image / directory ----
    paths = []
    if Path(a.source).is_dir():
        for ext in ("*.jpg", "*.jpeg", "*.png", "*.bmp"):
            paths += glob.glob(str(Path(a.source) / ext))
    else:
        paths = [a.source]

    times = []
    for p in paths:
        img = cv2.imread(p)
        if img is None: continue
        t0 = time.time()
        if a.no_sahi:
            from ultralytics import YOLO  # already loaded above; safe
            r = model.predict(img, imgsz=a.imgsz, conf=a.conf, iou=a.iou, verbose=False, device=a.device)[0]
            annotated = r.plot()
            n = len(r.boxes)
        else:
            r = sahi_predict(det, img, a.slice, a.overlap)
            annotated = draw_sahi(img, r, names)
            n = len(r.object_prediction_list)
        dt = time.time() - t0
        times.append(dt)
        print(f"{Path(p).name}: {n} dets  {dt*1000:.0f} ms")
        if a.save:
            outp = out_dir / Path(p).name
            cv2.imwrite(str(outp), annotated)
        if a.show:
            cv2.imshow("fabric", annotated); cv2.waitKey(0)

    if times:
        avg = sum(times) / len(times)
        print(f"\navg latency: {avg*1000:.1f} ms  (~{1/avg:.1f} FPS)")

if __name__ == "__main__":
    main()
