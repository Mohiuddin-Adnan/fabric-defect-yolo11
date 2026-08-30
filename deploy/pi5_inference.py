"""Phase D — Slim Raspberry Pi 5 inference loop.

Designed for NCNN INT8 export from Phase D. Uses Ultralytics wrapper which
auto-dispatches to NCNN runtime when given a *_ncnn_model directory.

Hardware target: Pi 5 (4-8 GB), USB camera or PiCam.

Run:
    python3 pi5_inference.py --weights /home/pi/best_ncnn_model --source /dev/video0
"""
import argparse, time, csv
from pathlib import Path

def parse():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True, help="path to *_ncnn_model dir")
    ap.add_argument("--source", default="0")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--conf", type=float, default=0.30)
    ap.add_argument("--iou", type=float, default=0.45)
    ap.add_argument("--show", action="store_true")
    ap.add_argument("--save-video", action="store_true")
    ap.add_argument("--out", default="/home/pi/fabric_runs")
    ap.add_argument("--max-frames", type=int, default=0, help="0 = unlimited")
    return ap.parse_args()

def main():
    a = parse()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    import cv2
    from ultralytics import YOLO

    model = YOLO(a.weights, task="detect")
    names = model.names

    src = 0 if a.source == "0" else (int(a.source) if a.source.isdigit() else a.source)
    cap = cv2.VideoCapture(src)
    if not cap.isOpened():
        raise SystemExit(f"cannot open {a.source}")

    W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps_in = cap.get(cv2.CAP_PROP_FPS) or 25

    writer = None
    if a.save_video:
        writer = cv2.VideoWriter(str(out / "pi5_out.mp4"),
                                 cv2.VideoWriter_fourcc(*"mp4v"), fps_in, (W, H))
    log_f = open(out / "pi5_log.csv", "w", newline="")
    cw = csv.writer(log_f)
    cw.writerow(["frame", "ms", "n_dets", "classes"])

    n = 0; t_start = time.time()
    while True:
        ok, frame = cap.read()
        if not ok: break
        n += 1
        t0 = time.time()
        r = model.predict(frame, imgsz=a.imgsz, conf=a.conf, iou=a.iou, verbose=False)[0]
        dt = (time.time() - t0) * 1000
        boxes = r.boxes
        cls_list = []
        for b in boxes:
            cls_list.append(names[int(b.cls)])
            x1, y1, x2, y2 = map(int, b.xyxy[0].tolist())
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(frame, f"{names[int(b.cls)]} {float(b.conf):.2f}",
                        (x1, max(15, y1 - 6)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1, cv2.LINE_AA)
        cw.writerow([n, f"{dt:.1f}", len(boxes), "|".join(cls_list)])

        elapsed = time.time() - t_start
        avg_fps = n / max(1e-3, elapsed)
        cv2.putText(frame, f"FPS {avg_fps:.1f}  {dt:.0f}ms  dets {len(boxes)}",
                    (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
        if writer: writer.write(frame)
        if a.show:
            cv2.imshow("pi5", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"): break
        if a.max_frames and n >= a.max_frames: break

    cap.release()
    if writer: writer.release()
    log_f.close()
    if a.show: cv2.destroyAllWindows()
    elapsed = time.time() - t_start
    print(f"frames={n}  time={elapsed:.1f}s  avg_fps={n/elapsed:.2f}")
    print(f"log: {out / 'pi5_log.csv'}")

if __name__ == "__main__":
    main()
