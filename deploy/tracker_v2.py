"""Phase E — Production realtime pipeline.

Upgrades over realtime_pipeline.py:
  - BoT-SORT tracker via Ultralytics model.track()  (vanilla path)
  - Optional SAHI path keeps naive-IoU tracker (BoT-SORT not compatible with sliced)
  - SQLite event logger (defect_db.py)
  - Encoder-driven OR speed-driven yard accumulator (fixes the 0.01 placeholder)
  - Live Four-Point grading with rolling 100-yard window
  - Snapshot crops saved per defect track (for QA portfolio)

Usage:
    python tracker_v2.py --weights best.pt --source video.mp4 \
                         --fabric-width-in 60 --fabric-speed-mpm 8.0 --show
"""
import argparse, time, math
from pathlib import Path
from collections import defaultdict, deque
from defect_db import DefectDB

def parse():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True)
    ap.add_argument("--source", required=True)
    ap.add_argument("--out", default=r"D:/Local Disk (B)/Thesis/Claude_Modified/runs_v2/realtime_v2")
    ap.add_argument("--fabric-width-in", type=float, default=60.0)
    ap.add_argument("--px-per-inch", type=float, default=None)
    ap.add_argument("--fabric-speed-mpm", type=float, default=8.0,
                    help="fabric linear speed in meters/min for yard accumulator")
    ap.add_argument("--encoder-csv", default=None,
                    help="optional encoder log: ts_s,yard_count")
    ap.add_argument("--imgsz", type=int, default=960)
    ap.add_argument("--conf", type=float, default=0.30)
    ap.add_argument("--iou", type=float, default=0.45)
    ap.add_argument("--device", default="0")
    ap.add_argument("--sahi", action="store_true")
    ap.add_argument("--slice", type=int, default=640)
    ap.add_argument("--overlap", type=float, default=0.20)
    ap.add_argument("--show", action="store_true")
    ap.add_argument("--save-snapshots", action="store_true")
    return ap.parse_args()

def four_point(longest_in, is_hole):
    if is_hole: return 4 if longest_in > 1 else 2
    if longest_in <= 3: return 1
    if longest_in <= 6: return 2
    if longest_in <= 9: return 3
    return 4

def grade_label(p100):
    if p100 <= 20: return "A"
    if p100 <= 30: return "B"
    if p100 <= 40: return "C"
    return "Reject"

def load_encoder(path):
    if not path: return None
    rows = []
    for ln in Path(path).read_text().strip().splitlines()[1:]:
        ts, yd = ln.split(",")
        rows.append((float(ts), float(yd)))
    rows.sort()
    return rows

def encoder_yards(rows, ts_s):
    if not rows: return None
    if ts_s <= rows[0][0]: return rows[0][1]
    if ts_s >= rows[-1][0]: return rows[-1][1]
    # binary search
    lo, hi = 0, len(rows) - 1
    while lo + 1 < hi:
        mid = (lo + hi) // 2
        if rows[mid][0] < ts_s: lo = mid
        else: hi = mid
    t1, y1 = rows[lo]; t2, y2 = rows[hi]
    return y1 + (y2 - y1) * (ts_s - t1) / max(1e-6, t2 - t1)

def main():
    a = parse()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    snap_dir = out / "snapshots"
    if a.save_snapshots: snap_dir.mkdir(exist_ok=True)
    import cv2

    # ----- Detector -----
    if a.sahi:
        from sahi import AutoDetectionModel
        from sahi.predict import get_sliced_prediction
        det = AutoDetectionModel.from_pretrained(
            model_type="ultralytics", model_path=a.weights,
            confidence_threshold=a.conf,
            device="cpu" if a.device == "cpu" else f"cuda:{a.device}")
        names = det.model.model.names if hasattr(det.model, "model") else det.category_mapping
    else:
        from ultralytics import YOLO
        model = YOLO(a.weights)
        names = model.names

    cap = cv2.VideoCapture(0 if a.source == "0" else a.source)
    if not cap.isOpened():
        raise SystemExit(f"cannot open {a.source}")
    fps_in = cap.get(cv2.CAP_PROP_FPS) or 25
    W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    px_per_inch = a.px_per_inch or (W / a.fabric_width_in)

    # Yards/frame from speed: m/min * (1 min / 60 s) * (1 frame_dt s) * (1.0936 yd/m)
    yd_per_frame = (a.fabric_speed_mpm / 60.0) * (1.0 / fps_in) * 1.0936

    encoder_rows = load_encoder(a.encoder_csv)

    db = DefectDB(out / "fabric.db")
    db.start_run(a.source, a.fabric_width_in, px_per_inch,
                 notes=f"speed={a.fabric_speed_mpm}m/min sahi={a.sahi}")

    writer = cv2.VideoWriter(str(out / "annotated.mp4"),
                             cv2.VideoWriter_fourcc(*"mp4v"), fps_in, (W, H))

    # rolling defect points within last 100 yd window
    point_window = deque()  # (yd, points)
    track_peak_pts = {}     # track_id -> int
    next_naive_id = 1
    prev_tracks = []
    n = 0; total_yd = 0.0; cum_points = 0
    t_start = time.time()

    # Stream Ultralytics tracker for vanilla path
    if not a.sahi:
        gen = model.track(source=a.source, imgsz=a.imgsz, conf=a.conf, iou=a.iou,
                          device=a.device, persist=True, stream=True,
                          tracker="botsort.yaml", verbose=False)

    def iou_xyxy(b1, b2):
        ix1 = max(b1[0], b2[0]); iy1 = max(b1[1], b2[1])
        ix2 = min(b1[2], b2[2]); iy2 = min(b1[3], b2[3])
        iw = max(0, ix2 - ix1); ih = max(0, iy2 - iy1)
        inter = iw * ih
        u = (b1[2]-b1[0])*(b1[3]-b1[1]) + (b2[2]-b2[0])*(b2[3]-b2[1]) - inter + 1e-9
        return inter / u

    sahi_get = None
    if a.sahi:
        from sahi.predict import get_sliced_prediction as sahi_get_p
        sahi_get = sahi_get_p

    while True:
        if a.sahi:
            ok, frame = cap.read()
            if not ok: break
            r_obj = sahi_get(frame, det,
                             slice_height=a.slice, slice_width=a.slice,
                             overlap_height_ratio=a.overlap, overlap_width_ratio=a.overlap,
                             postprocess_type="GREEDYNMM", postprocess_match_threshold=0.5,
                             verbose=0)
            dets = []
            for op in r_obj.object_prediction_list:
                bb = op.bbox
                dets.append((op.category.id, op.score.value,
                             bb.minx, bb.miny, bb.maxx, bb.maxy, None))
            # naive tracker for SAHI path
            assigned = []
            used = set()
            for d in dets:
                cls, sc, x1, y1, x2, y2, _ = d
                best_j = -1; best_iou = 0.30
                for j, (tid, tcls, tbox) in enumerate(prev_tracks):
                    if j in used or tcls != cls: continue
                    ii = iou_xyxy(tbox, (x1, y1, x2, y2))
                    if ii > best_iou:
                        best_iou = ii; best_j = j
                if best_j >= 0:
                    tid = prev_tracks[best_j][0]; used.add(best_j)
                else:
                    tid = next_naive_id; next_naive_id += 1
                assigned.append((tid, cls, sc, x1, y1, x2, y2))
            prev_tracks = [(tid, cls, (x1,y1,x2,y2)) for (tid,cls,_,x1,y1,x2,y2) in assigned]
        else:
            try:
                r = next(gen)
            except StopIteration:
                break
            frame = r.orig_img
            assigned = []
            if r.boxes is None or r.boxes.id is None:
                pass
            else:
                ids = r.boxes.id.int().cpu().tolist()
                clses = r.boxes.cls.int().cpu().tolist()
                scores = r.boxes.conf.cpu().tolist()
                xyxys = r.boxes.xyxy.cpu().tolist()
                for tid, cls, sc, (x1,y1,x2,y2) in zip(ids, clses, scores, xyxys):
                    assigned.append((tid, cls, sc, x1, y1, x2, y2))

        n += 1
        ts_s = n / fps_in

        # yard accumulator priority: encoder > speed
        if encoder_rows:
            yd_now = encoder_yards(encoder_rows, ts_s) or total_yd
            total_yd = yd_now
        else:
            total_yd += yd_per_frame
        if n % int(max(1, fps_in)) == 0:
            db.log_yards(ts_s, total_yd)

        for tid, cls, sc, x1, y1, x2, y2 in assigned:
            longest_px = max(x2 - x1, y2 - y1)
            longest_in = longest_px / px_per_inch
            is_hole = (names[cls].lower() in ("hole", "holes"))
            pts = four_point(longest_in, is_hole)

            prev = track_peak_pts.get(tid, 0)
            if pts > prev:
                delta = pts - prev
                track_peak_pts[tid] = pts
                cum_points += delta
                point_window.append((total_yd, delta))

                # snapshot
                if a.save_snapshots:
                    crop = frame[max(0,int(y1)):int(y2), max(0,int(x1)):int(x2)]
                    if crop.size > 0:
                        import cv2 as _cv
                        _cv.imwrite(str(snap_dir / f"track{tid:05d}_{names[cls]}.jpg"), crop)

            db.log_defect(n, ts_s, tid, names[cls],
                          (x1, y1, x2, y2), longest_in, sc, pts)

            color = (0, 255, 0) if not is_hole else (0, 165, 255)
            cv2.rectangle(frame, (int(x1), int(y1)), (int(x2), int(y2)), color, 2)
            cv2.putText(frame, f"#{tid} {names[cls]} {sc:.2f} {pts}p",
                        (int(x1), max(15, int(y1) - 6)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv2.LINE_AA)

        # rolling 100-yd window
        while point_window and total_yd - point_window[0][0] > 100:
            point_window.popleft()
        rolling_pts = sum(p for _, p in point_window)
        rolling_yd = max(1e-3, min(100, total_yd))
        p100 = rolling_pts / rolling_yd * 100
        grade = grade_label(p100)

        elapsed = time.time() - t_start
        fps_now = n / max(1e-3, elapsed)
        hud = [
            f"FPS {fps_now:.1f}  frame {n}",
            f"yards {total_yd:.2f}  cum_pts {cum_points}",
            f"100yd-pts {p100:.1f}  grade {grade}",
        ]
        for i, t in enumerate(hud):
            cv2.putText(frame, t, (10, 25 + i * 22),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2, cv2.LINE_AA)

        writer.write(frame)
        if a.show:
            cv2.imshow("tracker_v2", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"): break

        if n % 50 == 0: db.commit()

    db.end_run()
    cap.release(); writer.release()
    if a.show:
        import cv2 as _cv; _cv.destroyAllWindows()
    print(f"frames={n}  unique_tracks={len(track_peak_pts)}  total_yd={total_yd:.2f}")
    print(f"final cum_points={cum_points}  rolling100 grade={grade}")
    print(f"db: {out / 'fabric.db'}  video: {out / 'annotated.mp4'}")

if __name__ == "__main__":
    main()
