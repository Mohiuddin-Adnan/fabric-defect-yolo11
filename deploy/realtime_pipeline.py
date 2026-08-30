"""Phase C+ — End-to-end realtime pipeline:
  - SAHI sliced detection (or vanilla if --no-sahi)
  - ByteTrack persistence so each defect logs once across frames
  - Four-Point grading aggregator
  - CSV log + annotated video output

Usage:
    python realtime_pipeline.py --weights best.pt --source video.mp4 --fabric-width 60
"""
import argparse, csv, time, math
from collections import defaultdict
from pathlib import Path

def parse():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True)
    ap.add_argument("--source", required=True)
    ap.add_argument("--out", default=r"D:/Local Disk (B)/Thesis/runs_v2/realtime")
    ap.add_argument("--fabric-width-in", type=float, default=60.0,
                    help="fabric width in inches (for Four-Point conversion)")
    ap.add_argument("--px-per-inch", type=float, default=None,
                    help="explicit calibration; overrides fabric-width-in")
    ap.add_argument("--slice", type=int, default=640)
    ap.add_argument("--overlap", type=float, default=0.20)
    ap.add_argument("--conf", type=float, default=0.30)
    ap.add_argument("--iou", type=float, default=0.45)
    ap.add_argument("--imgsz", type=int, default=960)
    ap.add_argument("--device", default="0")
    ap.add_argument("--no-sahi", action="store_true")
    ap.add_argument("--show", action="store_true")
    return ap.parse_args()

def four_point(longest_in, is_hole):
    if is_hole:
        return 4 if longest_in > 1 else 2
    if longest_in <= 3: return 1
    if longest_in <= 6: return 2
    if longest_in <= 9: return 3
    return 4

def grade_total(points, yards_inspected):
    if yards_inspected <= 0: return None, None
    p100 = points / yards_inspected * 100
    if p100 <= 20: return p100, "A"
    if p100 <= 30: return p100, "B"
    if p100 <= 40: return p100, "C"
    return p100, "Reject"

def main():
    a = parse()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    import cv2

    # ----- Detector setup -----
    if a.no_sahi:
        from ultralytics import YOLO
        model = YOLO(a.weights)
        names = model.names
    else:
        from sahi import AutoDetectionModel
        from sahi.predict import get_sliced_prediction
        det = AutoDetectionModel.from_pretrained(
            model_type="ultralytics", model_path=a.weights,
            confidence_threshold=a.conf,
            device="cpu" if a.device == "cpu" else f"cuda:{a.device}",
        )
        # ultralytics names via underlying model
        names = det.model.model.names if hasattr(det.model, "model") else det.category_mapping

    cap = cv2.VideoCapture(0 if a.source == "0" else a.source)
    if not cap.isOpened():
        raise SystemExit(f"cannot open {a.source}")
    fps_in = cap.get(cv2.CAP_PROP_FPS) or 25
    W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    # px->inch calibration
    px_per_inch = a.px_per_inch or (W / a.fabric_width_in)
    print(f"calibration: {px_per_inch:.2f} px/in (frame W={W}, fabric width={a.fabric_width_in} in)")

    writer = cv2.VideoWriter(str(out / "annotated.mp4"),
                             cv2.VideoWriter_fourcc(*"mp4v"), fps_in, (W, H))
    csv_f = open(out / "defects.csv", "w", newline="")
    cw = csv.writer(csv_f)
    cw.writerow(["frame", "track_id", "class", "x1", "y1", "x2", "y2",
                 "longest_in", "score", "points", "timestamp_s"])

    # ----- Tracking via Ultralytics built-in (BoT-SORT). Only valid for non-SAHI fast path.
    # For SAHI: do per-frame greedy IoU tracker between current dets and previous frame.
    prev_tracks = []   # list of (id, cls, box, last_seen_frame)
    next_id = 1
    seen_track_points = {}  # track_id -> max points (avoid double counting)
    total_points = 0
    fabric_yards = 0.0  # estimated based on assumed fabric speed; placeholder
    n_frames = 0
    t0 = time.time()

    while True:
        ok, frame = cap.read()
        if not ok: break
        n_frames += 1

        # --- detect ---
        dets = []   # list of (cls, score, x1, y1, x2, y2)
        if a.no_sahi:
            r = model.predict(frame, imgsz=a.imgsz, conf=a.conf, iou=a.iou,
                              verbose=False, device=a.device)[0]
            for b in r.boxes:
                x1, y1, x2, y2 = b.xyxy[0].tolist()
                dets.append((int(b.cls), float(b.conf), x1, y1, x2, y2))
        else:
            r = get_sliced_prediction(
                frame, det,
                slice_height=a.slice, slice_width=a.slice,
                overlap_height_ratio=a.overlap, overlap_width_ratio=a.overlap,
                postprocess_type="GREEDYNMM", postprocess_match_threshold=0.5, verbose=0,
            )
            for op in r.object_prediction_list:
                b = op.bbox
                dets.append((op.category.id, op.score.value,
                             b.minx, b.miny, b.maxx, b.maxy))

        # --- naive IoU tracking ---
        def iou(a, b):
            ax1, ay1, ax2, ay2 = a; bx1, by1, bx2, by2 = b
            ix1 = max(ax1, bx1); iy1 = max(ay1, by1)
            ix2 = min(ax2, bx2); iy2 = min(ay2, by2)
            iw = max(0, ix2 - ix1); ih = max(0, iy2 - iy1)
            inter = iw * ih
            ua = (ax2 - ax1) * (ay2 - ay1) + (bx2 - bx1) * (by2 - by1) - inter + 1e-9
            return inter / ua

        new_tracks = []
        used = set()
        for d in dets:
            cls, score, x1, y1, x2, y2 = d
            best_j = -1; best_iou = 0.30  # match threshold
            for j, (tid, tcls, tbox, _) in enumerate(prev_tracks):
                if j in used or tcls != cls: continue
                ii = iou(tbox, (x1, y1, x2, y2))
                if ii > best_iou:
                    best_iou = ii; best_j = j
            if best_j >= 0:
                tid = prev_tracks[best_j][0]
                used.add(best_j)
            else:
                tid = next_id; next_id += 1
            new_tracks.append((tid, cls, (x1, y1, x2, y2), n_frames))

            # ---- Four-Point ----
            longest_px = max(x2 - x1, y2 - y1)
            longest_in = longest_px / px_per_inch
            is_hole = (names[cls].lower() in ("hole", "holes"))
            pts = four_point(longest_in, is_hole)

            # only credit each track once at its peak observed size
            prev_pts = seen_track_points.get(tid, 0)
            if pts > prev_pts:
                total_points += (pts - prev_pts)
                seen_track_points[tid] = pts

            cw.writerow([n_frames, tid, names[cls],
                         int(x1), int(y1), int(x2), int(y2),
                         f"{longest_in:.2f}", f"{score:.3f}", pts,
                         f"{n_frames / fps_in:.2f}"])

            color = (0, 255, 0)
            cv2.rectangle(frame, (int(x1), int(y1)), (int(x2), int(y2)), color, 2)
            cv2.putText(frame, f"#{tid} {names[cls]} {score:.2f} ({pts}p)",
                        (int(x1), max(15, int(y1) - 6)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv2.LINE_AA)

        prev_tracks = [t for t in new_tracks]

        elapsed = time.time() - t0
        fps_now = n_frames / max(1e-3, elapsed)
        # rough yard accounting: assume one frame ~ small fabric advance — placeholder 0.01 yd/frame
        fabric_yards = n_frames * 0.01
        p100, grade = grade_total(total_points, fabric_yards) if fabric_yards > 0 else (0, "-")

        hud = [
            f"FPS {fps_now:.1f}",
            f"frame {n_frames}",
            f"defects {len(dets)}  tracks {len(seen_track_points)}",
            f"pts {total_points}  pts/100yd {p100:.1f}  grade {grade}",
        ]
        for i, t in enumerate(hud):
            cv2.putText(frame, t, (10, 25 + i * 22),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2, cv2.LINE_AA)

        writer.write(frame)
        if a.show:
            cv2.imshow("realtime", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"): break

    cap.release(); writer.release(); csv_f.close()
    if a.show: cv2.destroyAllWindows()

    print(f"\nframes={n_frames}  total_time={time.time()-t0:.1f}s  avg_fps={fps_now:.2f}")
    print(f"unique defect tracks: {len(seen_track_points)}")
    print(f"total points: {total_points}  fabric_yards (assumed): {fabric_yards:.2f}")
    print(f"grade: {grade}  ({p100:.1f} pts/100yd)")
    print(f"video: {out / 'annotated.mp4'}")
    print(f"log:   {out / 'defects.csv'}")

if __name__ == "__main__":
    main()
