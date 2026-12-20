"""Phase 3 -- retrain and re-evaluate everything on Fabric_Dataset_v3, the split in which no source
photograph appears in more than one split (see build_dataset_v3.py).

Steps, in priority order. Every step is resume-safe: it writes a JSON marker to the artifact
directory and is skipped when that marker exists. Training and evaluation run in child processes
so GPU memory is released between steps. A crash or power cut loses at most the step in flight;
rerunning the command resumes training from weights/last.pt.

    r4         YOLO11s @640, full recipe (the proposed model)
    eval4      proposed model on the four-class test split
    r1 r2 r3   ablation rungs, base recipe
    eval3      every rung (and the published train9 checkpoint) on the matched three-class test split
    ladder     attribution table
    bootstrap  per-class 95% bootstrap CIs
    confusion  confusion matrix at conf 0.30
    export     deployment formats for the proposed model
    bench      process-isolated CPU benchmark (waits for an idle CPU)
    sahi       vanilla vs SAHI
    demo       tracker + Four-Point pipeline on the demo video
    nosyn      proposed recipe without synthetic images (the dataset's contribution)
    seeds      proposed recipe at seeds 1 and 2
    summary    one JSON with every headline number

GPU steps first wait until the GPU is actually free (another program -- a game, another training
run -- can hold most of the 8 GB), checking once a minute inside this process.

Usage:
    python Codes/phase3_pipeline.py                  full run
    python Codes/phase3_pipeline.py --smoke          1-epoch end-to-end check in *_smoke directories
    python Codes/phase3_pipeline.py --only r4,eval4
"""
import argparse
import csv
import json
import os
import shutil
import sqlite3
import subprocess
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

CODES = Path(__file__).resolve().parent
ROOT = CODES.parent
THESIS = ROOT.parent
DATA_ART = ROOT / "phase3_artifacts"
DATA_4C = DATA_ART / "data_4class.yaml"
DATA_3C = DATA_ART / "data_3class.yaml"
DATASET = ROOT / "Fabric_Dataset_v3"
W_YOLO11S = ROOT / "yolo11s.pt"
W_YOLOV10M = THESIS / "yolov10m.pt"
W_TRAIN9 = THESIS / "runs" / "detect" / "train9" / "weights" / "best.pt"
DEMO_VIDEO = THESIS / "runs" / "Fabric defect.mp4"
PY = sys.executable
NAMES = ["hole", "horizontal_line", "vertical_line", "stain"]

# train9's argument set, as used for the phase-2 ladder (batch and optimizer pinned)
BASE = dict(epochs=100, batch=8, optimizer="SGD", lr0=0.01, lrf=0.01, momentum=0.937, weight_decay=0.0005,
            warmup_epochs=3.0, cos_lr=False, patience=100, close_mosaic=10, workers=4, seed=0,
            deterministic=True, amp=True, hsv_h=0.015, hsv_s=0.7, hsv_v=0.4, degrees=0.0, translate=0.1,
            scale=0.5, shear=0.0, perspective=0.0, flipud=0.0, fliplr=0.5, mosaic=1.0, mixup=0.0,
            copy_paste=0.0, erasing=0.4)
# runs_v2/fabric_v2/args.yaml, verbatim
FULL = dict(epochs=300, patience=30, batch=8, optimizer="AdamW", lr0=0.001, lrf=0.01, momentum=0.937,
            weight_decay=0.0005, warmup_epochs=3.0, warmup_momentum=0.8, warmup_bias_lr=0.1, cos_lr=True,
            close_mosaic=20, amp=True, seed=0, deterministic=True, workers=4, nbs=64, hsv_h=0.015,
            hsv_s=0.5, hsv_v=0.4, degrees=10.0, translate=0.1, scale=0.5, shear=2.0, perspective=0.0,
            flipud=0.5, fliplr=0.5, mosaic=1.0, mixup=0.15, cutmix=0.0, copy_paste=0.3,
            copy_paste_mode="flip", auto_augment="randaugment", erasing=0.4)

RUNGS = {
    "R4_v11s_640_full": dict(weights=W_YOLO11S, imgsz=640, recipe=FULL, data="4c", arch="YOLO11s"),
    "R1_v10m_320_base": dict(weights=W_YOLOV10M, imgsz=320, recipe=BASE, data="4c", arch="YOLOv10m"),
    "R2_v11s_320_base": dict(weights=W_YOLO11S, imgsz=320, recipe=BASE, data="4c", arch="YOLO11s"),
    "R3_v11s_640_base": dict(weights=W_YOLO11S, imgsz=640, recipe=BASE, data="4c", arch="YOLO11s"),
    "R4_nosyn": dict(weights=W_YOLO11S, imgsz=640, recipe=FULL, data="nosyn", arch="YOLO11s"),
    "R4_seed1": dict(weights=W_YOLO11S, imgsz=640, recipe={**FULL, "seed": 1}, data="4c", arch="YOLO11s"),
    "R4_seed2": dict(weights=W_YOLO11S, imgsz=640, recipe={**FULL, "seed": 2}, data="4c", arch="YOLO11s"),
}
LADDER = ["R1_v10m_320_base", "R2_v11s_320_base", "R3_v11s_640_base", "R4_v11s_640_full"]

SMOKE = False
ART = DATA_ART
RUNS = ROOT / "runs_v3"
STATUS = []


# ------------------------------------------------------------------ small helpers
def now():
    return time.strftime("%Y-%m-%d %H:%M:%S")


def log(msg):
    print("[" + now() + "] " + msg, flush=True)


def dump(name, payload):
    (ART / name).write_text(json.dumps(payload, indent=2), encoding="utf-8")


def load(name):
    p = ART / name
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def save_status(current=None, note=None):
    dump("phase3_status.json", {"smoke": SMOKE, "current": current, "note": note, "steps": STATUS, "updated": now()})


def record(step, ok, detail=""):
    STATUS.append({"step": step, "ok": ok, "detail": detail, "at": now()})
    log(("OK   " if ok else "FAIL ") + step + ("  " + detail if detail else ""))
    save_status()


def gpu_state():
    try:
        r = subprocess.run(["nvidia-smi", "--query-gpu=memory.free,memory.used,utilization.gpu",
                            "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=30)
        free, used, util = [int(float(x)) for x in r.stdout.strip().splitlines()[0].split(",")]
        return free, used, util
    except Exception:
        return None


def gpu_free_now(need_free=4000):
    st = gpu_state()
    return st is not None and st[0] >= need_free and st[2] <= 40


# other GPU jobs on this machine that must finish first (the UNLV segmentation overnight batch)
BLOCKING_CMDLINES = ["run_overnight.bat", "train_seg.py"]


def other_gpu_jobs():
    try:
        import psutil
        hits = []
        for p in psutil.process_iter(["pid", "cmdline"]):
            cmd = " ".join(p.info.get("cmdline") or [])
            if any(pat in cmd for pat in BLOCKING_CMDLINES):
                hits.append(p.info["pid"])
        return hits
    except Exception:
        return []


def wait_gpu(label, need_free=5000, max_util=35, max_hours=30):
    if SMOKE:
        return True
    t0, streak, last_note = time.time(), 0, 0
    while True:
        st = gpu_state()
        if st is None:
            return True
        free, used, util = st
        blockers = other_gpu_jobs()
        streak = streak + 1 if (free >= need_free and util <= max_util and not blockers) else 0
        if streak >= 6:
            if time.time() - t0 > 90:
                log("GPU free for %s after %.0f min" % (label, (time.time() - t0) / 60))
            return True
        if time.time() - last_note > 600:
            note = "waiting for GPU before %s: free %d MiB, used %d MiB, util %d%%, other GPU jobs %s" % (label, free, used, util, blockers)
            log(note)
            save_status(current=label, note=note)
            last_note = time.time()
        if time.time() - t0 > max_hours * 3600:
            return False
        time.sleep(30)


def wait_cpu(label, max_pct=20, max_hours=4):
    import psutil
    t0, streak, samples = time.time(), 0, []
    while True:
        pct = psutil.cpu_percent(interval=10)
        samples.append(pct)
        streak = streak + 1 if pct <= max_pct else 0
        if streak >= 3 or SMOKE:
            return {"idle": True, "last_pct": pct, "waited_min": round((time.time() - t0) / 60, 1)}
        if len(samples) % 60 == 0:
            note = "waiting for idle CPU before %s: %.0f%%" % (label, pct)
            log(note)
            save_status(current=label, note=note)
        if time.time() - t0 > max_hours * 3600:
            return {"idle": False, "last_pct": pct, "waited_min": round((time.time() - t0) / 60, 1),
                    "median_pct_last_hour": sorted(samples[-360:])[len(samples[-360:]) // 2]}
        time.sleep(20)


def run_child(args, logname, env_extra=None):
    (ART / "logs").mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, PYTHONIOENCODING="utf-8", **(env_extra or {}))
    with open(ART / "logs" / logname, "a", encoding="utf-8") as fh:
        fh.write("\n===== " + now() + "  " + " ".join(str(a) for a in args) + "\n")
        fh.flush()
        return subprocess.run([PY] + [str(a) for a in args], stdout=fh, stderr=subprocess.STDOUT,
                              env=env, cwd=str(ROOT)).returncode


def self_child(args, logname):
    return run_child([CODES / "phase3_pipeline.py"] + args + (["--smoke"] if SMOKE else []), logname)


def nosyn_yaml():
    lst = ART / "train_nosyn.txt"
    imgs = sorted(p for p in (DATASET / "train" / "images").iterdir() if not p.name.startswith("syn_"))
    lst.write_text("\n".join(p.as_posix() for p in imgs) + "\n", encoding="utf-8")
    y = ART / "data_4class_nosyn.yaml"
    y.write_text("path: %s\ntrain: %s\nval: valid/images\ntest: test/images\n\nnc: 4\nnames:\n%s"
                 % (DATASET.as_posix(), lst.as_posix(), "".join("  - %s\n" % n for n in NAMES)), encoding="utf-8")
    return y


def results_summary(run_dir, target_epochs):
    f = run_dir / "results.csv"
    if not f.exists():
        return {}
    rows = [{k.strip(): v for k, v in r.items()} for r in csv.DictReader(open(f, encoding="utf-8"))]
    if not rows:
        return {}
    fit = lambda r: 0.1 * float(r["metrics/mAP50(B)"]) + 0.9 * float(r["metrics/mAP50-95(B)"])
    best = max(rows, key=fit)
    last = rows[-1]
    return {"last_epoch": int(float(last["epoch"])), "target_epochs": target_epochs,
            "early_stopped": int(float(last["epoch"])) < target_epochs,
            "train_minutes": round(float(last["time"]) / 60, 1),
            "best_epoch_by_fitness": int(float(best["epoch"])),
            "best_val_mAP50": float(best["metrics/mAP50(B)"]), "best_val_mAP50_95": float(best["metrics/mAP50-95(B)"])}


def weights_of(tag):
    return RUNS / tag / "weights" / "best.pt"


def test_instances(labels_dir):
    c = Counter()
    n_img = 0
    for f in Path(labels_dir).glob("*.txt"):
        n_img += 1
        for ln in f.read_text(encoding="utf-8").splitlines():
            if len(ln.split()) >= 5:
                c[NAMES[int(ln.split()[0])]] += 1
    return {"images": n_img, "instances": dict(c), "total": sum(c.values())}


# ------------------------------------------------------------------ child workers
def worker_train(tag):
    from ultralytics import YOLO
    cfg = RUNGS[tag]
    recipe = dict(cfg["recipe"])
    if SMOKE:
        recipe.update(epochs=1, patience=1, fraction=0.1, batch=4, workers=0)
    data = DATA_4C if cfg["data"] == "4c" else nosyn_yaml()
    out_dir = RUNS / tag
    last = out_dir / "weights" / "last.pt"
    device = 0 if (not SMOKE or gpu_free_now()) else "cpu"
    if last.exists():
        try:
            log("resuming " + tag + " from " + str(last))
            YOLO(str(last)).train(resume=True)
            return
        except Exception as e:
            msg = str(e).lower()
            if "nothing to resume" in msg or "is finished" in msg or "finished" in msg:
                log("already finished: " + str(e)[:200])
                return
            raise
    YOLO(str(cfg["weights"])).train(data=str(data), imgsz=cfg["imgsz"], device=device, project=str(RUNS),
                                    name=tag, exist_ok=True, val=True, plots=not SMOKE, verbose=True, **recipe)


def worker_eval(weights, data, imgsz, out_name):
    from ultralytics import YOLO
    m = YOLO(weights)
    device = 0 if gpu_free_now(2000) else "cpu"
    res = m.val(data=data, split="test", imgsz=int(imgsz), device=device, conf=0.001, iou=0.7, plots=False,
                verbose=False, project=str(ART / "val_runs"), name=out_name.replace(".json", ""), exist_ok=True)
    b = res.box
    names = list(m.names.values()) if isinstance(m.names, dict) else list(m.names)
    per_class = {}
    for i, ap50 in enumerate(b.ap50):
        idx = int(b.ap_class_index[i])
        per_class[names[idx]] = {"mAP50": round(float(ap50), 4), "mAP50_95": round(float(b.ap[i]), 4),
                                 "P": round(float(b.p[i]), 4), "R": round(float(b.r[i]), 4)}
    dump(out_name, {"weights": str(weights), "data": str(data), "split": "test", "imgsz": int(imgsz),
                    "conf": 0.001, "nms_iou": 0.7, "device": str(device),
                    "overall": {"P": round(float(b.mp), 4), "R": round(float(b.mr), 4),
                                "mAP50": round(float(b.map50), 4), "mAP50_95": round(float(b.map), 4)},
                    "per_class": per_class, "generated": now()})


# ------------------------------------------------------------------ parent steps
def step_train(tag):
    marker = "phase3_train_%s.json" % tag
    if load(marker):
        record("train " + tag, True, "already trained")
        return True
    if not wait_gpu("train " + tag):
        record("train " + tag, False, "GPU still busy after the wait cap")
        return False
    save_status(current="train " + tag)
    t0 = time.time()
    rc = self_child(["--worker", "train", "--tag", tag], "train_%s.log" % tag)
    best = weights_of(tag)
    if rc != 0 or not best.exists():
        record("train " + tag, False, "child exit %d; see logs/train_%s.log" % (rc, tag))
        return False
    cfg = RUNGS[tag]
    info = {"tag": tag, "arch": cfg["arch"], "pretrained": str(cfg["weights"]), "imgsz": cfg["imgsz"],
            "data": cfg["data"], "recipe": cfg["recipe"], "smoke": SMOKE, "run_dir": str(RUNS / tag),
            "wall_minutes_this_process": round((time.time() - t0) / 60, 1),
            **results_summary(RUNS / tag, 1 if SMOKE else cfg["recipe"]["epochs"]), "generated": now()}
    dump(marker, info)
    record("train " + tag, True, "%s epochs, best %s, %.0f min" % (info.get("last_epoch"), info.get("best_epoch_by_fitness"),
                                                                  info.get("train_minutes", 0)))
    return True


def step_eval(tag, which):
    out = "phase3_eval%s_%s.json" % (which, tag)
    if load(out):
        return True
    w = W_TRAIN9 if tag == "train9_published" else weights_of(tag)
    if not Path(w).exists():
        record("eval%s %s" % (which, tag), False, "weights missing")
        return False
    imgsz = 320 if tag == "train9_published" else RUNGS[tag]["imgsz"]
    wait_gpu("eval " + tag, need_free=2000)
    rc = self_child(["--worker", "eval", "--weights", w, "--data", DATA_4C if which == "4" else DATA_3C,
                     "--imgsz", imgsz, "--out-name", out], "eval.log")
    r = load(out)
    if rc != 0 or not r:
        record("eval%s %s" % (which, tag), False, "child exit %d; see logs/eval.log" % rc)
        return False
    o = r["overall"]
    record("eval%s %s" % (which, tag), True, "mAP50 %.4f  mAP50-95 %.4f  P %.3f  R %.3f" % (o["mAP50"], o["mAP50_95"], o["P"], o["R"]))
    return True


def step_ladder():
    ev = {t: load("phase3_eval3_%s.json" % t) for t in LADDER}
    missing = [t for t, v in ev.items() if not v]
    if missing:
        record("ladder", False, "missing: " + ", ".join(missing))
        return

    def delta(a, b, key):
        lo, hi = ev[a]["overall"][key], ev[b]["overall"][key]
        return {"from": lo, "to": hi, "abs": round(hi - lo, 4), "rel_pct": round((hi / lo - 1) * 100, 1) if lo else None}

    steps = [("architecture", LADDER[0], LADDER[1]), ("resolution", LADDER[1], LADDER[2]), ("training recipe", LADDER[2], LADDER[3])]
    ladder = [{"factor": f, "mAP50": delta(a, b, "mAP50"), "mAP50_95": delta(a, b, "mAP50_95")} for f, a, b in steps]
    total = {"mAP50": delta(LADDER[0], LADDER[3], "mAP50"), "mAP50_95": delta(LADDER[0], LADDER[3], "mAP50_95")}
    for row in ladder:
        row["share_of_total_mAP50_pct"] = round(100 * row["mAP50"]["abs"] / total["mAP50"]["abs"], 1) if total["mAP50"]["abs"] else None
    t3 = test_instances(DATA_ART / "test_3class" / "test" / "labels")
    leaked = load("phase3_eval3_train9_published.json")
    dump("phase3_ladder.json", {
        "protocol": "All rungs train on Fabric_Dataset_v3/train (source-photograph-grouped split) and are scored "
                    "on the matched three-class test set at their own training resolution, conf=0.001, NMS IoU 0.7.",
        "test_3class": t3, "rungs": {t: ev[t]["overall"] for t in LADDER}, "ladder": ladder, "total": total,
        "published_train9_on_v3_matched_test": leaked["overall"] if leaked else None, "generated": now()})
    record("ladder", True, "total mAP50 %.4f -> %.4f (%+.1f%%); shares %s" % (
        total["mAP50"]["from"], total["mAP50"]["to"], total["mAP50"]["rel_pct"] or 0,
        [r["share_of_total_mAP50_pct"] for r in ladder]))


def step_bootstrap():
    out = ART / "phase3_bootstrap_ci.json"
    if out.exists():
        return
    wait_gpu("bootstrap", need_free=2000)
    rc = run_child([CODES / "bootstrap_ci_v3.py", "--weights", weights_of("R4_v11s_640_full"), "--data", DATA_4C,
                    "--n", 20 if SMOKE else 2000, "--device", "0" if gpu_free_now(2000) else "cpu",
                    "--project", ART / "val_runs", "--out", out], "bootstrap.log")
    r = load("phase3_bootstrap_ci.json")
    record("bootstrap", rc == 0 and r is not None,
           ("sanity passes %s" % r["sanity"]["passes"]) if r else "child exit %d" % rc)


def step_confusion():
    out = ART / "phase3_confusion_matrix_conf030.json"
    if out.exists():
        return
    rc = run_child([CODES / "confusion_matrix_conf030.py"], "confusion.log",
                   {"CM_WEIGHTS": str(weights_of("R4_v11s_640_full")), "CM_DATA": str(DATA_4C), "CM_OUT": str(out)})
    r = load(out.name)
    record("confusion", rc == 0 and r is not None,
           str({k: (v["recall_at_conf"], v["precision_at_conf"]) for k, v in r["per_class"].items()}) if r else "child exit %d" % rc)


def step_export():
    marker = ART / "exports" / "export_log.json"
    if marker.exists():
        return
    skip = ["onnx_fp16", "engine_fp16", "engine_int8"] + (["tflite_fp32", "tflite_int8"] if SMOKE else [])
    rc = run_child([CODES / "export_all.py", "--weights", weights_of("R4_v11s_640_full"), "--data", DATA_4C,
                    "--out", ART / "exports", "--skip"] + skip, "export.log")
    logj = json.loads(marker.read_text()) if marker.exists() else []
    bad = [x["format"] for x in logj if x.get("error")]
    record("export", rc == 0 and marker.exists() and not bad, "failed: %s" % bad if bad else "ok")


def step_bench():
    out = ART / "summary_cpu_isolated.json"
    if out.exists():
        return
    idle = wait_cpu("bench")
    args = [CODES / "bench_isolated.py", "--device", "cpu"]
    if SMOKE:
        args += ["--repeats", 1, "--n-iter", 3, "--n-warm", 1, "--only", "pt", "pt_square", "onnx_fp32", "openvino_int8"]
    rc = run_child(args, "bench.log", {"BENCH_OUT": str(ART), "BENCH_DATA": str(DATA_4C),
                                        "BENCH_WEIGHTS_DIR": str(weights_of("R4_v11s_640_full").parent)})
    r = load(out.name)
    if r:
        r["cpu_idle_check_before_start"] = idle
        dump(out.name, r)
    record("bench", rc == 0 and r is not None,
           ("openvino_int8 speedup %s (warm); idle=%s" % (r.get("openvino_int8_speedup_over_pt_warm"), idle["idle"])) if r else "child exit %d" % rc)


def step_sahi():
    out = ART / "sahi" / "benchmark.json"
    if out.exists():
        return
    wait_gpu("sahi", need_free=3000)
    rc = run_child([CODES / "benchmark_vanilla_vs_sahi.py", "--weights", weights_of("R4_v11s_640_full"), "--data", DATA_4C,
                    "--imgsz", 640, "--iou", 0.6, "--device", "0" if gpu_free_now(2000) else "cpu", "--out", ART / "sahi"], "sahi.log")
    ok = rc == 0 and out.exists()
    detail = "child exit %d" % rc
    if ok:
        j = json.loads(out.read_text())
        detail = "vanilla mAP50 %.3f, SAHI %.3f" % (j["vanilla"]["mAP50"], j["sahi"]["mAP50_per_image_mean"])
    record("sahi", ok, detail)


def step_demo():
    out_json = ART / "phase3_demo.json"
    if out_json.exists():
        return
    out_dir = ART / "demo"
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True)
    wait_gpu("demo", need_free=3000)
    t0 = time.time()
    rc = run_child([CODES / "tracker_v2.py", "--weights", weights_of("R4_v11s_640_full"), "--source", DEMO_VIDEO,
                    "--out", out_dir, "--device", "0" if gpu_free_now(2000) else "cpu"], "demo.log")
    wall = time.time() - t0
    db = out_dir / "fabric.db"
    if rc != 0 or not db.exists():
        record("demo", False, "child exit %d" % rc)
        return
    c = sqlite3.connect(str(db))
    run = c.execute("select id, started_at, ended_at, source, fabric_width_in, px_per_inch, notes from runs order by id desc limit 1").fetchone()
    rows = c.execute("select frame, track_id, class, points from defects where run_id=?", (run[0],)).fetchall()
    yards = c.execute("select max(yard_count) from yards where run_id=?", (run[0],)).fetchone()[0] or 0.0
    by_track = defaultdict(list)
    for frame, tid, cls, pts in rows:
        by_track[tid].append((cls, pts, frame))
    majority = {t: Counter(cls for cls, _, _ in v).most_common(1)[0][0] for t, v in by_track.items()}
    peak = {t: max(p for _, p, _ in v) for t, v in by_track.items()}
    pairs = len({(t, cls) for t, v in by_track.items() for cls, _, _ in v})
    frames = max((f for f, _, _, _ in rows), default=0)
    total_pts = sum(peak.values())
    import cv2
    cap = cv2.VideoCapture(str(DEMO_VIDEO))
    n_frames, fps_in = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)), cap.get(cv2.CAP_PROP_FPS)
    ended = run[2] or time.time()
    dump(out_json.name, {
        "source": run[3], "fabric_width_in": run[4], "px_per_inch": run[5], "notes": run[6],
        "video_frames": n_frames, "video_fps": fps_in, "video_seconds": round(n_frames / fps_in, 1) if fps_in else None,
        "pipeline_wall_seconds_db": round(ended - run[1], 1), "child_process_wall_seconds": round(wall, 1),
        "avg_fps_db": round(n_frames / (ended - run[1]), 1) if ended > run[1] else None,
        "detection_rows": len(rows), "last_frame_with_detection": frames,
        "unique_tracks": len(by_track), "tracks_by_majority_class": dict(Counter(majority.values())),
        "track_class_pairs": pairs, "four_point_total_peak_points": total_pts, "yards": round(yards, 2),
        "points_per_100_linear_yd": round(total_pts / yards * 100, 1) if yards else None,
        "points_per_100_sq_yd": round(total_pts * 3600 / (yards * run[4]), 1) if yards else None,
        "generated": now()})
    record("demo", True, "%d tracks, %d points over %.2f yd, %.1f FPS" % (len(by_track), total_pts, yards,
                                                                         n_frames / (ended - run[1]) if ended > run[1] else 0))


def step_summary():
    s = {"dataset": (load("dataset_v3_manifest.json") or json.loads((DATA_ART / "dataset_v3_manifest.json").read_text())),
         "test_4class": test_instances(DATASET / "test" / "labels"),
         "test_3class": test_instances(DATA_ART / "test_3class" / "test" / "labels"),
         "training": {t: load("phase3_train_%s.json" % t) for t in RUNGS},
         "eval4": {t: load("phase3_eval4_%s.json" % t) for t in list(RUNGS)},
         "eval3": {t: load("phase3_eval3_%s.json" % t) for t in list(RUNGS) + ["train9_published"]},
         "ladder": load("phase3_ladder.json"), "bootstrap": load("phase3_bootstrap_ci.json"),
         "confusion": load("phase3_confusion_matrix_conf030.json"), "bench": load("summary_cpu_isolated.json"),
         "sahi": json.loads((ART / "sahi" / "benchmark.json").read_text()) if (ART / "sahi" / "benchmark.json").exists() else None,
         "demo": load("phase3_demo.json"), "status": STATUS, "generated": now()}
    seeds = [s["eval4"][t]["overall"]["mAP50"] for t in ("R4_v11s_640_full", "R4_seed1", "R4_seed2") if s["eval4"].get(t)]
    if len(seeds) >= 2:
        import statistics as st
        s["seed_spread_mAP50_4class"] = {"values": seeds, "mean": round(st.mean(seeds), 4), "sd": round(st.stdev(seeds), 4)}
    s["dataset"] = {k: s["dataset"][k] for k in ("grouping", "v4_photographs_per_split", "splits_real_images", "synthetic", "test_3class", "audit")}
    dump("phase3_summary.json", s)
    record("summary", True, "phase3_summary.json")


PLAN = ["r4", "eval4", "r1", "r2", "r3", "eval3", "ladder", "bootstrap", "confusion", "export", "bench", "sahi", "demo",
        "nosyn", "seeds", "summary"]
SMOKE_PLAN = ["r4", "eval4", "r1", "eval3", "ladder", "bootstrap", "confusion", "export", "bench", "summary"]


def run_step(name):
    if name == "r4":
        return step_train("R4_v11s_640_full")
    if name in ("r1", "r2", "r3"):
        return step_train({"r1": LADDER[0], "r2": LADDER[1], "r3": LADDER[2]}[name])
    if name == "eval4":
        return step_eval("R4_v11s_640_full", "4")
    if name == "eval3":
        for t in LADDER + ["train9_published"]:
            if t == "train9_published" or weights_of(t).exists():
                step_eval(t, "3")
        return True
    if name == "ladder":
        return step_ladder()
    if name == "bootstrap":
        return step_bootstrap()
    if name == "confusion":
        return step_confusion()
    if name == "export":
        return step_export()
    if name == "bench":
        return step_bench()
    if name == "sahi":
        return step_sahi()
    if name == "demo":
        return step_demo()
    if name == "nosyn":
        if step_train("R4_nosyn"):
            step_eval("R4_nosyn", "4")
            step_eval("R4_nosyn", "3")
        return True
    if name == "seeds":
        for t in ("R4_seed1", "R4_seed2"):
            if step_train(t):
                step_eval(t, "4")
                step_eval(t, "3")
        return True
    if name == "summary":
        return step_summary()
    raise SystemExit("unknown step " + name)


def main():
    global SMOKE, ART, RUNS
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--only", default="")
    ap.add_argument("--worker", default=None)
    ap.add_argument("--tag", default=None)
    ap.add_argument("--weights", default=None)
    ap.add_argument("--data", default=None)
    ap.add_argument("--imgsz", default=None)
    ap.add_argument("--out-name", default=None)
    a = ap.parse_args()
    SMOKE = a.smoke
    ART = ROOT / ("phase3_smoke" if SMOKE else "phase3_artifacts")
    RUNS = ROOT / ("runs_v3_smoke" if SMOKE else "runs_v3")
    ART.mkdir(parents=True, exist_ok=True)
    RUNS.mkdir(parents=True, exist_ok=True)

    if a.worker == "train":
        worker_train(a.tag)
        return 0
    if a.worker == "eval":
        worker_eval(a.weights, a.data, a.imgsz, a.out_name)
        return 0

    if not DATA_4C.exists():
        raise SystemExit("run build_dataset_v3.py first")
    plan = [s.strip() for s in a.only.split(",") if s.strip()] or (SMOKE_PLAN if SMOKE else PLAN)
    log("phase 3 %s plan: %s" % ("SMOKE" if SMOKE else "FULL", ", ".join(plan)))
    t0 = time.time()
    for s in plan:
        save_status(current=s)
        try:
            run_step(s)
        except Exception as e:
            record(s, False, "%s: %s" % (type(e).__name__, str(e)[:300]))
    save_status(current=None, note="finished in %.1f h" % ((time.time() - t0) / 3600))
    log("done in %.1f h; %d ok, %d failed" % ((time.time() - t0) / 3600, sum(x["ok"] for x in STATUS),
                                             sum(not x["ok"] for x in STATUS)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
