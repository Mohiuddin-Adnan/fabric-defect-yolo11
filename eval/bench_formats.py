"""Phase D — Benchmark every exported format on the local machine.

Measures:
  - cold-start time (first inference)
  - warm latency p50 / p95 / p99 over N runs
  - throughput FPS
  - peak RAM delta (psutil)
  - mAP@0.5 / mAP@0.5:0.95 on test split (Ultralytics validator)

Usage:
    python bench_formats.py --weights-dir "D:/.../runs_v2/fabric_v2/weights"
"""
import argparse, time, json, gc, os
from pathlib import Path
import statistics as stats

DATA = r"D:/Local Disk (B)/Thesis/Claude_Modified/Fabric_Dataset_v2/data.yaml"

CANDIDATES = [
    ("pt",            "best.pt"),
    ("onnx_fp32",     "best.onnx"),
    ("torchscript",   "best.torchscript"),
    ("openvino_fp32", "best_openvino_model"),
    ("openvino_int8", "best_int8_openvino_model"),
    ("ncnn",          "best_ncnn_model"),
    ("tflite_fp32",   "best_saved_model/best_float32.tflite"),
    ("tflite_int8",   "best_saved_model/best_int8.tflite"),
    ("engine_fp16",   "best.engine"),
    ("engine_int8",   "best_int8.engine"),
]

def parse():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights-dir", required=True, help="folder with best.pt + exported artifacts")
    ap.add_argument("--data", default=DATA)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--device", default="0")
    ap.add_argument("--n-warm", type=int, default=5)
    ap.add_argument("--n-iter", type=int, default=50)
    ap.add_argument("--out", default=r"D:/Local Disk (B)/Thesis/Claude_Modified/runs_v2/bench_formats")
    return ap.parse_args()

def get_rss_mb():
    try:
        import psutil
        return psutil.Process().memory_info().rss / 1024 / 1024
    except Exception:
        return None

def bench_one(label, path, args):
    import numpy as np, cv2
    from ultralytics import YOLO
    if not Path(path).exists():
        return {"format": label, "missing": True}
    print(f"\n=== {label} ({path}) ===")
    rss0 = get_rss_mb()
    t_load_0 = time.time()
    model = YOLO(str(path))
    t_load = time.time() - t_load_0
    rss_loaded = get_rss_mb()

    # Dummy frame for latency benchmark
    dummy = np.random.randint(0, 255, (args.imgsz, args.imgsz, 3), dtype=np.uint8)

    # Cold
    t0 = time.time()
    _ = model.predict(dummy, imgsz=args.imgsz, device=args.device, verbose=False)
    t_cold = time.time() - t0

    # Warm
    for _ in range(args.n_warm):
        model.predict(dummy, imgsz=args.imgsz, device=args.device, verbose=False)

    times = []
    for _ in range(args.n_iter):
        t0 = time.time()
        model.predict(dummy, imgsz=args.imgsz, device=args.device, verbose=False)
        times.append((time.time() - t0) * 1000)
    p50 = stats.median(times)
    p95 = stats.quantiles(times, n=20)[18] if len(times) >= 20 else max(times)
    p99 = stats.quantiles(times, n=100)[98] if len(times) >= 100 else max(times)
    fps = 1000 / p50 if p50 > 0 else 0
    rss_run = get_rss_mb()

    # mAP on test split (only if loadable in val mode — some formats limited)
    mAP50 = mAP = None
    try:
        res = model.val(data=args.data, split="test", imgsz=args.imgsz, device=args.device,
                        plots=False, verbose=False, project=args.out, name=label, exist_ok=True)
        mAP50 = float(res.box.map50)
        mAP = float(res.box.map)
    except Exception as e:
        print(f"  val skipped: {str(e)[:120]}")

    del model; gc.collect()
    return {
        "format": label, "path": str(path),
        "load_s": round(t_load, 3), "cold_s": round(t_cold, 3),
        "p50_ms": round(p50, 2), "p95_ms": round(p95, 2), "p99_ms": round(p99, 2),
        "fps": round(fps, 1),
        "rss_mb_loaded": round(rss_loaded, 1) if rss_loaded else None,
        "rss_mb_run":    round(rss_run, 1) if rss_run else None,
        "mAP50": round(mAP50, 4) if mAP50 is not None else None,
        "mAP50_95": round(mAP, 4) if mAP is not None else None,
    }

def main():
    a = parse()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    base = Path(a.weights_dir)
    results = []
    for label, fname in CANDIDATES:
        path = base / fname
        try:
            results.append(bench_one(label, path, a))
        except Exception as e:
            results.append({"format": label, "error": str(e)[:200]})

    # Pretty table
    cols = ["format", "p50_ms", "p95_ms", "fps", "mAP50", "mAP50_95", "rss_mb_run", "load_s"]
    print("\n\nFINAL TABLE")
    print("-" * 100)
    print(("{:<16}" + " {:>10}" * (len(cols) - 1)).format(*cols))
    for r in results:
        if r.get("missing") or r.get("error"):
            print(f"{r['format']:<16}  {'MISSING/ERR':<10}  {r.get('error','')[:60]}")
            continue
        print(("{:<16}" + " {:>10}" * (len(cols) - 1)).format(
            r["format"],
            r.get("p50_ms", "-"), r.get("p95_ms", "-"),
            r.get("fps", "-"), r.get("mAP50", "-"),
            r.get("mAP50_95", "-"),
            r.get("rss_mb_run", "-"), r.get("load_s", "-"),
        ))
    (out / "summary.json").write_text(json.dumps(results, indent=2))
    print(f"\nsummary: {out / 'summary.json'}")

if __name__ == "__main__":
    main()
