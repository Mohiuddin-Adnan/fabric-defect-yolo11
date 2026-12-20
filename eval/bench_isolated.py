"""Process-isolated CPU benchmark. Replaces bench_formats.py for the paper's CPU table.

Why this exists
---------------
bench_formats.py loads all eight backends sequentially in a single process.
`del model; gc.collect()` releases the Python object but not the OpenMP and intra-op
thread pools that ONNXRuntime, PyTorch and TensorFlow leave running for the lifetime
of the process. Formats benchmarked later therefore compete for cores with the
thread pools of formats benchmarked earlier, and the effect is large enough to move
the paper's headline number.

Measured evidence, same machine, same artifacts, three runs of bench_formats.py:

    format           contended   device=0*    idle
    pt                   90.97      13.52     92.85     stable
    onnx_fp32            58.57       fail     58.61     stable
    ncnn                 98.35      95.13     96.01     stable
    openvino_fp32        54.69      36.35     73.87     +35%
    openvino_int8        33.34      23.27     37.51     +13%

    * the device=0 run is still a CPU measurement for every row except pt;
      OpenVINO, NCNN and TFLite have no CUDA backend. What matters here is that
      ONNXRuntime and TorchScript failed to load in that run, so OpenVINO ran with
      two fewer thread pools alive and was the fastest of the three runs.

Only OpenVINO moves, and it moves in step with how many backends loaded before it.
This script runs every format in its own subprocess so no format inherits another's
threads, and repeats each measurement so the spread is visible rather than assumed.

Second finding, from the first isolated run (3 repeats)
------------------------------------------------------
Process isolation fixed the ordering effect but exposed a separate one: repeat 0 is
systematically slower for every format that reads a large artifact off disk, and the
penalty survives the warm-up iterations.

    format          rep0     rep1     rep2
    openvino_int8   50.44    26.48    28.68     <- 76% first-repeat penalty
    openvino_fp32   62.30    43.82    49.94
    tflite_int8    308.19   277.88   274.18
    torchscript    139.05   104.04   138.77
    pt              93.88    96.30    87.81     <- flat
    onnx_fp32       58.49    57.87    61.29     <- flat
    ncnn            91.38    87.98    95.22     <- flat

pt, onnx and ncnn are flat; the OpenVINO IR, the TFLite blob and the TorchScript
archive are the ones that move. Cold page cache and first-touch AV scanning, not
thread contention. The script therefore reports two figures: p50_ms over all repeats,
and p50_warm_ms with repeat 0 discarded. Quote p50_warm_ms as steady state and
cold_ms for cold start; do not average the two.

Usage
-----
    python bench_isolated.py                    # 5 repeats, CPU
    python bench_isolated.py --repeats 7
    python bench_isolated.py --only openvino_int8 pt

Close other programs first. This is a latency measurement.
Output: phase1_artifacts/summary_cpu_isolated.json

The `pt_square` row is not a deployment format. It is the PyTorch checkpoint scored
with rect=False, i.e. the same fixed-square input pipeline that exported models are
forced to use, and it is the correct accuracy reference for every exported row.
"""
import argparse
import json
import os
import statistics as stats
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path("D:/Local Disk (B)/Thesis")
V11S = ROOT / "Claude_Modified_YOLOv11s"
OUT = Path(os.environ.get("BENCH_OUT", str(V11S / "phase1_artifacts")))
WEIGHTS_DIR = Path(os.environ.get("BENCH_WEIGHTS_DIR", str(V11S / "runs_v2/fabric_v2/weights")))
DATA_4C = Path(os.environ.get("BENCH_DATA", str(OUT / "data_4class.yaml")))

CANDIDATES = [
    ("pt",            "best.pt",                              True),
    ("pt_square",     "best.pt",                              False),
    ("onnx_fp32",     "best.onnx",                            False),
    ("torchscript",   "best.torchscript",                     False),
    ("openvino_fp32", "best_openvino_model",                  False),
    ("openvino_int8", "best_int8_openvino_model",             False),
    ("ncnn",          "best_ncnn_model",                      False),
    ("tflite_fp32",   "best_saved_model/best_float32.tflite", False),
    ("tflite_int8",   "best_saved_model/best_int8.tflite",    False),
]


# ------------------------------------------------------------------ worker
def worker(label, rel, rect, imgsz, device, n_warm, n_iter, do_val, out_json):
    import numpy as np
    from ultralytics import YOLO

    path = WEIGHTS_DIR / rel
    if not path.exists():
        Path(out_json).write_text(json.dumps({"format": label, "missing": True}), encoding="utf-8")
        return

    def rss_mb():
        try:
            import psutil
            return round(psutil.Process().memory_info().rss / 1024 / 1024)
        except Exception:
            return None

    rss_base = rss_mb()
    model = YOLO(str(path))
    rss_loaded = rss_mb()
    dummy = np.random.randint(0, 255, (imgsz, imgsz, 3), dtype=np.uint8)

    t0 = time.time()
    model.predict(dummy, imgsz=imgsz, device=device, verbose=False)
    t_cold = (time.time() - t0) * 1000

    for _ in range(n_warm):
        model.predict(dummy, imgsz=imgsz, device=device, verbose=False)

    times = []
    for _ in range(n_iter):
        t0 = time.time()
        model.predict(dummy, imgsz=imgsz, device=device, verbose=False)
        times.append((time.time() - t0) * 1000)

    row = {
        "format": label,
        "p50_ms": round(stats.median(times), 3),
        "p95_ms": round(stats.quantiles(times, n=20)[18], 3) if len(times) >= 20 else round(max(times), 3),
        "mean_ms": round(stats.fmean(times), 3),
        "stdev_ms": round(stats.stdev(times), 3) if len(times) > 1 else 0.0,
        "cold_ms": round(t_cold, 1),
        "rss_base_mb": rss_base,
        "rss_loaded_mb": rss_loaded,
        "rss_run_mb": rss_mb(),
        "n_iter": n_iter,
    }
    row["fps"] = round(1000.0 / row["p50_ms"], 2) if row["p50_ms"] else None

    if do_val:
        try:
            res = model.val(data=str(DATA_4C), split="test", imgsz=imgsz, device=device,
                            conf=0.001, iou=0.7, rect=rect, plots=False, verbose=False,
                            project=str(OUT / "bench_isolated_val"), name=label, exist_ok=True)
            row["mAP50"] = round(float(res.box.map50), 4)
            row["mAP50_95"] = round(float(res.box.map), 4)
            row["rect"] = rect
        except Exception as e:
            row["val_error"] = str(e)[:200]

    Path(out_json).write_text(json.dumps(row, indent=2), encoding="utf-8")


# ------------------------------------------------------------------ parent
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--worker", default=None, help=argparse.SUPPRESS)
    ap.add_argument("--rel", default=None, help=argparse.SUPPRESS)
    ap.add_argument("--rect", default=None, help=argparse.SUPPRESS)
    ap.add_argument("--out-json", default=None, help=argparse.SUPPRESS)
    ap.add_argument("--do-val", default=None, help=argparse.SUPPRESS)
    ap.add_argument("--only", nargs="*", default=None)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--n-warm", type=int, default=5)
    ap.add_argument("--n-iter", type=int, default=50)
    ap.add_argument("--repeats", type=int, default=5)
    a = ap.parse_args()

    if a.worker:
        worker(a.worker, a.rel, a.rect == "1", a.imgsz, a.device,
               a.n_warm, a.n_iter, a.do_val == "1", a.out_json)
        return

    OUT.mkdir(parents=True, exist_ok=True)
    tmp = OUT / "_isolated_tmp"
    tmp.mkdir(exist_ok=True)
    todo = [c for c in CANDIDATES if a.only is None or c[0] in a.only]

    t_start = time.time()
    collected = {}
    for rep in range(a.repeats):
        print("")
        print("--- repeat " + str(rep + 1) + " of " + str(a.repeats) + " ---", flush=True)
        for label, rel, rect in todo:
            if not (WEIGHTS_DIR / rel).exists():
                print("  skip   " + label + "  (artifact not found)", flush=True)
                continue
            out_json = tmp / (label + "_" + str(rep) + ".json")
            cmd = [
                sys.executable, str(Path(__file__).resolve()),
                "--worker", label, "--rel", rel,
                "--rect", "1" if rect else "0",
                "--out-json", str(out_json),
                "--do-val", "1" if rep == 0 else "0",
                "--imgsz", str(a.imgsz), "--device", a.device,
                "--n-warm", str(a.n_warm), "--n-iter", str(a.n_iter),
            ]
            env = dict(os.environ)
            r = subprocess.run(cmd, capture_output=True, text=True, env=env)
            if not out_json.exists():
                print("  FAIL   " + label + "  " + (r.stderr or r.stdout)[-160:].replace("\n", " "),
                      flush=True)
                continue
            row = json.loads(out_json.read_text(encoding="utf-8"))
            if row.get("missing"):
                print("  skip   " + label + "  (artifact not found)", flush=True)
                continue
            collected.setdefault(label, []).append(row)
            acc = ""
            if row.get("mAP50") is not None:
                acc = "  mAP50=" + str(row["mAP50"]) + " mAP50-95=" + str(row["mAP50_95"])
            print("  OK     %-14s p50=%8.2f ms  fps=%6.2f%s"
                  % (label, row["p50_ms"], row["fps"], acc), flush=True)

    rows = []
    for label, reps in collected.items():
        p50s = [x["p50_ms"] for x in reps]
        warm = p50s[1:] if len(p50s) > 1 else p50s
        first = reps[0]
        rows.append({
            "format": label,
            "p50_ms": round(stats.median(p50s), 3),
            "p50_min_ms": round(min(p50s), 3),
            "p50_max_ms": round(max(p50s), 3),
            "p50_spread_pct": round((max(p50s) / min(p50s) - 1) * 100, 1) if min(p50s) else None,
            "p50_warm_ms": round(stats.median(warm), 3),
            "p50_warm_spread_pct": round((max(warm) / min(warm) - 1) * 100, 1) if min(warm) else None,
            "fps_warm": round(1000.0 / stats.median(warm), 2),
            "first_repeat_penalty_pct": round((p50s[0] / stats.median(warm) - 1) * 100, 1) if len(p50s) > 1 else None,
            "fps": round(1000.0 / stats.median(p50s), 2),
            "p95_ms": first.get("p95_ms"),
            "cold_ms": first.get("cold_ms"),
            "rss_loaded_mb": first.get("rss_loaded_mb"),
            "rss_run_mb": first.get("rss_run_mb"),
            "mAP50": first.get("mAP50"),
            "mAP50_95": first.get("mAP50_95"),
            "rect": first.get("rect"),
            "repeats": len(reps),
            "all_p50_ms": p50s,
        })

    def get(fmt, key):
        for r in rows:
            if r["format"] == fmt:
                return r.get(key)
        return None

    pt, ov = get("pt", "p50_ms"), get("openvino_int8", "p50_ms")
    ptw, ovw = get("pt", "p50_warm_ms"), get("openvino_int8", "p50_warm_ms")
    payload = {
        "device": a.device,
        "device_label": "AMD Ryzen 7 5800X, 16 threads",
        "imgsz": a.imgsz,
        "n_warm": a.n_warm,
        "n_iter": a.n_iter,
        "repeats": a.repeats,
        "isolation": "one subprocess per format per repeat; no backend inherits another's thread pools",
        "note": (
            "p50_ms is the median across repeats of the per-repeat median. Accuracy is "
            "measured once, on the first repeat. The pt_square row is the PyTorch "
            "checkpoint validated with rect=False, which is the same fixed-square input "
            "pipeline exported models are forced to use; it is the correct accuracy "
            "reference for every exported row, not the rectangular pt row."
        ),
        "openvino_int8_speedup_over_pt": round(pt / ov, 2) if pt and ov else None,
        "openvino_int8_speedup_over_pt_warm": round(ptw / ovw, 2) if ptw and ovw else None,
        "first_repeat_note": (
            "Repeat 0 is systematically slower for formats that read a large artifact "
            "from disk (OpenVINO IR, TFLite blob, TorchScript archive) and the penalty "
            "survives the warm-up iterations. p50_warm_ms discards repeat 0; report it "
            "as the steady-state figure and cite cold_ms separately for cold start."
        ),
        "rows": rows,
        "generated": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    dst = OUT / "summary_cpu_isolated.json"
    dst.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    print("")
    print("=" * 78)
    print("ISOLATED CPU BENCHMARK  (%.1f min, %d repeats)"
          % ((time.time() - t_start) / 60, a.repeats))
    print("=" * 78)
    print("%-15s %9s %9s %9s %8s %8s %9s %7s"
          % ("format", "p50_all", "p50_warm", "fps_warm", "warm+-", "rep0+%", "mAP50", "RAM"))
    for r in rows:
        f = lambda v, w, d: (("%" + str(w) + "." + str(d) + "f") % v) if isinstance(v, (int, float)) else ("%" + str(w) + "s") % "-"
        print("%-15s %s %s %s %7s%% %7s%% %s %7s"
              % (r["format"], f(r["p50_ms"], 9, 2), f(r["p50_warm_ms"], 9, 2),
                 f(r["fps_warm"], 9, 2), r["p50_warm_spread_pct"],
                 r["first_repeat_penalty_pct"],
                 f(r["mAP50"], 9, 4), r.get("rss_run_mb")))
    print("")
    print("openvino_int8 speedup over pt: "
          + str(payload["openvino_int8_speedup_over_pt"]) + "x all repeats, "
          + str(payload["openvino_int8_speedup_over_pt_warm"]) + "x discarding repeat 0")
    print("artifacts: " + str(dst))


if __name__ == "__main__":
    main()
