"""Phase 1 follow-up: two loose ends left after rerun_phase1.py.

Run this yourself, then tell Claude it finished. Everything writes JSON to
phase1_artifacts/ so nothing needs to be pasted back by hand.

    python phase1_followup.py                # both steps
    python phase1_followup.py --only rect    # just the rect ablation
    python phase1_followup.py --only benchcpu

Step 1  rect      Explains why every exported format reports an identical
                  mAP@0.5 = 0.67 while the .pt checkpoint reports 0.76.
                  Hypothesis: Ultralytics validates exported models at a fixed
                  square 640x640, but validates .pt with rectangular batching.
                  If rect=False on the .pt checkpoint also lands near 0.67, the
                  identical numbers are correct behaviour, not a broken
                  validation path, and the paper can say so.

Step 2  benchcpu  Re-measures the CPU benchmark on an idle machine. The paper
                  claims OpenVINO INT8 at 42.2 FPS / 3.6x; today's run under
                  load measured 30.0 FPS / 2.7x. Close every other program
                  before running this one.

BEFORE RUNNING STEP 2: close browsers, editors and anything else using CPU.
The whole point of the step is an uncontended measurement.
"""
import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path("D:/Local Disk (B)/Thesis")
V11S = ROOT / "Claude_Modified_YOLOv11s"
OUT = V11S / "phase1_artifacts"
CODES = V11S / "Codes"

W_V11S = V11S / "runs_v2/fabric_v2/weights/best.pt"
WEIGHTS_DIR = V11S / "runs_v2/fabric_v2/weights"
DATA_4C = OUT / "data_4class.yaml"

STATUS = []


def record(step, ok, detail=""):
    STATUS.append({"step": step, "ok": ok, "detail": detail})
    print("[" + ("OK  " if ok else "FAIL") + "] " + step + ("  " + detail if detail else ""),
          flush=True)


# ---------------------------------------------------------------- step 1
def step_rect():
    from ultralytics import YOLO

    out = {}
    for rect in (True, False):
        m = YOLO(str(W_V11S))
        r = m.val(
            data=str(DATA_4C), split="test", imgsz=640, device=0,
            conf=0.001, iou=0.7, rect=rect, plots=False, verbose=False,
            project=str(OUT / "val_rect"), name="rect_" + str(rect), exist_ok=True,
        )
        out["rect_" + str(rect)] = {
            "mAP50": round(float(r.box.map50), 4),
            "mAP50_95": round(float(r.box.map), 4),
            "P": round(float(r.box.mp), 4),
            "R": round(float(r.box.mr), 4),
        }

    a = out["rect_True"]["mAP50"]
    b = out["rect_False"]["mAP50"]
    exported = 0.67  # what every FP32 export reports
    verdict = (
        "CONFIRMED: square-input validation explains the gap; the identical "
        "exported-format numbers are correct behaviour, not a broken validator."
        if abs(b - exported) < 0.02 else
        "NOT CONFIRMED: rect=False does not reproduce the exported-format number. "
        "The shared 0.67 across formats needs a different explanation before "
        "the accuracy column can be published."
    )
    payload = {
        "weights": str(W_V11S),
        "data": str(DATA_4C),
        "imgsz": 640, "conf": 0.001, "nms_iou": 0.7, "device": "cuda:0",
        "results": out,
        "exported_format_mAP50": exported,
        "verdict": verdict,
        "generated": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    (OUT / "rect_ablation.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    record("1 rect", True, "rect=True " + str(a) + "  rect=False " + str(b)
           + "  exported " + str(exported))
    print("      " + verdict, flush=True)


# ---------------------------------------------------------------- step 2
def step_benchcpu(n_iter):
    script = CODES / "bench_formats.py"
    outdir = OUT / "bench_cpu_clean"
    cmd = [
        sys.executable, str(script),
        "--weights-dir", str(WEIGHTS_DIR),
        "--data", str(DATA_4C),
        "--imgsz", "640",
        "--device", "cpu",
        "--n-iter", str(n_iter),
        "--out", str(outdir),
    ]
    r = subprocess.run(cmd, capture_output=True, text=True)
    src = outdir / "summary.json"
    if not src.exists():
        record("2 benchcpu", False, (r.stderr or r.stdout)[-300:])
        return
    rows = json.loads(src.read_text(encoding="utf-8"))

    def get(fmt, key):
        for x in rows:
            if x.get("format") == fmt:
                return x.get(key)
        return None

    pt = get("pt", "p50_ms")
    ov = get("openvino_int8", "p50_ms")
    speedup = round(pt / ov, 2) if pt and ov else None
    payload = {
        "device": "cpu",
        "device_label": "AMD Ryzen 7 5800X, 16 threads",
        "imgsz": 640, "n_warm": 5, "n_iter": n_iter,
        "data": str(DATA_4C),
        "note": (
            "Uncontended re-measurement. The paper as written claims OpenVINO INT8 "
            "at 42.2 FPS and a 3.6x speedup over native PyTorch; a contended run on "
            "2026-08-22 measured 30.0 FPS and 2.7x. Use whichever of the two runs was "
            "made on an idle machine, and state the thread count and load conditions."
        ),
        "openvino_int8_speedup_over_pt": speedup,
        "rows": rows,
        "generated": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    (OUT / "summary_cpu_clean.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    record("2 benchcpu", True,
           "pt p50=" + str(pt) + "ms  openvino_int8 p50=" + str(ov)
           + "ms  speedup=" + str(speedup) + "x")


STEPS = ["rect", "benchcpu"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="*", default=None)
    ap.add_argument("--skip", nargs="*", default=[])
    ap.add_argument("--n-iter", type=int, default=50)
    a = ap.parse_args()
    todo = [s for s in (a.only or STEPS) if s not in a.skip]
    OUT.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    def run(name, fn):
        if name not in todo:
            return
        try:
            fn()
        except Exception as e:
            record(name, False, type(e).__name__ + ": " + str(e)[:200])

    run("rect", step_rect)
    run("benchcpu", lambda: step_benchcpu(a.n_iter))

    (OUT / "phase1_followup_status.json").write_text(
        json.dumps({"status": STATUS, "seconds": round(time.time() - t0, 1)}, indent=2),
        encoding="utf-8")
    print("")
    print("=" * 72)
    print("FOLLOW-UP SUMMARY   (" + str(round((time.time() - t0) / 60, 1)) + " min)")
    print("=" * 72)
    for s in STATUS:
        print(("  OK   " if s["ok"] else "  FAIL ") + s["step"] + "  " + s["detail"])
    print("")
    print("artifacts: " + str(OUT))


if __name__ == "__main__":
    main()
