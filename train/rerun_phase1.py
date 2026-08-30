"""Phase 1 re-run bundle: produce a saved artifact for every number in the paper.

One command:
    python rerun_phase1.py

Every step writes JSON to Codes/../phase1_artifacts/ and is independently skippable.
Failures are recorded and do not abort the run; a status table prints at the end.

Steps
-----
 1  fix-data      Write a data.yaml with a correct `path:` (the shipped one points at
                  a folder that was renamed) and a 3-class variant of the test split.
 2  eval-v11s     YOLO11s on the 4-class test split           -> eval_v11s_4class.json
 3  eval-v26m     YOLO26m on the 4-class test split           -> eval_v26m_4class.json
 4  eval-base     YOLOv10m baseline on the 3-class test split -> eval_baseline_3class_*.json
 5  eval-v11s-3c  YOLO11s on the SAME 3-class test split      -> eval_v11s_3class.json
 6  export-onnx   Re-export ONNX FP32 and FP16 to separate paths
 7  bench-cpu     bench_formats on CPU                        -> summary_cpu.json
 8  bench-gpu     bench_formats on GPU                        -> summary_gpu.json

Why step 4/5 exist
------------------
The baseline (runs/detect/train9) was trained on a 3-class, 407-image dataset at 320 px
and its published numbers come from that dataset's own split. The proposed model is
evaluated on the 121-image 4-class test split. Those are different test sets, so the
current side-by-side table is not a like-for-like comparison. Steps 4 and 5 put both
models on one identical 3-class test set so the comparison is real. The `stain` class
is reported separately as a new capability rather than folded into a delta.
"""
import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path("D:/Local Disk (B)/Thesis")
V11S = ROOT / "Claude_Modified_YOLOv11s"
V26M = ROOT / "Claude_Modified_YOLOv26m"

DATASET = V11S / "Fabric_Dataset_v2"
OUT = V11S / "phase1_artifacts"
CODES = V11S / "Codes"

W_V11S = V11S / "runs_v2/fabric_v2/weights/best.pt"
W_V26M = V26M / "runs/fabric_yolo26/weights/best.pt"
W_BASE = ROOT / "runs/detect/train9/weights/best.pt"
WEIGHTS_DIR = V11S / "runs_v2/fabric_v2/weights"

DATA_4C = OUT / "data_4class.yaml"
DATA_3C = OUT / "data_3class.yaml"
TEST_3C = OUT / "test_3class"

NAMES_4C = ["hole", "horizontal_line", "vertical_line", "stain"]
NAMES_3C = ["hole", "horizontal_line", "vertical_line"]

STATUS = []


def record(step, ok, detail=""):
    STATUS.append({"step": step, "ok": ok, "detail": detail})
    mark = "OK  " if ok else "FAIL"
    print("[" + mark + "] " + step + ("  " + detail if detail else ""), flush=True)


def write_yaml(path, root, names):
    lines = [
        "path: " + str(root).replace(os.sep, "/"),
        "train: train/images",
        "val: valid/images",
        "test: test/images",
        "",
        "nc: " + str(len(names)),
        "names:",
    ]
    for n in names:
        lines.append("  - " + n)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


# ---------------------------------------------------------------- step 1
def step_fix_data():
    OUT.mkdir(parents=True, exist_ok=True)
    write_yaml(DATA_4C, DATASET, NAMES_4C)

    src_img = DATASET / "test/images"
    src_lbl = DATASET / "test/labels"
    dst_img = TEST_3C / "test/images"
    dst_lbl = TEST_3C / "test/labels"
    for d in (dst_img, dst_lbl):
        if d.exists():
            shutil.rmtree(d)
        d.mkdir(parents=True, exist_ok=True)

    # class ids 0,1,2 are identical in both taxonomies (hole / horizontal / vertical).
    # id 3 (stain) does not exist in the baseline model and is dropped.
    n_img = 0
    n_kept = 0
    n_dropped = 0
    n_empty = 0
    for img in sorted(src_img.iterdir()):
        if not img.is_file():
            continue
        shutil.copy2(img, dst_img / img.name)
        n_img += 1
        lbl = src_lbl / (img.stem + ".txt")
        keep = []
        if lbl.exists():
            for line in lbl.read_text(encoding="utf-8").splitlines():
                line = line.strip()
                if not line:
                    continue
                cid = line.split()[0]
                if cid == "3":
                    n_dropped += 1
                else:
                    keep.append(line)
                    n_kept += 1
        (dst_lbl / (img.stem + ".txt")).write_text(
            "\n".join(keep) + ("\n" if keep else ""), encoding="utf-8"
        )
        if not keep:
            n_empty += 1

    write_yaml(DATA_3C, TEST_3C, NAMES_3C)
    # the 3-class set only has a test split; point train/val at it so the loader is happy
    txt = DATA_3C.read_text(encoding="utf-8")
    txt = txt.replace("train: train/images", "train: test/images")
    txt = txt.replace("val: valid/images", "val: test/images")
    DATA_3C.write_text(txt, encoding="utf-8")

    detail = (
        str(n_img) + " images, " + str(n_kept) + " boxes kept, "
        + str(n_dropped) + " stain boxes dropped, " + str(n_empty) + " images now empty"
    )
    (OUT / "test_3class_manifest.json").write_text(
        json.dumps(
            {
                "images": n_img,
                "boxes_kept": n_kept,
                "stain_boxes_dropped": n_dropped,
                "images_with_no_boxes": n_empty,
                "note": "class ids 0/1/2 identical in both taxonomies; id 3 (stain) removed",
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    record("1 fix-data", True, detail)


# ---------------------------------------------------------------- eval helper
def evaluate(tag, weights, data_yaml, imgsz, split="test"):
    from ultralytics import YOLO

    if not Path(weights).exists():
        record(tag, False, "weights not found: " + str(weights))
        return
    m = YOLO(str(weights))
    res = m.val(
        data=str(data_yaml),
        split=split,
        imgsz=imgsz,
        device=0,
        conf=0.001,
        iou=0.7,
        plots=False,
        verbose=False,
        project=str(OUT / "val_runs"),
        name=tag,
        exist_ok=True,
    )
    b = res.box
    names = list(m.names.values()) if isinstance(m.names, dict) else list(m.names)
    per_class = {}
    try:
        for i, ap50 in enumerate(b.ap50):
            idx = int(b.ap_class_index[i])
            per_class[names[idx] if idx < len(names) else str(idx)] = {
                "mAP50": round(float(ap50), 4),
                "mAP50_95": round(float(b.ap[i]), 4),
                "P": round(float(b.p[i]), 4),
                "R": round(float(b.r[i]), 4),
            }
    except Exception as e:
        per_class = {"error": str(e)[:200]}

    payload = {
        "tag": tag,
        "weights": str(weights),
        "data": str(data_yaml),
        "split": split,
        "imgsz": imgsz,
        "conf": 0.001,
        "nms_iou": 0.7,
        "device": "cuda:0",
        "model_classes": names,
        "overall": {
            "P": round(float(b.mp), 4),
            "R": round(float(b.mr), 4),
            "mAP50": round(float(b.map50), 4),
            "mAP50_95": round(float(b.map), 4),
        },
        "per_class": per_class,
        "generated": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    (OUT / (tag + ".json")).write_text(json.dumps(payload, indent=2), encoding="utf-8")
    o = payload["overall"]
    record(
        tag,
        True,
        "mAP50=" + str(o["mAP50"]) + " mAP50-95=" + str(o["mAP50_95"])
        + " P=" + str(o["P"]) + " R=" + str(o["R"]),
    )


# ---------------------------------------------------------------- step 6
def step_export_onnx():
    from ultralytics import YOLO

    wd = WEIGHTS_DIR
    m = YOLO(str(W_V11S))
    p32 = Path(m.export(format="onnx", imgsz=640, opset=12, simplify=True, dynamic=False))
    t32 = wd / "best_fp32.onnx"
    if t32.exists():
        t32.unlink()
    shutil.move(str(p32), str(t32))

    m = YOLO(str(W_V11S))
    p16 = Path(m.export(format="onnx", imgsz=640, opset=12, simplify=True, half=True))
    t16 = wd / "best_fp16.onnx"
    if t16.exists():
        t16.unlink()
    shutil.move(str(p16), str(t16))

    # bench_formats.py looks for best.onnx; point it at the FP32 build so the
    # benchmarked ONNX row is a working model rather than the FP16 leftover.
    shutil.copy2(str(t32), str(wd / "best.onnx"))

    record(
        "6 export-onnx",
        True,
        "fp32=" + str(round(t32.stat().st_size / 1e6, 1)) + "MB  fp16="
        + str(round(t16.stat().st_size / 1e6, 1)) + "MB (separate paths; best.onnx=fp32)",
    )


# ---------------------------------------------------------------- steps 7/8
def step_bench(device, tag, n_iter):
    script = CODES / "bench_formats.py"
    outdir = OUT / ("bench_" + tag)
    cmd = [
        sys.executable, str(script),
        "--weights-dir", str(WEIGHTS_DIR),
        "--data", str(DATA_4C),
        "--imgsz", "640",
        "--device", device,
        "--n-iter", str(n_iter),
        "--out", str(outdir),
    ]
    r = subprocess.run(cmd, capture_output=True, text=True)
    src = outdir / "summary.json"
    if not src.exists():
        record("bench-" + tag, False, (r.stderr or r.stdout)[-300:])
        return
    rows = json.loads(src.read_text(encoding="utf-8"))
    payload = {
        "device": device,
        "device_label": "cuda:0" if device == "0" else "cpu",
        "imgsz": 640,
        "n_warm": 5,
        "n_iter": n_iter,
        "data": str(DATA_4C),
        "note": (
            "OpenVINO, NCNN and TFLite are CPU-only runtimes. On device=0 they either "
            "fall back to CPU or error; rows for those formats in a GPU table are not "
            "GPU measurements and must not be presented as such."
        ),
        "rows": rows,
        "generated": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    dst = OUT / ("summary_" + tag + ".json")
    dst.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    ok = [x for x in rows if x.get("p50_ms")]
    record("bench-" + tag, True, str(len(ok)) + " formats measured -> " + dst.name)


# ---------------------------------------------------------------- main
STEPS = ["fix-data", "eval-v11s", "eval-v26m", "eval-base", "eval-v11s-3c",
         "export-onnx", "bench-cpu", "bench-gpu"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="*", default=None, help="run only these steps")
    ap.add_argument("--skip", nargs="*", default=[], help="skip these steps")
    ap.add_argument("--n-iter", type=int, default=50, help="benchmark iterations")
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

    run("fix-data", step_fix_data)
    run("eval-v11s", lambda: evaluate("2_eval_v11s_4class", W_V11S, DATA_4C, 640))
    run("eval-v26m", lambda: evaluate("3_eval_v26m_4class", W_V26M, DATA_4C, 640))
    # baseline at its native 320 and again at 640, so resolution is not a hidden variable
    run("eval-base", lambda: (
        evaluate("4a_eval_baseline_3class_320", W_BASE, DATA_3C, 320),
        evaluate("4b_eval_baseline_3class_640", W_BASE, DATA_3C, 640),
    ))
    run("eval-v11s-3c", lambda: evaluate("5_eval_v11s_3class", W_V11S, DATA_3C, 640))
    run("export-onnx", step_export_onnx)
    run("bench-cpu", lambda: step_bench("cpu", "cpu", a.n_iter))
    run("bench-gpu", lambda: step_bench("0", "gpu", a.n_iter))

    (OUT / "phase1_status.json").write_text(
        json.dumps({"status": STATUS, "seconds": round(time.time() - t0, 1)}, indent=2),
        encoding="utf-8",
    )
    print("")
    print("=" * 72)
    print("PHASE 1 RE-RUN SUMMARY   (" + str(round((time.time() - t0) / 60, 1)) + " min)")
    print("=" * 72)
    for s in STATUS:
        print(("  OK   " if s["ok"] else "  FAIL ") + s["step"] + "  " + s["detail"])
    print("")
    print("artifacts: " + str(OUT))
    bad = [s for s in STATUS if not s["ok"]]
    print(str(len(STATUS) - len(bad)) + " of " + str(len(STATUS)) + " steps succeeded")


if __name__ == "__main__":
    main()
