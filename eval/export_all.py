"""Phase D — Export trained best.pt to all deployment formats.

Formats produced:
  - ONNX FP32 / FP16        (universal, ONNXRuntime / TRT / DirectML)
  - TorchScript             (mobile, JIT)
  - OpenVINO IR             (Intel CPU/iGPU/NPU)
  - NCNN                    (Raspberry Pi, ARM)
  - TFLite FP32 / INT8      (Edge TPU, mobile)
  - TensorRT FP16 / INT8    (NVIDIA GPU; only if CUDA + tensorrt available)

INT8 quantization uses the dataset val split as calibration data (Ultralytics auto-handles).

Usage:
    python export_all.py --weights "D:/.../best.pt"
"""
import argparse, time, json
from pathlib import Path

DATA = r"D:/Local Disk (B)/Thesis/Claude_Modified/Fabric_Dataset_v2/data.yaml"

def parse():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--data", default=DATA)
    ap.add_argument("--out", default=r"D:/Local Disk (B)/Thesis/Claude_Modified/exports")
    ap.add_argument("--skip", nargs="*", default=[],
                    help="format names to skip e.g. tensorrt openvino")
    return ap.parse_args()

def main():
    a = parse()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    from ultralytics import YOLO
    model = YOLO(a.weights)

    log = []
    def run(name, fn):
        if name in a.skip:
            log.append({"format": name, "skipped": True}); return
        t0 = time.time()
        try:
            path = fn()
            log.append({"format": name, "path": str(path), "seconds": round(time.time() - t0, 1)})
            print(f"  OK  {name:18s}  {path}  ({time.time()-t0:.1f}s)")
        except Exception as e:
            log.append({"format": name, "error": str(e)[:200]})
            print(f"  FAIL {name:18s}  {e}")

    print("[Export] starting ...")

    run("onnx_fp32",      lambda: model.export(format="onnx",        imgsz=a.imgsz, opset=12, simplify=True, dynamic=False))
    run("onnx_fp16",      lambda: model.export(format="onnx",        imgsz=a.imgsz, opset=12, simplify=True, half=True))
    run("torchscript",    lambda: model.export(format="torchscript", imgsz=a.imgsz, optimize=True))
    run("openvino_fp32",  lambda: model.export(format="openvino",    imgsz=a.imgsz))
    run("openvino_int8",  lambda: model.export(format="openvino",    imgsz=a.imgsz, int8=True, data=a.data))
    run("ncnn",           lambda: model.export(format="ncnn",        imgsz=a.imgsz))
    run("tflite_fp32",    lambda: model.export(format="tflite",      imgsz=a.imgsz))
    run("tflite_int8",    lambda: model.export(format="tflite",      imgsz=a.imgsz, int8=True, data=a.data))
    run("engine_fp16",    lambda: model.export(format="engine",      imgsz=a.imgsz, half=True))
    run("engine_int8",    lambda: model.export(format="engine",      imgsz=a.imgsz, int8=True, data=a.data))

    summary = out / "export_log.json"
    summary.write_text(json.dumps(log, indent=2))
    print(f"\nlog: {summary}")

    # Move/copy exported artifacts beside best.pt into central exports dir.
    src_dir = Path(a.weights).parent
    print(f"\nartifacts produced in: {src_dir}")
    print(f"central log: {summary}")

if __name__ == "__main__":
    main()
