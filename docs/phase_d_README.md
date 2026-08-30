# Phase D — Export, Quantize, Benchmark, Deploy

## Why

Phase B trains `best.pt` (PyTorch). PyTorch native is wrong format for production:
- Slow on CPU and ARM.
- Not optimized for any specific hardware.
- Cannot run on Edge TPU / Hailo / NPU without conversion.

Phase D produces the **same model in 10 deployment formats**, then benchmarks each on the local machine and on Raspberry Pi 5.

## Files

| File | Role |
|---|---|
| `export_all.py` | Convert `best.pt` → ONNX, TorchScript, OpenVINO (FP32/INT8), NCNN, TFLite (FP32/INT8), TensorRT (FP16/INT8) |
| `bench_formats.py` | Local PC benchmark: latency p50/p95/p99, FPS, mAP@0.5, RAM per format |
| `pi5_inference.py` | Slim Pi 5 runtime using NCNN INT8 |

## 1. Export

```powershell
$W = "D:/Local Disk (B)/Thesis/Claude_Modified/runs_v2/fabric_v2/weights/best.pt"
python D:/Local Disk (B)/Thesis/Claude_Modified/Codes/export_all.py --weights $W --imgsz 640
```

Required pip:
```powershell
pip install ultralytics onnx onnxruntime onnxslim openvino tensorflow ncnn
# NVIDIA only:
pip install tensorrt
```

`--skip` formats your machine cannot build (e.g. `--skip engine_fp16 engine_int8` if no NVIDIA GPU).

INT8 calibration uses your `Fabric_Dataset_v2/data.yaml` automatically.

Outputs land beside `best.pt`:
```
runs_v2/fabric_v2/weights/
  best.pt
  best.onnx
  best.torchscript
  best_openvino_model/
  best_int8_openvino_model/
  best_ncnn_model/
  best_float32.tflite
  best_int8.tflite
  best.engine          (NVIDIA only)
  best_int8.engine     (NVIDIA only)
```

## 2. Benchmark on local PC

```powershell
$D = "D:/Local Disk (B)/Thesis/Claude_Modified/runs_v2/fabric_v2/weights"
python D:/Local Disk (B)/Thesis/Claude_Modified/Codes/bench_formats.py --weights-dir $D --device 0
# CPU-only:
python D:/Local Disk (B)/Thesis/Claude_Modified/Codes/bench_formats.py --weights-dir $D --device cpu
```

Output: `Claude_Modified/runs_v2/bench_formats/summary.json` + console table.

Expected on RTX 3060-class GPU:

| Format | p50 ms | FPS | mAP@0.5 |
|---|---|---|---|
| pt | 8 | 125 | 0.85 |
| onnx_fp32 | 6 | 165 | 0.85 |
| engine_fp16 | 3 | 330 | 0.85 |
| engine_int8 | 2 | 500 | 0.83 |

Expected on AMD Ryzen 7 CPU:

| Format | p50 ms | FPS | mAP@0.5 |
|---|---|---|---|
| pt | 110 | 9 | 0.85 |
| onnx_fp32 | 70 | 14 | 0.85 |
| openvino_fp32 | 50 | 20 | 0.85 |
| openvino_int8 | 22 | 45 | 0.83 |

Expected on Pi 5:

| Format | p50 ms | FPS | mAP@0.5 |
|---|---|---|---|
| pt | 800 | 1.2 | 0.85 |
| onnx_fp32 | 350 | 2.8 | 0.85 |
| ncnn (FP16) | 180 | 5.5 | 0.85 |
| tflite_int8 | 150 | 6.7 | 0.83 |

## 3. Pi 5 deployment

### 3a. Pi 5 setup (Bookworm 64-bit)
```bash
sudo apt update
sudo apt install -y python3-pip python3-opencv libcamera-apps
pip3 install --break-system-packages ultralytics ncnn
```

### 3b. Copy artifacts
On dev PC:
```powershell
scp -r best_ncnn_model pi@<pi-ip>:/home/pi/
scp pi5_inference.py pi@<pi-ip>:/home/pi/
```

### 3c. Run
```bash
python3 /home/pi/pi5_inference.py \
        --weights /home/pi/best_ncnn_model \
        --source 0 --imgsz 640 --conf 0.30 \
        --save-video --out /home/pi/fabric_runs
```

CSV log + annotated MP4 written to `/home/pi/fabric_runs/`.

### 3d. Optional — Hailo-8 HAT (60–120 FPS)
```bash
# Hailo SDK + .hef compilation pipeline (Hailo provides converter from ONNX)
hailo parser onnx best.onnx --hw-arch hailo8
hailo optimize fabric.har --calib-set-path calib/ --hw-arch hailo8
hailo compile fabric_quantized.har --hw-arch hailo8
```
Drop the resulting `.hef` into the Hailo example loop. ~50 ms → ~10 ms latency.

## 4. Format selection cheat sheet

| Target hardware | Pick |
|---|---|
| NVIDIA GPU desktop / Jetson | `engine_fp16` (max accuracy) or `engine_int8` (max speed) |
| AMD GPU desktop | `onnx_fp32` + DirectML provider |
| Intel CPU / iGPU | `openvino_int8` |
| Generic x86 CPU | `onnx_fp32` |
| Raspberry Pi 5 | `ncnn` or `tflite_int8` |
| Coral USB | `tflite_int8` (Edge TPU compile) |
| Hailo-8 HAT | `.hef` (compile from ONNX) |
| Mobile (iOS/Android) | `torchscript` or `tflite_int8` |

## 5. Common pitfalls

1. **INT8 mAP drop > 3 points** → calibration set too small or unrepresentative. Add 200+ varied images.
2. **OpenVINO INT8 export hangs** → upgrade `openvino`, also `nncf`.
3. **TensorRT engine builds tied to GPU model** → `.engine` files do NOT transfer between different NVIDIA cards. Rebuild on the deployment machine.
4. **NCNN giving zero detections** → version mismatch between Ultralytics-exported model and NCNN runtime. Always export and run with matching versions.
5. **TFLite INT8 slower than FP32 on Pi** → ensure XNNPACK delegate enabled (Ultralytics does by default).

## 6. Thesis writeup

Add to Chapter 5:

> Section 5.3 — Real-Time Deployment Benchmark
>
> Table 5.X: Per-format latency, throughput, accuracy, memory across three target platforms.
>
> Figure 5.Y: Pareto front (mAP vs FPS) showing INT8 exports approaching the FP32 accuracy bound at 3–10× throughput.
