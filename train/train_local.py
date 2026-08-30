"""Phase B — Local training script with auto device detection.

Order of preference:
  1. CUDA  (NVIDIA)
  2. DirectML (AMD/Intel on Windows via torch-directml)
  3. CPU   (last resort — very slow)

Run:
    python train_local.py
"""
import os, sys
from pathlib import Path

os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

DATA_YAML = r"D:/Local Disk (B)/Thesis/Fabric_Dataset_v2/data.yaml"
PROJECT   = r"D:/Local Disk (B)/Thesis/runs_v2"
NAME      = "fabric_v2"

# ---------- Device detection ----------
device = "cpu"
backend = "cpu"
try:
    import torch
    if torch.cuda.is_available():
        device = 0
        backend = f"cuda ({torch.cuda.get_device_name(0)})"
except ImportError:
    print("torch not installed. pip install torch torchvision ultralytics")
    sys.exit(1)

if backend == "cpu":
    try:
        import torch_directml
        dml = torch_directml.device()
        device = dml
        backend = f"directml ({torch_directml.device_name(0)})"
    except ImportError:
        pass

print(f"Backend: {backend}")

# ---------- Train ----------
from ultralytics import YOLO

# YOLO11s: best accuracy/speed for ~1.6k imgs. Drop to yolo11n for very weak hardware.
model = YOLO("yolo11s.pt")

results = model.train(
    data=DATA_YAML,
    epochs=300,
    patience=30,
    imgsz=960,
    batch=-1 if backend.startswith("cuda") else 8,
    optimizer="AdamW",
    lr0=0.001, lrf=0.01,
    warmup_epochs=3.0,
    cos_lr=True,
    momentum=0.937, weight_decay=0.0005,
    mosaic=1.0, mixup=0.15, copy_paste=0.30,
    hsv_h=0.015, hsv_s=0.5, hsv_v=0.4,
    degrees=10.0, translate=0.1, scale=0.5, shear=2.0,
    fliplr=0.5, flipud=0.5,
    close_mosaic=20,
    label_smoothing=0.05,
    seed=0, deterministic=True,
    device=device,
    amp=backend.startswith("cuda"),
    project=PROJECT,
    name=NAME,
    exist_ok=False,
    plots=True,
    verbose=True,
)

print("\n=== TRAINING DONE ===")
print(f"best.pt: {Path(PROJECT) / NAME / 'weights' / 'best.pt'}")

# ---------- Validate on test split ----------
best = YOLO(str(Path(PROJECT) / NAME / "weights" / "best.pt"))
print("\n=== TEST SET EVAL ===")
metrics = best.val(data=DATA_YAML, split="test", imgsz=960, device=device, plots=True,
                   project=PROJECT, name=f"{NAME}_test")
print(metrics.results_dict)
