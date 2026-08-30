"""Phase B — local training tuned for GTX 980Ti (Maxwell, 6 GB).

VRAM-conscious config:
  - yolo11s @ imgsz 640 (down from 960; still ~4x original 320)
  - batch 8 (small enough to fit 6 GB w/ AMP)
  - workers 4 (Windows: needs __main__ guard)
  - amp=True (FP16) - works on Maxwell

Falls back to yolo11n if OOM mid-train.
"""
import os, sys, time, traceback, multiprocessing as mp
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
os.environ["PYTHONUNBUFFERED"] = "1"

DATA = r"D:/Local Disk (B)/Thesis/Claude_Modified/Fabric_Dataset_v2/data.yaml"
PROJECT = r"D:/Local Disk (B)/Thesis/Claude_Modified/runs_v2"
NAME = "fabric_v2"


def attempt(model_name, imgsz, batch, epochs):
    from ultralytics import YOLO
    print(f"\n=== Train attempt: model={model_name} imgsz={imgsz} batch={batch} epochs={epochs} ===", flush=True)
    m = YOLO(model_name)
    return m.train(
        data=DATA,
        epochs=epochs,
        patience=30,
        imgsz=imgsz,
        batch=batch,
        workers=4,
        cache=False,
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
        seed=0, deterministic=True,
        device=0, amp=True,
        project=PROJECT,
        name=NAME,
        exist_ok=True,
        plots=True,
        verbose=True,
    )


def main():
    import torch
    print(f"torch {torch.__version__}  cuda {torch.cuda.is_available()}", flush=True)
    print(f"GPU: {torch.cuda.get_device_name(0)}  cap {torch.cuda.get_device_capability(0)}", flush=True)
    print(f"VRAM total: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.1f} GiB", flush=True)

    t0 = time.time()
    try:
        attempt("yolo11s.pt", 640, 8, 300)
    except torch.cuda.OutOfMemoryError as e:
        print(f"\n[OOM-1] yolo11s 640/8 OOM: {e}", flush=True)
        torch.cuda.empty_cache()
        try:
            attempt("yolo11s.pt", 512, 8, 300)
        except torch.cuda.OutOfMemoryError as e2:
            print(f"\n[OOM-2] yolo11s 512/8 OOM: {e2}", flush=True)
            torch.cuda.empty_cache()
            attempt("yolo11n.pt", 640, 8, 300)
    except Exception as e:
        print("[ERR]", type(e).__name__, e, flush=True)
        traceback.print_exc()
        sys.exit(1)

    print(f"\n=== Train wall: {(time.time()-t0)/60:.1f} min ===", flush=True)

    from ultralytics import YOLO
    best = YOLO(f"{PROJECT}/{NAME}/weights/best.pt")
    print("\n=== TEST EVAL ===", flush=True)
    res = best.val(data=DATA, split="test", imgsz=640, device=0, plots=True,
                   project=PROJECT, name=f"{NAME}_test", exist_ok=True)
    print({"P": float(res.box.mp), "R": float(res.box.mr),
           "mAP50": float(res.box.map50), "mAP50_95": float(res.box.map)}, flush=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    mp.freeze_support()
    main()
