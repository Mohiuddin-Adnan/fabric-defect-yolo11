"""Phase 2 -- attribution ladder for the YOLO11s gain, plus the leakage audit
that forced the ladder to be built this way.

One command (long; run it overnight):

    python phase2_ablation.py

Every step writes JSON to ../phase1_artifacts/ and is independently skippable.
Failures are recorded and do not abort the run; a status table prints at the end.

    python phase2_ablation.py --only manifest
    python phase2_ablation.py --only r1,r2,r3
    python phase2_ablation.py --skip r1


Why this script exists
----------------------
The matched three-class comparison in the paper scores the published baseline
(runs/detect/train9, YOLOv10m @320) on the 121-image test split of
Fabric_Dataset_v2. build_dataset_v2.py re-ingested all 466 images of
"Fabric Defect.v4i.yolov11" and re-split them at random, so images that were in
the OLD TRAIN split landed in the NEW TEST split.

Measured overlap (step `manifest` reproduces this):

    new-test images duplicated in the old dataset : 42 of 121
      of those, sitting in old train              : 41
      of those, sitting in old valid              :  1
    new-test images also present in new-train     :  0
    3-class instances on contaminated images      : 56  (hole 18, horiz 14, vert 24)
    3-class instances on clean images             :  0

Every three-class instance in the matched test set lies on an image the baseline
trained on. The baseline column is therefore measuring memorisation, not
generalisation, and the split cannot be repaired by filtering: removing the
contaminated images removes all 56 instances.

YOLO11s is unaffected -- it was trained on new-train, which is disjoint from
new-test.

The fix is to stop using the leaked checkpoint as the baseline and retrain the
baseline architecture on the same training split as everything else. That is R1
below. It also happens to be the control the ablation needed anyway.


The ladder
----------
All four rungs train on Fabric_Dataset_v2/train and are scored on the matched
three-class test set, each at its own training resolution.

    rung  model      imgsz  recipe  isolates
    R1    YOLOv10m    320   base    honest baseline (replaces train9)
    R2    YOLO11s     320   base    architecture      (R2 - R1)
    R3    YOLO11s     640   base    resolution        (R3 - R2)
    R4    YOLO11s     640   full    training recipe   (R4 - R3)   [already trained]

`base` is train9's own argument set: ultralytics default augmentation, 100
epochs, no flipud/degrees/shear/mixup/copy_paste, cos_lr off. Two deviations,
both deliberate:

  * batch is pinned to 8 for every rung so that R2->R3 differs only in imgsz.
    train9 used 16; the rung is a fresh control, so internal consistency across
    the ladder matters more than matching train9's batch size.
  * optimizer is pinned to SGD(lr0=0.01). train9 recorded `optimizer: auto` and
    left no training log, so what `auto` resolved to at runtime is unrecoverable.
    Pinning it makes all three new rungs reproducible and comparable.

`full` is the existing runs_v2/fabric_v2 run: 300 epochs (early-stopped at 269),
AdamW lr0=0.001, cosine LR, flipud 0.5, degrees 10, shear 2, mixup 0.15,
copy_paste 0.3. The R3->R4 delta therefore bundles optimizer, augmentation,
LR schedule and epoch budget. It is reported as one "training recipe" term, not
decomposed further.


What this ladder cannot measure
-------------------------------
The dataset contribution. Any rung trained on the old dataset would be scored on
its own training images, for the reason above. Measuring it needs either a fresh
annotated held-out set or a rebuilt split with provenance-aware partitioning.


Runtime
-------
RTX 5060, 8 GB. torch 2.4.1+cu118 has no sm_120 SASS, so every CUDA kernel is
JIT-compiled from PTX by the driver on first use -- expect the first rung to sit
apparently idle for a few minutes before the first epoch starts. This is normal
and only happens once per process.

    R1  YOLOv10m @320, 100 ep    ~45-60 min
    R2  YOLO11s  @320, 100 ep    ~30-40 min
    R3  YOLO11s  @640, 100 ep    ~2 h
    eval + manifest              ~5 min
                                 ---------
                                 ~3.5-4 h

Close other GPU programs first. Peak VRAM is R3 at roughly 6 GB.
"""
import argparse
import hashlib
import json
import time
from pathlib import Path

ROOT = Path("D:/Local Disk (B)/Thesis")
V11S = ROOT / "Claude_Modified_YOLOv11s"

DATASET = V11S / "Fabric_Dataset_v2"
OLD_DATASET = ROOT / "Fabric Defect.v4i.yolov11"
OUT = V11S / "phase1_artifacts"
RUNS = V11S / "runs_phase2"

DATA_4C = OUT / "data_4class.yaml"
DATA_3C = OUT / "data_3class.yaml"
OLD_DATA = OUT / "data_old3class.yaml"

W_YOLOV10M = ROOT / "yolov10m.pt"
W_YOLO11S = V11S / "yolo11s.pt"
W_R4 = V11S / "runs_v2/fabric_v2/weights/best.pt"
W_TRAIN9 = ROOT / "runs/detect/train9/weights/best.pt"

STATUS = []

# ---------------------------------------------------------------- base recipe
# train9's args.yaml, verbatim, except batch (pinned to 8 across the ladder) and
# optimizer (pinned; train9 recorded `auto` and left no log).
BASE = dict(
    epochs=100,
    batch=8,
    optimizer="SGD",
    lr0=0.01,
    lrf=0.01,
    momentum=0.937,
    weight_decay=0.0005,
    warmup_epochs=3.0,
    cos_lr=False,
    patience=100,
    close_mosaic=10,
    workers=4,
    seed=0,
    deterministic=True,
    amp=True,
    # ultralytics defaults == train9's augmentation
    hsv_h=0.015,
    hsv_s=0.7,
    hsv_v=0.4,
    degrees=0.0,
    translate=0.1,
    scale=0.5,
    shear=0.0,
    perspective=0.0,
    flipud=0.0,
    fliplr=0.5,
    mosaic=1.0,
    mixup=0.0,
    copy_paste=0.0,
    erasing=0.4,
)

RUNGS = {
    "R1_v10m_320_base": dict(weights=W_YOLOV10M, imgsz=320, arch="YOLOv10m"),
    "R2_v11s_320_base": dict(weights=W_YOLO11S, imgsz=320, arch="YOLO11s"),
    "R3_v11s_640_base": dict(weights=W_YOLO11S, imgsz=640, arch="YOLO11s"),
}


def record(step, ok, detail=""):
    STATUS.append({"step": step, "ok": ok, "detail": detail})
    mark = "OK  " if ok else "FAIL"
    print("[" + mark + "] " + step + ("  " + detail if detail else ""), flush=True)


def dump(name, payload):
    (OUT / (name + ".json")).write_text(json.dumps(payload, indent=2), encoding="utf-8")


# ---------------------------------------------------------------- step manifest
def sig(path):
    """Downscaled-grayscale digest. Survives re-encoding, unlike a file hash."""
    from PIL import Image

    try:
        im = Image.open(path).convert("L").resize((16, 16))
        return hashlib.md5(im.tobytes()).hexdigest()
    except Exception:
        return None


def read_classes(label_path):
    out = []
    if label_path.exists():
        for line in label_path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line:
                out.append(int(line.split()[0]))
    return out


def step_manifest():
    """Provenance audit: which new-split images came from which old split."""
    OUT.mkdir(parents=True, exist_ok=True)

    old_where = {}
    old_counts = {}
    for split in ("train", "valid", "test"):
        d = OLD_DATASET / split / "images"
        if not d.exists():
            continue
        n = 0
        for f in sorted(d.iterdir()):
            h = sig(f)
            if h:
                old_where.setdefault(h, set()).add(split)
                n += 1
        old_counts[split] = n

    new_sig = {}
    for split in ("train", "valid", "test"):
        d = DATASET / split / "images"
        if not d.exists():
            continue
        for f in sorted(d.iterdir()):
            h = sig(f)
            if h:
                new_sig.setdefault(split, {})[f.name] = h

    names3 = {0: "hole", 1: "horizontal_line", 2: "vertical_line"}
    report = {}
    for split, mapping in new_sig.items():
        dirty = []
        clean = []
        inst_dirty = {v: 0 for v in names3.values()}
        inst_clean = {v: 0 for v in names3.values()}
        src = {}
        for fname, h in mapping.items():
            three = [c for c in read_classes(DATASET / split / "labels" / (Path(fname).stem + ".txt"))
                     if c in names3]
            origin = old_where.get(h)
            if origin:
                key = "+".join(sorted(origin))
                src[key] = src.get(key, 0) + 1
                dirty.append(fname)
                for c in three:
                    inst_dirty[names3[c]] += 1
            else:
                clean.append(fname)
                for c in three:
                    inst_clean[names3[c]] += 1
        report[split] = {
            "images": len(mapping),
            "images_from_old_dataset": len(dirty),
            "images_not_in_old_dataset": len(clean),
            "old_split_of_origin": src,
            "three_class_instances_on_old_images": inst_dirty,
            "three_class_instances_on_new_images": inst_clean,
            "contaminated_image_names": sorted(dirty),
        }

    # the splits that matter for the proposed model: does anything reach new-train?
    train_sigs = set(new_sig.get("train", {}).values())
    test_overlap_train = sum(1 for h in new_sig.get("test", {}).values() if h in train_sigs)
    valid_overlap_train = sum(1 for h in new_sig.get("valid", {}).values() if h in train_sigs)

    payload = {
        "method": "16x16 grayscale downscale + md5; survives JPEG re-encoding",
        "old_dataset": str(OLD_DATASET),
        "old_split_sizes": old_counts,
        "new_dataset": str(DATASET),
        "per_new_split": report,
        "new_test_images_also_in_new_train": test_overlap_train,
        "new_valid_images_also_in_new_train": valid_overlap_train,
        "proposed_model_is_clean": {
            "test_train_overlap": test_overlap_train,
            "valid_train_overlap": valid_overlap_train,
            "copy_paste_provenance": (
                "augment_copy_paste.py indexes crops from train/images only and "
                "writes synthesised images to the train split only, so no defect "
                "instance cropped from a test image appears in training."
            ),
            "conclusion": (
                "YOLO11s trained on new-train and evaluated on new-test is a valid "
                "held-out measurement. The leakage is confined to the baseline "
                "checkpoint, which predates this dataset and was trained on the "
                "old split."
            ),
        },
        "verdict": (
            "The baseline checkpoint runs/detect/train9 was trained on the old "
            "train split. Every three-class instance in the new test split lies "
            "on an image drawn from that old train split, so the baseline column "
            "of the matched comparison measures memorisation. Filtering cannot "
            "repair the split because no three-class instances survive it. The "
            "baseline must be retrained on the new train split instead (rung R1)."
        ),
        "generated": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    dump("leakage_manifest", payload)

    t = report.get("test", {})
    record(
        "manifest",
        True,
        str(t.get("images_from_old_dataset")) + "/" + str(t.get("images")) + " test images "
        "came from the old dataset; " + str(sum(t.get("three_class_instances_on_new_images", {}).values()))
        + " 3-class instances survive filtering",
    )


# ---------------------------------------------------------------- old test yaml
def step_old_yaml():
    """data.yaml for the old dataset's own test split, with a corrected path."""
    OUT.mkdir(parents=True, exist_ok=True)
    lines = [
        "path: " + str(OLD_DATASET).replace("\\", "/"),
        "train: train/images",
        "val: valid/images",
        "test: test/images",
        "",
        "nc: 3",
        "names:",
        "  - hole",
        "  - horizontal_line",
        "  - vertical_line",
    ]
    OLD_DATA.write_text("\n".join(lines) + "\n", encoding="utf-8")
    record("old-yaml", True, str(OLD_DATA.name))


# ---------------------------------------------------------------- training
def epochs_done(out_dir):
    """Completed epochs per results.csv. 0 if the rung never started."""
    csv = out_dir / "results.csv"
    if not csv.exists():
        return 0
    rows = [r for r in csv.read_text(encoding="utf-8").splitlines() if r.strip()]
    if len(rows) < 2:
        return 0
    try:
        return int(float(rows[-1].split(",")[0].strip()))
    except Exception:
        return 0


def train_rung(tag):
    from ultralytics import YOLO

    cfg = RUNGS[tag]
    w = cfg["weights"]
    if not w.exists():
        record(tag, False, "pretrained weights not found: " + str(w))
        return

    out_dir = RUNS / tag
    target = BASE["epochs"]
    done = epochs_done(out_dir)
    last_ckpt = out_dir / "weights/last.pt"

    if done >= target:
        record(tag, True, "already trained " + str(done) + "/" + str(target)
               + " epochs, skipping (delete " + str(out_dir) + " to redo)")
        return

    resume_from = None
    if done > 0 and last_ckpt.exists():
        resume_from = done
        print("[" + tag + "] incomplete run found: " + str(done) + "/" + str(target)
              + " epochs. Resuming from last.pt.")
    elif done > 0:
        record(tag, False, "results.csv shows " + str(done) + " epochs but weights/last.pt is "
               "missing; delete " + str(out_dir) + " and rerun this rung from scratch")
        return

    t0 = time.time()
    if resume_from is not None:
        # resume=True reloads data/imgsz/hyperparameters from the checkpoint,
        # so the recipe cannot drift across the interruption.
        model = YOLO(str(last_ckpt))
        try:
            model.train(resume=True)
        except Exception as e:
            record(tag, False, "resume failed (" + type(e).__name__ + ": " + str(e)
                   + "); delete " + str(out_dir) + " and rerun this rung from scratch")
            return
    else:
        model = YOLO(str(w))
        model.train(
            data=str(DATA_4C),
            imgsz=cfg["imgsz"],
            device=0,
            project=str(RUNS),
            name=tag,
            exist_ok=True,
            val=True,
            plots=True,
            verbose=True,
            **BASE
        )
    elapsed = time.time() - t0

    last_epoch = epochs_done(out_dir)
    if last_epoch < target:
        record(tag, False, "training ended early at epoch " + str(last_epoch) + "/"
               + str(target) + "; rerun to resume")
        return

    dump(
        "phase2_train_" + tag,
        {
            "tag": tag,
            "arch": cfg["arch"],
            "pretrained": str(w),
            "data": str(DATA_4C),
            "imgsz": cfg["imgsz"],
            "recipe": "base",
            "recipe_args": BASE,
            "run_dir": str(out_dir),
            "wall_seconds": round(elapsed, 1),
            "wall_minutes": round(elapsed / 60.0, 1),
            "last_epoch_in_results_csv": last_epoch,
            "resumed_from_epoch": resume_from,
            "wall_seconds_excludes_pre_interruption": resume_from is not None,
            "generated": time.strftime("%Y-%m-%d %H:%M:%S"),
        },
    )
    record(tag, True, str(round(elapsed / 60.0, 1)) + " min, last epoch " + str(last_epoch))


# ---------------------------------------------------------------- evaluation
def evaluate(tag, weights, data_yaml, imgsz, split="test"):
    from ultralytics import YOLO

    weights = Path(weights)
    if not weights.exists():
        record("eval " + tag, False, "weights not found: " + str(weights))
        return None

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
        project=str(OUT / "val_runs_phase2"),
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
    dump("phase2_eval_" + tag, payload)
    o = payload["overall"]
    record(
        "eval " + tag,
        True,
        "mAP50=" + str(o["mAP50"]) + " mAP50-95=" + str(o["mAP50_95"])
        + " P=" + str(o["P"]) + " R=" + str(o["R"]),
    )
    return payload


def step_eval():
    """Every rung on the matched three-class test set, at its native resolution."""
    results = {}
    for tag, cfg in RUNGS.items():
        w = RUNS / tag / "weights/best.pt"
        r = evaluate(tag, w, DATA_3C, cfg["imgsz"])
        if r:
            results[tag] = r
    r4 = evaluate("R4_v11s_640_full", W_R4, DATA_3C, 640)
    if r4:
        results["R4_v11s_640_full"] = r4

    # for the record only: the leaked checkpoint, scored on the split it leaked into
    leaked = evaluate("train9_leaked_on_matched", W_TRAIN9, DATA_3C, 320)
    if leaked:
        results["train9_leaked_on_matched"] = leaked

    # and the same checkpoint on genuinely held-out data (old test, 20 images)
    if OLD_DATA.exists():
        honest = evaluate("train9_on_old_heldout_test", W_TRAIN9, OLD_DATA, 320)
        if honest:
            results["train9_on_old_heldout_test"] = honest

    dump("phase2_eval_all", {"results": {k: v["overall"] for k, v in results.items()},
                             "generated": time.strftime("%Y-%m-%d %H:%M:%S")})
    return results


# ---------------------------------------------------------------- ladder
def step_ladder():
    def load(tag):
        p = OUT / ("phase2_eval_" + tag + ".json")
        if not p.exists():
            return None
        return json.loads(p.read_text(encoding="utf-8"))

    order = ["R1_v10m_320_base", "R2_v11s_320_base", "R3_v11s_640_base", "R4_v11s_640_full"]
    evals = {t: load(t) for t in order}
    missing = [t for t in order if not evals[t]]
    if missing:
        record("ladder", False, "missing evals: " + ", ".join(missing))
        return

    def m50(t):
        return evals[t]["overall"]["mAP50"]

    def m5095(t):
        return evals[t]["overall"]["mAP50_95"]

    def delta(a, b, fn):
        lo, hi = fn(a), fn(b)
        return {
            "from": round(lo, 4),
            "to": round(hi, 4),
            "abs": round(hi - lo, 4),
            "rel_pct": round((hi / lo - 1) * 100, 1) if lo else None,
        }

    steps = [
        ("architecture: YOLOv10m -> YOLO11s (both @320, base recipe)",
         "R1_v10m_320_base", "R2_v11s_320_base"),
        ("resolution: 320 -> 640 (YOLO11s, base recipe)",
         "R2_v11s_320_base", "R3_v11s_640_base"),
        ("training recipe: base -> AdamW + cosine + heavy aug + 300 ep (YOLO11s @640)",
         "R3_v11s_640_base", "R4_v11s_640_full"),
    ]
    ladder = [
        {
            "factor": label,
            "mAP50": delta(a, b, m50),
            "mAP50_95": delta(a, b, m5095),
        }
        for label, a, b in steps
    ]

    leaked = load("train9_leaked_on_matched")
    honest = load("train9_on_old_heldout_test")

    payload = {
        "protocol": (
            "All four rungs train on Fabric_Dataset_v2/train and are scored on the "
            "matched three-class test set (121 images, 56 instances, stain removed) "
            "at their own training resolution, conf=0.001, NMS IoU 0.7."
        ),
        "rungs": {t: evals[t]["overall"] for t in order},
        "ladder": ladder,
        "total": {
            "mAP50": delta("R1_v10m_320_base", "R4_v11s_640_full", m50),
            "mAP50_95": delta("R1_v10m_320_base", "R4_v11s_640_full", m5095),
        },
        "leaked_baseline_for_reference": {
            "note": (
                "runs/detect/train9 trained on the old train split, which supplies "
                "every three-class instance of the matched test set. Reported here "
                "only to quantify the inflation, never as a baseline."
            ),
            "on_matched_test_leaked": leaked["overall"] if leaked else None,
            "on_old_heldout_test": honest["overall"] if honest else None,
        },
        "not_measured": (
            "Dataset contribution. Any rung trained on the old dataset would be "
            "scored on its own training images; see leakage_manifest.json."
        ),
        "generated": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    dump("phase2_ladder", payload)

    print("")
    print("ATTRIBUTION LADDER  (matched 3-class test set)")
    print("%-58s %8s %8s %8s" % ("factor", "from", "to", "rel"))
    for row in ladder:
        d = row["mAP50"]
        print("%-58s %8.4f %8.4f %7s%%" % (row["factor"][:58], d["from"], d["to"], d["rel_pct"]))
    tot = payload["total"]["mAP50"]
    print("%-58s %8.4f %8.4f %7s%%" % ("TOTAL R1 -> R4", tot["from"], tot["to"], tot["rel_pct"]))
    record("ladder", True, "total mAP50 " + str(tot["from"]) + " -> " + str(tot["to"]))


# ---------------------------------------------------------------- main
STEPS = {
    "manifest": step_manifest,
    "old-yaml": step_old_yaml,
    "r1": lambda: train_rung("R1_v10m_320_base"),
    "r2": lambda: train_rung("R2_v11s_320_base"),
    "r3": lambda: train_rung("R3_v11s_640_base"),
    "eval": step_eval,
    "ladder": step_ladder,
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default="", help="comma-separated subset of: " + ",".join(STEPS))
    ap.add_argument("--skip", default="", help="comma-separated steps to skip")
    args = ap.parse_args()

    only = [s.strip() for s in args.only.split(",") if s.strip()]
    skip = [s.strip() for s in args.skip.split(",") if s.strip()]
    plan = only or list(STEPS)
    plan = [s for s in plan if s not in skip]

    bad = [s for s in plan if s not in STEPS]
    if bad:
        print("unknown step(s): " + ", ".join(bad))
        return 2

    OUT.mkdir(parents=True, exist_ok=True)
    RUNS.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    for s in plan:
        print("")
        print("=" * 70)
        print("STEP " + s)
        print("=" * 70, flush=True)
        try:
            STEPS[s]()
        except Exception as e:
            record(s, False, type(e).__name__ + ": " + str(e)[:300])

    print("")
    print("=" * 70)
    print("STATUS  (" + str(round((time.time() - t0) / 60.0, 1)) + " min total)")
    for st in STATUS:
        print(("  OK   " if st["ok"] else "  FAIL ") + st["step"] + "  " + st["detail"])
    dump("phase2_status", {"status": STATUS, "generated": time.strftime("%Y-%m-%d %H:%M:%S")})
    return 0 if all(s["ok"] for s in STATUS) else 1


if __name__ == "__main__":
    raise SystemExit(main())
