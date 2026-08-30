"""Phase A — Build unified Fabric_Dataset_v2 for YOLO detection.

Sources:
  - Fabric Defect.v4i.yolov11/  (466 imgs, classes {Holes, Horizontal line, Vertical line})
  - fabric-stain-DatasetNinja/  (398 stain imgs, json annotations)
  - Fabric_Final_Dataset/defect_free/ (1666 backgrounds)
  - fabric-stain-DatasetNinja/ defect_free imgs (68 backgrounds)

Output:
  D:/Local Disk (B)/Thesis/Fabric_Dataset_v2/
    train/{images,labels}
    valid/{images,labels}
    test/{images,labels}
    data.yaml

Unified taxonomy:
  0 = hole
  1 = horizontal_line
  2 = vertical_line
  3 = stain
"""
import json, os, random, shutil, hashlib
from pathlib import Path
from PIL import Image

random.seed(0)

ROOT = Path(r"D:/Local Disk (B)/Thesis")
OUT  = ROOT / "Fabric_Dataset_v2"

V4   = ROOT / "Fabric Defect.v4i.yolov11"
NINJA = ROOT / "fabric-stain-DatasetNinja" / "ds"
FINAL_FREE = ROOT / "Fabric_Final_Dataset" / "defect_free"

CLASS_NAMES = ["hole", "horizontal_line", "vertical_line", "stain"]

# v4 class id remap (already 0,1,2 — same order)
V4_REMAP = {0: 0, 1: 1, 2: 2}

# scratch staging: list of (src_img_path, label_lines, has_defect)
records = []

def file_hash(p):
    h = hashlib.md5()
    with open(p, "rb") as f:
        while chunk := f.read(65536):
            h.update(chunk)
    return h.hexdigest()

# ---------- 1. v4 yolov11 ----------
print("[1/4] Ingesting Fabric Defect.v4i.yolov11 ...")
v4_count = 0
for split in ("train", "valid", "test"):
    img_dir = V4 / split / "images"
    lbl_dir = V4 / split / "labels"
    if not img_dir.exists():
        continue
    for img in img_dir.iterdir():
        if img.suffix.lower() not in (".jpg", ".jpeg", ".png", ".bmp"):
            continue
        lbl = lbl_dir / (img.stem + ".txt")
        lines = []
        if lbl.exists():
            for ln in lbl.read_text().strip().splitlines():
                parts = ln.split()
                if len(parts) < 5:
                    continue
                cid = int(parts[0])
                if cid not in V4_REMAP:
                    continue
                new_cid = V4_REMAP[cid]
                lines.append(f"{new_cid} {parts[1]} {parts[2]} {parts[3]} {parts[4]}")
        records.append((img, lines, len(lines) > 0, "v4"))
        v4_count += 1
print(f"  v4 added: {v4_count}")

# ---------- 2. ninja stain ----------
print("[2/4] Ingesting fabric-stain-DatasetNinja stain ...")
ninja_stain_count = 0
ninja_free_count = 0
img_root = NINJA / "img"
ann_root = NINJA / "ann"
for img in img_root.iterdir():
    if img.suffix.lower() not in (".jpg", ".jpeg", ".png"):
        continue
    ann_path = ann_root / (img.name + ".json")
    if not ann_path.exists():
        continue
    ann = json.loads(ann_path.read_text())
    W = ann["size"]["width"]
    H = ann["size"]["height"]
    lines = []
    for obj in ann.get("objects", []):
        if obj.get("classTitle") != "stain":
            continue
        if obj.get("geometryType") != "rectangle":
            continue
        (x1, y1), (x2, y2) = obj["points"]["exterior"]
        x1, x2 = sorted((x1, x2)); y1, y2 = sorted((y1, y2))
        # clamp
        x1 = max(0, min(W, x1)); x2 = max(0, min(W, x2))
        y1 = max(0, min(H, y1)); y2 = max(0, min(H, y2))
        if x2 - x1 < 2 or y2 - y1 < 2:
            continue
        cx = (x1 + x2) / 2 / W
        cy = (y1 + y2) / 2 / H
        bw = (x2 - x1) / W
        bh = (y2 - y1) / H
        lines.append(f"3 {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}")
    if img.name.startswith("stain"):
        records.append((img, lines, len(lines) > 0, "ninja_stain"))
        ninja_stain_count += 1
    elif img.name.startswith("defect_free"):
        records.append((img, [], False, "ninja_free"))
        ninja_free_count += 1
print(f"  ninja stain added: {ninja_stain_count}, ninja defect_free: {ninja_free_count}")

# ---------- 3. Fabric_Final_Dataset/defect_free ----------
print("[3/4] Ingesting Fabric_Final_Dataset/defect_free as backgrounds ...")
free_count = 0
for img in FINAL_FREE.iterdir():
    if img.suffix.lower() not in (".jpg", ".jpeg", ".png", ".bmp"):
        continue
    records.append((img, [], False, "final_free"))
    free_count += 1
print(f"  final defect_free added: {free_count}")

# ---------- 4. Dedup by file hash ----------
print("[4/4] Dedup by content hash ...")
seen = {}
unique = []
for rec in records:
    img = rec[0]
    try:
        h = file_hash(img)
    except Exception as e:
        print(f"  skip unreadable: {img} ({e})")
        continue
    if h in seen:
        continue
    seen[h] = True
    unique.append(rec)
print(f"  before dedup: {len(records)}, after: {len(unique)}")

# Cap backgrounds to ~30% of total to avoid drowning positives.
positives = [r for r in unique if r[2]]
backgrounds = [r for r in unique if not r[2]]
random.shuffle(backgrounds)
target_bg = min(len(backgrounds), int(0.30 * len(positives) / 0.70))
backgrounds = backgrounds[:target_bg]
print(f"  positives: {len(positives)}, backgrounds capped: {len(backgrounds)}")

final = positives + backgrounds
random.shuffle(final)

# ---------- Split 80/10/10 ----------
n = len(final)
n_train = int(n * 0.80)
n_valid = int(n * 0.10)
splits = {
    "train": final[:n_train],
    "valid": final[n_train:n_train + n_valid],
    "test":  final[n_train + n_valid:],
}

# ---------- Write out ----------
if OUT.exists():
    print(f"  Removing existing {OUT}")
    shutil.rmtree(OUT)

class_counts = {c: 0 for c in CLASS_NAMES}
src_counts = {}
split_counts = {}

for split, recs in splits.items():
    img_out = OUT / split / "images"
    lbl_out = OUT / split / "labels"
    img_out.mkdir(parents=True, exist_ok=True)
    lbl_out.mkdir(parents=True, exist_ok=True)
    split_counts[split] = {"total": 0, "with_defect": 0, "background": 0}
    for src_img, lines, has_def, source in recs:
        # unique safe name
        new_stem = f"{source}_{src_img.stem}"
        # sanitize
        new_stem = "".join(ch if ch.isalnum() or ch in "-_." else "_" for ch in new_stem)
        new_img = img_out / (new_stem + src_img.suffix.lower().replace(".jpeg", ".jpg"))
        new_lbl = lbl_out / (new_stem + ".txt")
        # convert to jpg for consistency if needed
        if src_img.suffix.lower() in (".jpg", ".jpeg"):
            shutil.copy2(src_img, new_img)
        else:
            try:
                im = Image.open(src_img).convert("RGB")
                im.save(new_img.with_suffix(".jpg"), quality=92)
                new_img = new_img.with_suffix(".jpg")
            except Exception as e:
                print(f"  fail convert {src_img}: {e}")
                continue
        new_lbl.write_text("\n".join(lines))
        split_counts[split]["total"] += 1
        if has_def:
            split_counts[split]["with_defect"] += 1
        else:
            split_counts[split]["background"] += 1
        for ln in lines:
            cid = int(ln.split()[0])
            class_counts[CLASS_NAMES[cid]] += 1
        src_counts[source] = src_counts.get(source, 0) + 1

# ---------- data.yaml ----------
yaml = OUT / "data.yaml"
yaml.write_text(
    f"path: {OUT.as_posix()}\n"
    f"train: train/images\n"
    f"val: valid/images\n"
    f"test: test/images\n\n"
    f"nc: {len(CLASS_NAMES)}\n"
    f"names:\n"
    + "".join(f"  - {n}\n" for n in CLASS_NAMES)
)

# ---------- Report ----------
print("\n" + "=" * 60)
print("DATASET v2 BUILD COMPLETE")
print("=" * 60)
print(f"Output: {OUT}")
print(f"\nSource breakdown:")
for k, v in src_counts.items():
    print(f"  {k:20s} {v:5d}")
print(f"\nSplits:")
for k, v in split_counts.items():
    print(f"  {k:6s} total={v['total']:4d}  defective={v['with_defect']:4d}  bg={v['background']:4d}")
print(f"\nClass instance counts (annotations, not images):")
for c, n in class_counts.items():
    print(f"  {c:20s} {n}")
print(f"\ndata.yaml: {yaml}")
