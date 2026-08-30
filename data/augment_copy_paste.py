"""Phase A.2 — Copy-paste augmentation for minority classes.

For each minority class (hole, horizontal_line, vertical_line):
  - Crop defect patches from existing labeled training images
  - Paste onto random defect-free backgrounds at random scale/rotation/position
  - Multiple defects per synthetic image allowed (1-3 random)
  - Write to train split only (no val/test contamination)

Targets per class (training instances): hole=600, h_line=600, v_line=600
Stain stays as-is (already 870 overall).
"""
import os, random, math
from pathlib import Path
from PIL import Image, ImageFilter
import numpy as np

random.seed(1)
np.random.seed(1)

OUT = Path(r"D:/Local Disk (B)/Thesis/Fabric_Dataset_v2")
TRAIN_IMG = OUT / "train" / "images"
TRAIN_LBL = OUT / "train" / "labels"

CLASS_NAMES = ["hole", "horizontal_line", "vertical_line", "stain"]
TARGET = {0: 600, 1: 600, 2: 600}      # only minority classes get synthesis
SYN_PER_IMAGE = (1, 3)                 # min,max defects per synthetic frame

# 1. Index existing train labels: collect crops per class + list of background images.
crops_by_class = {0: [], 1: [], 2: []}    # list of (PIL_crop, src_image_path)
backgrounds = []                          # list of paths to label-empty imgs
class_counts = {0: 0, 1: 0, 2: 0, 3: 0}

print("[1/3] Indexing training set ...")
for img_path in TRAIN_IMG.iterdir():
    if img_path.suffix.lower() not in (".jpg", ".jpeg", ".png"):
        continue
    lbl_path = TRAIN_LBL / (img_path.stem + ".txt")
    if not lbl_path.exists():
        continue
    txt = lbl_path.read_text().strip()
    if not txt:
        backgrounds.append(img_path)
        continue
    try:
        im = Image.open(img_path).convert("RGB")
    except Exception:
        continue
    W, H = im.size
    for ln in txt.splitlines():
        parts = ln.split()
        cid = int(parts[0])
        class_counts[cid] += 1
        if cid not in crops_by_class:
            continue
        cx, cy, bw, bh = map(float, parts[1:5])
        x1 = int((cx - bw / 2) * W); y1 = int((cy - bh / 2) * H)
        x2 = int((cx + bw / 2) * W); y2 = int((cy + bh / 2) * H)
        x1 = max(0, x1); y1 = max(0, y1)
        x2 = min(W, x2); y2 = min(H, y2)
        if x2 - x1 < 8 or y2 - y1 < 8:
            continue
        crop = im.crop((x1, y1, x2, y2)).copy()
        crops_by_class[cid].append((crop, img_path.stem))

print(f"  current train instance counts: {class_counts}")
for cid, crops in crops_by_class.items():
    print(f"  class {CLASS_NAMES[cid]:18s} crop pool: {len(crops)}")
print(f"  background images available: {len(backgrounds)}")

if not backgrounds:
    print("ERROR: no background imgs in train. Aborting.")
    raise SystemExit(1)

# 2. Plan synthesis. Each synthetic frame attempts to add multiple defects across needed classes.
needed = {cid: max(0, TARGET[cid] - class_counts[cid]) for cid in TARGET}
print(f"  needed (extra instances per class): {needed}")

# Round-robin queue weighted by need.
def pick_class():
    total = sum(max(0, v) for v in needed.values())
    if total <= 0:
        return None
    r = random.uniform(0, total)
    acc = 0
    for cid, v in needed.items():
        if v <= 0: continue
        acc += v
        if r <= acc:
            return cid
    return None

def alpha_blend_paste(bg, patch, x, y):
    """Soft-edge paste with feathered alpha mask."""
    pw, ph = patch.size
    mask = Image.new("L", (pw, ph), 255)
    mask = mask.filter(ImageFilter.GaussianBlur(radius=max(2, min(pw, ph) // 12)))
    bg.paste(patch, (x, y), mask)

# 3. Generate synthetic samples.
print("[2/3] Synthesizing ...")
SYN_DIR_IMG = TRAIN_IMG
SYN_DIR_LBL = TRAIN_LBL
syn_count = 0
attempts = 0
MAX_ATTEMPTS = 4000

while sum(max(0, v) for v in needed.values()) > 0 and attempts < MAX_ATTEMPTS:
    attempts += 1
    bg_path = random.choice(backgrounds)
    try:
        bg = Image.open(bg_path).convert("RGB").copy()
    except Exception:
        continue
    BW, BH = bg.size
    n_paste = random.randint(*SYN_PER_IMAGE)
    placed = []
    lines = []
    for _ in range(n_paste):
        cid = pick_class()
        if cid is None:
            break
        pool = crops_by_class[cid]
        if not pool:
            continue
        crop, _ = random.choice(pool)
        cw, ch = crop.size
        # random scale 0.6–1.4
        scale = random.uniform(0.6, 1.4)
        nw = max(8, int(cw * scale)); nh = max(8, int(ch * scale))
        if nw >= BW - 4 or nh >= BH - 4:
            continue
        patch = crop.resize((nw, nh), Image.BICUBIC)
        # random rotation (small for lines, larger for holes)
        if cid in (1, 2):
            ang = random.uniform(-8, 8)
        else:
            ang = random.uniform(-180, 180)
        patch = patch.rotate(ang, expand=True, resample=Image.BICUBIC)
        nw, nh = patch.size
        if nw >= BW - 4 or nh >= BH - 4:
            continue
        # random brightness jitter
        if random.random() < 0.5:
            arr = np.array(patch).astype(np.float32)
            factor = random.uniform(0.8, 1.2)
            arr = np.clip(arr * factor, 0, 255).astype(np.uint8)
            patch = Image.fromarray(arr)
        # find non-overlapping position (best-effort)
        ok = False
        for _try in range(20):
            x = random.randint(2, BW - nw - 2)
            y = random.randint(2, BH - nh - 2)
            box = (x, y, x + nw, y + nh)
            collision = False
            for pb in placed:
                if not (box[2] < pb[0] or box[0] > pb[2] or box[3] < pb[1] or box[1] > pb[3]):
                    collision = True
                    break
            if not collision:
                ok = True
                break
        if not ok:
            continue
        alpha_blend_paste(bg, patch, x, y)
        placed.append((x, y, x + nw, y + nh))
        cx = (x + nw / 2) / BW
        cy = (y + nh / 2) / BH
        bw = nw / BW
        bh = nh / BH
        lines.append(f"{cid} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}")
        needed[cid] = max(0, needed[cid] - 1)
    if not lines:
        continue
    syn_count += 1
    out_stem = f"syn_{syn_count:05d}"
    bg.save(SYN_DIR_IMG / f"{out_stem}.jpg", quality=92)
    (SYN_DIR_LBL / f"{out_stem}.txt").write_text("\n".join(lines))

print("[3/3] Done.")
# Recount
final_counts = {0: 0, 1: 0, 2: 0, 3: 0}
img_total = 0
for img_path in TRAIN_IMG.iterdir():
    if img_path.suffix.lower() not in (".jpg", ".jpeg", ".png"):
        continue
    img_total += 1
    lbl_path = TRAIN_LBL / (img_path.stem + ".txt")
    if not lbl_path.exists():
        continue
    for ln in lbl_path.read_text().strip().splitlines():
        if not ln: continue
        cid = int(ln.split()[0])
        final_counts[cid] = final_counts.get(cid, 0) + 1

print("\n" + "=" * 60)
print("AUGMENTATION COMPLETE")
print("=" * 60)
print(f"Synthetic images created: {syn_count}")
print(f"Train images now: {img_total}")
print(f"Final train instance counts:")
for cid, n in final_counts.items():
    print(f"  {CLASS_NAMES[cid]:18s} {n}")
