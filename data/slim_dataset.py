"""Make slim dataset copy with images resized to max long edge 1280px.
Bboxes are normalized so labels need no edit.
"""
from pathlib import Path
from PIL import Image
import shutil

SRC = Path(r"D:/Local Disk (B)/Thesis/Fabric_Dataset_v2")
DST = Path(r"D:/Local Disk (B)/Thesis/Fabric_Dataset_v2_slim")
MAX_EDGE = 1280
JPEG_Q = 85

if DST.exists():
    shutil.rmtree(DST)

count = 0
for split in ("train", "valid", "test"):
    (DST / split / "images").mkdir(parents=True, exist_ok=True)
    (DST / split / "labels").mkdir(parents=True, exist_ok=True)
    src_img = SRC / split / "images"
    src_lbl = SRC / split / "labels"
    for img in src_img.iterdir():
        if img.suffix.lower() not in (".jpg", ".jpeg", ".png"):
            continue
        lbl = src_lbl / (img.stem + ".txt")
        try:
            im = Image.open(img).convert("RGB")
        except Exception:
            continue
        w, h = im.size
        if max(w, h) > MAX_EDGE:
            r = MAX_EDGE / max(w, h)
            im = im.resize((int(w * r), int(h * r)), Image.BICUBIC)
        out_img = DST / split / "images" / (img.stem + ".jpg")
        im.save(out_img, "JPEG", quality=JPEG_Q, optimize=True)
        if lbl.exists():
            shutil.copy2(lbl, DST / split / "labels" / (img.stem + ".txt"))
        else:
            (DST / split / "labels" / (img.stem + ".txt")).write_text("")
        count += 1

(DST / "data.yaml").write_text(
    f"path: {DST.as_posix()}\n"
    "train: train/images\n"
    "val: valid/images\n"
    "test: test/images\n\n"
    "nc: 4\n"
    "names:\n  - hole\n  - horizontal_line\n  - vertical_line\n  - stain\n"
)

import os
shutil.make_archive(str(DST.parent / "Fabric_Dataset_v2_slim"), "zip", str(DST.parent), DST.name)
sz = os.path.getsize(str(DST.parent / "Fabric_Dataset_v2_slim.zip"))
print(f"images processed: {count}")
print(f"slim zip: {sz/1024/1024:.1f} MB")
