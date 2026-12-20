"""Build Fabric_Dataset_v3: Fabric_Dataset_v2 re-split so that no source photograph appears in
more than one split, with the synthetic copy-paste set regenerated from the new training split
and the paste bug fixed.

Why v2 had to be rebuilt
------------------------
The custom corpus is a Roboflow export with augmentation: each source photograph was written up to
three times (rotated, regrayed, re-exposed) as `<source>.rf.<hash>.jpg`. build_dataset_v2 split those
copies at random, so 38 of the 121 test images shared a source photograph with the training split,
carrying 49 of the 56 hole / line test instances. The v2 synthetic generator also blurred a uniform
alpha mask (no feathering) and pasted black rotation corners.

What this script does
---------------------
1. Groups every custom (v4) image by its Roboflow source name, with the "-1-" duplicate-upload marker
   removed. This matches exactly how the copies were produced.
2. Keeps the stain and defect-free images in their v2 splits. They carry no Roboflow copies (v2 already
   removed byte-identical files), and keeping them fixes the 100-instance stain test set.
3. Assigns custom photographs to test / valid / train with a seeded greedy pass: each photograph goes
   to whichever evaluation split its classes are most under target in (relative deficit), rarest class
   first, never overshooting a target by more than the tolerance; the rest go to train. Test and valid
   receive ONE copy per photograph (fewest black rotation pixels, then most colour); train receives
   every copy.
4. Regenerates synthetic images from the new training split only: the alpha mask has a real feathered
   border, the mask rotates with the patch so corners stay transparent, crops carrying Roboflow
   rotation corners are excluded, and boxes are the tight bounds of the visible alpha.
5. Audits: source-name overlap across splits (must be zero); provenance of every custom test image in
   the ORIGINAL Roboflow export splits; and a calibration of three content-based duplicate detectors
   (dihedral dHash, rotation-searched thumbnail correlation, ORB + RANSAC) on known copy pairs versus
   pairs of different photographs, recorded so the paper can state why no content audit is claimed.

Writes Fabric_Dataset_v3/, phase3_artifacts/{data_4class.yaml, data_3class.yaml, test_3class/,
dataset_v3_manifest.json}. CPU only. Run:  python Codes/build_dataset_v3.py
"""
import hashlib
import json
import random
import re
import shutil
import time
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageFilter

ROOT = Path(__file__).resolve().parent.parent
THESIS = ROOT.parent
SRC = ROOT / "Fabric_Dataset_v2"
DST = ROOT / "Fabric_Dataset_v3"
ART = ROOT / "phase3_artifacts"
OLD_EXPORT = THESIS / "Fabric Defect.v4i.yolov11"

NAMES = ["hole", "horizontal_line", "vertical_line", "stain"]
SPLITS = ("train", "valid", "test")
TEST_TARGET = {0: 20, 1: 16, 2: 22}
VALID_TARGET = {0: 12, 1: 10, 2: 12}
TOLERANCE = 2
SYN_TARGET = 600
SYN_PER_IMAGE = (1, 3)
SEED = 0
IMG_EXT = (".jpg", ".jpeg", ".png")


def read_label(path):
    if not path.exists():
        return []
    return [ln.strip() for ln in path.read_text(encoding="utf-8").splitlines() if len(ln.split()) >= 5]


def family(name):
    for f in ("v4", "ninja_stain", "ninja_free", "final_free", "syn"):
        if name.startswith(f + "_"):
            return f
    return "other"


def source_key(name):
    return re.sub(r"-\d+-_jpg$", "_jpg", name.split(".rf.")[0])


def black_fraction(arr):
    return float((arr.max(axis=2) < 12).mean())


def colourfulness(arr):
    hsv = cv2.cvtColor(arr[:, :, ::-1].copy(), cv2.COLOR_BGR2HSV)
    return float(hsv[:, :, 1].mean())


def sig16(path):
    im = Image.open(path).convert("L").resize((16, 16))
    return hashlib.md5(im.tobytes()).hexdigest()


# ---------------------------------------------------------------- 1. index v2 (minus synthetic)
t0 = time.time()
recs = []
for sp in SPLITS:
    for img in sorted((SRC / sp / "images").iterdir()):
        if img.suffix.lower() not in IMG_EXT or img.name.startswith("syn_"):
            continue
        rows = read_label(SRC / sp / "labels" / (img.stem + ".txt"))
        recs.append({"img": img, "split_v2": sp, "family": family(img.name), "rows": rows,
                     "classes": Counter(int(r.split()[0]) for r in rows)})
print("indexed %d non-synthetic v2 images" % len(recs), flush=True)

# ---------------------------------------------------------------- 2. group custom images by source photograph
groups = defaultdict(list)
for i, r in enumerate(recs):
    groups[source_key(r["img"].name) if r["family"] == "v4" else "single:" + r["img"].name].append(i)
v4_groups = {g: m for g, m in groups.items() if not g.startswith("single:")}

rep, g_inst = {}, {}
for g, members in v4_groups.items():
    scored = []
    for i in members:
        arr = np.array(Image.open(recs[i]["img"]).convert("RGB"))
        scored.append((black_fraction(arr), -colourfulness(arr), recs[i]["img"].name, i))
    scored.sort()
    rep[g] = scored[0][3]
    g_inst[g] = Counter({c: n for c, n in recs[rep[g]]["classes"].items() if c in (0, 1, 2)})
label_consistency = Counter(len({sum(recs[i]["classes"].values()) for i in m}) for m in v4_groups.values())
print("custom photographs: %d from %d images; copies per photograph %s" % (
    len(v4_groups), sum(len(m) for m in v4_groups.values()), dict(Counter(len(m) for m in v4_groups.values()))), flush=True)

# ---------------------------------------------------------------- 3. split custom photographs
rng = random.Random(SEED)
order = sorted(v4_groups)
rng.shuffle(order)
order.sort(key=lambda g: 0 if g_inst[g].get(1) else 1 if g_inst[g].get(0) else 2)
assign, filled = {}, {"test": Counter(), "valid": Counter()}
for g in order:
    inst, best, best_score = g_inst[g], "train", 0.0
    for sp, tgt in (("test", TEST_TARGET), ("valid", VALID_TARGET)):
        if not inst or not all(filled[sp][c] + inst[c] <= tgt[c] + TOLERANCE for c in inst):
            continue
        score = sum(max(0, tgt[c] - filled[sp][c]) / tgt[c] for c in inst)
        if score > best_score:
            best, best_score = sp, score
    if best != "train":
        filled[best].update(inst)
    assign[g] = best
print("evaluation-split fill: test %s, valid %s" % (dict(filled["test"]), dict(filled["valid"])), flush=True)

# ---------------------------------------------------------------- 4. write v3 (real images)
if DST.exists():
    shutil.rmtree(DST)
for sp in SPLITS:
    (DST / sp / "images").mkdir(parents=True)
    (DST / sp / "labels").mkdir(parents=True)
written, dropped = defaultdict(list), []
for g, members in groups.items():
    if g in v4_groups:
        sp = assign[g]
        keep = members if sp == "train" else [rep[g]]
        dropped += [recs[i]["img"].name for i in members if i not in keep]
    else:
        sp, keep = recs[members[0]]["split_v2"], members
    for i in keep:
        r = recs[i]
        r["split_v3"], r["group"] = sp, g
        shutil.copy2(r["img"], DST / sp / "images" / r["img"].name)
        (DST / sp / "labels" / (r["img"].stem + ".txt")).write_text("\n".join(r["rows"]), encoding="utf-8")
        written[sp].append(i)


def split_stats(sp):
    inst, fam = Counter(), Counter()
    for i in written[sp]:
        inst.update(recs[i]["classes"])
        fam[recs[i]["family"]] += 1
    return {"images": len(written[sp]), "by_family": dict(fam),
            "empty_label_images": sum(1 for i in written[sp] if not recs[i]["rows"]),
            "instances": {NAMES[c]: inst.get(c, 0) for c in range(4)}}


real_stats = {sp: split_stats(sp) for sp in SPLITS}
print("real-image splits:", json.dumps(real_stats), flush=True)

# ---------------------------------------------------------------- 5. synthetic, from v3 train only
random.seed(1)
np.random.seed(1)
train_img, train_lbl = DST / "train" / "images", DST / "train" / "labels"
crops, backgrounds, train_counts, excluded_black = {0: [], 1: [], 2: []}, [], Counter(), 0
for i in written["train"]:
    r = recs[i]
    if not r["rows"]:
        backgrounds.append(train_img / r["img"].name)
        continue
    train_counts.update(r["classes"])
    if r["family"] != "v4":
        continue
    im = Image.open(train_img / r["img"].name).convert("RGB")
    W, H = im.size
    for row in r["rows"]:
        p = row.split()
        c, cx, cy, bw, bh = int(p[0]), float(p[1]), float(p[2]), float(p[3]), float(p[4])
        if c not in crops:
            continue
        x1, y1 = max(0, int((cx - bw / 2) * W)), max(0, int((cy - bh / 2) * H))
        x2, y2 = min(W, int((cx + bw / 2) * W)), min(H, int((cy + bh / 2) * H))
        if x2 - x1 < 8 or y2 - y1 < 8:
            continue
        crop = im.crop((x1, y1, x2, y2))
        if black_fraction(np.array(crop)) > 0.02:
            excluded_black += 1
            continue
        crops[c].append(crop.copy())
needed = {c: max(0, SYN_TARGET - train_counts.get(c, 0)) for c in crops}
print("train instances before synthesis %s; crop pools %s (excluded %d with black corners); backgrounds %d; needed %s"
      % (dict(train_counts), {c: len(v) for c, v in crops.items()}, excluded_black, len(backgrounds), needed), flush=True)
if not all(crops.values()):
    raise SystemExit("a minority class has no clean crops in train; aborting before writing synthetic images")


def pick_class():
    total = sum(v for v in needed.values() if v > 0)
    if total <= 0:
        return None
    x, acc = random.uniform(0, total), 0
    for c, v in needed.items():
        if v > 0:
            acc += v
            if x <= acc:
                return c
    return None


def feathered_patch(crop):
    w, h = crop.size
    r = max(1, min(max(2, min(w, h) // 12), (min(w, h) - 2) // 4))
    mask = Image.new("L", (w, h), 0)
    mask.paste(Image.new("L", (max(1, w - 2 * r), max(1, h - 2 * r)), 255), (r, r))
    mask = mask.filter(ImageFilter.GaussianBlur(radius=r))
    patch = crop.convert("RGBA")
    patch.putalpha(mask)
    return patch


syn_count, attempts, syn_black = 0, 0, defaultdict(list)
while sum(v for v in needed.values() if v > 0) > 0 and attempts < 4000:
    attempts += 1
    bg = Image.open(random.choice(backgrounds)).convert("RGB")
    BW, BH = bg.size
    placed, lines = [], []
    for _ in range(random.randint(*SYN_PER_IMAGE)):
        c = pick_class()
        if c is None:
            break
        crop = random.choice(crops[c])
        s = random.uniform(0.6, 1.4)
        nw, nh = max(8, int(crop.width * s)), max(8, int(crop.height * s))
        if nw >= BW - 4 or nh >= BH - 4:
            continue
        patch = feathered_patch(crop.resize((nw, nh), Image.BICUBIC))
        ang = random.uniform(-8, 8) if c in (1, 2) else random.uniform(-180, 180)
        patch = patch.rotate(ang, expand=True, resample=Image.BICUBIC)
        if random.random() < 0.5:
            alpha = patch.getchannel("A")
            rgb = np.array(patch.convert("RGB")).astype(np.float32) * random.uniform(0.8, 1.2)
            patch = Image.fromarray(np.clip(rgb, 0, 255).astype(np.uint8)).convert("RGBA")
            patch.putalpha(alpha)
        vis = patch.getchannel("A").point(lambda v: 255 if v > 64 else 0).getbbox()
        pw, ph = patch.size
        if vis is None or pw >= BW - 4 or ph >= BH - 4:
            continue
        box = None
        for _try in range(20):
            x, y = random.randint(2, BW - pw - 2), random.randint(2, BH - ph - 2)
            cand = (x + vis[0], y + vis[1], x + vis[2], y + vis[3])
            if all(cand[2] < b[0] or cand[0] > b[2] or cand[3] < b[1] or cand[1] > b[3] for b in placed):
                box = cand
                break
        if box is None:
            continue
        bg.paste(patch, (x, y), patch)
        placed.append(box)
        lines.append("%d %.6f %.6f %.6f %.6f" % (c, (box[0] + box[2]) / 2 / BW, (box[1] + box[3]) / 2 / BH,
                                                 (box[2] - box[0]) / BW, (box[3] - box[1]) / BH))
        syn_black[c].append(black_fraction(np.array(bg.crop(box))))
        needed[c] -= 1
    if lines:
        syn_count += 1
        stem = "syn_%05d" % syn_count
        bg.save(train_img / (stem + ".jpg"), quality=92)
        (train_lbl / (stem + ".txt")).write_text("\n".join(lines), encoding="utf-8")

final_train = Counter()
for f in train_lbl.glob("*.txt"):
    final_train.update(int(r.split()[0]) for r in read_label(f))
print("synthetic images: %d; train instances now %s" % (syn_count, dict(final_train)), flush=True)

real_black = defaultdict(list)
for i in written["train"]:
    r = recs[i]
    if r["family"] != "v4" or not r["rows"]:
        continue
    arr = np.array(Image.open(train_img / r["img"].name).convert("RGB"))
    h, w = arr.shape[:2]
    for row in r["rows"]:
        p = row.split()
        c, cx, cy, bw, bh = int(p[0]), float(p[1]), float(p[2]), float(p[3]), float(p[4])
        x1, y1 = max(0, int((cx - bw / 2) * w)), max(0, int((cy - bh / 2) * h))
        x2, y2 = min(w, int((cx + bw / 2) * w)), min(h, int((cy + bh / 2) * h))
        if x2 > x1 and y2 > y1 and c in (0, 1, 2):
            real_black[c].append(black_fraction(arr[y1:y2, x1:x2]))

# ---------------------------------------------------------------- 6. yamls and the matched 3-class test copy
ART.mkdir(parents=True, exist_ok=True)


def write_yaml(path, root, names, test_only=False):
    tr, va = ("test/images", "test/images") if test_only else ("train/images", "valid/images")
    path.write_text("path: %s\ntrain: %s\nval: %s\ntest: test/images\n\nnc: %d\nnames:\n%s"
                    % (Path(root).as_posix(), tr, va, len(names), "".join("  - %s\n" % n for n in names)),
                    encoding="utf-8")


write_yaml(DST / "data.yaml", DST, NAMES)
write_yaml(ART / "data_4class.yaml", DST, NAMES)
t3 = ART / "test_3class"
if t3.exists():
    shutil.rmtree(t3)
(t3 / "test" / "images").mkdir(parents=True)
(t3 / "test" / "labels").mkdir(parents=True)
kept3 = Counter()
for img in sorted((DST / "test" / "images").iterdir()):
    shutil.copy2(img, t3 / "test" / "images" / img.name)
    rows = [r for r in read_label(DST / "test" / "labels" / (img.stem + ".txt")) if r.split()[0] != "3"]
    kept3.update(int(r.split()[0]) for r in rows)
    (t3 / "test" / "labels" / (img.stem + ".txt")).write_text("\n".join(rows) + ("\n" if rows else ""), encoding="utf-8")
write_yaml(ART / "data_3class.yaml", t3, NAMES[:3], test_only=True)

# ---------------------------------------------------------------- 7. audits
sets = {sp: {recs[i]["group"] for i in written[sp] if recs[i]["family"] == "v4"} for sp in SPLITS}
name_overlap = {a + "&" + b: len(sets[a] & sets[b]) for a, b in (("train", "valid"), ("train", "test"), ("valid", "test"))}

# calibration of content-based duplicate detectors on known copies vs different photographs
v4_imgs = [recs[i]["img"] for g in v4_groups.values() for i in g]
v4_key = {recs[i]["img"]: g for g, m in v4_groups.items() for i in m}
pairs_same = [(recs[m[a]]["img"], recs[m[b]]["img"]) for m in v4_groups.values() for a in range(len(m)) for b in range(a + 1, len(m))]
crng = random.Random(1)
pairs_diff = []
while len(pairs_diff) < 2000:
    a, b = crng.sample(v4_imgs, 2)
    if v4_key[a] != v4_key[b]:
        pairs_diff.append((a, b))


def dhash_set(p):
    g = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
    out = []
    for k in range(4):
        for f in (False, True):
            t = np.rot90(g, k)
            t = np.fliplr(t) if f else t
            s = cv2.resize(np.ascontiguousarray(t), (9, 8), interpolation=cv2.INTER_AREA)
            out.append(np.packbits((s[:, 1:] > s[:, :-1]).flatten()))
    return out


def thumb(p):
    g = cv2.resize(cv2.imread(str(p), cv2.IMREAD_GRAYSCALE), (64, 64), interpolation=cv2.INTER_AREA)
    return cv2.equalizeHist(g).astype(np.float32)


def nvec(x):
    v = x.reshape(-1) - x.mean()
    return v / (np.linalg.norm(v) + 1e-6)


def rot_variants(t):
    out = []
    for k in range(4):
        for f in (False, True):
            b = np.rot90(t, k)
            b = np.ascontiguousarray(np.fliplr(b) if f else b)
            for ang in range(-30, 31, 3):
                M = cv2.getRotationMatrix2D((32, 32), ang, 1.0)
                out.append(nvec(cv2.warpAffine(b, M, (64, 64), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)[16:48, 16:48]))
    return np.stack(out)


orb = cv2.ORB_create(nfeatures=1000, fastThreshold=10)
bfm = cv2.BFMatcher(cv2.NORM_HAMMING)
cache = {}


def orb_inliers(a, b):
    for p in (a, b):
        if ("orb", p) not in cache:
            g = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(4, 4)).apply(cv2.imread(str(p), cv2.IMREAD_GRAYSCALE))
            cache[("orb", p)] = orb.detectAndCompute(g, None)
    (ka, da), (kb, db) = cache[("orb", a)], cache[("orb", b)]
    if da is None or db is None or len(da) < 10 or len(db) < 10:
        return 0
    good = [m for m, n in (x for x in bfm.knnMatch(da, db, k=2) if len(x) == 2) if m.distance < 0.8 * n.distance]
    if len(good) < 10:
        return 0
    src = np.float32([ka[m.queryIdx].pt for m in good]).reshape(-1, 1, 2)
    dst = np.float32([kb[m.trainIdx].pt for m in good]).reshape(-1, 1, 2)
    _, mask = cv2.estimateAffinePartial2D(src, dst, method=cv2.RANSAC, ransacReprojThreshold=4.0)
    return int(mask.sum()) if mask is not None else 0


def detector_scores(a, b):
    for p in (a, b):
        if ("dh", p) not in cache:
            cache[("dh", p)] = dhash_set(p)
            cache[("th", p)] = thumb(p)
    ha, hb = cache[("dh", a)][0], cache[("dh", b)]
    dh = min(int(np.unpackbits(np.bitwise_xor(ha, x)).sum()) for x in hb)
    if ("rv", a) not in cache:
        cache[("rv", a)] = rot_variants(cache[("th", a)])
    ncc = float((cache[("rv", a)] @ nvec(cache[("th", b)][16:48, 16:48])).max())
    return dh, ncc, orb_inliers(a, b)


def best_operating_point(same, diff, higher_is_match):
    same, diff = np.array(same, float), np.array(diff, float)
    best = None
    for th in np.unique(np.concatenate([same, diff])):
        rec = (same >= th).mean() if higher_is_match else (same <= th).mean()
        fmr = (diff >= th).mean() if higher_is_match else (diff <= th).mean()
        if fmr <= 0.01 and (best is None or rec > best["copy_recall"]):
            best = {"threshold": float(th), "copy_recall": round(float(rec), 3), "false_match_rate": round(float(fmr), 4)}
    return best


print("calibrating content-based duplicate detectors ...", flush=True)
S = [detector_scores(a, b) for a, b in pairs_same]
D = [detector_scores(a, b) for a, b in pairs_diff]
calib = {}
for k, name, hi in ((0, "dihedral_dhash_bits", False), (1, "rotation_searched_thumbnail_ncc", True), (2, "orb_ransac_inliers", True)):
    s, d = [x[k] for x in S], [x[k] for x in D]
    calib[name] = {"copy_pairs_median": float(np.median(s)), "different_photo_median": float(np.median(d)),
                   "best_at_1pct_false_matches": best_operating_point(s, d, hi)}
print("detector calibration:", json.dumps(calib), flush=True)

old_where = {}
for sp in SPLITS:
    d = OLD_EXPORT / sp / "images"
    if d.exists():
        for f in d.iterdir():
            if f.suffix.lower() in IMG_EXT:
                old_where.setdefault(sig16(f), set()).add(sp)
old_by_group = defaultdict(set)
for g, m in v4_groups.items():
    for i in m:
        old_by_group[g] |= old_where.get(sig16(recs[i]["img"]), set())
prov_rep, prov_group, prov_inst = Counter(), Counter(), defaultdict(Counter)
for i in written["test"]:
    if recs[i]["family"] != "v4":
        continue
    g = recs[i]["group"]
    prov_rep["+".join(sorted(old_where.get(sig16(DST / "test" / "images" / recs[i]["img"].name), {"not found"})))] += 1
    key = "a copy was in the original train split" if "train" in old_by_group[g] else "no copy in the original train split"
    prov_group[key] += 1
    prov_inst[key].update({NAMES[c]: n for c, n in recs[i]["classes"].items() if c < 3})

manifest = {
    "source": str(SRC), "output": str(DST),
    "grouping": {
        "method": "Roboflow source name with the duplicate-upload marker removed",
        "v4_images": sum(len(m) for m in v4_groups.values()), "v4_source_photographs": len(v4_groups),
        "copies_per_photograph": dict(Counter(len(m) for m in v4_groups.values())),
        "groups_with_consistent_instance_counts": label_consistency.get(1, 0),
        "unique_instances_one_copy_per_photo": {NAMES[c]: sum(g_inst[g].get(c, 0) for g in v4_groups) for c in range(3)},
    },
    "targets": {"test": {NAMES[c]: v for c, v in TEST_TARGET.items()},
                "valid": {NAMES[c]: v for c, v in VALID_TARGET.items()}, "tolerance": TOLERANCE},
    "v4_photographs_per_split": dict(Counter(assign.values())),
    "splits_real_images": real_stats,
    "dropped_extra_copies_in_valid_test": len(dropped),
    "synthetic": {
        "images": syn_count, "attempts": attempts,
        "crop_pool": {NAMES[c]: len(v) for c, v in crops.items()},
        "crops_excluded_for_black_corners": excluded_black,
        "train_instances_before": {NAMES[c]: train_counts.get(c, 0) for c in range(4)},
        "train_instances_after": {NAMES[c]: final_train.get(c, 0) for c in range(4)},
        "mean_black_fraction_in_boxes": {
            "synthetic": {NAMES[c]: round(float(np.mean(v)), 4) for c, v in syn_black.items() if v},
            "real_train": {NAMES[c]: round(float(np.mean(v)), 4) for c, v in real_black.items() if v}},
        "fixes": ["alpha mask with a feathered border", "mask rotated with the patch, so rotation corners are transparent",
                  "crops with >2% black pixels (Roboflow rotation corners) excluded", "labels are the tight bounds of alpha > 64"],
    },
    "test_3class": {NAMES[c]: kept3.get(c, 0) for c in range(3)},
    "audit": {
        "source_name_overlap_across_splits": name_overlap,
        "content_detector_calibration": {
            "copy_pairs": len(pairs_same), "different_photo_pairs": len(pairs_diff), "detectors": calib,
            "conclusion": "none of the content-based detectors separates Roboflow copies from different photographs of "
                          "similar fabric well enough to serve as an independent audit; the split guarantee rests on "
                          "source-name grouping, which reproduces exactly how the copies were generated"},
        "test_v4_representatives_by_original_roboflow_split": dict(prov_rep),
        "test_v4_photographs_vs_original_train_split": dict(prov_group),
        "test_v4_instances_vs_original_train_split": {k: dict(v) for k, v in prov_inst.items()},
    },
    "seconds": round(time.time() - t0, 1), "generated": time.strftime("%Y-%m-%d %H:%M:%S"),
}
(ART / "dataset_v3_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
print("\nwrote %s in %.0fs" % (ART / "dataset_v3_manifest.json", time.time() - t0))
print(json.dumps({k: manifest[k] for k in ("v4_photographs_per_split", "splits_real_images", "test_3class")}))
print("synthetic:", json.dumps({k: manifest["synthetic"][k] for k in ("images", "train_instances_after", "mean_black_fraction_in_boxes")}))
print("audit:", json.dumps({k: manifest["audit"][k] for k in manifest["audit"] if k != "content_detector_calibration"}))
