"""Compare original (train9) vs new (Phase B) model side-by-side.

Reads:
  - runs/detect/train9/results.csv         (original training curves)
  - runs/detect/train9/weights/best.pt     (original)
  - Claude_Modified/runs_v2/fabric_v2/results.csv (new)
  - Claude_Modified/runs_v2/fabric_v2/weights/best.pt (new)

Outputs:
  Claude_Modified/Comparison_Report.pdf
  Claude_Modified/runs_v2/comparison/
    overall_table.csv
    per_class_table.csv
    loss_overlay.png
    map_overlay.png
"""
import argparse, csv, json
from pathlib import Path

ORIG_RUN = Path(r"D:/Local Disk (B)/Thesis/runs/detect/train9")
NEW_RUN  = Path(r"D:/Local Disk (B)/Thesis/Claude_Modified/runs_v2/fabric_v2")
NEW_DATA = r"D:/Local Disk (B)/Thesis/Claude_Modified/Fabric_Dataset_v2/data.yaml"
ORIG_DATA = r"D:/Local Disk (B)/Thesis/Fabric Defect.v4i.yolov11/data.yaml"
OUT = Path(r"D:/Local Disk (B)/Thesis/Claude_Modified/runs_v2/comparison")
PDF_OUT = Path(r"D:/Local Disk (B)/Thesis/Claude_Modified/Comparison_Report.pdf")

def parse():
    ap = argparse.ArgumentParser()
    ap.add_argument("--orig-run", default=str(ORIG_RUN))
    ap.add_argument("--new-run", default=str(NEW_RUN))
    ap.add_argument("--orig-data", default=ORIG_DATA)
    ap.add_argument("--new-data", default=NEW_DATA)
    ap.add_argument("--imgsz", type=int, default=960)
    ap.add_argument("--device", default="0")
    ap.add_argument("--skip-eval", action="store_true",
                    help="don't re-run val; rely on results.csv last row")
    return ap.parse_args()

def read_results_csv(p):
    rows = []
    if not p.exists(): return rows
    with open(p) as f:
        rdr = csv.reader(f)
        head = [h.strip() for h in next(rdr)]
        for row in rdr:
            rows.append({head[i]: row[i].strip() for i in range(len(head))})
    return rows

def last_metrics(csv_rows):
    if not csv_rows: return {}
    last = csv_rows[-1]
    out = {}
    for k, v in last.items():
        try: out[k] = float(v)
        except: out[k] = v
    return out

def eval_model(weights, data_yaml, imgsz, device, name, project):
    from ultralytics import YOLO
    m = YOLO(str(weights))
    res = m.val(data=data_yaml, split="test", imgsz=imgsz, device=device,
                plots=False, verbose=False,
                project=str(project), name=name, exist_ok=True)
    out = {
        "P": float(res.box.mp),
        "R": float(res.box.mr),
        "mAP50": float(res.box.map50),
        "mAP50_95": float(res.box.map),
    }
    try:
        out["per_class_mAP50"] = [float(x) for x in res.box.maps.tolist()] \
                                 if hasattr(res.box.maps, "tolist") else list(map(float, res.box.maps))
    except Exception:
        pass
    out["names"] = list(m.names.values()) if isinstance(m.names, dict) else m.names
    return out

def main():
    a = parse()
    OUT.mkdir(parents=True, exist_ok=True)
    orig_run = Path(a.orig_run); new_run = Path(a.new_run)

    # ---- 1. Curves from results.csv ----
    orig_rows = read_results_csv(orig_run / "results.csv")
    new_rows  = read_results_csv(new_run / "results.csv")

    orig_last = last_metrics(orig_rows)
    new_last  = last_metrics(new_rows)

    # ---- 2. Re-evaluate on respective test splits (preferred) ----
    orig_eval = new_eval = None
    if not a.skip_eval:
        orig_w = orig_run / "weights" / "best.pt"
        new_w  = new_run / "weights" / "best.pt"
        if orig_w.exists():
            try:
                orig_eval = eval_model(orig_w, a.orig_data, 320, a.device, "orig_eval", OUT)
            except Exception as e:
                print(f"orig eval failed: {e}")
        if new_w.exists():
            try:
                new_eval = eval_model(new_w, a.new_data, a.imgsz, a.device, "new_eval", OUT)
            except Exception as e:
                print(f"new eval failed: {e}")

    # ---- 3. Build comparison table ----
    def pick(d, *keys):
        for k in keys:
            if d and k in d: return d[k]
        return None

    table = []
    metrics_map = [
        ("Precision",       ["P", "metrics/precision(B)"]),
        ("Recall",          ["R", "metrics/recall(B)"]),
        ("mAP@0.5",         ["mAP50", "metrics/mAP50(B)"]),
        ("mAP@0.5:0.95",    ["mAP50_95", "metrics/mAP50-95(B)"]),
    ]
    orig_src = orig_eval or orig_last
    new_src  = new_eval  or new_last
    for label, keys in metrics_map:
        ov = pick(orig_src, *keys)
        nv = pick(new_src,  *keys)
        delta = (nv - ov) if (isinstance(ov, (int, float)) and isinstance(nv, (int, float))) else None
        table.append((label, ov, nv, delta))

    # Save CSV
    with open(OUT / "overall_table.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["metric", "original_yolov10m@320", "new_yolo11s@960", "delta"])
        for r in table: w.writerow(r)

    # Per-class
    pc_rows = []
    if orig_eval and new_eval:
        on = orig_eval.get("names", []); op = orig_eval.get("per_class_mAP50", [])
        nn = new_eval.get("names", []); np_ = new_eval.get("per_class_mAP50", [])
        all_names = sorted(set(on) | set(nn))
        for name in all_names:
            o = op[on.index(name)] if name in on and on.index(name) < len(op) else None
            n = np_[nn.index(name)] if name in nn and nn.index(name) < len(np_) else None
            pc_rows.append((name, o, n))
        with open(OUT / "per_class_table.csv", "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["class", "original_mAP50", "new_mAP50"])
            for r in pc_rows: w.writerow(r)

    # ---- 4. Plot overlays ----
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        def col(rows, key):
            xs, ys = [], []
            for r in rows:
                if key in r:
                    try:
                        xs.append(float(r.get("epoch", len(xs) + 1)))
                        ys.append(float(r[key]))
                    except: pass
            return xs, ys

        # mAP overlay
        plt.figure(figsize=(8, 4.5))
        for rows, label, color in [(orig_rows, "Original (yolov10m@320)", "tab:red"),
                                   (new_rows,  "New (yolo11s@960)",        "tab:blue")]:
            xs, ys = col(rows, "metrics/mAP50(B)")
            if xs: plt.plot(xs, ys, label=label, color=color, linewidth=2)
        plt.xlabel("Epoch"); plt.ylabel("mAP@0.5"); plt.title("mAP@0.5 — Original vs New")
        plt.grid(alpha=0.3); plt.legend(); plt.tight_layout()
        plt.savefig(OUT / "map_overlay.png", dpi=140); plt.close()

        # Loss overlay
        plt.figure(figsize=(8, 4.5))
        for rows, label, color in [(orig_rows, "Original train/box_loss", "tab:red"),
                                   (new_rows,  "New train/box_loss",      "tab:blue")]:
            xs, ys = col(rows, "train/box_loss")
            if xs: plt.plot(xs, ys, label=label, color=color, linewidth=2)
        plt.xlabel("Epoch"); plt.ylabel("box_loss"); plt.title("Box Loss — Original vs New")
        plt.grid(alpha=0.3); plt.legend(); plt.tight_layout()
        plt.savefig(OUT / "loss_overlay.png", dpi=140); plt.close()
    except Exception as e:
        print(f"plot failed: {e}")

    # ---- 5. PDF report ----
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
    from reportlab.lib.units import cm
    from reportlab.lib import colors
    from reportlab.platypus import (SimpleDocTemplate, Paragraph, Spacer, Table,
                                    TableStyle, Image as RImage, PageBreak)
    s = getSampleStyleSheet()
    H1 = ParagraphStyle('H1', parent=s['Heading1'], fontSize=18, textColor=colors.HexColor('#1a3a5c'))
    H2 = ParagraphStyle('H2', parent=s['Heading2'], fontSize=14, textColor=colors.HexColor('#2c5f8d'))
    P  = ParagraphStyle('P',  parent=s['BodyText'], fontSize=10, leading=14)

    story = []
    story.append(Paragraph("Original vs Modified Model — Comparison Report", H1))
    story.append(Spacer(1, 0.3*cm))
    story.append(Paragraph(
        "Original: yolov10m, imgsz 320, dataset Fabric Defect v4 (407/39/20), 3 classes.<br/>"
        "Modified: yolo11s, imgsz 960, dataset Fabric_Dataset_v2 (1613/119/121), 4 classes, "
        "AdamW + mosaic/mixup/copy-paste, GPU AMP.", P))
    story.append(Spacer(1, 0.3*cm))

    story.append(Paragraph("1. Overall metrics", H2))
    rows = [["Metric", "Original", "Modified", "Δ"]]
    for label, ov, nv, delta in table:
        ov_s = f"{ov:.4f}" if isinstance(ov, (int, float)) else "—"
        nv_s = f"{nv:.4f}" if isinstance(nv, (int, float)) else "—"
        d_s  = (f"+{delta:.4f}" if delta and delta >= 0 else f"{delta:.4f}") if delta is not None else "—"
        rows.append([label, ov_s, nv_s, d_s])
    t = Table(rows, hAlign="LEFT")
    t.setStyle(TableStyle([
        ('BACKGROUND', (0,0), (-1,0), colors.HexColor('#2c5f8d')),
        ('TEXTCOLOR',  (0,0), (-1,0), colors.white),
        ('FONT',       (0,0), (-1,0), 'Helvetica-Bold', 10),
        ('FONT',       (0,1), (-1,-1), 'Helvetica', 10),
        ('GRID',       (0,0), (-1,-1), 0.4, colors.grey),
    ]))
    story.append(t); story.append(Spacer(1, 0.5*cm))

    if pc_rows:
        story.append(Paragraph("2. Per-class mAP@0.5", H2))
        rows = [["Class", "Original", "Modified"]]
        for name, o, n in pc_rows:
            rows.append([name,
                         f"{o:.4f}" if isinstance(o, float) else "—",
                         f"{n:.4f}" if isinstance(n, float) else "—"])
        t = Table(rows, hAlign="LEFT")
        t.setStyle(TableStyle([
            ('BACKGROUND', (0,0), (-1,0), colors.HexColor('#2c5f8d')),
            ('TEXTCOLOR',  (0,0), (-1,0), colors.white),
            ('FONT',       (0,0), (-1,0), 'Helvetica-Bold', 10),
            ('GRID',       (0,0), (-1,-1), 0.4, colors.grey),
        ]))
        story.append(t); story.append(Spacer(1, 0.5*cm))

    for fig in ("map_overlay.png", "loss_overlay.png"):
        fp = OUT / fig
        if fp.exists():
            story.append(Paragraph(fig, H2))
            story.append(RImage(str(fp), width=16*cm, height=8.5*cm))
            story.append(Spacer(1, 0.4*cm))

    SimpleDocTemplate(str(PDF_OUT), pagesize=A4,
                      leftMargin=2*cm, rightMargin=2*cm,
                      topMargin=2*cm, bottomMargin=2*cm).build(story)
    print(f"\nPDF: {PDF_OUT}")
    print(f"CSV: {OUT}/overall_table.csv")
    print(f"plots: {OUT}/")

if __name__ == "__main__":
    main()
