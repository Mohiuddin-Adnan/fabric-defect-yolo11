"""Phase E — Streamlit live dashboard for fabric inspection.

Two modes:
  - Live: spawn tracker_v2.py as subprocess, tail SQLite db, refresh every 2s.
  - Post-run: open existing fabric.db, render full report.

Usage:
    pip install streamlit pandas plotly
    streamlit run dashboard.py
"""
import os, sqlite3, subprocess, sys, time, signal
from pathlib import Path
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Fabric Defect Inspection", layout="wide")
st.title("Fabric Defect Inspection — Live Dashboard")

DEFAULT_DB = r"D:/Local Disk (B)/Thesis/Claude_Modified/runs_v2/realtime_v2/fabric.db"

with st.sidebar:
    st.header("Configuration")
    db_path = st.text_input("SQLite DB", DEFAULT_DB)
    refresh_s = st.slider("Refresh sec", 1, 10, 2)
    auto = st.checkbox("Auto-refresh", value=True)
    st.divider()
    st.caption("To start a new run, launch tracker_v2.py separately and point this dashboard at the resulting fabric.db.")

if not Path(db_path).exists():
    st.warning(f"DB not found: {db_path}")
    st.stop()

con = sqlite3.connect(db_path)

runs = pd.read_sql("SELECT * FROM runs ORDER BY id DESC", con)
if runs.empty:
    st.info("No runs in DB yet."); st.stop()
sel_run = st.selectbox("Run", runs["id"].tolist(),
                       format_func=lambda i: f"#{i} — {runs.loc[runs['id']==i,'source'].values[0]}")
run_row = runs[runs["id"] == sel_run].iloc[0]

defects = pd.read_sql("SELECT * FROM defects WHERE run_id=? ORDER BY frame", con, params=(int(sel_run),))
yards = pd.read_sql("SELECT * FROM yards WHERE run_id=? ORDER BY ts_s", con, params=(int(sel_run),))

c1, c2, c3, c4 = st.columns(4)
total_pts = int(defects.groupby("track_id")["points"].max().sum()) if not defects.empty else 0
total_yd = float(yards["yard_count"].max()) if not yards.empty else 0.0
p100 = (total_pts / max(1e-3, total_yd) * 100) if total_yd > 0 else 0
grade = "A" if p100 <= 20 else "B" if p100 <= 30 else "C" if p100 <= 40 else "Reject"
unique_defects = defects["track_id"].nunique() if not defects.empty else 0

c1.metric("Yards inspected", f"{total_yd:.1f}")
c2.metric("Unique defects", unique_defects)
c3.metric("Cumulative points", total_pts)
c4.metric("Grade", grade, delta=f"{p100:.1f} pts/100yd")

st.subheader("Defect counts by class")
if not defects.empty:
    by_class = defects.drop_duplicates("track_id").groupby("class").size().reset_index(name="count")
    st.bar_chart(by_class, x="class", y="count")
else:
    st.write("no defects yet")

st.subheader("Defect timeline")
if not defects.empty:
    timeline = defects.drop_duplicates("track_id")[["ts_s", "class", "points", "longest_in", "score"]]
    st.line_chart(defects.groupby("frame")["points"].count().rename("dets/frame"))
    st.dataframe(timeline.sort_values("ts_s", ascending=False), use_container_width=True, height=300)

st.subheader("Yard progress")
if not yards.empty:
    st.line_chart(yards.set_index("ts_s")["yard_count"])

st.subheader("Recent defect log")
st.dataframe(defects.tail(50)[["frame", "ts_s", "track_id", "class",
                               "longest_in", "score", "points"]],
             use_container_width=True, height=300)

# Export
st.download_button("Download CSV (current run)",
                   defects.to_csv(index=False),
                   file_name=f"run_{sel_run}_defects.csv")

con.close()

if auto:
    time.sleep(refresh_s)
    st.rerun()
