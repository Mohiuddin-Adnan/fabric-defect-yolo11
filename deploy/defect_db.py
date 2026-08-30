"""SQLite logger for fabric defect events.

Schema:
  runs(id, started_at, ended_at, source, fabric_width_in, px_per_inch, notes)
  defects(id, run_id, frame, ts_s, track_id, class, x1,y1,x2,y2, longest_in, score, points)
  yards(id, run_id, ts_s, yard_count)
"""
import sqlite3, time
from pathlib import Path

SCHEMA = """
CREATE TABLE IF NOT EXISTS runs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    started_at REAL, ended_at REAL,
    source TEXT, fabric_width_in REAL, px_per_inch REAL, notes TEXT
);
CREATE TABLE IF NOT EXISTS defects (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id INTEGER, frame INTEGER, ts_s REAL, track_id INTEGER,
    class TEXT, x1 INTEGER, y1 INTEGER, x2 INTEGER, y2 INTEGER,
    longest_in REAL, score REAL, points INTEGER,
    FOREIGN KEY(run_id) REFERENCES runs(id)
);
CREATE TABLE IF NOT EXISTS yards (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id INTEGER, ts_s REAL, yard_count REAL,
    FOREIGN KEY(run_id) REFERENCES runs(id)
);
CREATE INDEX IF NOT EXISTS idx_defects_run  ON defects(run_id);
CREATE INDEX IF NOT EXISTS idx_defects_track ON defects(track_id);
"""

class DefectDB:
    def __init__(self, path):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(str(path))
        self.conn.executescript(SCHEMA)
        self.run_id = None

    def start_run(self, source, fabric_width_in, px_per_inch, notes=""):
        cur = self.conn.execute(
            "INSERT INTO runs(started_at, source, fabric_width_in, px_per_inch, notes) "
            "VALUES (?,?,?,?,?)",
            (time.time(), str(source), fabric_width_in, px_per_inch, notes))
        self.run_id = cur.lastrowid
        self.conn.commit()
        return self.run_id

    def log_defect(self, frame, ts_s, track_id, cls, box, longest_in, score, points):
        x1, y1, x2, y2 = [int(v) for v in box]
        self.conn.execute(
            "INSERT INTO defects(run_id,frame,ts_s,track_id,class,x1,y1,x2,y2,longest_in,score,points) "
            "VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
            (self.run_id, frame, ts_s, track_id, cls, x1, y1, x2, y2,
             float(longest_in), float(score), int(points)))

    def log_yards(self, ts_s, yard_count):
        self.conn.execute(
            "INSERT INTO yards(run_id, ts_s, yard_count) VALUES (?,?,?)",
            (self.run_id, ts_s, float(yard_count)))

    def commit(self):
        self.conn.commit()

    def end_run(self):
        if self.run_id:
            self.conn.execute("UPDATE runs SET ended_at=? WHERE id=?",
                              (time.time(), self.run_id))
        self.conn.commit(); self.conn.close()
