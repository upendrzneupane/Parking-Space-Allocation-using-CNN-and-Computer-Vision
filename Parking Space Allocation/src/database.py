"""Central database (Report Step 13): SQLite file parking.db in the project root.

Tables
  snapshots  (ts, lot, total, vacant, occupied)      - written every few seconds
  events     (ts, lot, slot, status)                 - written when a slot changes
  allocations(ts, lot, slot, ticket)                 - every allocation made
"""
import os
import sqlite3
import threading
import time

from .slots import ROOT

DB_PATH = os.path.join(ROOT, "parking.db")


class Database:
    def __init__(self, path=DB_PATH):
        self.lock = threading.Lock()
        self.conn = sqlite3.connect(path, check_same_thread=False)
        with self.lock:
            self.conn.executescript("""
                CREATE TABLE IF NOT EXISTS snapshots(ts REAL, lot TEXT, total INT, vacant INT, occupied INT);
                CREATE TABLE IF NOT EXISTS events(ts REAL, lot TEXT, slot TEXT, status TEXT);
                CREATE TABLE IF NOT EXISTS allocations(ts REAL, lot TEXT, slot TEXT, ticket INT);
                CREATE INDEX IF NOT EXISTS ix_snap ON snapshots(lot, ts);
                CREATE INDEX IF NOT EXISTS ix_evt ON events(lot, ts);
            """)
            self.conn.commit()

    def snapshot(self, lot, s):
        with self.lock:
            self.conn.execute("INSERT INTO snapshots VALUES(?,?,?,?,?)",
                              (time.time(), lot, s["total"], s["vacant"], s["occupied"]))
            self.conn.commit()

    def event(self, lot, slot, status):
        with self.lock:
            self.conn.execute("INSERT INTO events VALUES(?,?,?,?)", (time.time(), lot, slot, status))
            self.conn.commit()

    def allocation(self, lot, slot, ticket):
        with self.lock:
            self.conn.execute("INSERT INTO allocations VALUES(?,?,?,?)", (time.time(), lot, slot, ticket))
            self.conn.commit()

    def history(self, lot, limit=120):
        with self.lock:
            rows = self.conn.execute("SELECT ts, vacant, occupied FROM snapshots WHERE lot=? "
                                     "ORDER BY ts DESC LIMIT ?", (lot, limit)).fetchall()
        return [{"ts": r[0], "vacant": r[1], "occupied": r[2]} for r in reversed(rows)]

    def recent_events(self, lot, limit=15):
        with self.lock:
            rows = self.conn.execute("SELECT ts, slot, status FROM events WHERE lot=? ORDER BY ts DESC LIMIT ?",
                                     (lot, limit)).fetchall()
        return [{"ts": r[0], "slot": r[1], "status": r[2]} for r in rows]
