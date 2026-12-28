"""Central database (Report Step 13): SQLite file parking.db in the project root.

Tables
  snapshots  (ts, lot, total, vacant, occupied)      - written every few seconds
  events     (ts, lot, slot, status)                 - written when a slot changes
  allocations(ts, lot, slot, ticket)                 - every allocation made
  reservations(...)                                  - slots reserved by users (active and finished)
  slot_status(lot, slot, status, vehicle, updated)   - current status and vehicle type of every slot
  a4_layouts / a4_slots                              - slots drawn on an A4 paper and confirmed by the user
"""
import json
import os
import secrets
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
                CREATE TABLE IF NOT EXISTS reservations(id INTEGER PRIMARY KEY, lot TEXT, slot TEXT, name TEXT,
                    vehicle_no TEXT, code TEXT, state TEXT, created REAL, ended REAL, reason TEXT);
                CREATE UNIQUE INDEX IF NOT EXISTS ux_res_active ON reservations(lot, slot) WHERE state='active';
                CREATE TABLE IF NOT EXISTS slot_status(lot TEXT, slot TEXT, status TEXT, vehicle TEXT, updated REAL,
                    PRIMARY KEY(lot, slot));
                CREATE TABLE IF NOT EXISTS a4_layouts(id INTEGER PRIMARY KEY, ts REAL, lot TEXT, source TEXT,
                    mapping TEXT, corners TEXT, frame_w INT, frame_h INT, reference BLOB, active INT);
                CREATE TABLE IF NOT EXISTS a4_slots(layout_id INT, slot TEXT, type TEXT, points TEXT,
                    PRIMARY KEY(layout_id, slot));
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

    def history(self, lot, limit=120, since=0):
        with self.lock:
            rows = self.conn.execute("SELECT ts, vacant, occupied FROM snapshots WHERE lot=? AND ts>=? "
                                     "ORDER BY ts DESC LIMIT ?", (lot, since, limit)).fetchall()
        return [{"ts": r[0], "vacant": r[1], "occupied": r[2]} for r in reversed(rows)]

    def recent_events(self, lot, limit=15, since=0):
        with self.lock:
            rows = self.conn.execute("SELECT ts, slot, status FROM events WHERE lot=? AND ts>=? "
                                     "ORDER BY ts DESC LIMIT ?", (lot, since, limit)).fetchall()
        return [{"ts": r[0], "slot": r[1], "status": r[2]} for r in rows]

    # -------------------------------------------------------------- reservations
    def reserve(self, lot, slot, name, vehicle_no=""):
        """-> cancel code, or None when the slot is already reserved (the database itself prevents duplicates)."""
        code = "".join(secrets.choice("ABCDEFGHJKLMNPQRSTUVWXYZ23456789") for _ in range(6))
        with self.lock:
            try:
                self.conn.execute("INSERT INTO reservations(lot, slot, name, vehicle_no, code, state, created) "
                                  "VALUES(?,?,?,?,?,'active',?)", (lot, slot, name, vehicle_no, code, time.time()))
            except sqlite3.IntegrityError:
                self.conn.rollback()
                return None
            self.conn.commit()
        return code

    def reservations(self, lot):
        """Active reservations: slot -> name, vehicle number, time (the cancel code is never included)."""
        with self.lock:
            rows = self.conn.execute("SELECT slot, name, vehicle_no, created FROM reservations "
                                     "WHERE lot=? AND state='active'", (lot,)).fetchall()
        return {r[0]: {"name": r[1], "vehicle_no": r[2], "since": r[3]} for r in rows}

    def cancel_reservation(self, lot, slot, code):
        """-> 'ok', 'wrong_code' or 'not_reserved'."""
        with self.lock:
            row = self.conn.execute("SELECT id, code FROM reservations WHERE lot=? AND slot=? AND state='active'",
                                    (lot, slot)).fetchone()
            if row is None:
                return "not_reserved"
            if not secrets.compare_digest(row[1].encode(), str(code).strip().upper().encode()):
                return "wrong_code"
            self.conn.execute("UPDATE reservations SET state='cancelled', ended=?, reason='cancelled by user' "
                              "WHERE id=?", (time.time(), row[0]))
            self.conn.commit()
        return "ok"

    # -------------------------------------------------------------- current status
    def slot_status(self, lot, slot, status, vehicle=None):
        with self.lock:
            self.conn.execute("INSERT OR REPLACE INTO slot_status VALUES(?,?,?,?,?)",
                              (lot, slot, status, vehicle, time.time()))
            self.conn.commit()

    # -------------------------------------------------------------- slots drawn on an A4 paper
    def save_layout(self, lot, layout, reference_png):
        """Makes this the active layout. Older layouts stay in the database. Reservations of the old layout are
        closed, because S1 is a different place now."""
        now = time.time()
        with self.lock:
            self.conn.execute("UPDATE a4_layouts SET active=0 WHERE lot=?", (lot,))
            self.conn.execute("UPDATE reservations SET state='released', ended=?, reason='slots were drawn again' "
                              "WHERE lot=? AND state='active'", (now, lot))
            self.conn.execute("DELETE FROM slot_status WHERE lot=?", (lot,))
            cur = self.conn.execute(
                "INSERT INTO a4_layouts(ts, lot, source, mapping, corners, frame_w, frame_h, reference, active) "
                "VALUES(?,?,?,?,?,?,?,?,1)", (now, lot, str(layout["source"]), layout["mapping"],
                                              json.dumps([[float(v) for v in p] for p in layout["corners"]]),
                                              *layout["frame_size"], reference_png))
            self.conn.executemany("INSERT INTO a4_slots VALUES(?,?,?,?)", [
                (cur.lastrowid, s["id"], s["type"], json.dumps([[float(v) for v in p] for p in s["paper"]]))
                for s in layout["slots"]])
            self.conn.commit()
            return cur.lastrowid

    def load_layout(self, lot):
        with self.lock:
            r = self.conn.execute("SELECT id, ts, source, mapping, corners, frame_w, frame_h, reference "
                                  "FROM a4_layouts WHERE lot=? AND active=1 ORDER BY id DESC", (lot,)).fetchone()
            if r is None:
                return None
            slots = self.conn.execute("SELECT slot, type, points FROM a4_slots WHERE layout_id=? ORDER BY rowid",
                                      (r[0],)).fetchall()
        return {"id": r[0], "ts": r[1], "source": r[2], "mapping": r[3], "corners": json.loads(r[4]),
                "frame_size": (r[5], r[6]), "reference_png": r[7],
                "slots": [{"id": s[0], "type": s[1], "paper": json.loads(s[2])} for s in slots]}
