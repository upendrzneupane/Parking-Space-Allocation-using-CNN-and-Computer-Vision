"""Parking space allocation.

When a driver asks for a space, the system picks the vacant slot that is
closest to the lot entrance (shortest walk / drive), reserves it for a short
time so two drivers are not sent to the same slot, and returns it.
"""
import math
import time


class Allocator:
    def __init__(self, lot, hold_seconds=120):
        self.lot = lot
        self.hold = hold_seconds
        self.reservations = {}   # slot id -> (expires_at, ticket)
        self._ticket = 0

    def _clean(self):
        now = time.time()
        self.reservations = {k: v for k, v in self.reservations.items() if v[0] > now}

    def distance(self, slot):
        ex, ey = self.lot.get("entrance", (0, 0))
        cx, cy = slot["center"]
        return math.hypot(cx - ex, cy - ey)

    def allocate(self, status):
        """status: dict slot_id -> {'status': 'vacant'|'occupied', ...}"""
        self._clean()
        candidates = [s for s in self.lot["slots"]
                      if status.get(s["id"], {}).get("status") == "vacant" and s["id"] not in self.reservations]
        if not candidates:
            return None
        best = min(candidates, key=self.distance)
        self._ticket += 1
        self.reservations[best["id"]] = (time.time() + self.hold, self._ticket)
        return {"slot": best["id"], "ticket": self._ticket, "hold_seconds": self.hold,
                "distance_px": round(self.distance(best))}

    def release(self, slot_id):
        self.reservations.pop(slot_id, None)

    def reserved(self, status=None):
        """Drop reservations whose slot has become occupied (the driver has parked)."""
        self._clean()
        if status:
            for sid in list(self.reservations):
                if status.get(sid, {}).get("status") == "occupied":
                    self.reservations.pop(sid)
        return {k: round(v[0] - time.time()) for k, v in self.reservations.items()}
