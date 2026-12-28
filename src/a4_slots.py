"""Manual parking-slot definition with a white A4 paper (Computer Vision only, no fixed coordinates).

The user draws parking slots with a black pen on a white A4 paper and shows it to the camera:

    frame --> find the white paper (4 corners) --> straighten it with a perspective transform
          --> find the black lines --> every enclosed area = one parking slot --> S1, S2, S3 ...

Slot corners are kept in PAPER coordinates (0..1), so they stay on the right place when the
paper or the camera moves a little (class PaperTracker).
"""
import threading
import time
from collections import deque

import cv2
import numpy as np

A4_RATIO = 297 / 210
LONG, SHORT = 1188, 840          # size of the straightened paper (4 pixels per millimetre)
MIN_SLOT, MAX_SLOT = 0.008, 0.80  # a slot must cover this share of the paper


def brighten(frame):
    """Makes a dark camera picture brighter (dim room). A normal picture is returned unchanged."""
    top = float(np.percentile(frame[::8, ::8].max(-1), 96))
    if top >= 170:
        return frame
    return cv2.convertScaleAbs(frame, alpha=min(5.0, 215 / max(top, 20)))


# ------------------------------------------------------------------ paper
def order_corners(p):
    """Clockwise order, starting with the top-left corner."""
    p = np.asarray(p, np.float32).reshape(4, 2)
    c = p.mean(0)
    p = p[np.argsort(np.arctan2(p[:, 1] - c[1], p[:, 0] - c[0]))]
    return np.roll(p, -int(np.argmin(p.sum(1))), axis=0)


def _side_lengths(q):
    return (np.linalg.norm(q[1] - q[0]) + np.linalg.norm(q[2] - q[3])) / 2, \
           (np.linalg.norm(q[3] - q[0]) + np.linalg.norm(q[2] - q[1])) / 2


def paper_size(q):
    """(width, height) of the straightened paper: landscape or portrait."""
    w, h = _side_lengths(q)
    return (LONG, SHORT) if w >= h else (SHORT, LONG)


def _cross(l1, l2):
    (vx, vy, x, y), (ux, uy, a, b) = l1, l2
    d = vx * uy - vy * ux
    if abs(d) < 1e-6:
        return None
    t = ((a - x) * uy - (b - y) * ux) / d
    return [x + t * vx, y + t * vy]


def _quad_from(contour):
    """Four straight sides from the outline of a white area (rounded or covered corners are repaired)."""
    hull = cv2.convexHull(contour)
    per, area = cv2.arcLength(hull, True), cv2.contourArea(hull)
    quad = None
    for eps in (0.015, 0.02, 0.03, 0.045, 0.06):
        a = cv2.approxPolyDP(hull, eps * per, True)
        if len(a) <= 4:
            quad = a.reshape(-1, 2).astype(np.float32) if len(a) == 4 else None
            break
    # the four corners must really describe the whole shape (rejects hands, cables, round things)
    if quad is None or area <= 0 or not 0.90 < cv2.contourArea(quad) / area < 1.10:
        return None
    quad = order_corners(quad)
    pts, lines = contour.reshape(-1, 2).astype(np.float32), []
    for i in range(4):                                    # fit every side to the outline points next to it
        p, q = quad[i], quad[(i + 1) % 4]
        d = (q - p) / (np.linalg.norm(q - p) + 1e-6)
        along, off = (pts - p) @ d, np.abs((pts - p) @ np.array([-d[1], d[0]], np.float32))
        n = np.linalg.norm(q - p)
        near = pts[(off < 0.012 * per) & (along > 0.1 * n) & (along < 0.9 * n)]
        if len(near) < 6:
            return quad
        lines.append(cv2.fitLine(near, cv2.DIST_HUBER, 0, 0.01, 0.01).reshape(-1))
    c = [_cross(lines[i - 1], lines[i]) for i in range(4)]
    if any(x is None for x in c):
        return quad
    c = np.array(c, np.float32)
    return c if np.linalg.norm(c - quad, axis=1).max() < 0.05 * per else quad


def _side_support(near_edge, q):
    """Share of every side that lies on a visible edge in the picture (weakest side counts)."""
    h, w = near_edge.shape
    out = []
    for i in range(4):
        t = np.linspace(0.04, 0.96, 60)[:, None]
        p = np.round(q[i] * (1 - t) + q[(i + 1) % 4] * t).astype(int)
        ok = (p[:, 0] > 2) & (p[:, 1] > 2) & (p[:, 0] < w - 3) & (p[:, 1] < h - 3)
        out.append(float((near_edge[p[ok, 1], p[ok, 0]] > 0).sum()) / 60)
    return min(out) * 0.6 + np.mean(out) * 0.4


def paper_candidates(frame, min_area=0.04, keep=4):
    """Possible papers in the picture, best first: [(score, corners in frame pixels)]."""
    H, W = frame.shape[:2]
    s = min(1.0, 720 / max(H, W))
    small = cv2.resize(frame, None, fx=s, fy=s, interpolation=cv2.INTER_AREA) if s < 1 else frame
    h, w = small.shape[:2]
    sat = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)[..., 1]
    gray = cv2.GaussianBlur(cv2.cvtColor(small, cv2.COLOR_BGR2GRAY), (5, 5), 0)
    white = np.where(sat < 90, gray, 0).astype(np.uint8)              # white = bright and not colourful
    otsu, _ = cv2.threshold(white, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
    canny = [cv2.Canny(gray, lo, 2.5 * lo) for lo in (12, 25, 45)]
    near_edge = cv2.dilate(canny[0], np.ones((5, 5), np.uint8))
    masks = [cv2.threshold(white, t, 255, cv2.THRESH_BINARY)[1]
             for t in sorted({int(otsu), int(min(235, otsu * 1.2)), 100, 125, 150, 175, 200})]
    masks.append(cv2.adaptiveThreshold(white, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY, 151, -4))
    masks = [cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8)) for m in masks]
    masks += [cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((17, 17), np.uint8)) for m in masks[1:6:2]]  # lines up to the edge
    cut = [cv2.bitwise_not(cv2.dilate(e, np.ones((3, 3), np.uint8))) for e in canny]      # cut along visible edges:
    masks += cut + [cv2.bitwise_and(m, e) for m in masks[1:7:2] for e in cut[:2]]        # paper on a light background
    found = []
    for m in masks:
        cs, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        n = 0
        for c in sorted(cs, key=len, reverse=True)[:8]:
            hull = cv2.contourArea(cv2.convexHull(c))
            if not min_area * h * w < hull < 0.97 * h * w:
                continue
            q = _quad_from(c)
            if q is None or q.min() < -0.03 * w or (q > np.array([w, h]) * 1.03).any():
                continue
            lw, lh = _side_lengths(q)
            ratio = max(lw, lh) / max(1.0, min(lw, lh))
            if ratio > 2.4:                                           # A4 is 1.41, tilt changes it
                continue
            support = _side_support(near_edge, q)
            if support < 0.55:
                continue
            inside = np.zeros((h, w), np.uint8)
            cv2.fillConvexPoly(inside, q.astype(np.int32), 255)
            level, colour = np.percentile(gray[inside > 0], 75), np.median(sat[inside > 0])
            if level < 80 or colour > 80:
                continue
            ring = cv2.dilate(inside, np.ones((17, 17), np.uint8)) & ~cv2.dilate(inside, np.ones((7, 7), np.uint8))
            around = np.median(gray[ring > 0]) if (ring > 0).any() else 0
            contrast = float(np.clip((level - around) / 40, 0, 1))
            area = cv2.contourArea(q) / (h * w)
            score = support ** 2 * area ** 0.35 * (0.4 + 0.6 * contrast) * (1 - 0.4 * min(1, abs(ratio - A4_RATIO)))
            found.append((score, q))
            n += 1
    found.sort(key=lambda t: -t[0])
    out = []
    for score, q in found:                                            # the same paper is found by many masks
        if all(np.abs(q - o).max() > 6 for _, o in out):
            out.append((score, q))
        if len(out) == keep:
            break
    return [(sc, (q / s).astype(np.float32)) for sc, q in out]


def _drawn_lines(frame):
    """Pen lines in the camera picture (also pale ones in a dim room): the largest connected drawings.
    -> scale, list of (mask outline points, touches the picture border)."""
    H, W = frame.shape[:2]
    s = min(1.0, 960 / max(H, W))
    g = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    g = cv2.resize(g, None, fx=s, fy=s, interpolation=cv2.INTER_AREA) if s < 1 else g
    g = cv2.GaussianBlur(g, (3, 3), 0)
    white = cv2.morphologyEx(g, cv2.MORPH_CLOSE, np.ones((23, 23), np.uint8))        # brightness without the lines
    rel = (white.astype(np.float32) - g) / np.maximum(white, 30)
    out, h, w = [], *g.shape
    for limit in (0.30, 0.20, 0.14):
        ink = cv2.morphologyEx((rel > limit).astype(np.uint8), cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
        n, lab, st, _ = cv2.connectedComponentsWithStats(ink, connectivity=8)
        for i in sorted(range(1, n), key=lambda i: -int(st[i][2]) * int(st[i][3]))[:3]:
            x, y, bw, bh, area = st[i]
            if bw * bh < 0.03 * g.size or area > 0.35 * bw * bh:      # small, or a dark thing instead of thin lines
                continue
            c = max(cv2.findContours((lab == i).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0], key=len)
            out.append((c, x <= 2 or y <= 2 or x + bw >= w - 2 or y + bh >= h - 2))
    return s, out


def drawing_cut_off(frame):
    """Boxes (x0, y0, x1, y1 in frame pixels) of large drawings that run out of the camera picture."""
    s, found = _drawn_lines(frame)
    out = []
    for c, cut in found:
        x, y, w, h = cv2.boundingRect(c)
        if cut and w * h > 0.12 * frame.shape[0] * frame.shape[1] * s * s:
            out.append((x / s, y / s, (x + w) / s, (y + h) / s))
    return out


def drawing_candidates(frame):
    """The outer border of the black drawing itself, with a small margin around it. This also works when the
    paper edge cannot be seen (white paper on a white table, fingers, paper partly outside the picture)."""
    s, found = _drawn_lines(frame)
    out = []
    for c, cut in found:
        q = None if cut else _quad_from(c)
        if q is not None and min(_side_lengths(q)) * 6 > max(_side_lengths(q)):
            m = q.mean(0)
            q = ((m + (q - m) * 1.10) / s).astype(np.float32)
            if all(np.abs(q - o).max() > 12 for o in out):
                out.append(q)
    return out


def find_paper(frame, min_area=0.04):
    """Corners of the A4 paper in frame pixels (clockwise from top-left), or None."""
    c = paper_candidates(frame, min_area, keep=1)
    return c[0][1] if c else None


def straighten(frame, corners, size=None):
    w, h = size or paper_size(corners)
    dst = np.array([[0, 0], [w, 0], [w, h], [0, h]], np.float32)
    return cv2.warpPerspective(frame, cv2.getPerspectiveTransform(np.float32(corners), dst), (w, h),
                               flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


# ------------------------------------------------------------------ what is on the paper?
def paper_content(paper):
    """Half-size masks: (everything that is not white paper, solid things only without pen lines)."""
    p = cv2.GaussianBlur(cv2.resize(paper, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA), (5, 5), 0)
    lab = cv2.cvtColor(p, cv2.COLOR_BGR2LAB).astype(np.float32)
    L, ab = lab[..., 0], lab[..., 1:]
    h, w = L.shape
    # brightness of the white paper at every place (light from one side, soft shadows): a plane through bright cells
    gy, gx = np.mgrid[0:12, 0:16]
    cells = np.array([[np.percentile(c, 85) for c in np.array_split(r, 16, axis=1)] for r in np.array_split(L, 12)])
    A = np.stack([gx.ravel(), gy.ravel(), (gx * gy).ravel(), np.ones(gx.size)], 1).astype(np.float64)
    v, use = cells.ravel(), cells.ravel() > np.percentile(cells, 30)
    for _ in range(4):
        fit = A @ np.linalg.lstsq(A[use], v[use], rcond=None)[0]
        now = v > 0.93 * fit
        if now.sum() < 24:
            break
        use = now
    white = cv2.resize(fit.reshape(12, 16).astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR)
    white = np.maximum(white, 40)
    ref = np.median(ab[L > 0.93 * white], 0) if (L > 0.93 * white).sum() > 100 else np.median(ab.reshape(-1, 2), 0)
    colour = np.abs(ab - ref).max(-1) > 12
    grad = cv2.morphologyEx(L, cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8))
    full = ((L < 0.74 * white) | colour).astype(np.uint8)
    m = cv2.morphologyEx(full | (grad > 0.13 * white).astype(np.uint8), cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    solid = cv2.morphologyEx(full, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (13, 13)))
    return m, solid


# ------------------------------------------------------------------ drawn lines
def ink_mask(paper_bgr):
    """Black pen lines on the straightened paper (shadows are removed first)."""
    g = cv2.cvtColor(paper_bgr, cv2.COLOR_BGR2GRAY)
    small = cv2.resize(g, None, fx=0.25, fy=0.25, interpolation=cv2.INTER_AREA)
    bg = cv2.medianBlur(cv2.dilate(small, np.ones((9, 9), np.uint8)), 31)
    bg = cv2.resize(bg, g.shape[::-1], interpolation=cv2.INTER_LINEAR)
    flat = cv2.GaussianBlur(cv2.divide(g, bg, scale=255), (3, 3), 0)
    strong = (flat < 180).astype(np.uint8)                            # lines look grey in a dim room
    weak = (flat < 210).astype(np.uint8)
    n, lab = cv2.connectedComponents(weak, connectivity=8)            # keep faint parts of real lines only
    keep = np.zeros(n, bool)
    keep[np.unique(lab[strong > 0])] = True
    keep[0] = False
    return keep[lab].astype(np.uint8) * 255


def _corners4(contour):
    """Four corners of a (roughly) four-sided area."""
    hull = cv2.convexHull(contour)
    per = cv2.arcLength(hull, True)
    for eps in (0.02, 0.03, 0.045, 0.06, 0.08):
        a = cv2.approxPolyDP(hull, eps * per, True)
        if len(a) == 4 and cv2.contourArea(a) > 0.85 * cv2.contourArea(hull):
            return order_corners(a)
    return order_corners(cv2.boxPoints(cv2.minAreaRect(hull)))


def _areas(ink, close, use_edge):
    h, w = ink.shape
    lines = cv2.morphologyEx(ink, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (close, close)))
    b = 14
    for sl in (np.s_[:b], np.s_[-b:], np.s_[:, :b], np.s_[:, -b:]):   # the paper edge itself is not a drawn line
        lines[sl] = 255 if use_edge else 0
    n, lab, st, _ = cv2.connectedComponentsWithStats(cv2.bitwise_not(lines), connectivity=4)
    found = []
    for i in range(1, n):
        x, y, bw, bh, area = st[i]
        if not MIN_SLOT < area / (h * w) < MAX_SLOT or min(bw, bh) < 30:
            continue
        if not use_edge and (x == 0 or y == 0 or x + bw >= w or y + bh >= h):
            continue                                                  # open to the outside: not enclosed
        m = (lab[y:y + bh, x:x + bw] == i).astype(np.uint8)
        c = max(cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0], key=cv2.contourArea) + [x, y]
        full = cv2.contourArea(c)
        if full < 0.62 * cv2.contourArea(cv2.convexHull(c)):
            continue
        found.append((full, c))
    found.sort(key=lambda t: -t[0])
    slots = []
    for full, c in found:                                             # holes of letters (A, B, O, R) are not slots
        q = cv2.moments(c)
        cx, cy = q["m10"] / q["m00"], q["m01"] / q["m00"]
        if any(cv2.pointPolygonTest(o, (cx, cy), False) >= 0 for o in slots):
            continue
        slots.append(c)
    return slots


def _without_photos(paper_bgr, ink):
    """Photos or model cars in a slot are taken out, so that only the pen lines are left. A photo may nearly touch
    a line, so three versions are made: cut out exactly, a little more, a little less."""
    _, solid = paper_content(paper_bgr)
    solid = cv2.morphologyEx(solid, cv2.MORPH_OPEN, np.ones((17, 17), np.uint8))
    solid = cv2.morphologyEx(solid, cv2.MORPH_CLOSE, np.ones((23, 23), np.uint8))
    H, W = solid.shape
    parts = []
    for c in cv2.findContours(solid, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]:
        x, y, bw, bh = cv2.boundingRect(c)
        if x <= 2 or y <= 2 or x + bw >= W - 2 or y + bh >= H - 2:    # table or hand at the edge of the picture
            continue
        if cv2.contourArea(c) > 0.004 * solid.size:
            parts.append(cv2.convexHull(c).reshape(-1, 2) * 2.0)
    out = []
    for grow in (0, 8, -8) if parts else ():
        pen = ink.copy()
        for h in parts:
            m, r = h.mean(0), max(20.0, np.ptp(h, 0).mean() / 2)
            cv2.fillConvexPoly(pen, np.int32(m + (h - m) * (1 + grow / r)), 0)
        out.append(pen)
    return out


def _four_sided(c):
    return 0.88 < cv2.contourArea(c) / max(cv2.contourArea(_corners4(c)), 1.0) < 1.14


def _split_joined(best, every):
    """A photo that touches a line can hide it, and two slots become one. When another version shows one of the two
    slots clearly and the rest is a clean four-sided area as well, they are separated again."""
    if len(best) < 3:
        return best
    usual = float(np.median([cv2.contourArea(c) for c in best]))
    out = []
    for c in best:
        x, y, w, h = cv2.boundingRect(c)
        area, done = cv2.contourArea(c), cv2.contourArea(c) < 1.55 * usual       # normal size: nothing to split
        for g in sorted(every, key=cv2.contourArea, reverse=True):
            a = cv2.contourArea(g)
            if done or not 0.25 < a / area < 0.75 or not 0.6 < a / usual < 1.5 or not _four_sided(g):
                continue
            m = np.zeros((h, w), np.uint8)
            cv2.drawContours(m, [c - [x, y]], -1, 1, -1)
            if m.sum() < 1:
                continue
            part = np.zeros((h, w), np.uint8)
            cv2.drawContours(part, [g - [x, y]], -1, 1, -1)
            if (part & m).sum() < 0.95 * part.sum():                  # not inside this slot
                continue
            rest = m & ~cv2.dilate(part, np.ones((15, 15), np.uint8))
            rest = cv2.morphologyEx(rest, cv2.MORPH_OPEN, np.ones((15, 15), np.uint8))
            cs, tree = cv2.findContours(rest, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
            if len(cs) == 1 and _four_sided(cs[0]) and cv2.contourArea(cs[0]) > 0.2 * area:
                out += [g, cs[0] + [x, y]]
                break
        else:
            out.append(c)
    return out


def _quality(areas):
    """Large, clean four-sided slots are good; pieces of a slot or two joined slots are not."""
    v = 0.0
    for c in areas:
        a = cv2.contourArea(c)
        v += a if _four_sided(c) else 0.4 * a
    return v * (1 + 0.02 * len(areas))


def find_slots(paper_bgr):
    """List of slots; each is a 4x2 array in paper coordinates 0..1. Order: rows from the top, left to right."""
    ink = ink_mask(paper_bgr)
    h, w = ink.shape
    versions = [(ink, (5, 11, 19))] + [(p, (5, 11)) for p in _without_photos(paper_bgr, ink)]
    best, best_q, every = [], 0.0, []
    for pen, sizes in versions:
        for close in sizes:                                           # closes small gaps in hand-drawn lines
            found = _areas(pen, close, False)
            every += found
            q = _quality(found)
            if q > 1.02 * best_q:
                best, best_q = found, q
    if len(versions) > 1:
        best = _split_joined(best, every)
    if not best:                                                      # lines drawn from edge to edge of the paper
        s = _areas(ink, 11, True)
        best = s if len(s) >= 2 else []
    quads = [_corners4(c) for c in best]
    quads.sort(key=lambda q: q[:, 1].mean())
    rows = []
    for q in quads:
        cy, hh = q[:, 1].mean(), np.ptp(q[:, 1])
        if rows and cy - np.mean([r[:, 1].mean() for r in rows[-1]]) < 0.5 * hh:
            rows[-1].append(q)
        else:
            rows.append([q])
    return [np.clip(q / [w, h], 0, 1).astype(np.float32) for r in rows for q in sorted(r, key=lambda q: q[:, 0].mean())]


def _is_plan(paper, slots):
    """Real drawing on white paper? Next to the drawn lines the paper must be white and evenly lit
    (rejects windows, shelves, screens, tiles ...). Photos or words inside the slots do not matter."""
    small = cv2.resize(paper, None, fx=0.25, fy=0.25, interpolation=cv2.INTER_AREA)
    g, sat = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY), cv2.cvtColor(small, cv2.COLOR_BGR2HSV)[..., 1]
    h, w = g.shape
    good, levels = 0, []
    for q in slots:
        q = q * [w, h]
        m = q.mean(0)
        ring = np.zeros((h, w), np.uint8)
        cv2.fillConvexPoly(ring, np.int32(m + (q - m) * 0.95), 1)
        cv2.fillConvexPoly(ring, np.int32(m + (q - m) * 0.80), 0)
        px, sa = g[ring > 0], sat[ring > 0]
        if len(px) < 12:
            continue
        top = np.percentile(px, 70)
        white = (px > 0.86 * top) & (sa < 75)
        if white.mean() > 0.72 and top > 85:
            good += 1
            levels.append(top)
    return good >= max(1, 0.6 * len(slots)) and min(levels) > 0.5 * max(levels)


def detect_layout(frame, whole_paper=False):
    """-> (paper corners or None, list of slots in paper coordinates).
    whole_paper: use the edge of the paper, not the outer border of the drawing (needed for plans).

    Several places in the picture can look like a paper (even one drawn box on a paper that fills the whole
    picture), so every candidate is read and the one with the largest total slot area is used."""
    frame = brighten(frame)
    H, W = frame.shape[:2]
    best, best_area, first = None, 0.0, None

    def read(corners, score):
        nonlocal best, best_area
        paper = straighten(frame, corners)
        slots = find_slots(paper)
        if slots and _is_plan(paper, slots):
            area = sum(cv2.contourArea(to_frame(s, corners)) for s in slots) / (H * W) * (1 + 0.1 * score)
            if area > best_area * 1.02:
                best, best_area = (corners, slots), area

    def complete(corners):
        """The slots fill the whole drawing (otherwise pale lines were missed: look again in another way)."""
        inside = cv2.contourArea(np.float32(corners)) / 1.21 / (H * W)
        return bool(best) and len(best[1]) >= 2 and best_area > 0.82 * inside

    for corners in () if whole_paper else drawing_candidates(frame):  # fast, and right in most cases
        read(corners, 0.0)
        if complete(corners):
            break
    if not best or len(best[1]) < 2 or not complete(best[0]):
        found = paper_candidates(frame)
        first = found[0][1] if found else None
        for score, corners in found:
            read(corners, score)
        if best is None and whole_paper:
            for corners in drawing_candidates(frame):
                read(corners, 0.0)
    if best is None:
        return first, []
    for x0, y0, x1, y1 in drawing_cut_off(frame):                     # only a part of the drawing is in the picture:
        mid = [to_frame(q, best[0]).mean(0) for q in best[1]]         # do not start with too few slots
        if all(x0 < m[0] < x1 and y0 < m[1] < y1 for m in mid):
            return best[0], []
    return best


def to_frame(points01, corners):
    """Paper coordinates (0..1) -> camera pixels."""
    M = cv2.getPerspectiveTransform(np.array([[0, 0], [1, 0], [1, 1], [0, 1]], np.float32), np.float32(corners))
    return cv2.perspectiveTransform(np.float32(points01).reshape(-1, 1, 2), M).reshape(-1, 2)


SEEN = 0.50     # the drawing counts as 'still there' above this match


# ------------------------------------------------------------------ keep the slots on the paper
class PaperTracker:
    """Follows the confirmed paper. Cars standing on the paper or a hand over a corner do not matter:
    the last good position is kept as long as the drawn lines are still seen there."""

    def __init__(self, corners, reference):
        self.corners = np.float32(corners)
        self.size = reference.shape[1::-1]
        self.ref = self._edges(reference)
        self.lines = self._lines(reference)
        self.points = cv2.goodFeaturesToTrack(self.lines, 250, 0.02, 8)
        self.visible, self.good = True, 0.0

    @staticmethod
    def _edges(img):
        ink = cv2.resize(ink_mask(img), None, fx=0.25, fy=0.25, interpolation=cv2.INTER_AREA)
        return cv2.GaussianBlur(ink.astype(np.float32), (0, 0), 2.2)

    def _match(self, frame, corners):
        """(seen, whole): how well the drawn lines are found again. 'seen' uses the best parts of the paper,
        so cars that hide many lines do not matter; 'whole' uses all of it."""
        a, b = self._edges(straighten(frame, corners, self.size)), self.ref
        ncc = lambda p, q: float((p * q).sum() / (np.sqrt((p * p).sum() * (q * q).sum()) + 1e-6))
        parts = []
        for ra, rb in zip(np.array_split(a, 4), np.array_split(b, 4)):
            for p, q in zip(np.array_split(ra, 6, axis=1), np.array_split(rb, 6, axis=1)):
                if q.std() > 8:                                       # only parts where something is drawn
                    parts.append(ncc(p - p.mean(), q - q.mean()))
        parts.sort(reverse=True)
        seen = float(np.mean(parts[:max(3, int(0.4 * len(parts)))])) if parts else 0.0
        return seen, ncc(a - a.mean(), b - b.mean())

    @staticmethod
    def _lines(img):
        ink = cv2.resize(ink_mask(img), None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)
        return cv2.GaussianBlur(ink, (0, 0), 2.0)

    def _align(self, frame, corners):
        """Shifts the corners until the drawn lines lie exactly on the lines of the confirmed drawing, or None."""
        if self.points is None or len(self.points) < 12:
            return None
        now = self._lines(straighten(frame, corners, self.size))
        lk = dict(winSize=(41, 41), maxLevel=3, criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 25, 0.03))
        q, ok, _ = cv2.calcOpticalFlowPyrLK(self.lines, now, self.points, None, **lk)
        back, ok2, _ = cv2.calcOpticalFlowPyrLK(now, self.lines, q, None, **lk)
        good = (ok.ravel() == 1) & (ok2.ravel() == 1) & (np.abs(back - self.points).reshape(-1, 2).max(1) < 1.0)
        if good.sum() < 12:
            return None
        M, used = cv2.findHomography(self.points[good], q[good], cv2.RANSAC, 2.5)
        if M is None or used.sum() < max(12, 0.45 * good.sum()):
            return None
        p = self.points[good][used.ravel() == 1].reshape(-1, 2)
        if (np.ptp(p, 0) < 0.4 * np.array(self.lines.shape[::-1])).any():     # must be seen in most of the drawing
            return None
        w, h = self.size
        box = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
        there = cv2.perspectiveTransform(box.reshape(-1, 1, 2) / 2, M).reshape(-1, 2) * 2
        P = cv2.getPerspectiveTransform(box, np.float32(corners))
        new = cv2.perspectiveTransform(there.reshape(-1, 1, 2).astype(np.float32), P).reshape(-1, 2)
        ratio = cv2.contourArea(new) / max(1.0, cv2.contourArea(np.float32(corners)))
        return new if 0.7 < ratio < 1.4 and cv2.isContourConvex(np.int32(new)) else None

    def _covered(self, frame):
        """Large things on the paper hide the lines. Without them the lines are simply gone: another paper."""
        _, solid = paper_content(straighten(frame, self.corners, self.size))
        return float(solid[20:-20, 20:-20].mean()) > 0.08

    def update(self, frame):
        diag = np.linalg.norm(self.corners[2] - self.corners[0])
        fit = self._align(frame, self.corners)
        if fit is not None:                                           # normal case: the lines are found again
            here, _ = self._match(frame, fit)
            if here > SEEN:
                self.corners, self.good, self.visible = fit, here, True
                return self.corners
        here, _ = self._match(frame, self.corners)
        best, best_score, same_place = None, SEEN, False
        found = drawing_candidates(frame)
        if not any(self._match(frame, np.roll(q, k, axis=0))[0] > 0.7 for q in found for k in range(4)):
            found += [q for _, q in paper_candidates(frame)]
        for q in found:
            turns = [np.roll(q, k, axis=0) for k in range(4)]
            cand = min(turns, key=lambda t: np.linalg.norm(t - self.corners, axis=1).max())
            move = np.linalg.norm(cand - self.corners, axis=1).max() / diag
            same_place = same_place or bool(move < 0.02)                                 # outline still there, lines hidden by cars
            if move > 0.15:                                           # big jump: which way round is the paper?
                cand = max(turns, key=lambda t: self._match(frame, t)[1])
            score, whole = self._match(frame, cand)
            flip = np.roll(cand, 2, axis=0)
            other = self._match(frame, flip)
            if other[1] > whole + 0.10 and other[0] > score:          # paper was turned upside down on the spot
                cand, score = flip, other[0]
            if score > best_score:
                best, best_score = cand, score
        if best is not None and best_score >= here - 0.03:
            fit = self._align(frame, best)
            self.corners = fit if fit is not None else np.float32(best)
            self.good, self.visible = best_score, True
            return self.corners
        self.good, self.visible = max(here, 0.3), bool(here > SEEN or (same_place and self._covered(frame)))
        return self.corners


class FlowTracker:
    """Moves the paper corners along with EVERY camera picture (optical flow, about 3 ms), so the slots stay on a
    paper that is held by hand. The slower detection corrects the position whenever it has a new result."""

    def __init__(self):
        self.lock = threading.Lock()
        self.frames = deque(maxlen=90)          # (number, small grey picture, corners or None)
        self.n, self.corners, self.speed, self.scale, self.time = 0, None, 0.0, 1.0, 0.0

    def reset(self):
        with self.lock:
            self.corners, self.speed = None, 0.0

    @staticmethod
    def _step(a, b, corners):
        mask = np.zeros(a.shape, np.uint8)
        m = corners.mean(0)
        cv2.fillConvexPoly(mask, np.int32(m + (corners - m) * 1.02), 255)
        p = cv2.goodFeaturesToTrack(a, 150, 0.01, 5, mask=mask)
        if p is None or len(p) < 10:
            return None
        lk = dict(winSize=(21, 21), maxLevel=3, criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 20, 0.03))
        q, ok, _ = cv2.calcOpticalFlowPyrLK(a, b, p, None, **lk)
        back, ok2, _ = cv2.calcOpticalFlowPyrLK(b, a, q, None, **lk)
        good = (ok.ravel() == 1) & (ok2.ravel() == 1) & (np.abs(back - p).reshape(-1, 2).max(1) < 0.8)
        if good.sum() < 10:
            return None
        M, used = cv2.findHomography(p[good], q[good], cv2.RANSAC, 1.5)
        if M is None or used.sum() < max(10, 0.5 * good.sum()):
            return None
        new = cv2.perspectiveTransform(corners.reshape(-1, 1, 2).astype(np.float32), M).reshape(-1, 2)
        ratio = cv2.contourArea(new) / max(1.0, cv2.contourArea(corners.astype(np.float32)))
        return new if 0.7 < ratio < 1.4 and cv2.isContourConvex(np.int32(new)) else None

    def add(self, frame):
        """Call with every camera picture -> its number."""
        h, w = frame.shape[:2]
        s = min(1.0, 480 / max(h, w))
        g = cv2.cvtColor(cv2.resize(frame, None, fx=s, fy=s, interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
        with self.lock:
            self.scale = s
            now = time.time()
            dt, self.time = max(0.02, now - self.time), now
            if self.corners is not None and self.frames and self.frames[-1][1].shape == g.shape:
                new = self._step(self.frames[-1][1], g, self.corners)
                if new is not None:
                    diag = np.linalg.norm(new[2] - new[0]) + 1e-6
                    # paper sizes per second
                    self.speed = 0.5 * self.speed + 0.5 * float(np.linalg.norm(new - self.corners, axis=1).max() / diag / dt)
                self.corners = new
            self.n += 1
            self.frames.append((self.n, g, self.corners))
            return self.n

    def at(self, n):
        """Corners in picture n (camera pixels), or None when the paper was lost."""
        with self.lock:
            for k, _, c in reversed(self.frames):
                if k == n:
                    return None if c is None else (c / self.scale).astype(np.float32)
        return None

    def now(self):
        with self.lock:
            return None if self.corners is None else (self.corners / self.scale).astype(np.float32)

    def correct(self, n, corners):
        """The detection found the paper in picture n; follow it through the pictures that came since then."""
        with self.lock:
            later = [f for f in self.frames if f[0] >= n]
            if not later or later[0][0] != n:
                return
            c = np.float32(corners) * self.scale
            for (_, a, _), (_, b, _) in zip(later, later[1:]):
                c = self._step(a, b, c) if a.shape == b.shape else None
                if c is None:
                    break
            if c is not None or self.corners is None:
                self.corners = c
