#!/usr/bin/env python3
"""make.fun image entry: "Standoff at Sundown".

A lone sock and a robot vacuum face off on a crimson rug. The low sun turns
the sock's tiny shadow into a giant gunslinger on the wall.

Pure Python standard library. Everything is drawn from shapes on a 1600x1600
canvas, then box-filtered down to 800x800 (2x2 supersampling).
"""
import math
import os
import random
import struct
import zlib

random.seed(1226)

W = H = 1600
OUT = 800
buf = bytearray(W * H * 3)


# ---------------------------------------------------------------- helpers
def hexc(s):
    s = s.lstrip("#")
    return (int(s[0:2], 16), int(s[2:4], 16), int(s[4:6], 16))


def sp_poly(pts):
    """Scanline-fill a polygon (even-odd). Returns {y: [(x0, x1), ...]}."""
    ys = [p[1] for p in pts]
    ymin = max(0, int(math.floor(min(ys))))
    ymax = min(H - 1, int(math.ceil(max(ys))))
    edges = []
    n = len(pts)
    for i in range(n):
        x0, y0 = pts[i]
        x1, y1 = pts[(i + 1) % n]
        if y0 == y1:
            continue
        if y0 > y1:
            x0, y0, x1, y1 = x1, y1, x0, y0
        edges.append((y0, y1, x0, (x1 - x0) / (y1 - y0)))
    spans = {}
    for y in range(ymin, ymax + 1):
        sy = y + 0.5
        xs = [x0 + (sy - e0) * k for (e0, e1, x0, k) in edges if e0 <= sy < e1]
        if len(xs) < 2:
            continue
        xs.sort()
        row = []
        for i in range(0, len(xs) - 1, 2):
            a = max(0, math.ceil(xs[i] - 0.5))
            b = min(W, math.ceil(xs[i + 1] - 0.5))
            if b > a:
                row.append((a, b))
        if row:
            spans[y] = row
    return spans


def ell_pts(cx, cy, rx, ry, rot=0.0, n=None, a0=0.0, a1=2 * math.pi):
    if n is None:
        n = max(20, int((rx + ry) * 0.6))
    c, s = math.cos(rot), math.sin(rot)
    pts = []
    for i in range(n):
        t = a0 + (a1 - a0) * i / n
        x, y = rx * math.cos(t), ry * math.sin(t)
        pts.append((cx + x * c - y * s, cy + x * s + y * c))
    return pts


def sp_ell(cx, cy, rx, ry, rot=0.0):
    return sp_poly(ell_pts(cx, cy, rx, ry, rot))


def union(*spl):
    rows = {}
    for sp in spl:
        for y, r in sp.items():
            rows.setdefault(y, []).extend(r)
    out = {}
    for y, r in rows.items():
        r.sort()
        m = [list(r[0])]
        for a, b in r[1:]:
            if a <= m[-1][1]:
                if b > m[-1][1]:
                    m[-1][1] = b
            else:
                m.append([a, b])
        out[y] = [tuple(v) for v in m]
    return out


def intersect(sp, clip):
    out = {}
    for y, r in sp.items():
        c = clip.get(y)
        if not c:
            continue
        res = []
        for a, b in r:
            for ca, cb in c:
                lo, hi = max(a, ca), min(b, cb)
                if hi > lo:
                    res.append((lo, hi))
        if res:
            out[y] = res
    return out


def sp_line(pts, w):
    r = w / 2.0
    parts = []
    for (x0, y0), (x1, y1) in zip(pts, pts[1:]):
        dx, dy = x1 - x0, y1 - y0
        L = math.hypot(dx, dy) or 1.0
        nx, ny = -dy / L * r, dx / L * r
        parts.append(sp_poly([(x0 + nx, y0 + ny), (x1 + nx, y1 + ny),
                              (x1 - nx, y1 - ny), (x0 - nx, y0 - ny)]))
    for x, y in pts:
        parts.append(sp_ell(x, y, r, r))
    return union(*parts)


def sp_rect(x0, y0, x1, y1):
    return sp_poly([(x0, y0), (x1, y0), (x1, y1), (x0, y1)])


def alpha_tables(col, a):
    return [bytes(min(255, int(v * (1 - a) + c * a + 0.5)) for v in range(256))
            for c in col]


def apply_tables(sp, tabs):
    for y, row in sp.items():
        base = y * W * 3
        for a, b in row:
            i0, i1 = base + a * 3, base + b * 3
            seg = buf[i0:i1]
            for c in range(3):
                seg[c::3] = seg[c::3].translate(tabs[c])
            buf[i0:i1] = seg


def fill(sp, col, alpha=1.0, clip=None):
    if clip is not None:
        sp = intersect(sp, clip)
    if alpha >= 1.0:
        cb = bytes(col)
        for y, row in sp.items():
            base = y * W * 3
            for a, b in row:
                buf[base + a * 3:base + b * 3] = cb * (b - a)
    else:
        apply_tables(sp, alpha_tables(col, alpha))


def copy_from(sp, src):
    for y, row in sp.items():
        base = y * W * 3
        for a, b in row:
            buf[base + a * 3:base + b * 3] = src[base + a * 3:base + b * 3]


def outlined(sp_shape, col, ocol, ow, pts=None):
    """Fill a polygon and stroke its outline."""
    fill(sp_shape, col)
    if pts is not None:
        fill(sp_line(pts + [pts[0]], ow), ocol)


def chaikin(pts, it=3):
    for _ in range(it):
        new = []
        n = len(pts)
        for i in range(n):
            (x0, y0), (x1, y1) = pts[i], pts[(i + 1) % n]
            new.append((0.75 * x0 + 0.25 * x1, 0.75 * y0 + 0.25 * y1))
            new.append((0.25 * x0 + 0.75 * x1, 0.25 * y0 + 0.75 * y1))
        pts = new
    return pts


def xform(pts, ang, ox, oy, px=0.0, py=0.0, s=1.0):
    """Rotate around (px, py) by ang, scale, then move to (ox, oy)."""
    c, sn = math.cos(ang), math.sin(ang)
    out = []
    for x, y in pts:
        x, y = x - px, y - py
        out.append((ox + s * (x * c - y * sn), oy + s * (x * sn + y * c)))
    return out


SHADE_T = [bytes(int(v * 0.36) for v in range(256)),
           bytes(int(v * 0.27) for v in range(256)),
           bytes(min(255, int(v * 0.38 + 20)) for v in range(256))]
SOFT_SHADE_T = [bytes(int(v * 0.70) for v in range(256)),
                bytes(int(v * 0.62) for v in range(256)),
                bytes(min(255, int(v * 0.70 + 10)) for v in range(256))]
LIT_T = [bytes(min(255, int(v + (255 - v) * 0.20)) for v in range(256)),
         bytes(min(255, int(v + (255 - v) * 0.15)) for v in range(256)),
         bytes(min(255, int(v + (255 - v) * 0.06)) for v in range(256))]

INK = hexc("2a1610")
WALL_Y = 1000          # wall/floor seam

# ---------------------------------------------------------------- wall
top, bot = hexc("9c4634"), hexc("e99a5e")
for y in range(WALL_Y):
    t = (y / WALL_Y) ** 0.8
    c = tuple(int(top[i] + (bot[i] - top[i]) * t) for i in range(3))
    s = tuple(int(v * 0.93) for v in c)
    row = (bytes(c) * 56 + bytes(s) * 24) * (W // 80)
    buf[y * W * 3:(y + 1) * W * 3] = row

# baseboard
fill(sp_rect(0, 948, W, WALL_Y + 4), hexc("5e3320"))
fill(sp_rect(0, 940, W, 952), hexc("7f4a2b"))

# ---------------------------------------------------------------- floor
VPX, VPY = 800.0, -900.0


def xat(xb, y):
    return VPX + (xb - VPX) * (y - VPY) / (1600 - VPY)


plank_cols = [hexc("8f532c"), hexc("80492a"), hexc("995c31")]
xbs = [-1400 + i * 130 for i in range(36)]
for i in range(len(xbs) - 1):
    a, b = xbs[i], xbs[i + 1]
    poly = [(xat(a, WALL_Y), WALL_Y), (xat(b, WALL_Y), WALL_Y), (b, 1600), (a, 1600)]
    fill(sp_poly(poly), plank_cols[(i * 7 + random.randint(0, 2)) % 3])
    # staggered butt joints
    for _ in range(2):
        yj = random.randint(WALL_Y + 40, 1580)
        fill(sp_line([(xat(a, yj), yj), (xat(b, yj), yj)], 3), hexc("4e2a16"))
for xb in xbs:
    fill(sp_poly([(xat(xb, WALL_Y) - 1, WALL_Y), (xat(xb, WALL_Y) + 1, WALL_Y),
                  (xb + 2.5, 1600), (xb - 2.5, 1600)]), hexc("4e2a16"))
fill(sp_rect(0, WALL_Y, W, WALL_Y + 6), hexc("3e2012"))

# ---------------------------------------------------------------- rug
RX, RY = 800, 1325
# fringe
for i in range(150):
    t = 2 * math.pi * i / 150
    p0 = (RX + 700 * math.cos(t), RY + 200 * math.sin(t))
    p1 = (RX + 726 * math.cos(t), RY + 212 * math.sin(t))
    fill(sp_line([p0, p1], 5), hexc("ead9b0"))
fill(sp_ell(RX, RY, 702, 202), hexc("4a0910"))
fill(sp_ell(RX, RY, 690, 195), hexc("6c0c16"))
fill(sp_ell(RX, RY, 676, 188), hexc("d9a441"))
fill(sp_ell(RX, RY, 668, 183), hexc("8e0f1b"))
# diamond band
for i in range(34):
    t = 2 * math.pi * (i + 0.5) / 34
    cx, cy = RX + 622 * math.cos(t), RY + 165 * math.sin(t)
    fill(sp_poly([(cx - 20, cy), (cx, cy - 9), (cx + 20, cy), (cx, cy + 9)]), hexc("d9a441"))
    fill(sp_poly([(cx - 8, cy), (cx, cy - 4), (cx + 8, cy), (cx, cy + 4)]), hexc("1f2a4a"))
fill(sp_ell(RX, RY, 578, 148), hexc("d9a441"))
fill(sp_ell(RX, RY, 570, 144), hexc("a3121f"))
# field motifs
for i in range(70):
    t = random.random() * 2 * math.pi
    rr = math.sqrt(random.random()) * 0.85
    cx, cy = RX + 540 * rr * math.cos(t), RY + 130 * rr * math.sin(t)
    if abs(cx - RX) < 200 and abs(cy - RY) < 70:
        continue
    fill(sp_poly([(cx - 12, cy), (cx, cy - 5), (cx + 12, cy), (cx, cy + 5)]), hexc("c8363a"))
# medallion
fill(sp_poly([(RX - 230, RY), (RX, RY - 80), (RX + 230, RY), (RX, RY + 80)]), hexc("d9a441"))
fill(sp_poly([(RX - 210, RY), (RX, RY - 72), (RX + 210, RY), (RX, RY + 72)]), hexc("1f2a4a"))
fill(sp_poly([(RX - 140, RY), (RX, RY - 48), (RX + 140, RY), (RX, RY + 48)]), hexc("a3121f"))
fill(sp_poly([(RX - 60, RY), (RX, RY - 21), (RX + 60, RY), (RX, RY + 21)]), hexc("d9a441"))

# ---------------------------------------------------------------- light & mood
for r, a in ((620, 0.10), (430, 0.10), (260, 0.12)):
    fill(sp_ell(-80, 400, r, r * 1.1), hexc("ffd38a"), a)
for i, y in enumerate(range(1480, 1600, 4)):
    fill(sp_rect(0, y, W, y + 4), hexc("1a0a08"), 0.02 + i * 0.012)
for i, y in enumerate(range(0, 120, 4)):
    fill(sp_rect(0, y, W, y + 4), hexc("1a0a08"), 0.30 - i * 0.01)

# ---------------------------------------------------------------- wall props
# framed desert picture
apply_tables(sp_rect(1136, 214, 1406, 456), SOFT_SHADE_T)
fill(sp_rect(1118, 196, 1392, 442), INK)
fill(sp_rect(1124, 202, 1386, 436), hexc("6b3b1c"))
fill(sp_rect(1142, 220, 1368, 418), hexc("f5b450"))
fill(sp_rect(1142, 220, 1368, 280), hexc("f08a46"))
fill(sp_ell(1290, 330, 40, 40), hexc("ffe6a0"))
fill(sp_poly([(1142, 418), (1142, 330), (1170, 330), (1180, 300), (1240, 300),
              (1250, 335), (1300, 350), (1318, 320), (1350, 320), (1368, 345),
              (1368, 418)]), hexc("9a3325"))
fill(sp_rect(1142, 395, 1368, 418), hexc("c96a33"))

# potted cactus
cac = union(sp_line([(1490, 790), (1490, 960)], 62),
            sp_line([(1462, 900), (1430, 900), (1430, 850)], 34),
            sp_line([(1518, 880), (1552, 880), (1552, 815)], 34))
pot = [(1432, 950), (1548, 950), (1534, 1048), (1446, 1048)]
cac_shadow = {}
for y, r in cac.items():
    row = [(a + 44, min(W, b + 44)) for a, b in r if a + 44 < W]
    if row and y + 6 < 948:
        cac_shadow[y + 6] = row
apply_tables(cac_shadow, SOFT_SHADE_T)
fill(cac, INK)
cac_in = union(sp_line([(1490, 790), (1490, 960)], 50),
               sp_line([(1462, 900), (1430, 900), (1430, 850)], 22),
               sp_line([(1518, 880), (1552, 880), (1552, 815)], 22))
fill(cac_in, hexc("4f8a3c"))
fill(sp_line([(1478, 800), (1478, 950)], 8), hexc("78b55a"))
for yy in range(805, 950, 24):
    fill(sp_line([(1500, yy), (1508, yy - 6)], 3), hexc("f3e6c0"))
apply_tables(sp_ell(1500, 1050, 70, 12), SOFT_SHADE_T)
fill(sp_poly([(1426, 940), (1554, 940), (1538, 1054), (1442, 1054)]), INK)
fill(sp_poly(pot), hexc("b5532f"))
fill(sp_rect(1428, 942, 1552, 968), INK)
fill(sp_rect(1432, 946, 1548, 964), hexc("cf6b3e"))

# ---------------------------------------------------------------- shadow snapshot
dark = bytearray(buf)
for c in range(3):
    dark[c::3] = dark[c::3].translate(SHADE_T[c])

# ---------------------------------------------------------------- light rays
O = (-380.0, 430.0)
rays = []
for a0, a1 in ((-17, -12.5), (-8.5, -6.5), (-3, 2.5), (5.5, 7), (10, 15)):
    t0, t1 = math.radians(a0), math.radians(a1)
    rays.append(sp_poly([O, (O[0] + 3000 * math.cos(t0), O[1] + 3000 * math.sin(t0)),
                         (O[0] + 3000 * math.cos(t1), O[1] + 3000 * math.sin(t1))]))
apply_tables(union(*rays), LIT_T)

# ---------------------------------------------------------------- the giant shadow
SOCK_X, SOCK_Y, SOCK_S = 560, 1350, 1.3


def g(pts):
    """Lean the gunslinger back (top drifts left, away from the robot)."""
    return [(x - (1005 - y) * 0.07, y) for x, y in pts]


def mir(pts):
    return [(1480 - x, y) for x, y in pts]


def gpoly(pts):
    return sp_poly(g(pts))


parts = []
# hat
parts.append(gpoly([(678, 304), (666, 222), (700, 200), (740, 220), (780, 200),
                    (814, 222), (802, 304)]))
parts.append(gpoly([(552, 270), (585, 296), (650, 306), (740, 311), (830, 306),
                    (895, 296), (928, 270), (918, 302), (870, 324), (740, 334),
                    (610, 324), (562, 302)]))
# head, neck, bandana
parts.append(sp_poly(g(ell_pts(740, 362, 44, 52))))
parts.append(gpoly([(716, 395), (764, 395), (768, 432), (712, 432)]))
parts.append(gpoly([(690, 418), (790, 418), (740, 470)]))
# torso + shoulders
parts.append(gpoly([(612, 428), (868, 428), (884, 478), (822, 644), (658, 644), (596, 478)]))
for sx in (628, 852):
    parts.append(sp_poly(g(ell_pts(sx, 462, 46, 46))))
# hips / belt
parts.append(gpoly([(650, 612), (830, 612), (842, 694), (638, 694)]))
# legs and boots (wide stance)
left_leg = [(642, 668), (744, 682), (662, 978), (596, 978)]
left_boot = [(594, 938), (664, 938), (668, 1004), (548, 1004), (552, 984), (590, 970)]
left_holster = [(608, 650), (652, 650), (648, 772), (628, 786), (606, 772)]
left_grip = [(596, 624), (628, 616), (652, 664), (614, 670)]
for shp in (left_leg, left_boot, left_holster, left_grip):
    parts.append(gpoly(shp))
    parts.append(gpoly(mir(shp)))
# spurs
for sx in (672, 808):
    parts.append(sp_line(g([(sx - 14, 990), (sx + 14, 990)]), 6))
    parts.append(sp_line(g([(sx, 976), (sx, 1002)]), 6))
# arms: elbows out, hands hovering over the holster grips, fingers spread
left_arm = [(634, 458), (546, 520), (580, 560)]
fingers = [[(574, 572), (564, 604)], [(586, 576), (582, 610)],
           [(598, 576), (600, 608)], [(610, 570), (618, 598)]]
for mirror in (False, True):
    f = mir if mirror else (lambda p: p)
    parts.append(sp_line(g(f(left_arm)), 54))
    parts.append(sp_poly(g(f(ell_pts(590, 566, 28, 20)))))
    for fg in fingers:
        parts.append(sp_line(g(f(fg)), 12))
# stretched legs of shadow across the floor, back to the little sock
parts.append(sp_poly([(SOCK_X - 40, SOCK_Y), (SOCK_X + 6, SOCK_Y),
                      (668, 1003), (548, 1003)]))
parts.append(sp_poly([(SOCK_X + 8, SOCK_Y), (SOCK_X + 56, SOCK_Y),
                      (932, 1003), (812, 1003)]))
copy_from(union(*parts), dark)

# ---------------------------------------------------------------- robot vacuum (setup)
CX, CY, RRX, RRY, SH = 1185, 1248, 222, 75, 58
copy_from(sp_ell(CX + 80, CY + SH - 6, RRX + 6, RRY + 4), dark)   # ordinary shadow

# tumbleweed dust bunny shadow
TX, TY = 822, 1302
copy_from(sp_ell(TX + 40, TY + 30, 42, 11), dark)


# ---------------------------------------------------------------- dust puffs
def cloud(cx, cy, size, col, a):
    blobs = []
    for _ in range(random.randint(4, 6)):
        r = size * random.uniform(0.45, 0.85)
        blobs.append(sp_ell(cx + random.uniform(-size, size) * 1.1,
                            cy + random.uniform(-size, size) * 0.45, r, r * 0.8))
    fill(union(*blobs), col, a)


for _ in range(7):
    cloud(random.uniform(120, 1450), random.uniform(420, 900), random.uniform(16, 30),
          hexc("ffe9c4"), 0.28)

# ---------------------------------------------------------------- tumbleweed
fill(sp_ell(TX, TY, 36, 33), hexc("cbbfa8"), 0.55)
for _ in range(11):
    rx_, ry_ = random.uniform(18, 36), random.uniform(10, 30)
    ox, oy = random.uniform(-8, 8), random.uniform(-6, 6)
    ring = ell_pts(TX + ox, TY + oy, rx_, ry_, random.random() * math.pi, n=28)
    fill(sp_line(ring + [ring[0]], 4), hexc("6b5a46"))
for _ in range(14):
    a = random.random() * 2 * math.pi
    p0 = (TX + 30 * math.cos(a), TY + 27 * math.sin(a))
    p1 = (TX + 44 * math.cos(a + 0.2), TY + 40 * math.sin(a + 0.2))
    fill(sp_line([p0, p1], 3), hexc("6b5a46"))
# speed puffs behind it
for i, (dx, r) in enumerate(((-62, 12), (-88, 9), (-108, 6))):
    fill(sp_ell(TX + dx, TY + 22 - i * 3, r, r * 0.8), hexc("e9dcc6"), 0.7)

# ---------------------------------------------------------------- robot vacuum
K = RRX / 190.0
fill(sp_ell(CX, CY + SH, RRX + 8, RRY + 8), INK)
fill(sp_rect(CX - RRX - 8, CY, CX + RRX + 8, CY + SH), INK)
fill(sp_ell(CX, CY, RRX + 8, RRY + 8), INK)
fill(sp_ell(CX, CY + SH, RRX, RRY), hexc("454b57"))
fill(sp_rect(CX - RRX, CY, CX + RRX, CY + SH), hexc("454b57"))
# bumper highlight line
fill(sp_line(ell_pts(CX, CY + 16, RRX - 1, RRY, n=60, a0=0.15, a1=math.pi - 0.15), 5),
     hexc("6a7282"))
fill(sp_ell(CX, CY, RRX, RRY), hexc("dfe3ea"))
fill(sp_ell(CX + 7, CY - 5, RRX - 26, RRY - 12), hexc("c7ccd6"))
# top panel
fill(sp_ell(CX + 12, CY - 7, 152 * K / 1.17, 47), INK)
fill(sp_ell(CX + 12, CY - 7, 146 * K / 1.17, 42), hexc("323947"))
fill(sp_line(ell_pts(CX + 12, CY - 9, 126, 33, n=30, a0=math.pi * 1.1,
                     a1=math.pi * 1.55), 6), hexc("7d8aa3"))
fill(sp_ell(CX + 12, CY - 7, 30, 10), hexc("8f9bb0"))
fill(sp_ell(CX + 12, CY - 8, 20, 6), hexc("cfd8e6"))
fill(sp_ell(CX + 82, CY - 12, 7, 3.5), hexc("7bff9e"))


def band(t, f):
    """Point on the robot's side band. t = angle, f = 0 (top) .. 1 (bottom)."""
    return (CX + RRX * math.cos(t), CY + RRY * math.sin(t) + SH * f)


# visor (front-left, facing the sock)
vt0, vt1 = math.radians(100), math.radians(174)
vis = [band(vt0 + (vt1 - vt0) * i / 30, 0.06) for i in range(31)]
vis += [band(vt1 - (vt1 - vt0) * i / 30, 0.96) for i in range(31)]
fill(sp_poly(vis), hexc("0c0f15"))
# narrowed, glowing eyes, glaring left at the sock
CYAN = hexc("3ee8ff")
eyes = [(band(math.radians(ang), 0.52), d) for ang, d in ((122, -1), (156, 1))]
for (ex, ey), _ in eyes:          # glare spilling toward the sock
    fill(sp_ell(ex - 26, ey + 2, 92, 40), CYAN, 0.16)
    fill(sp_ell(ex - 14, ey, 60, 24), CYAN, 0.30)
for (ex, ey), inner_dir in eyes:
    # slanted slit; inner end (toward the other eye) sits lower = scowl
    lo, hi = 10 * inner_dir, -10 * inner_dir
    slit = [(ex - 38, ey - 7 + hi), (ex + 34, ey - 7 + lo),
            (ex + 31, ey + 7 + lo), (ex - 35, ey + 7 + hi)]
    fill(sp_poly(slit), CYAN)
    core = [(ex - 30, ey - 3 + hi * 0.85), (ex + 26, ey - 3 + lo * 0.85),
            (ex + 23, ey + 3.5 + lo * 0.85), (ex - 27, ey + 3.5 + hi * 0.85)]
    fill(sp_poly(core), hexc("f4ffff"))
    # bright "pupil" at the sock-side end of each slit
    fill(sp_ell(ex - 24, ey + hi * 0.65, 9, 6), hexc("ffffff"))
# hard lid line over the eyes (narrowed, determined)
lid = [band(math.radians(100 + 74 * i / 30), 0.12) for i in range(31)]
fill(sp_line(lid, 6), hexc("000000"))

# side brush: big bristle tufts splayed like a hand an inch from the draw
hx, hy = band(math.radians(140), 1.0)
hx, hy = hx - 8, hy + 10
bristles = []
for ang in (78, 104, 130, 156, 182, 208):
    t = math.radians(ang)
    L = 116
    p1 = (hx + L * 0.5 * math.cos(t), hy + L * 0.5 * math.sin(t))
    t2 = t - math.radians(26)          # fingertips curl, poised
    p2 = (p1[0] + L * 0.38 * math.cos(t2), p1[1] + L * 0.38 * math.sin(t2))
    t3 = t2 - math.radians(22)
    p3 = (p2[0] + L * 0.16 * math.cos(t3), p2[1] + L * 0.16 * math.sin(t3))
    bristles.append([(hx, hy), p1, p2, p3])
fill(union(*[sp_line(b, 24) for b in bristles]), INK)
fill(union(*[sp_line(b, 12) for b in bristles]), hexc("f4f1ea"))
fill(union(*[sp_line(b[1:3], 4) for b in bristles]), hexc("ffffff"))
fill(sp_ell(hx, hy, 27, 21), INK)
fill(sp_ell(hx, hy, 20, 15), hexc("2f343d"))
fill(sp_ell(hx - 4, hy - 3, 7, 4), hexc("9aa3b3"))

# kicked-up dust at the robot's skirt
cloud(CX - 250, CY + SH + 30, 22, hexc("f1e2c8"), 0.55)
cloud(CX + 235, CY + SH + 26, 16, hexc("f1e2c8"), 0.45)

# ---------------------------------------------------------------- the sock
LEAN = math.radians(-18)
sock_ctrl = [(-36, -175), (-14, -179), (10, -175), (34, -178),
             (38, -150), (33, -124), (47, -98), (38, -70), (46, -48),
             (70, -46), (94, -40), (120, -31), (133, -12), (126, 5), (100, 11),
             (60, 8), (25, 11), (-10, 8),
             (-40, 3), (-58, -20), (-53, -50),
             (-42, -76), (-50, -106), (-40, -134), (-46, -160)]
sock_local = chaikin(sock_ctrl, 3)


def S(pts):
    return xform(pts, LEAN, SOCK_X, SOCK_Y, s=SOCK_S)


sock_pts = S(sock_local)
sock_sp = sp_poly(sock_pts)
fill(sp_line(sock_pts + [sock_pts[0]], 16), INK)
fill(sock_sp, hexc("f3e7c9"))
# stripes, heel and toe patches (clipped to the sock)
teal = hexc("2e8b84")
for y0, y1 in ((-168, -152), (-140, -126)):
    fill(sp_poly(S([(-90, y0), (90, y0), (90, y1), (-90, y1)])), teal, clip=sock_sp)
fill(sp_poly(S(ell_pts(-48, -12, 32, 30))), teal, clip=sock_sp)
fill(sp_poly(S(ell_pts(128, -8, 32, 34))), teal, clip=sock_sp)
# soft shading on the back edge
fill(sp_poly(S([(-70, -180), (-26, -180), (-30, -60), (-70, -40)])), hexc("b8a27e"),
     0.35, clip=sock_sp)
fill(sp_line(sock_pts + [sock_pts[0]], 8), INK)
# big squinting eye (looking at the robot), heavy scowling brow, smug smirk
eye_sp = sp_poly(S(ell_pts(15, -98, 17, 9, math.radians(8))))
fill(eye_sp, INK)
fill(sp_poly(S(ell_pts(15, -97, 14, 6.5, math.radians(8)))), hexc("ffffff"))
fill(sp_poly(S(ell_pts(22, -96, 6, 6))), INK, clip=eye_sp)
fill(sp_poly(S([(-6, -108), (36, -102), (36, -97), (-6, -99)])), hexc("f3e7c9"))
fill(sp_line(S([(-6, -103), (37, -99)]), 9), INK)
fill(sp_poly(S([(-10, -126), (40, -114), (38, -107), (-8, -116)])), INK)
fill(sp_line(S([(10, -74), (22, -70), (34, -77)]), 7), INK)
# tiny cowboy hat, cocked even further back
HAT = math.radians(-14)
crown = [(-30, -181), (-27, -226), (-11, -236), (0, -227), (11, -236), (27, -226), (30, -181)]
brim = [(-72, -196), (-56, -182), (-30, -176), (0, -174), (30, -176), (56, -182),
        (72, -196), (68, -180), (48, -168), (0, -163), (-48, -168), (-68, -180)]
band_ = [(-30, -195), (30, -195), (30, -181), (-30, -181)]


def Hh(pts):
    return S(xform(pts, HAT, 4, -180, 0, -180))


for shp in (crown, brim):
    p = Hh(shp)
    fill(sp_line(p + [p[0]], 14), INK)
fill(sp_poly(Hh(crown)), hexc("8b5a2b"))
fill(sp_poly(Hh(brim)), hexc("8b5a2b"))
fill(sp_poly(Hh(band_)), hexc("3d2414"))
fill(sp_line(Hh([(-20, -214), (-12, -228)]), 5), hexc("b07a43"))

cloud(SOCK_X - 70, SOCK_Y + 4, 18, hexc("f1e2c8"), 0.5)

# ---------------------------------------------------------------- dust specks in the light
for _ in range(160):
    x, y = random.uniform(0, W), random.uniform(150, 1150)
    r = random.uniform(1.5, 4.0)
    fill(sp_ell(x, y, r, r), hexc("fff0c8"), random.uniform(0.35, 0.75))


# ---------------------------------------------------------------- downsample + PNG
def downsample(src):
    out = bytearray(OUT * OUT * 3)
    rs = W * 3
    for y in range(OUT):
        a = src[2 * y * rs:(2 * y + 1) * rs]
        b = src[(2 * y + 1) * rs:(2 * y + 2) * rs]
        row = bytearray(OUT * 3)
        for c in range(3):
            row[c::3] = bytes((p + q + r + s + 2) >> 2 for p, q, r, s in
                              zip(a[c::6], a[c + 3::6], b[c::6], b[c + 3::6]))
        out[y * OUT * 3:(y + 1) * OUT * 3] = row
    return out


def write_png(path, w, h, data):
    raw = bytearray()
    stride = w * 3
    prev = bytearray(stride)
    for y in range(h):
        line = data[y * stride:(y + 1) * stride]
        # "Up" filter: compresses flat cartoon fills very well
        raw.append(2)
        raw.extend(bytes((line[i] - prev[i]) & 255 for i in range(stride)))
        prev = line

    def chunk(tag, body):
        c = struct.pack(">I", len(body)) + tag + body
        return c + struct.pack(">I", zlib.crc32(tag + body) & 0xFFFFFFFF)

    png = (b"\x89PNG\r\n\x1a\n"
           + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0))
           + chunk(b"IDAT", zlib.compress(bytes(raw), 9))
           + chunk(b"IEND", b""))
    with open(path, "wb") as f:
        f.write(png)


out_dir = "/output" if os.path.isdir("/output") else os.getcwd()
out_path = os.path.join(out_dir, "entry.png")
write_png(out_path, OUT, OUT, downsample(buf))
print(out_path, os.path.getsize(out_path), "bytes")
