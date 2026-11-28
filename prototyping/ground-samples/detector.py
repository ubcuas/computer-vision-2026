"""Colour-based detector for Task 2 ground samples, plus pixel -> ground position.

Why colour first: the CONOPS fixes the colours (dung shell pink, droppings blue)
and the background (flat grass). Pink and saturated blue are rare in grass, so
a thresholded colour mask plus size and shape checks is a strong baseline that
needs no training data, runs in milliseconds on a Jetson, and fails in ways we
can reason about. A learned detector (YOLO) is the follow-up once real photos
of the actual props exist.

Colour space: CIE Lab rather than HSV. Pink sits across HSV's hue wrap-around
(red at 0/180), while in Lab every target is a simple half-plane on the colour
axes: pink = strongly +a (magenta/red), blue = strongly -b, grass = -a/+b, dry
grass ~ 0/+b. Lab chroma is also less sensitive to brightness than RGB.
Thresholds are placeholders tuned on synthetic colours; calibrate them on
photos of the real props with `fit_thresholds`.
"""
from dataclasses import dataclass, field
import math

import cv2
import numpy as np


@dataclass
class ClassSpec:
    name: str
    size_m: tuple          # (min, max) expected object diameter in metres
    a_range: tuple         # Lab a* range (real units, roughly -128..127)
    b_range: tuple         # Lab b* range
    min_L: float = 15      # Lab L* (0..100); excludes deep shadow noise
    hue_range: tuple = (-180, 180)   # Lab hue angle atan2(b*, a*) in degrees
    min_circularity: float = 0.0


# Placeholder thresholds (synthetic-tuned). Real props must be photographed and fitted.
DEFAULT_SPECS = [
    # Dung: pink pile >= 10 cm; allow larger piles and partially hidden ones.
    ClassSpec("dung", (0.06, 0.40), a_range=(18, 100), b_range=(-45, 25), hue_range=(-40, 40)),
    # Droppings: blue spheres <= 3 cm; spheres touching each other merge into one blob.
    # Hue window keeps purple/pink clover (Lab hue ~ -20 deg) out; blue sits at -60..-130 deg.
    # b* <= -8 also accepts dull slate blues (first photo test, 2026-11-28: b* median -15), not only
    # saturated marble blue; dry grass and dirt sit at b* >= 0.
    ClassSpec("droppings", (0.010, 0.20), a_range=(-40, 45), b_range=(-110, -8), hue_range=(-135, -50),
              min_L=10, min_circularity=0.3),
]
# Egg: colour not specified (white or brown?), so treated as experimental.
EGG_SPEC = ClassSpec("egg", (0.03, 0.08), a_range=(-8, 14), b_range=(-10, 22), min_L=78, min_circularity=0.55)


@dataclass
class Detection:
    cls: str
    cx: float                 # pixel centre
    cy: float
    box: tuple                # x, y, w, h in pixels
    diameter_m: float         # equivalent-circle diameter on the ground
    score: float
    n_parts: int = 1          # e.g. visible spheres inside a droppings blob
    extra: dict = field(default_factory=dict)


def to_lab(bgr):
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    lab[..., 0] *= 100 / 255
    lab[..., 1:] -= 128
    return lab


def class_mask(lab, spec):
    L, a, b = lab[..., 0], lab[..., 1], lab[..., 2]
    m = ((a >= spec.a_range[0]) & (a <= spec.a_range[1]) & (b >= spec.b_range[0]) & (b <= spec.b_range[1])
         & (L >= spec.min_L))
    if spec.hue_range != (-180, 180):
        hue = np.degrees(np.arctan2(b, a))
        m &= (hue >= spec.hue_range[0]) & (hue <= spec.hue_range[1])
    return m.astype(np.uint8) * 255


def detect(bgr, gsd_m, specs=DEFAULT_SPECS, min_px=3):
    """Find samples in a BGR frame. gsd_m = ground metres per pixel at the frame centre."""
    lab = to_lab(bgr)
    out = []
    for spec in specs:
        m = class_mask(lab, spec)
        k = 3 if spec.size_m[0] / gsd_m > 6 else 1     # don't erase tiny targets with morphology
        if k > 1:
            m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((k, k), np.uint8))
            m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((k, k), np.uint8))
        n, lbl, stats, cents = cv2.connectedComponentsWithStats(m, connectivity=8)
        dmin, dmax = spec.size_m
        amin = max(min_px, math.pi / 4 * (dmin / gsd_m) ** 2 * 0.35)   # partial occlusion by grass
        amax = math.pi / 4 * (dmax / gsd_m) ** 2 * 1.5
        for i in range(1, n):
            x, y, w, h, area = stats[i]
            if area < amin or area > amax:
                continue
            comp = (lbl[y:y + h, x:x + w] == i).astype(np.uint8)
            cnts, _ = cv2.findContours(comp, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
            per = max(cv2.arcLength(cnts[0], True), 1e-6)
            circ = min(1.0, 4 * math.pi * area / per ** 2) if area >= 12 else 1.0  # tiny blobs: undefined
            if circ < spec.min_circularity:
                # Not round. Keep compact clumps (e.g. touching spheres: thick and fairly solid);
                # reject thin or stringy shapes such as stems. Clumps in the first photo test had
                # thinnest side >= 0.3*sqrt(area) and solidity >= 0.53.
                hull = max(cv2.contourArea(cv2.convexHull(cnts[0])), 1.0)
                thinnest = min(cv2.minAreaRect(cnts[0])[1])
                if thinnest < max(4.0, 0.3 * math.sqrt(area)) or area / hull < 0.45:
                    continue
            fill = area / (w * h)
            # Colour strength: how far the blob's mean colour sits inside the threshold.
            mean_ab = lab[y:y + h, x:x + w][comp.astype(bool)][:, 1:].mean(0)
            chroma = float(np.hypot(*mean_ab))
            score = float(np.clip(0.35 + 0.35 * fill + 0.3 * min(1, chroma / 50), 0, 1))
            d_m = 2 * math.sqrt(area / math.pi) * gsd_m
            parts = 1
            if spec.name == "droppings":
                parts = max(1, round(area * gsd_m ** 2 / (math.pi / 4 * 0.03 ** 2)))  # >= this many 3 cm spheres
            out.append(Detection(spec.name, float(cents[i][0]), float(cents[i][1]), (int(x), int(y), int(w), int(h)),
                                 d_m, score, parts, {"circularity": circ, "chroma": chroma}))
    return out


def group_detections(dets, gsd_m, merge_m=None):
    """Merge same-class blobs that belong to one target (e.g. separate spheres of one droppings group).

    The pickup target is the group, since >= 4 spheres are needed. Default merge distances:
    droppings 0.15 m, others 0.05 m. Centre = area-weighted mean; n_parts = total spheres.
    """
    merge_m = merge_m or {"droppings": 0.15}
    out = []
    for cls in sorted({d.cls for d in dets}):
        ds = [d for d in dets if d.cls == cls]
        lim = merge_m.get(cls, 0.05) / gsd_m
        parent = list(range(len(ds)))

        def root(i):
            while parent[i] != i:
                parent[i] = parent[parent[i]]
                i = parent[i]
            return i
        for i in range(len(ds)):
            for j in range(i + 1, len(ds)):
                if math.hypot(ds[i].cx - ds[j].cx, ds[i].cy - ds[j].cy) <= lim:
                    parent[root(i)] = root(j)
        groups = {}
        for i, d in enumerate(ds):
            groups.setdefault(root(i), []).append(d)
        for g in groups.values():
            wts = np.array([d.diameter_m ** 2 for d in g])
            cx = float(np.average([d.cx for d in g], weights=wts))
            cy = float(np.average([d.cy for d in g], weights=wts))
            x0 = min(d.box[0] for d in g)
            y0 = min(d.box[1] for d in g)
            x1 = max(d.box[0] + d.box[2] for d in g)
            y1 = max(d.box[1] + d.box[3] for d in g)
            out.append(Detection(cls, cx, cy, (x0, y0, x1 - x0, y1 - y0),
                                 2 * math.sqrt(max(w * h for w, h in [((x1 - x0) * gsd_m, (y1 - y0) * gsd_m)]) / math.pi),
                                 max(d.score for d in g), sum(d.n_parts for d in g), {"blobs": len(g)}))
    return out


def fit_thresholds(bgr_crop, mask=None, margin=8.0):
    """Suggest Lab a*/b*/L* ranges from a photo crop of a real prop (mask = prop pixels).

    Uses the 2nd-98th percentiles plus a margin. Check the result on grass-only
    photos for false positives before adopting it.
    """
    lab = to_lab(bgr_crop).reshape(-1, 3)
    if mask is not None:
        lab = lab[mask.reshape(-1) > 0]
    lo, hi = np.percentile(lab, 2, 0), np.percentile(lab, 98, 0)
    hue = np.degrees(np.arctan2(lab[:, 2], lab[:, 1]))   # pink/blue/white never straddle +-180
    return {"a_range": (float(lo[1] - margin), float(hi[1] + margin)),
            "b_range": (float(lo[2] - margin), float(hi[2] + margin)),
            "min_L": float(max(0, lo[0] - margin)),
            "hue_range": (float(max(-180, np.percentile(hue, 2) - 10)), float(min(180, np.percentile(hue, 98) + 10)))}


# ---- pixel -> ground -------------------------------------------------------

def _rot_zyx(yaw, pitch, roll):
    cy, sy, cp, sp, cr, sr = (math.cos(yaw), math.sin(yaw), math.cos(pitch), math.sin(pitch),
                              math.cos(roll), math.sin(roll))
    return np.array([[cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
                     [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
                     [-sp, cp * sr, cp * cr]])


def pixel_to_ground(u, v, width_px, height_px, hfov_deg, alt_m, yaw_deg=0.0, pitch_deg=0.0, roll_deg=0.0):
    """North/east offset (m) from the point below the camera to the ground point seen at pixel (u, v).

    Assumes flat ground, a pinhole camera pointing straight down in the body
    frame with the top of the image toward the nose, and aerospace NED
    yaw/pitch/roll (degrees). With a gimbal that keeps the camera level, pass
    pitch=roll=0. At 8 m, an uncorrected 5 degree tilt shifts the result ~0.7 m,
    which matters for a grab, so feed in attitude when there is no gimbal.
    """
    f = (width_px / 2) / math.tan(math.radians(hfov_deg) / 2)
    xc, yc, zc = u - width_px / 2, v - height_px / 2, f
    d_body = np.array([-yc, xc, zc])          # camera x=right,y=down,z=optical -> body x=fwd,y=right,z=down
    d = _rot_zyx(*map(math.radians, (yaw_deg, pitch_deg, roll_deg))) @ d_body
    if d[2] <= 1e-9:
        raise ValueError("pixel ray does not hit the ground")
    t = alt_m / d[2]
    return float(t * d[0]), float(t * d[1])


def offset_to_latlon(lat, lon, north_m, east_m):
    R = 6378137.0
    return (lat + math.degrees(north_m / R),
            lon + math.degrees(east_m / (R * math.cos(math.radians(lat)))))


def draw(bgr, dets, gt=None, labels=True, thickness=2, pad=4):
    # Box colours contrast with the target (BGR): cyan on pink dung, red on blue droppings, yellow on eggs.
    colors = {"dung": (255, 255, 0), "droppings": (0, 0, 255), "egg": (0, 255, 255)}
    im = bgr.copy()
    scale = max(1, round(im.shape[1] / 900))       # thicker lines and text on big photos
    thickness, pad = thickness * scale, pad * scale
    for g in gt or []:
        x, y, w, h = map(int, g["box"])
        cv2.rectangle(im, (x - 2, y - 2), (x + w + 2, y + h + 2), (0, 255, 0), 1)
    for d in dets:
        x, y, w, h = d.box
        cv2.rectangle(im, (x - pad, y - pad), (x + w + pad, y + h + pad), colors.get(d.cls, (0, 0, 255)), thickness)
        if labels:
            txt = f"{d.cls} x{d.n_parts}" if d.cls == "droppings" and d.n_parts > 1 else f"{d.cls} {d.score:.2f}"
            fs = 0.45 * scale
            cv2.putText(im, txt, (x, max(10, y - pad - 2)), cv2.FONT_HERSHEY_SIMPLEX, fs, (0, 0, 0), 3 * scale)
            cv2.putText(im, txt, (x, max(10, y - pad - 2)), cv2.FONT_HERSHEY_SIMPLEX, fs, (255, 255, 255), scale)
    return im
