"""Synthetic top-down grass scenes with Task 2 samples and look-alike distractors.

Objects follow CONOPS v1.0 Table 6 (pink dung pile >= 10 cm with green interior,
blue droppings spheres <= 3 cm, a large chicken egg). Everything else is an
assumption made to stress the detector: grass colour from green to dry, pink
clover flowers, a blue bottle cap, white stones, yellow dandelions, cast shadows,
lighting changes, blur, noise and JPEG. Scenes are drawn at 4x resolution and
downsampled to the target ground sample distance so small objects blend into
the grass the way they would in a real camera.

This is a test bench for the colour detector, not a substitute for photos of
the real props.

    python synth_scene.py --alt 8 --out ../../artifacts/ground-samples/preview
"""
import argparse
import math
from pathlib import Path

import cv2
import numpy as np

SS = 4  # supersampling factor


def _bgr(rgb):
    return np.array(rgb[::-1], np.float32)


def grass(h, w, rng):
    """Directional grass texture, anywhere from lush green to dry tan."""
    green, dry = _bgr((75, 115, 45)), _bgr((175, 165, 115))
    t0 = rng.uniform(0, 1)
    # Patches only move along the green <-> dry axis (no unrealistic hues).
    patch = cv2.resize(rng.normal(0, 1, (5, 5)).astype(np.float32), (w, h), interpolation=cv2.INTER_CUBIC)
    t = np.clip(t0 + 0.2 * patch, 0, 1)[..., None]
    img = (1 - t) * green + t * dry
    # Blades: per-pixel noise smeared along random directions (rescaled so averaging doesn't flatten it),
    # mostly brightness, with a slight green/yellow bias for lit blades.
    blades = np.zeros((h, w), np.float32)
    for _ in range(3):
        n = rng.normal(0, 1, (h, w)).astype(np.float32)
        L = int(rng.integers(4, 12)) * SS // 2 * 2 + 1
        k = np.zeros((L, L), np.float32)
        k[L // 2] = 1 / L
        M = cv2.getRotationMatrix2D((L // 2, L // 2), rng.uniform(0, 180), 1)
        blades += cv2.filter2D(n, -1, cv2.warpAffine(k, M, (L, L))) * math.sqrt(L)
    blades /= math.sqrt(3)
    img *= (1 + 0.28 * rng.uniform(0.7, 1.3) * np.tanh(blades / 1.5))[..., None]
    img += (np.maximum(blades - 1.2, 0) * 12)[..., None] * np.array([0.3, 1.0, 0.8], np.float32)  # lit blade tips
    # Low-frequency brightness (terrain, cloud light).
    low = cv2.resize(rng.normal(0, 1, (4, 4)).astype(np.float32), (w, h), interpolation=cv2.INTER_CUBIC)
    img *= (1 + 0.08 * low)[..., None]
    return img


def _shade_disc(img, cx, cy, r, color, rng, highlight=0.25, edge_dark=0.45):
    """Draw a shaded sphere/mound: darker toward the edge, highlight toward the light."""
    x0, x1 = int(max(0, cx - r - 1)), int(min(img.shape[1], cx + r + 2))
    y0, y1 = int(max(0, cy - r - 1)), int(min(img.shape[0], cy + r + 2))
    if x1 <= x0 or y1 <= y0:
        return
    yy, xx = np.mgrid[y0:y1, x0:x1].astype(np.float32)
    d = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2) / max(r, 1e-3)
    inside = d <= 1
    shade = 1 - edge_dark * d ** 2
    hx, hy = cx - 0.35 * r, cy - 0.35 * r
    hl = np.exp(-(((xx - hx) ** 2 + (yy - hy) ** 2) / (0.3 * r) ** 2)) * highlight
    col = color[None, None, :] * shade[..., None] + 255 * hl[..., None]
    region = img[y0:y1, x0:x1]
    region[inside] = col[inside]


def dung(img, cx, cy, r, rng):
    """Irregular pink mound; sometimes the green interior shows (e.g. after a sample was taken)."""
    pink = _bgr((rng.uniform(220, 255), rng.uniform(100, 160), rng.uniform(150, 200)))
    ang = np.linspace(0, 2 * np.pi, 64, endpoint=False)
    rad = r * (1 + sum(rng.uniform(-0.12, 0.12) * np.cos(k * ang + rng.uniform(0, 6)) for k in (2, 3, 5)))
    pts = np.c_[cx + rad * np.cos(ang), cy + rad * np.sin(ang)].astype(np.int32)
    mask = np.zeros(img.shape[:2], np.uint8)
    cv2.fillPoly(mask, [pts], 255)
    yy, xx = np.nonzero(mask)
    d = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2) / r
    shade = (1 - 0.4 * np.clip(d, 0, 1.2) ** 2)[:, None]
    tex = rng.normal(1, 0.04, (len(xx), 1))
    img[yy, xx] = pink * shade * tex
    if rng.random() < 0.25:
        gr = r * rng.uniform(0.15, 0.35)
        gx, gy = cx + rng.uniform(-0.3, 0.3) * r, cy + rng.uniform(-0.3, 0.3) * r
        cv2.circle(img, (int(gx), int(gy)), int(gr), _bgr((60, 170, 70)).tolist(), -1)
    return pts


def blade_occlusion(img, cx, cy, r, rng, n=12):
    """A few grass blades lying over an object's edge."""
    for _ in range(n):
        a = rng.uniform(0, 2 * np.pi)
        x0, y0 = cx + r * math.cos(a) * rng.uniform(0.6, 1.3), cy + r * math.sin(a) * rng.uniform(0.6, 1.3)
        L = r * rng.uniform(0.3, 0.8)
        b = rng.uniform(0, np.pi)
        c = _bgr((rng.uniform(70, 170), rng.uniform(110, 160), rng.uniform(40, 110))).tolist()
        cv2.line(img, (int(x0), int(y0)), (int(x0 + L * math.cos(b)), int(y0 + L * math.sin(b))), c, max(1, SS // 2))


def make_scene(alt_m, rng, size_px=640, hfov_deg=80.0, width_px=1920, with_egg=True, distractors=True):
    """Returns (BGR uint8 image, ground-truth list, gsd_m)."""
    gsd = 2 * alt_m * math.tan(math.radians(hfov_deg) / 2) / width_px
    fg = gsd / SS
    H = W = size_px * SS
    img = grass(H, W, rng)
    gt, placed = [], []

    def spot(r_px):
        for _ in range(100):
            x, y = rng.uniform(r_px + 8, W - r_px - 8), rng.uniform(r_px + 8, H - r_px - 8)
            if all(math.hypot(x - px, y - py) > r_px + pr + 10 * SS for px, py, pr in placed):
                placed.append((x, y, r_px))
                return x, y
        return None

    # Distractors first so targets sit on top.
    if distractors:
        for _ in range(int(rng.integers(0, 25))):           # pink/purple clover heads, 1.2-2.5 cm
            r = rng.uniform(0.006, 0.0125) / fg
            x, y = rng.uniform(0, W), rng.uniform(0, H)
            _shade_disc(img, x, y, r, _bgr((rng.uniform(170, 215), rng.uniform(90, 140), rng.uniform(150, 200))), rng, 0.1)
        for _ in range(int(rng.integers(0, 15))):           # dandelions
            r = rng.uniform(0.01, 0.02) / fg
            _shade_disc(img, rng.uniform(0, W), rng.uniform(0, H), r, _bgr((240, 210, 30)), rng, 0.1)
        for _ in range(int(rng.integers(0, 5))):            # white/grey stones 2-8 cm
            r = rng.uniform(0.01, 0.04) / fg
            p = spot(r)
            if p:
                g = rng.uniform(150, 235)
                _shade_disc(img, *p, r, _bgr((g, g, g * rng.uniform(0.9, 1.0))), rng, 0.15)
        if rng.random() < 0.3:                              # blue bottle cap, 3 cm: a genuine look-alike
            r = 0.015 / fg
            p = spot(r)
            if p:
                cv2.circle(img, (int(p[0]), int(p[1])), int(r), _bgr((30, 80, 200)).tolist(), -1)
                gt.append({"cls": "distractor_blue_cap", "cx": p[0] / SS, "cy": p[1] / SS, "r": r / SS})

    for _ in range(int(rng.integers(1, 3))):                # dung piles, 10-20 cm
        r = rng.uniform(0.05, 0.10) / fg
        p = spot(r)
        if p:
            dung(img, *p, r, rng)
            blade_occlusion(img, *p, r, rng)
            gt.append({"cls": "dung", "cx": p[0] / SS, "cy": p[1] / SS, "r": r / SS})
    for _ in range(int(rng.integers(1, 4))):                # droppings clusters, 4-10 spheres
        k = int(rng.integers(4, 11))
        spread = rng.uniform(0.03, 0.12) / fg
        p = spot(spread + 0.015 / fg)
        if not p:
            continue
        pts = []
        for _ in range(k):
            sr = rng.uniform(0.009, 0.015) / fg
            a, dd = rng.uniform(0, 2 * np.pi), spread * math.sqrt(rng.uniform(0, 1))
            sx, sy = p[0] + dd * math.cos(a), p[1] + dd * math.sin(a)
            blue = _bgr((rng.uniform(20, 70), rng.uniform(60, 120), rng.uniform(170, 230)))
            _shade_disc(img, sx, sy, sr, blue, rng, 0.35)
            pts.append((sx, sy, sr))
        if rng.random() < 0.5:
            blade_occlusion(img, *p, spread, rng, n=6)
        xs = [q[0] for q in pts]
        ys = [q[1] for q in pts]
        cx, cy = np.mean(xs) / SS, np.mean(ys) / SS
        rr = max(math.hypot(q[0] / SS - cx, q[1] / SS - cy) + q[2] / SS for q in pts)
        gt.append({"cls": "droppings", "cx": cx, "cy": cy, "r": rr, "n_spheres": k})
    if with_egg and rng.random() < 0.6:                     # large egg ~5.7 x 4.4 cm, white or cream
        p = spot(0.03 / fg)
        if p:
            g = rng.uniform(225, 250)
            col = _bgr((g, g * rng.uniform(0.94, 1.0), g * rng.uniform(0.85, 0.97)))
            mask = np.zeros((H, W), np.uint8)
            cv2.ellipse(mask, (int(p[0]), int(p[1])), (int(0.0285 / fg), int(0.022 / fg)), rng.uniform(0, 180), 0, 360, 255, -1)
            yy, xx = np.nonzero(mask)
            d = np.sqrt((xx - p[0]) ** 2 + (yy - p[1]) ** 2) / (0.0285 / fg)
            img[yy, xx] = col * (1 - 0.3 * d[:, None] ** 2)
            gt.append({"cls": "egg", "cx": p[0] / SS, "cy": p[1] / SS, "r": 0.025 / fg / SS})

    # Lighting: cast shadow, global exposure and white balance.
    if rng.random() < 0.4:
        pts = rng.uniform(0, [W, H], (5, 2)).astype(np.int32)
        sm = np.zeros((H, W), np.float32)
        cv2.fillPoly(sm, [cv2.convexHull(pts)], 1.0)
        sm = cv2.GaussianBlur(sm, (0, 0), 6 * SS)
        img *= (1 - rng.uniform(0.35, 0.55) * sm)[..., None]
    img *= rng.uniform(0.7, 1.25)
    img *= rng.uniform(0.92, 1.08, 3).astype(np.float32)

    small = cv2.resize(np.clip(img, 0, 255), (size_px, size_px), interpolation=cv2.INTER_AREA)
    sig = rng.uniform(0, 0.8)
    if sig > 0.2:
        small = cv2.GaussianBlur(small, (0, 0), sig)
    small += rng.normal(0, rng.uniform(1, 5), small.shape).astype(np.float32)
    small = np.clip(small, 0, 255).astype(np.uint8)
    small = cv2.imdecode(cv2.imencode(".jpg", small, [cv2.IMWRITE_JPEG_QUALITY, int(rng.uniform(70, 95))])[1], 1)
    return small, gt, gsd


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--alt", type=float, nargs="+", default=[3, 5, 8, 12])
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(a.seed)
    for alt in a.alt:
        img, gt, gsd = make_scene(alt, rng)
        cv2.imwrite(str(out / f"scene_{alt:g}m.png"), img)
        print(f"{alt:g} m: gsd {gsd * 100:.2f} cm/px, objects {[g['cls'] for g in gt]}")


if __name__ == "__main__":
    main()
