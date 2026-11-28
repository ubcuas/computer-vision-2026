"""Colour detector on synthetic scenes: detection rate, false alarms and position error vs altitude.

    python evaluate.py                      # 1080p 80 deg camera, 3-20 m, 60 scenes per altitude
    python evaluate.py --hfov 50 --n 100

A target counts as found when a detection of the same class has its centre within
the target's radius + 3 cm. Extra detections on an already-found target are not
false alarms. Position error is centre-to-centre on the ground, in cm. All of it
is on synthetic scenes; real photos of the props are needed before trusting it.
Writes eval.md and example overlays to --out.
"""
import argparse
import math
import time
from pathlib import Path

import cv2
import numpy as np

from detector import DEFAULT_SPECS, EGG_SPEC, detect, draw, group_detections
from synth_scene import make_scene

CLASSES = ["dung", "droppings", "egg"]


def evaluate_alt(alt, n, rng, hfov, width_px, size_px, save=None):
    stats = {c: {"gt": 0, "tp": 0, "fp": 0, "err_cm": []} for c in CLASSES}
    cap_hits = caps = 0
    times = []
    for s in range(n):
        img, gt, gsd = make_scene(alt, rng, size_px=size_px, hfov_deg=hfov, width_px=width_px)
        t0 = time.perf_counter()
        dets = group_detections(detect(img, gsd, DEFAULT_SPECS + [EGG_SPEC]), gsd)
        times.append(time.perf_counter() - t0)
        tol = 0.03 / gsd
        used = set()
        for g in gt:
            if g["cls"] == "distractor_blue_cap":
                caps += 1
                hit = [i for i, d in enumerate(dets) if d.cls == "droppings"
                       and math.hypot(d.cx - g["cx"], d.cy - g["cy"]) <= g["r"] + tol]
                cap_hits += bool(hit)
                used.update(hit)   # counted in its own column, not as a generic false alarm
                continue
            st = stats[g["cls"]]
            st["gt"] += 1
            cand = [(math.hypot(d.cx - g["cx"], d.cy - g["cy"]), i) for i, d in enumerate(dets)
                    if d.cls == g["cls"] and math.hypot(d.cx - g["cx"], d.cy - g["cy"]) <= g["r"] + tol]
            if cand:
                dist, i = min(cand)
                st["tp"] += 1
                st["err_cm"].append(dist * gsd * 100)
                used.update(i for _, i in cand)
        for i, d in enumerate(dets):
            if i not in used:
                stats[d.cls]["fp"] += 1
        if save is not None and s < 2:
            vis = draw(img, dets, [{"box": (g["cx"] - g["r"], g["cy"] - g["r"], 2 * g["r"], 2 * g["r"])} for g in gt])
            cv2.imwrite(str(save / f"example_{alt:g}m_{s}.png"), vis)
    return stats, cap_hits, caps, float(np.median(times)), gsd


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--alt", type=float, nargs="+", default=[3, 5, 8, 10, 12, 15, 20])
    ap.add_argument("--n", type=int, default=60, help="scenes per altitude")
    ap.add_argument("--hfov", type=float, default=80.0)
    ap.add_argument("--width-px", type=int, default=1920)
    ap.add_argument("--size-px", type=int, default=640, help="scene crop size (a 1080p frame is ~5x this area)")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--out", default="../../artifacts/ground-samples/eval")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(a.seed)
    lines = [f"Camera {a.width_px} px wide, {a.hfov:g} deg HFOV, nadir. {a.n} synthetic {a.size_px}x{a.size_px} scenes "
             "per altitude. found = recall; FA/frame = false alarms per 1080p-sized frame (scaled from scene area); "
             "err = median / 90th-percentile centre error.", "",
             "| alt m | cm/px | dung found | dung FA/frame | dung err cm | droppings found | droppings FA/frame "
             "| droppings err cm | blue cap flagged | egg found | egg FA/frame | ms/frame |",
             "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    frame_scale = (a.width_px * a.width_px * 9 / 16) / a.size_px ** 2
    for alt in a.alt:
        st, ch, cn, t, gsd = evaluate_alt(alt, a.n, rng, a.hfov, a.width_px, a.size_px, save=out)

        def rec(c):
            return f"{st[c]['tp']}/{st[c]['gt']} ({st[c]['tp'] / max(1, st[c]['gt']):.0%})"

        def fa(c):
            return f"{st[c]['fp'] / a.n * frame_scale:.2f}"

        def err(c):
            e = st[c]["err_cm"]
            return f"{np.median(e):.1f} / {np.percentile(e, 90):.1f}" if e else "-"
        cap = f"{ch}/{cn}" if cn else "-"
        lines.append(f"| {alt:g} | {gsd * 100:.2f} | {rec('dung')} | {fa('dung')} | {err('dung')} | {rec('droppings')} "
                     f"| {fa('droppings')} | {err('droppings')} | {cap} | {rec('egg')} | {fa('egg')} "
                     f"| {t * 1000 * frame_scale:.0f} |")
        print(lines[-1], flush=True)
    (out / "eval.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines[:4]))


if __name__ == "__main__":
    main()
