"""How big do the Task 2 ground samples look, and how many passes cover the search area?

Sizes are from CONOPS v1.0 Table 6: dung >= 10 cm pile, droppings <= 3 cm spheres
(could be smaller), egg = large chicken egg (~5.7 x 4.4 cm, typical, not stated).
The search area is a 15 m radius circle (5.2.4 item 1b). Camera options are
illustrative; pass the real one with --width-px --height-px --hfov.

    python geometry.py
    python geometry.py --width-px 1920 --height-px 1080 --hfov 80 --alt 3 5 8 10
"""
import argparse
import math

OBJECTS_M = {"droppings (3 cm)": 0.03, "egg (4.4 cm wide)": 0.044, "dung (10 cm)": 0.10}
SEARCH_DIAMETER_M = 30.0
CAMERAS = [("1080p wide (80 deg)", 1920, 1080, 80), ("1080p normal (50 deg)", 1920, 1080, 50),
           ("12MP wide (80 deg)", 4056, 3040, 80)]


def gsd(alt_m, hfov_deg, width_px):
    """Metres per pixel on flat ground for a nadir camera."""
    return 2 * alt_m * math.tan(math.radians(hfov_deg) / 2) / width_px


def footprint(alt_m, hfov_deg, width_px, height_px):
    w = 2 * alt_m * math.tan(math.radians(hfov_deg) / 2)
    return w, w * height_px / width_px


def lawnmower(alt_m, hfov_deg, width_px, height_px, overlap=0.2, speed=3.0, fps=2.0):
    """Passes (flown along the frame's long side) and path length to cover the 30 m circle."""
    w, h = footprint(alt_m, hfov_deg, width_px, height_px)
    passes = max(1, math.ceil(SEARCH_DIAMETER_M / (w * (1 - overlap))))
    path = passes * SEARCH_DIAMETER_M + (passes - 1) * w * (1 - overlap)
    along_overlap = 1 - speed / fps / h   # fraction of each frame shared with the next one
    return passes, path, path / speed, along_overlap


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--width-px", type=int)
    ap.add_argument("--height-px", type=int)
    ap.add_argument("--hfov", type=float)
    ap.add_argument("--alt", type=float, nargs="+", default=[3, 5, 8, 10, 15, 20, 30])
    ap.add_argument("--speed", type=float, default=3.0, help="survey ground speed m/s")
    ap.add_argument("--fps", type=float, default=2.0, help="frames processed per second")
    a = ap.parse_args()
    cams = [("custom", a.width_px, a.height_px, a.hfov)] if a.width_px and a.hfov else CAMERAS
    for name, W, H, fov in cams:
        print(f"\n{name}: {W}x{H}")
        print(f"{'alt':>5} {'cm/px':>6} " + " ".join(f"{k:>18}" for k in OBJECTS_M)
              + f" {'footprint m':>12} {'passes':>6} {'time s':>7} {'fwd overlap':>11}")
        for alt in a.alt:
            g = gsd(alt, fov, W)
            fw, fh = footprint(alt, fov, W, H)
            p, _, t, ov = lawnmower(alt, fov, W, H, speed=a.speed, fps=a.fps)
            sizes = " ".join(f"{s / g:15.1f} px" for s in OBJECTS_M.values())
            print(f"{alt:5g} {g * 100:6.2f} {sizes} {fw:5.1f}x{fh:<6.1f} {p:6d} {t:7.0f} {ov:10.0%}")
    print("\nRule of thumb (to be measured with evaluate.py): a colour blob needs roughly 4+ px across")
    print("to survive blur and mixing with grass. Droppings set the altitude, dung is easy.")


if __name__ == "__main__":
    main()
