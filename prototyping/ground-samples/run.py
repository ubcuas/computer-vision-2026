"""Run the ground-sample detector on your own images, a video, or a webcam.

The detector's size check needs the scale (ground cm per pixel). Give it one of:
  --gsd-cm 0.44                     known cm per pixel
  --alt 5 --hfov 80                 drone altitude (m) and camera horizontal FOV (deg)
  --distance 0.6 --hfov 70          camera-to-surface distance for desk/webcam tests
Or use --no-size to test colours only (any size blob counts).

Examples
  python run.py photo.jpg --alt 5 --hfov 80
  python run.py photos/ --gsd-cm 0.5            # every image in a folder
  python run.py flight.mp4 --alt 6 --hfov 80
  python run.py 0 --distance 0.6 --hfov 70      # webcam 0, objects ~60 cm away
  python run.py 0 --no-size --reset             # ignore saved calibration this run

Calibration is remembered: each calibration (keys 1/2/3) is saved straight away to
thresholds.json in this folder, and that file is loaded automatically on every run.
Use --thresholds other.json for a different set (e.g. per camera), --reset for built-in colours.

Annotated images/videos go to ../../artifacts/ground-samples/run/ (git-ignored).

Live window keys (webcam/video, or images with --show):
  q / Esc  quit                     m  show/hide the colour masks
  space    pause                    s  save the current annotated frame
  1 / 2 / 3  calibrate dung / droppings / egg: drag a box INSIDE the prop, press Enter
             (saved immediately to the thresholds file)
"""
import argparse
import json
import math
import sys
import time
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np

from detector import DEFAULT_SPECS, EGG_SPEC, class_mask, detect, draw, fit_thresholds, group_detections, to_lab

HERE = Path(__file__).resolve().parent

# =============================================================================
# QUICK SETTINGS: edit these, then press Run in VS Code.
# (Used only when the script is run with no command-line arguments.)
# =============================================================================
SOURCE = r"C:\Users\itsan\Desktop\UAS\computer-vision-2026\prototyping\ground-samples\Gemini_Generated_Image_g9umerg9umerg9um.jpg"

#   Paste the full path to an image, a folder of images, or a video.
#   For the webcam use SOURCE = 0 (or 1 for a second camera).
#   Tip: in File Explorer, Shift + right-click the file -> "Copy as path", then paste between r"..."

# Scale, needed for the size check. Set ONE of these, or NO_SIZE = True:
GSD_CM = None        # cm per pixel (use for crops/resized images)
ALT_M = None         # drone altitude in m, with HFOV_DEG (full uncropped frames only)
DISTANCE_M = None    # camera-to-surface distance in m for desk/webcam tests, with HFOV_DEG
HFOV_DEG = None      # camera horizontal field of view in degrees (laptop webcams ~65-75)
NO_SIZE = True       # True = colour only, any size counts (best for random photos)

EGG = False          # also look for white eggs (experimental)
RESET = False        # True = ignore saved calibration for this run
SHOW = True          # pop up a window with the boxes (images: m = mask view, any key = next, q = quit)
# =============================================================================

IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
VID_EXT = {".mp4", ".avi", ".mov", ".mkv"}
OUT = Path(__file__).resolve().parents[2] / "artifacts" / "ground-samples" / "run"
DEFAULT_THRESHOLDS = Path(__file__).resolve().parent / "thresholds.json"
MASK_COLORS = {"dung": (255, 255, 0), "droppings": (0, 0, 255), "egg": (0, 255, 255)}   # same as box colours


def load_specs(path, with_egg):
    specs = {s.name: s for s in DEFAULT_SPECS + ([EGG_SPEC] if with_egg else [])}
    if path and Path(path).is_file():
        for name, vals in json.loads(Path(path).read_text()).items():
            base = specs.get(name) or (EGG_SPEC if name == "egg" else None)   # a calibrated egg is always used
            if base:
                specs[name] = replace(base, **{k: tuple(v) if isinstance(v, list) else v for k, v in vals.items()})
        print(f"loaded thresholds for {sorted(specs)} from {path}")
    return specs


def gsd_for(a, width_px):
    if a.gsd_cm:
        return a.gsd_cm / 100
    dist = a.alt or a.distance
    if dist and a.hfov:
        return 2 * dist * math.tan(math.radians(a.hfov) / 2) / width_px
    return None


def run_detector(frame, a, specs):
    gsd = gsd_for(a, frame.shape[1])
    sp = list(specs.values())
    if a.no_size or gsd is None:
        sp = [replace(s, size_m=(0.0, 1e9)) for s in sp]
        gsd = gsd or 0.001
    blobs = detect(frame, gsd, sp, min_px=a.min_px)
    # Grouping spheres into pickup targets needs a real scale (15 cm merge distance).
    groups = blobs if a.no_size else group_detections(blobs, gsd)
    return groups, blobs, gsd


def annotate(frame, dets, blobs, gsd, a, specs, show_mask, fps=None):
    """Thin box per blob (each sphere); thick labelled box per pickup group (only when scale is known)."""
    many = len(blobs) > 40
    vis = draw(frame, blobs, labels=not many and a.no_size, thickness=1, pad=2)
    if not a.no_size:
        vis = draw(vis, [d for d in dets if d.extra.get("blobs", 1) > 1 or not many], labels=True, thickness=2, pad=6)
    if show_mask:
        lab = to_lab(frame)
        for s in specs.values():
            m = class_mask(lab, s) > 0
            vis[m] = (0.5 * vis[m] + 0.5 * np.array(MASK_COLORS.get(s.name, (0, 0, 255)))).astype(np.uint8)
    info = f"{len(dets)} det | " + ("colour only" if a.no_size else f"{gsd * 100:.2f} cm/px")
    if fps:
        info += f" | {fps:.1f} fps"
    cv2.putText(vis, info, (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 3)
    cv2.putText(vis, info, (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)
    return vis


def report(name, dets, blobs=None, no_size=False):
    blobs = blobs if blobs is not None else dets
    counts = {c: sum(1 for b in blobs if b.cls == c) for c in sorted({b.cls for b in blobs})}
    print(f"{name}: {len(blobs)} blob(s) " + str(counts)
          + ("" if no_size else f", {len(dets)} pickup target(s) after grouping"))
    if len(dets) > 25:
        print("  (too many to list; see the annotated image)")
        return
    for d in dets:
        extra = f", ~{d.n_parts} sphere(s)" if d.cls == "droppings" else ""
        print(f"  {d.cls:9s} at px ({d.cx:.0f}, {d.cy:.0f}), size {d.diameter_m * 100:.1f} cm, score {d.score:.2f}{extra}")


def calibrate(frame, cls, specs, path):
    box = cv2.selectROI("calibrate: box INSIDE the prop, Enter=ok, c=cancel", frame, showCrosshair=True)
    cv2.destroyWindow("calibrate: box INSIDE the prop, Enter=ok, c=cancel")
    x, y, w, h = box
    if w < 3 or h < 3:
        print("calibration cancelled")
        return
    t = fit_thresholds(frame[y:y + h, x:x + w])
    base = specs.get(cls) or EGG_SPEC
    specs[cls] = replace(base, **t)
    print(f"{cls} thresholds -> " + ", ".join(f"{k}={tuple(round(x, 1) for x in v) if isinstance(v, tuple) else round(v, 1)}"
                                              for k, v in t.items()))
    save_specs(specs, path)


def save_specs(specs, path):
    data = {n: {"a_range": s.a_range, "b_range": s.b_range, "min_L": s.min_L, "hue_range": s.hue_range}
            for n, s in specs.items()}
    Path(path).write_text(json.dumps(data, indent=2))
    print(f"wrote thresholds to {path}")


def interactive(cap, a, specs, writer_path=None):
    show_mask, paused, frame, t_prev = False, False, None, time.time()
    writer = None
    while True:
        if not paused or frame is None:
            ok, frame = cap.read()
            if not ok:
                break
        dets, blobs, gsd = run_detector(frame, a, specs)
        now = time.time()
        fps = 1 / max(now - t_prev, 1e-6)
        t_prev = now
        vis = annotate(frame, dets, blobs, gsd, a, specs, show_mask, fps)
        if writer_path and writer is None:
            writer = cv2.VideoWriter(str(writer_path), cv2.VideoWriter_fourcc(*"mp4v"), 15, vis.shape[1::-1])
        if writer:
            writer.write(vis)
        show_fit("ground samples (q quits)", vis)
        k = cv2.waitKey(1 if not paused else 30) & 0xFF
        if k in (ord("q"), 27):
            break
        elif k == ord("m"):
            show_mask = not show_mask
        elif k == ord(" "):
            paused = not paused
        elif k == ord("s"):
            OUT.mkdir(parents=True, exist_ok=True)
            p = OUT / f"frame_{time.strftime('%H%M%S')}.jpg"
            cv2.imwrite(str(p), vis)
            report(p.name, dets, blobs, a.no_size)
            print("saved", p)
        elif k in (ord("1"), ord("2"), ord("3")):
            calibrate(frame, {ord("1"): "dung", ord("2"): "droppings", ord("3"): "egg"}[k], specs, a.thresholds)
    if writer:
        writer.release()
        print("wrote", writer_path)
    cap.release()
    cv2.destroyAllWindows()


def show_fit(title, img, max_w=1400, max_h=850):
    """imshow, shrunk to fit the screen (the saved files keep full resolution)."""
    s = min(1.0, max_w / img.shape[1], max_h / img.shape[0])
    cv2.imshow(title, img if s == 1 else cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA))


def settings_argv():
    """Turn the QUICK SETTINGS block into command-line arguments."""
    argv = [str(SOURCE)]
    for flag, val in [("--gsd-cm", GSD_CM), ("--alt", ALT_M), ("--distance", DISTANCE_M), ("--hfov", HFOV_DEG)]:
        if val is not None and not NO_SIZE:
            argv += [flag, str(val)]
    argv += [f for f, on in [("--no-size", NO_SIZE), ("--egg", EGG), ("--reset", RESET), ("--show", SHOW)] if on]
    return argv


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("source", help="image, folder, video file, or webcam index (0, 1, ...)")
    ap.add_argument("--gsd-cm", type=float, help="ground cm per pixel")
    ap.add_argument("--alt", type=float, help="drone altitude in m (with --hfov)")
    ap.add_argument("--distance", type=float, help="camera-to-surface distance in m (with --hfov)")
    ap.add_argument("--hfov", type=float, help="camera horizontal field of view in degrees")
    ap.add_argument("--no-size", action="store_true", help="skip the size check (colour only)")
    ap.add_argument("--min-px", type=int, default=12, help="smallest blob area in pixels")
    ap.add_argument("--egg", action="store_true", help="also look for (white) eggs - experimental")
    ap.add_argument("--thresholds", default=str(DEFAULT_THRESHOLDS),
                    help="calibration file, loaded at start and updated on each calibration (default: thresholds.json here)")
    ap.add_argument("--reset", action="store_true", help="ignore the saved calibration this run (file is kept)")
    ap.add_argument("--show", action="store_true", help="show image results in a window")
    argv = sys.argv[1:] or settings_argv()
    if not sys.argv[1:]:
        print("using QUICK SETTINGS from run.py:", " ".join(argv))
    a = ap.parse_args(argv)
    specs = load_specs(None if a.reset else a.thresholds, a.egg)
    if not a.reset and not Path(a.thresholds).is_file():
        print(f"no saved calibration yet ({a.thresholds}); using built-in colours. Press 1/2/3 in the live window to calibrate.")
    if not (a.gsd_cm or a.no_size or ((a.alt or a.distance) and a.hfov)):
        print("note: no scale given (--gsd-cm, --alt/--distance with --hfov); using colour only")
        a.no_size = True

    src = a.source
    if src.isdigit():
        cap = cv2.VideoCapture(int(src), cv2.CAP_DSHOW) if hasattr(cv2, "CAP_DSHOW") else cv2.VideoCapture(int(src))
        if not cap.isOpened():
            raise SystemExit(f"could not open webcam {src}")
        print(__doc__.split("Live window keys")[1])
        interactive(cap, a, specs)
        return
    p = Path(src)
    if p.suffix.lower() in VID_EXT:
        OUT.mkdir(parents=True, exist_ok=True)
        interactive(cv2.VideoCapture(str(p)), a, specs, writer_path=OUT / f"{p.stem}_det.mp4")
        return
    files = sorted(f for f in p.iterdir() if f.suffix.lower() in IMG_EXT) if p.is_dir() else [p]
    OUT.mkdir(parents=True, exist_ok=True)
    for f in files:
        frame = cv2.imread(str(f))
        if frame is None:
            print(f"skip {f} (not readable)")
            continue
        dets, blobs, gsd = run_detector(frame, a, specs)
        report(f.name, dets, blobs, a.no_size)
        vis = annotate(frame, dets, blobs, gsd, a, specs, show_mask=False)
        out = OUT / f"{f.stem}_det.jpg"
        cv2.imwrite(str(out), vis)
        cv2.imwrite(str(OUT / f"{f.stem}_mask.jpg"), annotate(frame, dets, blobs, gsd, a, specs, show_mask=True))
        if a.show:
            mask_vis = annotate(frame, dets, blobs, gsd, a, specs, show_mask=True)
            showing_mask, title = False, f"{f.name}  (m = mask, any key = next, q = quit)"
            show_fit(title, vis)
            while True:
                k = cv2.waitKey(0) & 0xFF
                if k == ord("m"):
                    showing_mask = not showing_mask
                    show_fit(title, mask_vis if showing_mask else vis)
                    continue
                break
            cv2.destroyWindow(title)
            if k in (ord("q"), 27):
                break
    print(f"annotated images (+ *_mask.jpg colour-mask views) in {OUT}")
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
