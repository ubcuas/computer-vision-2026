"""Fast sanity checks: python -m pytest prototyping/ground-samples -q"""
import math

import cv2
import numpy as np

from detector import DEFAULT_SPECS, detect, fit_thresholds, group_detections, pixel_to_ground


def test_pixel_to_ground_level():
    assert pixel_to_ground(960, 540, 1920, 1080, 80, 10) == (0.0, 0.0)
    n, e = pixel_to_ground(1920, 540, 1920, 1080, 80, 10)        # right edge = half footprint east
    assert abs(n) < 1e-9 and abs(e - 10 * math.tan(math.radians(40))) < 1e-6
    n, e = pixel_to_ground(960, 0, 1920, 1080, 80, 10)           # top of image = toward the nose (north)
    assert n > 0 and abs(e) < 1e-9


def test_pixel_to_ground_attitude():
    n, e = pixel_to_ground(960, 0, 1920, 1080, 80, 10, yaw_deg=90)   # nose east -> image top is east
    assert e > 0 and abs(n) < 1e-6
    n, _ = pixel_to_ground(960, 540, 1920, 1080, 80, 8, pitch_deg=5)  # nose up: belly camera looks forward
    assert abs(n - 8 * math.tan(math.radians(5))) < 1e-6
    _, e = pixel_to_ground(960, 540, 1920, 1080, 80, 8, roll_deg=5)   # right wing down: camera looks left
    assert e < 0


def _scene():
    img = np.full((400, 400, 3), (45, 115, 75), np.uint8)              # BGR green grass
    cv2.circle(img, (100, 100), 20, (180, 130, 240), -1)               # pink pile (40 px = 20 cm at 5 mm/px)
    for dx, dy in [(0, 0), (8, 3), (3, 9), (10, 11)]:
        cv2.circle(img, (300 + dx, 300 + dy), 3, (200, 90, 40), -1)    # blue spheres, ~3 cm
    cv2.circle(img, (300, 80), 2, (170, 110, 190), -1)                 # small pink clover: should be rejected
    return img


def test_detect_and_group():
    dets = group_detections(detect(_scene(), 0.005, DEFAULT_SPECS), 0.005)
    dung = [d for d in dets if d.cls == "dung"]
    drop = [d for d in dets if d.cls == "droppings"]
    assert len(dung) == 1 and math.hypot(dung[0].cx - 100, dung[0].cy - 100) < 2
    assert len(drop) == 1 and math.hypot(drop[0].cx - 305, drop[0].cy - 305) < 5


def test_fit_thresholds_contains_prop_colour():
    crop = np.full((20, 20, 3), (180, 130, 240), np.uint8)
    t = fit_thresholds(crop)
    assert t["a_range"][0] < 48 < t["a_range"][1]
