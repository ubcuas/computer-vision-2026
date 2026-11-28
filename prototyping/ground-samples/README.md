# Task 2 ground samples: dung and droppings detection (prototype)

Status: exploratory, started 2026-11-28. Synthetic-only results; no real photos of the props yet.

## What the CONOPS says (confirmed, v1.0 §5.2.4 items 1b, 7-9 and Table 6)

| Sample | Appearance | Success criterion | Points (return + autonomy) |
|---|---|---|---|
| Dung | Pile >= 10 cm wide and tall, 1 cm pink shell, green inside, soft like dough | 1-4 cm diameter core, >= 75% green, shape kept | 15 + 5 |
| Droppings | Blue hard spheres, <= 3 cm diameter | >= 4 spheres, not squished | 10 + 5 |
| Egg | Large chicken egg | Not cracked | 20 + 10 |

- Samples lie on flat, grassy terrain inside a 15 m radius circle whose centre GPS is given in advance.
- Several of each type are present, and repeated attempts are allowed. Landing is allowed but not required.
- No report is due. CV's job is to **find each sample and give a position good enough to grab it**,
  ideally without operator help (autonomy points).

## Approach

1. **Fly low enough** (`geometry.py`). Droppings set the altitude. With a 1080p ~80° camera, a 3 cm
   sphere is ~7 px at 5 m and ~4 px at 8 m, and a lawnmower sweep of the 30 m circle takes 3-5 passes
   (~40-60 s at 3 m/s). Dung is 14+ px at 8 m.
2. **Colour detector** (`detector.py`). Lab colour thresholds → connected blobs → size check from the
   known altitude (rejects e.g. 2 cm pink clover) → shape check → nearby droppings blobs merged into
   one group with a sphere count (`group_detections`) → `pixel_to_ground()` converts the blob centre to
   a north/east offset using altitude, yaw, pitch and roll, and `offset_to_latlon()` converts that to GPS.
3. **Confirm across frames** (to do). Accept a target only when 2-3 overlapping frames agree on its
   GPS position, and average the positions.
4. **Final approach** (to do). Re-run the detector during the descent and give the pickup a centring
   offset every frame instead of flying blind to a GPS point.
5. **Learned detector** (later, only if needed). YOLO trained on real photos of the props if colour
   thresholds struggle with lighting or clutter.

Design choices:

- **Colour thresholds before a neural network.** The rules fix the colours and the background, pink and
  saturated blue are rare in grass, and it needs no training data, runs in milliseconds on the Jetson,
  and fails in understandable ways.
- **Lab instead of HSV.** Pink straddles HSV's hue wrap-around; in Lab, pink (+a), blue (-b) and grass
  (-a/+b) separate with simple thresholds.
- **Groups as targets for droppings.** The pickup needs >= 4 spheres, so the useful output is "a group
  of N spheres here", not individual spheres.
- **Thresholds are placeholders** tuned on synthetic colours. `fit_thresholds()` derives them from a
  photo crop of the real prop; do that first once props exist.

## Files

| file | purpose |
|---|---|
| `geometry.py` | object size in px, frame footprint, passes and time to cover the 30 m circle |
| `detector.py` | colour detector, grouping, threshold fitting, pixel → ground → GPS |
| `synth_scene.py` | synthetic grass scenes with dung, droppings, egg and look-alike distractors |
| `evaluate.py` | found rate, false alarms and position error vs altitude on synthetic scenes |
| `test_detector.py` | quick sanity tests (`python -m pytest -q`) |

Everything is CPU-only (numpy, opencv-python); no GPU needed. Outputs go to the git-ignored `artifacts/`.

## Try it on your own images or a webcam (`run.py`)

```bash
cd prototyping/ground-samples
python run.py 0 --distance 0.6 --hfov 70     # webcam 0, props ~60 cm from the camera
python run.py 0 --no-size                    # colours only, ignore object size
python run.py photo.jpg --alt 5 --hfov 80    # full drone frame: scale from altitude + FOV
python run.py crops/ --gsd-cm 0.44           # crops or resized images: give cm per pixel directly
python run.py flight.mp4 --alt 6 --hfov 80   # video, writes an annotated copy
```

- The size check needs the scale. `--alt/--distance` with `--hfov` assumes the image is the full,
  uncropped camera frame; for crops use `--gsd-cm`, or `--no-size` to test colours alone.
- Live keys: `m` colour masks, `space` pause, `s` save frame, `q` quit, `1`/`2`/`3` calibrate
  dung/droppings/egg (drag a box inside the prop, Enter).
- **Calibration persists**: it is saved to `thresholds.json` here on every calibration and loaded
  automatically on every run. `--thresholds other.json` keeps separate sets (e.g. per camera);
  `--reset` uses the built-in colours for one run without deleting the file.
- Outputs (`*_det.jpg`, `*_mask.jpg`, videos, saved frames) go to `artifacts/ground-samples/run/`.

## Results so far (synthetic only, 2026-11-28)

`python evaluate.py --n 40`: 1080p camera, 80° FOV, nadir, 40 synthetic scenes per altitude (seed 7),
after the hue-angle fix. Full table: `artifacts/ground-samples/eval_v2/eval.md` (first run without the
fix kept in `eval/`). False alarms are per 1080p-sized frame; error = median / 90th percentile.

| alt | dung found | droppings found | droppings false alarms | droppings error cm | blue cap flagged | egg found |
|---:|---:|---:|---:|---:|---:|---:|
| 3 m | 97% | 99% | 1.3 | 0.6 / 1.8 | 14/14 | 52% |
| 5 m | 98% | 97% | 0.1 | 0.9 / 2.1 | 14/14 | 40% |
| 8 m | 100% | 73% | 0 | 2.0 / 5.8 | 8/13 | 55% |
| 10 m | 97% | 32% | 0 | 2.2 / 8.3 | 1/12 | 38% |
| 12 m | 98% | 22% | 0 | 2.7 / 5.5 | 0/14 | 30% |
| 15 m | 86% | 1% | 0 | - | 0/12 | 15% |
| 20 m | 75% | 0% | 0 | - | 0/8 | 10% |

- Dung: zero false alarms at every altitude and ~1 cm position error up to 12 m.
- Droppings: reliable at <= 5 m, falling off above 8 m, which suggests a ~5 m search altitude (5 passes,
  ~60 s for the 30 m circle with this camera).
- Fixed: the first run flagged purple clover as droppings (7.7 false alarms/frame at 3 m); a Lab hue-angle
  window cut that to 1.3 without losing detections.
- Open: a lone 3 cm blue cap is always flagged at <= 5 m (colour cannot tell it from a sphere; requiring
  >= 2-3 spheres close together would, if real droppings are clustered). White eggs are unreliable with
  many false alarms from stones and glare; the egg likely needs a learned detector.
- Runtime on a laptop CPU in plain Python: ~0.2-0.6 s per 1080p frame (not optimised; Jetson not measured).

## Next steps

1. **Make the props** (pink play-dough piles with green inside, blue 2-3 cm marbles/beads, an egg) and
   photograph them on real grass with the flight camera at 3/5/8/10 m. Fit thresholds on a few photos,
   keep the rest as the real test set.
2. Rerun `evaluate.py`-style scoring on those photos; that number replaces the synthetic one.
3. Implement multi-frame confirmation and the final-approach centring loop with the autonomy/payload team.
4. Questions to raise: are droppings clustered or scattered? Is the egg white or brown (only white is
   handled)? Is there a gimbal? What position format does the pickup mechanism need?
