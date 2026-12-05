# Deer v3 YOLO26s on AI-generated deer images

- Date: 2026-12-05
- Status: completed synthetic evaluation
- Objective: measure how the saved Deer v3 detector transfers to an annotated AI-generated image set.
- Data: [AI-generated deer evaluation set](../../datasets/README.md#ai-generated-deer-evaluation-set), 99 images and 305 deer boxes. All images were used for evaluation.
- Checkpoint: `/yolo26s/fit/weights/best.pt` in Modal volume `uas-deer-v3-yolo26s`. The uploaded checkpoint matched SHA-256 `a6374c47b5d1b97c8e4f8f16f586463a626de7a8a5eb1dbcdfd51bb0b3d1f672`.
- Code: ad hoc Kaggle notebook cell, with Ultralytics 8.4.155, Python 3.13.16 and PyTorch 2.11.0+cu130 on a Tesla T4. The notebook revision was not recorded.

## Reproduction

Stage the original JPEGs under `images/test` and the matching `labels_yolo` files under `labels/test` in a writable directory. Create a dataset YAML rooted there with `train`, `val`, and `test` all pointing to `images/test` for this evaluation-only notebook and define class 0 as `deer`. Run:

```python
metrics = YOLO(str(weights)).val(
    data=str(spec), split="test", imgsz=1280, batch=2, device=0,
    conf=0.001, plots=True, project="/kaggle/working/results", name="evaluation",
)
```

Kaggle wrote the plots to `/kaggle/working/results/evaluation`. The run reported zero corrupt images and 28.6 ms of inference per image, plus 2.1 ms preprocessing and 1.0 ms postprocessing. The reported timings describe this Kaggle run.

## Results

| Metric | AI-generated set | [Deer v3 held-out set](2026-11-10-deer-v3-modal-comparison.md) |
| --- | ---: | ---: |
| Images / deer boxes | 99 / 305 | 238 / 575 |
| AP50 | 86.8% | 70.3% |
| AP50–95 | 55.3% | 33.6% |
| Precision | 92.5% | 71.2% |
| Recall | 80.8% | 66.3% |

The synthetic run uses native Ultralytics validation. Deer v3 used the shared COCO evaluator. Precision and recall on Deer v3 use IoU 0.50 and the validation-selected confidence threshold of 0.31. The synthetic values use the Ultralytics evaluation operating point, so a threshold-matched precision and recall comparison is pending. The numerical AP differences are +16.5 and +21.7 percentage points respectively, with both the image set and evaluator differing.

The checkpoint performed well on the supplied synthetic positive scenes. The set contains zero empty scenes and provides limited evidence about false alarms in the field. The next comparison should use the same evaluator and threshold on both sets, then report exact-count rate and mean absolute count error and inspect misses on small or overlapping deer.
