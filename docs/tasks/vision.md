# Vision

**Segmentation.** Masks as integer arrays (images first):

```python
import numpy as np
import evalsuite as es

rng = np.random.default_rng(0)
truth = rng.integers(0, 3, (4, 32, 32))
pred = np.where(rng.random(truth.shape) < 0.85, truth, 0)
print(es.dice(truth, pred, num_classes=3), es.iou(truth, pred, num_classes=3))
print(es.segmentation_report(truth, pred, num_classes=3).summary())
```

**Detection.** One dict per image with `boxes` and `labels` (and `scores` for predictions), COCO-style:

```python
gt = [{"boxes": [[10, 10, 50, 50]], "labels": [1]}]
det = [{"boxes": [[12, 11, 49, 52]], "labels": [1], "scores": [0.9]}]
print(es.detection_report(gt, det).summary())  # mAP, mAP@50, mAP@75, recall, as pycocotools
```

Boundary metrics (Hausdorff distance, average surface distance) and per-class tables are in
`segmentation_report`; image quality (PSNR, SSIM) is in the metric catalogue.
