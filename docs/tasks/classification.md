# Classification

Labels in `y_true` and `y_pred`, probabilities in `y_prob` (one column, or one per class).

```python
import numpy as np
import evalsuite as es

rng = np.random.default_rng(0)
y = rng.integers(0, 2, 400)
prob = np.clip(0.35 * y + 0.65 * rng.random(400), 0, 1)
pred = (prob > 0.5).astype(int)

print(es.evaluate(y, pred, y_prob=prob).summary())  # accuracy, F1, ROC AUC, ... with intervals
print(es.f1(y, pred), es.roc_auc(y, prob), es.mcc(y, pred))
print(es.bootstrap_ci("average_precision", y, y_prob=prob, n_resamples=1000, random_state=0))
```

**Imbalanced data.** Prefer `average_precision`, `balanced_accuracy` and `mcc` over accuracy, and look at the
operating point you will use: `es.precision_at_recall(y, prob, recall=0.9)`,
`es.recall_at_precision(y, prob, precision=0.8)`, `es.fpr_at_tpr(y, prob, tpr=0.95)`.

**Choosing a threshold.** Tune on validation data, then report on the test set:

```python
t = es.tune_threshold(y, prob, objective="precision", min_recall=0.9, n_resamples=200, random_state=0)
print(t)  # threshold, its interval, and the operating point it gives
```

**Calibration.** `es.calibration_report(y, prob)` gives the Brier score, ECE, calibration slope and intercept and
the reliability curve; `es.recalibrate` fits Platt or isotonic scaling.

**Where it fails.** `es.failure_report(y, pred, y_prob=prob)` lists the most common confusions, the most
confident mistakes and the likely label errors; with `groups=` it adds the worst group.

**Scorecards and targeting.** `es.ks_statistic`, `es.gini` and `es.lift_at_k` accept any real-valued score.
