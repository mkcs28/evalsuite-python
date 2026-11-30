# Conformal prediction

Conformal prediction turns any model's scores into **prediction sets or intervals with a coverage guarantee**:
with α = 0.1, at least 90% of new cases get a set (or interval) containing the truth, provided calibration and
test data are exchangeable.

```python
import evalsuite as es

# classification: sets of labels
sets = es.conformal_classification(y_cal, p_cal, p_test, alpha=0.1, method="aps", y_test=y_test)
print(sets.summary())          # coverage, mean set size, singleton and empty rates
sets.labels(0)                 # the labels in the first test case's set

# regression: intervals (absolute, normalized or CQR)
iv = es.conformal_regression(y_cal, pred_cal, pred_test, alpha=0.1, y_test=y_test)

# per-group coverage (Mondrian): pass by= and by_test=
es.conformal_classification(y_cal, p_cal, p_test, by=site_cal, by_test=site_test)
```

## Beyond coverage

```python
# multi-label sets that miss at most 10% of the true labels on average
es.conformal_multilabel(Y_cal, P_cal, P_test, alpha=0.1, y_test=Y_test)

# any bounded loss that shrinks as the threshold grows (conformal risk control)
es.conformal_risk_control(losses, lambdas, alpha=0.1)

# time series: adaptive conformal inference keeps long-run coverage when the series drifts
es.adaptive_conformal(y, pred, alpha=0.1, gamma=0.005)
```

Use a calibration set the model never saw during training. Split conformal needs exchangeability; for data
ordered in time, use `adaptive_conformal`.
