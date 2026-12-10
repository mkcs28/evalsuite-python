# Regression

```python
import numpy as np
import evalsuite as es

rng = np.random.default_rng(0)
y = rng.normal(50, 10, 300)
pred = y + rng.normal(0, 4, 300)

print(es.evaluate(y, pred).summary())  # MAE, RMSE, R², ... with intervals
print(es.mae(y, pred), es.rmse(y, pred), es.r2(y, pred))
print(es.bootstrap_ci("rmse", y, pred, n_resamples=1000, random_state=0))
```

**Comparing two models** on the same test set uses paired resampling, which is far more sensitive than comparing
two separate intervals:

```python
other = y + rng.normal(0, 5, 300)
print(es.compare(y, {"new": pred, "current": other}, metrics=["mae", "rmse"], random_state=0).verdict())
```

**Percentage errors.** `mape` is undefined at zero targets and skews towards under-prediction; `smape`, `mase`
(scaled by a naive forecast) and `rmsle` are often better choices. Forecasting metrics (`mase`, `crps`,
`pinball_loss`, interval coverage) are listed in the metric catalogue.
