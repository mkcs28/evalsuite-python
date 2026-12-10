# Fairness and uplift

**Group fairness** of binary decisions, as fairlearn:

```python
import numpy as np
import evalsuite as es

rng = np.random.default_rng(0)
y = rng.integers(0, 2, 600)
pred = np.where(rng.random(600) < 0.8, y, 1 - y)
group = rng.choice(["a", "b", "c"], 600)

print(es.demographic_parity_difference(y, pred, sensitive_features=group))
print(es.equalized_odds_difference(y, pred, sensitive_features=group))
print(es.equal_opportunity_ratio(y, pred, sensitive_features=group))
print(es.fairness_report(y, pred, groups=group).summary())  # per-group table with intervals
```

Differences are 0 and ratios 1 when the groups are treated alike; `method="to_overall"` compares each group
with everyone. `es.worst_group` finds the group with the lowest score for any metric.

**Uplift models** (who to treat): the outcome, the predicted uplift and the treatment flag, as scikit-uplift:

```python
treated = rng.integers(0, 2, 600)
uplift = rng.normal(size=600)
print(es.qini_auc(y, uplift, treated), es.uplift_auc(y, uplift, treated))
print(es.uplift_at_k(y, uplift, treated, k=0.3))
```
