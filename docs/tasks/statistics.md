# Comparing models and testing differences

```python
import numpy as np
import evalsuite as es

rng = np.random.default_rng(0)
y = rng.integers(0, 2, 500)
models = {
    "a": np.where(rng.random(500) < 0.82, y, 1 - y),
    "b": np.where(rng.random(500) < 0.78, y, 1 - y),
    "c": np.where(rng.random(500) < 0.70, y, 1 - y),
}
result = es.compare(y, models, metrics=["accuracy", "f1"], random_state=0)
print("\n".join(result.verdict()))  # plain-English verdict per metric and overall
print(result.summary())             # intervals, paired differences, adjusted p-values
```

All models are resampled on the same bootstrap indices (paired), differences get intervals and p-values are
corrected for multiple comparisons (Holm by default). For two models on binary outcomes `es.mcnemar_test` and
for ROC AUC `es.delong_test` give the classical tests; for scores on several datasets use `es.friedman_test`
with `es.nemenyi_test` or `es.bayes_compare`.

**Clustered data** (several scans per patient, several questions per document): pass `clusters=` to
`evaluate` or `bootstrap_ci` so the resampling keeps each cluster together; otherwise the intervals are too
narrow.

**Many p-values:** `es.adjust_pvalues(p, method="holm")` (also Hochberg, Benjamini–Hochberg, BY, Bonferroni).
