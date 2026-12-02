# EvalSuite

Unified, reproducible evaluation for machine learning and research — every metric with a confidence interval.

```bash
pip install evalsuite-python            # needs only NumPy
pip install "evalsuite-python[pandas]"  # adds to_dataframe() and Parquet files
```

Every formula is EvalSuite's own: probability distributions, statistical tests, nearest-neighbour search,
optimal transport and the GEE / mixed models. The test suite checks each one against the library it replaces
(SciPy, statsmodels, pandas, scikit-learn, pycocotools).

```python
import evalsuite as es

result = es.evaluate(y_true, y_pred, y_prob=y_prob)
print(result.summary())
```

- **Guides** live in the [README](https://github.com/mkcs28/evalsuite-python#readme).
- **API reference**: see the sections in the navigation, generated from the docstrings of this version.
- **Stability**: see the [deprecation policy](deprecation.md).
