# Getting started

Install with `pip install evalsuite-python` (Python 3.12 or later) and import it as `evalsuite`. Prebuilt wheels
include the compiled core; elsewhere the pure-Python version installs and gives the same results.

## Evaluate a model

Pass the true labels, the predictions and, when you have them, the predicted probabilities. EvalSuite detects
the task (binary, multiclass, regression and so on), picks a sensible set of metrics and adds a confidence
interval to each one.

```python
import numpy as np
import evalsuite as es

rng = np.random.default_rng(0)
y_true = rng.integers(0, 2, 500)
y_prob = np.clip(0.3 * y_true + 0.7 * rng.random(500), 0, 1)
y_pred = (y_prob > 0.5).astype(int)

result = es.evaluate(y_true, y_pred, y_prob=y_prob)
print(result.summary())
```

Choose the metrics with `metrics=["f1", "roc_auc"]`, and the intervals with `ci="bootstrap"` (or `ci=None` to skip
them). The metric catalogue lists every metric and its name.

## Columns of a DataFrame

With `data=`, the inputs can be column names of a pandas or Polars DataFrame:
`es.evaluate("label", "pred", y_prob="prob", data=df)`; `es.compare` and `es.bootstrap_ci` take `data=` too.

## Tensors

PyTorch, JAX, CuPy and TensorFlow tensors work directly, on the CPU or a GPU: they are copied to the host once
(float values unchanged; bfloat16 becomes float32) and give the same results as NumPy arrays.

## One metric with its interval

```python
ci = es.bootstrap_ci("f1", y_true, y_pred, n_resamples=2000, random_state=0)
print(ci)  # f1 0.7458 [95% CI 0.7057, 0.7816] (bootstrap-bca)
```

## Compare models

`es.compare` tests every pair of models on the same test set, corrects for multiple comparisons and says in plain
words which model is better and how sure that is.

```python
other = (rng.random(500) < 0.75) * y_true + (rng.random(500) < 0.2) * (1 - y_true)
comparison = es.compare(y_true, {"model_a": y_pred, "model_b": other}, metrics=["f1", "accuracy"], random_state=0)
print(comparison.verdict())
```

## Find where the model fails

`es.failure_report` lists the most common confusions, the most confident mistakes and the examples whose labels
are most likely wrong; with `groups=` it also shows the worst group and the slices where the model fails.

```python
report = es.failure_report(y_true, y_pred, y_prob=y_prob)
print(report.summary())

groups = rng.choice(["site A", "site B", "site C"], 500)
print(es.worst_group("f1", y_true, y_pred, groups=groups).to_markdown())
```

## Speed and threads

EvalSuite sizes its thread pools from the machine: one worker per CPU the process may use, respecting CPU
affinity and container quotas (Docker, Kubernetes, cloud notebooks). The compiled core runs on all of them, and
intervals and model comparisons with several metrics compute those metrics side by side while the next batch of
resamples is drawn. `es.cpu_info()` shows what was detected; `es.set_num_threads(n)` (or the
`EVALSUITE_NUM_THREADS` environment variable) sets the number, and `es.set_num_threads(None)` goes back to
automatic. On a free-threaded Python (3.14t and later) the pure-Python version also spreads resamples across
threads. Results never depend on the number of threads.

**Plain lists** given to `accuracy`, `precision`, `recall`, `specificity`, `f1`, `mae`, `mse`, `rmse` or `r2` are
computed straight from the lists by the compiled core, without loading NumPy; anything else takes the full
path. The result is the same either way.

**GPU.** With PyTorch (CUDA), CuPy or JAX on a GPU installed, `resampling="gpu"` in `bootstrap_ci` and
`compare` draws and counts the resamples on the GPU, for confusion-matrix metrics on millions of rows. The
counts are exact, but the GPU's random numbers differ from NumPy's, so the intervals are statistically
equivalent rather than identical to the default ones.

## Next steps

- [Metric catalogue](metrics.md): every metric, its name and its reference.
- [Module notes](modules.md): what each part of the package covers.
- [Guides](guides/llm.md): LLM systems, conformal prediction, data quality, reporting checklists and CI workflows.
- [Version numbers](versioning.md): how releases and pre-releases are numbered.
