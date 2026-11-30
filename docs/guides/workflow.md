# Workflow: tests, history and CI

## Model tests with pytest

```python
import evalsuite as es

def test_model_quality(assert_metric):          # fixture provided by EvalSuite's pytest plugin
    result = es.evaluate(y, pred, y_prob=prob)
    assert_metric(result, "roc_auc", ">=", 0.80, using="ci_low")   # the whole interval clears the bar
```

## Evaluation history

```shell
evalsuite evaluate preds.csv --y-true y --y-pred pred --record model-v3          # append to the history
evalsuite evaluate preds.csv --y-true y --y-pred pred --check-history model-v3   # exit 1 on a clear drop
evalsuite history diff            # the last two entries side by side
evalsuite history html            # a trend page with intervals
```

## GitHub Action

```yaml
- uses: mkcs28/evalsuite-python@v2.1.0
  with:
    predictions: preds.csv
    y-true: label
    y-prob: risk
    history: .evalsuite/history.jsonl     # compare with the latest recorded evaluation
    fail-on-regression: "true"
```

The Action comments on the pull request with the metrics and any regression.

## Finding where a model fails

```python
es.find_failing_slices(y, pred, features=df[["age", "sex", "site"]]).top(5)
```
