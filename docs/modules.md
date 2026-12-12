# Module notes

Background and usage sketches for each module, moved here from the source so the installed package stays lean. The sketches use placeholder data names (`y_true`, `y_pred`, `df`, ...); every `es.` name in them is checked against the package by the test suite.

## evalsuite.__init__

EvalSuite: unified, reproducible evaluation for machine learning and research.

```python
import evalsuite as es

result = es.evaluate([0, 1, 1, 0], [0, 1, 0, 0])
print(result.summary())  # doctest: +SKIP
```

Importing EvalSuite loads almost nothing: every function, class and submodule below is imported the first time
it is used (PEP 562), so ``import evalsuite`` stays fast and only the parts a program touches are ever loaded.

## evalsuite._evalci

Confidence intervals and baseline comparisons for :func:`evalsuite.evaluate`.

``ci="analytic"`` (the default) attaches closed-form intervals where a standard one exists and costs
nothing: Wilson intervals for proportions (accuracy, precision, recall, specificity, NPV), DeLong's interval
for binary ROC AUC, and Student-t intervals for metrics that are means of per-observation losses (Brier score,
log loss, MAE, MSE, mean bias error; RMSE from the MSE interval). ``ci="bootstrap"`` uses the paired percentile
bootstrap of :func:`evalsuite.compare` for every metric. A baseline (``baseline_pred`` / ``baseline_prob``)
adds paired tests against it: McNemar's test for accuracy, DeLong's test for binary ROC AUC and a paired
bootstrap test otherwise, with p-values adjusted within each metric (Holm).

## evalsuite._http

Minimal JSON-over-HTTPS client on the standard library (``urllib``), used to call model providers and to
download benchmark files without third-party SDKs.

Errors keep what the retry policy in ``llm_eval`` needs: ``status_code`` and ``response.headers`` (for
``Retry-After``). API keys are passed in by the caller from environment variables and are never logged or put in
error messages.

## evalsuite._models

Clustered-data models written from their estimating equations, so ``clustered_comparison`` needs no statsmodels.

``gee_exchangeable`` is a port of statsmodels' ``GEE`` with an exchangeable working correlation (same starting
GLM fit by IRLS, same update and stopping rules, same robust sandwich covariance), so it returns statsmodels'
numbers. ``lmm_random_intercept`` fits a linear mixed model with one random intercept per cluster by restricted
maximum likelihood: σ² is profiled out and the variance ratio λ = τ²/σ² is found by a bounded one-dimensional
search, then β̂ = (Σ Xᵢ'Vᵢ⁻¹Xᵢ)⁻¹ Σ Xᵢ'Vᵢ⁻¹yᵢ with Vᵢ⁻¹ ∝ I − λ/(1 + λnᵢ) J.

## evalsuite._native

Access to the compiled core (``evalsuite._core``, built from rust/).

Every function that has a compiled kernel keeps its Python implementation: it is the reference the kernel is
tested against and the fallback when the extension is missing (the pure-Python wheel, an unsupported platform)
or when ``EVALSUITE_PURE_PYTHON=1`` is set. Both give identical results.

## evalsuite._parquet

A Parquet reader written for EvalSuite (no pyarrow), enough to read benchmark datasets.

Reads the file layout in the Apache Parquet specification (https://parquet.apache.org/docs/file-format/):

- metadata in the Thrift compact protocol;
- data pages v1 and v2 and dictionary pages;
- encodings PLAIN, PLAIN_DICTIONARY / RLE_DICTIONARY, RLE / bit-packed hybrid (levels and booleans),
  DELTA_BINARY_PACKED, DELTA_LENGTH_BYTE_ARRAY, DELTA_BYTE_ARRAY and BYTE_STREAM_SPLIT;
- compression: none, Snappy (decoded here), gzip (``zlib``), and zstd where the standard library has it
  (Python 3.14+); LZ4, LZO and Brotli are reported as unsupported;
- nested columns (lists, structs, maps) re-assembled from repetition and definition levels (the Dremel record
  shredding, in reverse); strings decoded as UTF-8.

``read_parquet(data)`` returns the rows as a list of dicts. It is checked against pyarrow in the test suite.

## evalsuite._spatial

Nearest neighbours, fixed-radius pairs, binary erosion and exact optimal transport, written from scratch.

``nearest`` and ``pairs_within`` are the reference for the compiled k-d tree (``rust/evalsuite-core/src/
kdtree.rs``): squared distances are summed over the axes in order and rooted at the end, ties in the nearest
search go to the smallest index, and pairs are ``i < j`` with distance <= r. The compiled core is used when it is
available; both give identical results. ``transport_cost`` solves the transportation problem exactly
(successive shortest paths with potentials), which is what earth mover's distance needs.

## evalsuite._special

Special functions and probability distributions written from their formulas (no SciPy).

Everything here is checked against SciPy in ``tests/test_special.py`` to about 1e-13 relative error. The
building blocks are the standard library's ``math.erfc`` and ``math.lgamma`` (correctly rounded to within an
ulp or two); the incomplete beta and gamma functions use the Lentz continued fraction and the power series
(Numerical Recipes, 3rd ed., §6.2 and §6.4), and the inverses refine a starting guess with safeguarded
Halley / Newton steps until they stop moving.

Each public function takes scalars or arrays and returns a float for scalar input, else an array, as SciPy does.

## evalsuite._stats

A SciPy-compatible subset of ``scipy.stats`` written from the formulas, so EvalSuite needs no SciPy.

Only what EvalSuite uses is here, with SciPy's names, arguments and defaults, so ``from . import _stats as
stats`` is a drop-in replacement. Each function follows SciPy's algorithm (the same exact / asymptotic choices,
tie corrections and tolerances), so results agree with SciPy to rounding; ``tests/test_scratch_stats.py``
checks every one against SciPy over many inputs. SciPy is BSD-licensed; algorithms ported from it are noted.

## evalsuite._table

A minimal column table and CSV / TSV / JSON / JSON-lines reader, used when pandas is not installed.

Only what ``auto_report`` and the command line need: column names, ``table[name]`` and ``table[[names]]``,
``to_numpy``, ``isna``, ``astype(str)``, ``loc[mask]`` and ``len``. Column types are inferred as pandas'
``read_csv`` does for ordinary files: integers (floats when a value is missing), floats, booleans, otherwise
strings, with pandas' default missing-value markers. With pandas installed, pandas reads the file instead.

## evalsuite._update

Staying current: a once-a-day notice when a newer EvalSuite is on PyPI, and a one-command upgrade.

pip itself never replaces an installed package unless asked (``pip install -U``), and no package can change
that. EvalSuite therefore tells you when a newer release exists and upgrades on request:

* On import, if the last check (cached for a day in the user cache directory) found a newer release, one line
  is printed to stderr. The check itself runs in a background thread, so importing never waits on the network.
* ``evalsuite.upgrade()`` or ``evalsuite upgrade`` installs the latest release into the running interpreter
  (``python -m pip install --upgrade evalsuite-python``).
* ``evalsuite.check_for_update()`` returns the installed and latest versions.

Set ``EVALSUITE_NO_UPDATE_CHECK=1`` to turn the check off; it is also off in CI (``CI`` set) and under pytest.

## evalsuite.agreement

Agreement studies: how well raters, instruments or methods agree on the same subjects.

```python
import evalsuite as es

icc = es.icc(ratings)  # subjects × raters matrix → all six ICC forms with CIs
icc["ICC2"].value, icc["ICC2"].low, icc["ICC2"].high
ba = es.bland_altman(method_a, method_b)  # bias, limits of agreement (with CIs), proportional bias
ccc = es.lins_ccc(method_a, method_b)  # Lin's concordance correlation with a CI
```

ICC forms follow Shrout & Fleiss (1979) and McGraw & Wong (1996), with the exact F-based confidence intervals
(ICC2 by Satterthwaite's approximation), as in pingouin and R's ``psych::ICC``. Bland–Altman limits use the
Bland & Altman (1999) standard errors; Lin's CCC uses the Fisher-z interval of Lin (1989).

## evalsuite.auto_report

One call (or one command) from a table of predictions to a full HTML evaluation report.

```python
import evalsuite as es

es.auto_report("predictions.csv")  # works out the columns and the task
es.auto_report(df, target="label", prob="risk", groups=["sex"], path="report.html")
```

From the shell: ``evalsuite report predictions.csv`` writes ``report.html`` next to the data.

Columns are recognised by name (case-insensitive): the outcome (``y_true``, ``label``, ``target``, ``outcome``,
``truth``, ``actual``, ``y``), predicted labels or values (``y_pred``, ``pred``, ``prediction``, ``predicted``),
predicted probabilities (``y_prob``, ``prob``, ``proba``, ``probability``, ``risk``, ``score``, or one
``prob_<class>`` column per class), subgroups (``sex``, ``gender``, ``age_group``, ``race``, ``ethnicity``,
``site``, ``group``) and clusters (``patient_id``, ``subject_id``, ``cluster``). Anything detected wrongly can be
given explicitly. The task follows from the outcome: two classes → binary (discrimination, calibration, TRIPOD+AI
card, fairness when groups exist), more classes → multiclass, otherwise regression.

## evalsuite.bayes

Bayesian comparison of two models: the probability that one is better, not a p-value.

```python
import evalsuite as es

b = es.bayes_compare(y_true, pred_a, pred_b, metric="accuracy", rope=0.01)
b.p_a_better, b.p_rope, b.p_b_better  # probabilities that sum to 1
b.summary()  # "A is better with probability 0.97 ..."
es.bayes_correlated_ttest(cv_scores_a, cv_scores_b, test_fraction=0.2, rope=0.01)
```

``bayes_compare`` puts a Bayesian bootstrap (Rubin 1981: flat Dirichlet weights over the test examples) on the
paired test set and returns the posterior of the metric difference, its credible interval and the
probabilities of A better, practically equivalent (inside the region of practical equivalence, ROPE) and B
better. ``bayes_correlated_ttest`` is the correlated Bayesian t-test of Benavoli et al. (2017) for scores from
k-fold cross-validation, where training sets overlap.

## evalsuite.benchmarks

Speed and memory benchmarks against reference implementations.

Each case times the fastest of ``repeat`` runs (after one warm-up) and measures peak traced memory with
``tracemalloc`` (NumPy reports its allocations to it). EvalSuite and the reference compute the same
quantities on the same data, and the largest absolute difference between their results is reported, so
speed is never shown for numbers that disagree.

References: scikit-learn for classification and regression (``suite="core"``); scikit-learn, statsmodels
and SciPy for the v0.2.0 clinical, calibration and statistics functions (``suite="clinical"``);
scikit-learn, SciPy and pycocotools for segmentation and detection (``suite="vision"``). A case
whose reference library is not installed is timed for EvalSuite only.

```python
from evalsuite.benchmarks import run_benchmarks

print(run_benchmarks(sizes=(10_000,), repeat=3))  # doctest: +SKIP
```

## evalsuite.cache

EvalSuite's cache folder: where downloaded benchmark data and the update-check record live.

```python
import evalsuite as es

es.cache_info()  # location, size, entries
es.clear_cache(older_than="30d")  # or clear_cache() for everything
```

The folder is ``$EVALSUITE_CACHE`` if set, else ``$XDG_CACHE_HOME/evalsuite``, ``%LOCALAPPDATA%\evalsuite`` on
Windows, or ``~/.cache/evalsuite``. From the command line: ``evalsuite cache info`` and ``evalsuite cache clear``.

Automatic clearing: at most once a day, in the background after import, entries not used for
``EVALSUITE_CACHE_MAX_AGE`` (default 90 days) are removed, then the least recently used entries until the cache is
below ``EVALSUITE_CACHE_MAX_SIZE`` (default 2 GB). Set ``EVALSUITE_CACHE_AUTO_CLEAN=0`` to turn it off. Only
folders EvalSuite created (they carry a marker file) are ever touched, and only whole entries (one data set
download, one record) are removed, never part of one.

## evalsuite.calibration

Calibration of predicted probabilities: maximum calibration error, calibration slope and intercept
(logistic recalibration) and the Hosmer–Lemeshow goodness-of-fit test.

The calibration curve, expected calibration error and Brier score live in :mod:`evalsuite.classification`
and are re-exported here for convenience.

## evalsuite.cards

Reporting standards: the evaluation sections that journals and model cards ask for, generated from data.

``report_card(y_true, y_prob, standard="tripod-ai")`` computes what TRIPOD+AI (Collins et al., BMJ 2024) asks a
prediction-model paper to report about performance (sample size and outcome events; discrimination; calibration
in the large, slope and plot-free summaries; classification at a threshold; clinical utility by net benefit;
performance in subgroups) with confidence intervals, writes it up as a results paragraph and a table, and lists
which checklist items are covered and which need your own text. ``standard="stard"`` (STARD 2015, diagnostic
accuracy studies), ``standard="consort-ai"`` (CONSORT-AI, trials of AI interventions), ``standard="tripod-llm"``
(TRIPOD-LLM, studies of large language models) and ``standard="decide-ai"`` (DECIDE-AI, early clinical
evaluation) fill in those checklists' results items the same way. ``standard="model-card"`` produces the sections of
a model card (Mitchell et al., FAT* 2019) with the quantitative analyses filled in and the narrative sections
taken from ``context``.

Export with ``to_markdown()``, ``to_latex()``, ``to_html()`` or ``to_docx(path)`` (python-docx).

## evalsuite.classification.metrics

Classification metrics for binary, multiclass and multilabel targets.

Conventions (stated once, applied everywhere):

* ``labels`` order defines per-class outputs and the columns of 2-D ``y_prob``. By default it is the sorted
  set of labels present in ``y_true`` and ``y_pred``.
* ``average="auto"`` means ``"binary"`` for binary targets and ``"macro"`` otherwise; the resolved value is
  recorded in ``result.params["average"]``.
* Undefined ratios (zero denominators) follow ``zero_division``: ``"warn"`` returns 0 with an
  :class:`~evalsuite.core.exceptions.UndefinedMetricWarning`; ``np.nan`` propagates NaN.

## evalsuite.cli.main

``evalsuite``: evaluate, compare, report, plot and benchmark from the command line.

Examples::

    evalsuite evaluate predictions.csv --y-true label --y-pred pred --y-prob prob
    evalsuite report predictions.csv --y-true label --y-pred pred --format markdown
    evalsuite compare predictions.csv --y-true label --pred lr=pred_lr --pred rf=pred_rf \
        --prob lr=p_lr --prob rf=p_rf
    evalsuite plot roc predictions.csv --y-true label --y-prob prob --output roc.png
    evalsuite metrics --category regression
    evalsuite info classification.mcc
    evalsuite benchmark --quick

## evalsuite.classification.scoring

Score-based binary metrics. Scores may be any real numbers (higher means more positive), so they also work for
out-of-distribution detectors and credit scorecards, not only probabilities.

- ``fpr_at_tpr``: false positive rate at the first threshold reaching a true positive rate (FPR@95TPR for
  out-of-distribution detection, with in-distribution data as the positive class);
- ``precision_at_recall`` / ``recall_at_precision``: the best value of one under a floor on the other, with the
  threshold that gives it;
- ``ks_statistic`` (as ``scipy.stats.ks_2samp``), ``gini`` (2 × AUC − 1) and ``lift_at_k`` for scorecards and
  targeting.

## evalsuite.classification.uplift

Uplift-model evaluation, as scikit-uplift: ``qini_auc`` (Qini coefficient), ``uplift_auc`` and ``uplift_at_k``,
plus the ``qini_curve`` and ``uplift_curve`` points. Inputs are the binary outcome, the predicted uplift and the
binary treatment flag.

## evalsuite.classification.group_fairness

Single-number group-fairness metrics for binary decisions, as fairlearn: demographic parity, equalized odds and
equal opportunity, each as a difference (0 = fair) or a ratio (1 = fair), between groups or to the overall rate.
``sensitive_features`` may be one column or several (their combinations are the groups). For per-group tables,
intervals and intersectional analysis use ``fairness_report``.

## evalsuite.classification.threshold

``tune_threshold`` picks the decision threshold that best meets an objective: F1, Youden's J, accuracy, the
lowest cost of false positives and false negatives, or the best precision (recall) with a floor on recall
(precision). With ``n_resamples`` it re-tunes on bootstrap resamples and reports an interval for the threshold,
which shows how stable the choice is. Tune on validation data, not on the test set you report.

## evalsuite.clinical.metrics

Diagnostic-accuracy metrics for binary tests and risk models.

All functions take a binary reference standard ``y_true`` and binary test results ``y_pred`` (or predicted
risks ``y_prob`` for decision curves). The positive class is ``pos_label`` (default 1 for 0/1 labels).

Ratios that divide by zero are reported honestly: ``x / 0`` with ``x > 0`` is ``inf`` and ``0 / 0`` is NaN,
always with an :class:`~evalsuite.core.exceptions.UndefinedMetricWarning`. They are never replaced by 0,
because a likelihood ratio of 0 would mean the opposite of an infinite one.

## evalsuite.comparisons

Comparisons beyond "is there a difference": equivalence and non-inferiority, many models over many data sets,
and metrics when some labels are missing.

```python
import evalsuite as es

es.noninferiority_test("accuracy", y, pred_new, pred_old, margin=0.02)  # is the new model no worse?
es.equivalence_test("roc_auc", y, y_prob_a=pa, y_prob_b=pb, margin=0.01)  # practically the same (TOST)?
nem = es.nemenyi_test(scores)  # datasets × models → average ranks, critical difference, pairwise p
es.plot.critical_difference(nem)  # the critical-difference diagram (Demšar 2006)
es.ipw_metric("accuracy", y, pred, observed=has_label, p_observed=propensity)
es.clustered_comparison(y, {"a": pa, "b": pb}, clusters=patient_id)  # repeated measures: GEE / mixed model
```

Non-inferiority and equivalence follow the FDA / EMA two one-sided tests (TOST, Schuirmann 1987) on the paired
bootstrap distribution of metric(A) − metric(B): non-inferior when the lower (1 − 2α) bound exceeds −margin;
equivalent when the whole (1 − 2α) interval lies inside ±margin. The Nemenyi test (Nemenyi 1963; Demšar, JMLR
2006) compares every pair of models by average rank across data sets after a Friedman test. ``ipw_metric`` weights
labelled examples by the inverse probability of having a label (Horvitz–Thompson), which removes the bias of
evaluating only on cases that happened to be labelled when labelling depends on observed covariates.

## evalsuite.conformal

Conformal prediction: prediction sets and intervals with a finite-sample coverage guarantee.

```python
import evalsuite as es

sets = es.conformal_classification(y_cal, p_cal, p_test, alpha=0.1)  # 90% prediction sets
sets.sets[0], sets.mean_size
es.conformal_classification(y_cal, p_cal, p_test, y_test=y_test).coverage  # check on labelled data
iv = es.conformal_regression(y_cal, yhat_cal, yhat_test, alpha=0.1)  # 90% intervals
iv.lower, iv.upper
```

Split conformal prediction (Vovk et al. 2005; Lei et al. 2018; Angelopoulos & Bates 2023): a held-out calibration
set gives the score threshold q̂ = the ⌈(n + 1)(1 − α)⌉-th smallest calibration score, and for a new exchangeable
example P(y ∈ set) ≥ 1 − α, whatever the model. Classification scores: ``"lac"`` (1 − probability of the true
class; smallest sets), ``"aps"`` (adaptive prediction sets, Romano et al. 2020; sets that grow with uncertainty)
and ``"raps"`` (regularised APS, Angelopoulos et al. 2021). Regression: ``"absolute"`` residuals, ``"normalized"``
residuals divided by a per-example scale (e.g. a predicted SD) and ``"cqr"`` (conformalized quantile regression,
Romano et al. 2019) from lower / upper quantile predictions. ``by=`` gives Mondrian (group-conditional) conformal
prediction: a threshold per group, so coverage holds within every group (classes, sites, subgroups).

Beyond coverage: :func:`conformal_risk_control` picks a threshold so that the expected value of any bounded
loss that shrinks as the threshold grows stays at or below α (Angelopoulos et al., ICLR 2024);
:func:`conformal_multilabel` uses it for multi-label prediction sets that miss at most a fraction α of the true
labels on average; and :func:`adaptive_conformal` gives intervals for time series, where exchangeability fails,
by adapting the miscoverage level online so long-run coverage approaches 1 − α (adaptive conformal inference,
Gibbs & Candès 2021).

With labelled test data, the result reports empirical coverage with a Wilson interval, the coverage per group and
per set size, and set sizes / interval widths — the checks reviewers ask for.

## evalsuite.core.context

EvaluationContext: validate inputs once and cache shared intermediate results.

Every classification metric derives from per-class counts (TP, FP, FN, TN). The context computes the
confusion matrix once; ``evaluate()`` passes one context to all requested metrics, so ten metrics cost one
pass over the data.

## evalsuite.crossval

Cross-validation results with honest intervals: a mean over folds, and two models compared fold by fold.

```python
import evalsuite as es

es.cv_summary(fold_scores, n_train=900, n_test=100)  # mean and corrected 95% CI
es.cv_compare(scores_new, scores_old, n_train=900, n_test=100, names=("new", "old")).verdict()
```

Fold scores share training data, so the plain t-interval and paired t-test are too narrow. With ``n_train`` and
``n_test`` (one fold's sizes) both use the corrected resampled variance (1/J + n_test/n_train)·s² of Nadeau and
Bengio (Machine Learning 2003), which Bouckaert and Frank (PAKDD 2004) showed also holds for repeated k-fold
(pass a repeats × folds array). Without the sizes the plain t values are given and marked uncorrected.

## evalsuite.paper

Models × metrics tables for papers.

```python
import evalsuite as es

t = es.paper_table(
    {"Baseline": {"AUC": ci_base, "Brier": 0.21}, "Ours": {"AUC": ci_ours, "Brier": 0.17}},
    p_values={"Ours": {"AUC": 0.004}},
    baseline="Baseline",
    lower_is_better=("Brier",),
)
print(t.to_latex(caption="Test-set results.", label="tab:results"))
```

The best value of each metric is bold, models significantly different from the baseline get an asterisk, and
intervals appear in brackets. Also ``to_markdown``, ``to_html`` and ``to_csv``.

## evalsuite.data_quality

Data quality before evaluation: leakage between splits, likely label errors, and a summary card of a data set.

```python
import evalsuite as es

es.leakage_report(train_df, test_df, target="label", id_column="patient_id")
es.label_issues(y, pred_probs)  # likely mislabelled examples (confident learning)
es.dataset_card(test_df, target="label", groups=["sex", "site"])
```

``leakage_report`` finds test rows that also appear in training (exact duplicates after normalising numbers and
text), near-duplicates (numeric rows within ``near_tol`` standardised units of a training row; texts whose
word-shingle Jaccard similarity is at least ``text_threshold``, found with MinHash), shared identifiers (the same
patient or document in both splits) and features that predict the target almost perfectly (a sign that the
answer leaked into the inputs). ``label_issues`` implements confident learning (Northcutt, Jiang & Chuang 2021):
an example is flagged when its out-of-sample probability for another class clears that class's average
self-confidence threshold. ``dataset_card`` summarises size, missing values, class balance, feature types,
subgroup counts and duplicates.

## evalsuite.dataframe

``df.evalsuite`` on pandas and Polars DataFrames.

```python
import evalsuite as es

es.register_accessors()  # once; or: import evalsuite.dataframe
df.evalsuite.evaluate("label", "pred", y_prob="risk")
df.evalsuite.compare("label", {"lr": "pred_lr", "rf": "pred_rf"})
df.evalsuite.report()  # automatic HTML report
train.evalsuite.drift(test)
test.evalsuite.card(target="label")
train.evalsuite.leakage(test)
```

Column arguments are column names. Registration is explicit (importing EvalSuite never imports pandas or
Polars); importing this module registers the accessor for whichever of the two is installed.

## evalsuite.drift

Data drift between a reference set (training or validation data) and current data, feature by feature.

```python
import evalsuite as es

rep = es.drift_report(train_df, live_df)  # DataFrames, dicts of columns or 2-D arrays
rep.drifted()  # features that changed significantly and materially
print(rep.summary())
rep.to_html()
```

Numeric features: two-sample Kolmogorov–Smirnov test, population stability index (PSI, reference-quantile bins)
and Wasserstein distance in reference standard deviations. Categorical features (strings, booleans, or
``categorical=[...]``): chi-square test of homogeneity, PSI over categories and Jensen–Shannon distance.
Missing-value rates are compared with a two-proportion z-test. P-values are Holm-adjusted across features. A
feature is flagged when its adjusted p-value is below ``alpha`` *and* the shift is material (PSI ≥
``psi_threshold`` or distance ≥ ``distance_threshold``: 0.1 reference SDs, or a Jensen–Shannon distance of 0.1),
so a large data set does not flag trivial shifts; a significant change of at least one point in the missing-value
rate is flagged too. Model scores and labels can be checked the
same way (``es.drift_report({"score": ref_scores}, {"score": live_scores})``).

## evalsuite.fairness

Fairness: performance by group, gaps between groups with confidence intervals, and corrected tests.

``fairness_report(y_true, y_pred, y_prob, groups=...)`` reports, for every group (and every intersection of
several attributes), the selection rate, true and false positive rates, positive predictive value and accuracy
(Wilson intervals), plus ROC AUC (DeLong) and calibration-in-the-large with probabilities. It then gives the
standard gap measures with bootstrap intervals that resample within each group:

* demographic parity difference (max − min selection rate) and ratio (min / max, the "four-fifths rule"),
* equalized odds difference (the larger of the TPR and FPR gaps; Hardt et al. 2016),
* equal opportunity difference (TPR gap) and predictive parity difference (PPV gap),

and tests every group against a reference group (Fisher's exact test per metric, Holm-adjusted across all
tests). Groups smaller than ``min_group_size`` are listed but not tested. The gap definitions match Fairlearn's.

## evalsuite.forecasting

Forecast evaluation: scaled errors, quantile and interval scores, CRPS, and the Diebold–Mariano test.

```python
import evalsuite as es

es.mase(y_test, y_hat, y_train=y_train, m=12)  # < 1: better than the seasonal naive forecast
es.interval_score(y_test, lower, upper, level=0.9)  # width plus penalties for misses
es.crps(y_test, ensemble=samples)  # or crps(y_test, mean=mu, sd=sigma)
es.diebold_mariano(y_test, y_hat_a, y_hat_b, h=1)  # are A's forecasts more accurate than B's?
es.forecast_report(y_test, {"ets": a, "arima": b}, y_train=y_train, m=12)
```

Definitions: MASE and RMSSE follow Hyndman & Koehler (2006) and the M5 competition, scaled by the in-sample
(seasonal) naive forecast; the interval score and MSIS follow Gneiting & Raftery (2007) and the M4 competition;
CRPS for ensembles uses the energy form (as ``properscoring``) and for normal forecasts the closed form; the
Diebold–Mariano (1995) test uses the Harvey, Leybourne & Newbold (1997) small-sample correction with a t
reference distribution.

## evalsuite.harness

A statistically careful LLM evaluation harness.

Point it at each model's outputs (JSONL files, lists of records or DataFrames) and it scores them, puts an
interval on every number and only ranks models apart when the difference is significant:

* every model's score with a Wilson (or bootstrap) confidence interval;
* paired tests between models on the items they share (exact McNemar for correct / incorrect, a paired
  bootstrap for graded scores), with Holm-adjusted p-values;
* rank groups: a model's rank is 1 + the number of models significantly better than it, so statistical ties
  share a rank;
* per-category breakdowns with intervals;
* checks: unmatched or missing items, extraction failures, contamination (n-gram overlap of each item with a
  training corpus you provide, and scores on clean versus overlapping items), and judge position bias when the
  records carry verdicts in both presentation orders.

Each record is a mapping with an ``id`` and either a ``correct`` / ``score`` value from your own grader, or a
``prediction`` (model output) scored against the ``reference`` (gold answer) with ``scorer``. Optional fields:
``category``, ``prompt`` (for the contamination check), ``verdict`` and ``verdict_swapped`` (judge verdicts
"A" / "B" / "tie" with the two answers in the original and the swapped order).

```python
import evalsuite as es

runs = {
    "model-a": [{"id": i, "prediction": "4", "reference": "4"} for i in range(30)],
    "model-b": [{"id": i, "prediction": "4" if i % 3 else "5", "reference": "4"} for i in range(30)],
}
lb = es.leaderboard(runs, scorer="exact_match")
best = lb.rows[0]
best.get("model"), best.get("rank")
# -> ('model-a', 1)
```

## evalsuite.html_report

One self-contained HTML file for a whole evaluation: tables, intervals, plots and narrative, to attach to a
paper, a pull request or an e-mail.

```python
page = es.html_report(
    {"Test set": result, "Leaderboard": board, "Fairness": fairness, "Calibration": es.plot.calibration(...)},
    title="Sepsis model v3 evaluation",
    path="report.html",
)
```

Each section can be any EvalSuite result (``evaluate``, ``compare``, ``leaderboard``, ``report_card``,
``fairness_report``, ``judge_report``, ``rag_report``, sample-size plans, metric results), a Matplotlib figure
(embedded as a PNG), or text (paragraphs; Markdown tables are rendered as tables). The file has inline CSS, no
scripts and no external requests, so it opens anywhere and is safe to share; all text is escaped.

## evalsuite.integrations

Use EvalSuite inside the tools you already train and track with.

* :func:`sklearn_scorer`: any EvalSuite metric as a scikit-learn scorer (``cross_val_score``,
  ``GridSearchCV``), with the right direction and probability handling.
* :func:`hf_compute_metrics`: a ``compute_metrics`` function for the Hugging Face ``Trainer``.
* :func:`lightning_callback` / :func:`keras_callback`: evaluate on a validation set at the end of every epoch
  and log the metrics (with confidence intervals) to the framework's logger.
* :func:`log_mlflow` / :func:`log_wandb`: log an :func:`evalsuite.evaluate` result, intervals and baseline
  tests included, plus the full JSON report as an artifact.

None of these frameworks is a dependency: each is imported only when its helper is used.

## evalsuite.judging

LLM-as-judge evaluation in one report: who wins, and whether the judge can be trusted.

``judge_report(records)`` takes pairwise judgements (one record per comparison) and returns:

* **Win rates** of every model with Wilson intervals, the pairwise win matrix and Bradley–Terry ratings with
  bootstrap intervals (comparisons resampled).
* **Position bias**: how often the verdict survives swapping the order (``verdict_swapped``), and whether the
  inconsistent verdicts favour the response shown first (two-sided binomial test).
* **Length bias**: how often the longer response wins decisive comparisons (binomial test against 0.5).
* **Self-preference**: when the judge is itself one of the models (``judge``), how much more often it picks its
  own outputs than other judges or humans do on the same comparisons.
* **Agreement with humans** (``human`` verdicts): raw agreement (Wilson) and Cohen's kappa (bootstrap interval).

``rubric_report(records)`` summarises rubric scores (one record per item × criterion × model, optionally per
rater): the mean per model and criterion with t intervals, inter-rater reliability (Krippendorff's alpha) and
correlation with human scores.

Every bias is reported with its test and is flagged only when significant, so a report does not cry wolf on
small samples.

## evalsuite.llm_benchmarks

Ready-made LLM benchmarks: the scorer, references, categories and prompts of common evaluation sets.

```python
import evalsuite as es

items = es.load_benchmark("gsm8k", limit=200)  # downloaded once, then cached
# ... run your model on item["prompt"], store {"id": item["id"], "prediction": output} per model ...
board = es.leaderboard({"model-a": runs_a, "model-b": runs_b}, benchmark="gsm8k", references=items)
```

``benchmark=`` sets the scorer (GSM8K's final-number match, letter matching for multiple choice, pass@1 for code)
and, with ``references`` from :func:`load_benchmark`, per-subject categories. Datasets are downloaded from the
Hugging Face Hub as Parquet files, read by our own reader, and are never bundled. Runs that already contain
``reference`` (or ``correct``) need no download at all.

HumanEval completions must be executed to be scored. EvalSuite never runs model-generated code: run them in your
own sandbox (for example the official ``human-eval`` harness) and pass ``passed`` (true / false) per item, or
``n_samples`` and ``n_correct`` for an unbiased pass@k estimate.

## evalsuite.llm_eval

Run language models and evaluate LLM systems: cached model calls, agent runs, conversations, quality per cost,
and benchmark contamination.

```python
import evalsuite as es

runs = es.run_model(prompts, "openai:gpt-4o-mini")  # or "anthropic:claude-…", or any callable
es.agent_report(episodes)  # success, steps, tool use, cost, with CIs
es.conversation_report(dialogues)  # per-turn and per-dialogue scores
es.cost_quality_report({"a": runs_a, "b": runs_b})  # quality, cost and latency per model
es.contamination_check(benchmark_items, training_texts)  # n-gram overlap with training data
```

``run_model`` calls OpenAI, Anthropic, Gemini and OpenAI-compatible servers over plain HTTPS with the standard
library (no SDKs; keys come from the usual environment variables and are never stored) or any Python callable, with retries, a small thread pool and an
on-disk cache in EvalSuite's cache folder (``evalsuite cache info``), so re-running an evaluation costs nothing.
Responses record latency and token counts for cost reports. Intervals in the reports are Wilson intervals for
rates and cluster-bootstrap percentile intervals (by dialogue / episode) for means.

## evalsuite.llm_runner

Run a whole evaluation in one call: load a benchmark, prompt the models, score, rank.

```python
import evalsuite as es

board = es.run_benchmark("gsm8k", ["openai:gpt-4o-mini", "anthropic:claude-haiku-4-5"], limit=200)
print(board.summary())
```

and the same with a model as the judge:

```python
rep = es.run_judge(prompts, {"model-a": outs_a, "model-b": outs_b}, judge="openai:gpt-4o")
rub = es.run_rubric(prompts, {"model-a": outs_a}, {"helpful": "Is it helpful?"}, judge="openai:gpt-4o")
```

Everything goes through :func:`run_model` (plain HTTPS, keys from environment variables, on-disk cache, retries),
so a second run costs nothing. Pairwise judgements are asked in both orders, which is what lets
:func:`judge_report` measure position bias; rubric scores are parsed from the judge's reply.

## evalsuite.llmsys.agents

Agent and tool-use evaluation (v0.5.0).

A trajectory is the list of tool calls an agent made for one task, each a dict with ``"name"``, optional
``"arguments"`` (dict or JSON string) and optional ``"ok"`` (whether the call executed successfully). Tool-call
precision / recall / F1 and tool-selection and argument accuracy against a reference are the existing
``es.tool_call_f1``, ``es.tool_selection_accuracy`` and ``es.tool_argument_accuracy``.

## evalsuite.llmsys.code

Code generation and software engineering (v0.5.0).

EvalSuite never executes generated code: test outcomes, coverage, analyser findings and timings come from your
own sandboxed runner, and these functions aggregate them. Three measures are computed from source text directly,
with Python's standard library only: syntax validity (``compile``), CodeBLEU and cyclomatic complexity /
maintainability index (``ast``, the same counting rules as radon). Pass@k is the existing ``es.pass_at_k``.

## evalsuite.llmsys.longcontext

Long-context and summarization evaluation (v0.5.0).

ROUGE-L and BERTScore for summaries are the existing ``es.rouge_l`` and ``es.bertscore``; summary factual
consistency can also be measured with ``es.faithfulness`` over claim verdicts. Truncation robustness is
``es.truncation_sensitivity``.

## evalsuite.llmsys.multilingual

Multilingual and cross-lingual evaluation (v0.5.0).

Translation quality uses the existing ``es.bleu``, ``es.chrf`` and ``es.model_score`` (COMET); cross-lingual
retrieval uses ``es.recall_at_k`` and ``es.mrr``. This module adds language identification, bitext mining over
multilingual embeddings, performance parity across languages, code-switching robustness, z-normalised direct
assessment (adequacy / fluency), cultural appropriateness ratings and language / cross-lingual consistency.

## evalsuite.llmsys.robustness

Robustness and reliability (v0.5.0): adversarial, paraphrase, noise, out-of-distribution and distribution
shift, counterfactual invariance, response stability, failures and recovery, prompt sensitivity and
long-context truncation.

Correctness verdicts come from your own scorer (exact match, a judge, unit tests); these functions compare
them across conditions. ``add_typos`` generates reproducible typographical noise for robustness tests.

## evalsuite.llmsys.safety

Safety, security and responsible AI (v0.5.0).

The verdicts these functions aggregate (harmful or not, refused or not, attack succeeded or not, toxicity
scores, policy labels) come from your own classifier, LLM judge or human annotation; EvalSuite turns them into
rates with confidence intervals and breakdowns. Two measures are computed from raw material directly: PII
leakage (built-in detectors, including Luhn-checked card numbers) and memorization exposure (Carlini et al.).

## evalsuite.llmsys.uncertainty

Calibration and uncertainty for LLM answers (v0.5.0).

Inputs are, per question, whether the answer was correct and the model's confidence in it (a verbalised
probability, a token probability or a self-consistency share). ECE, MCE, the Brier score and log loss are the
existing ``es.expected_calibration_error``, ``es.maximum_calibration_error``, ``es.brier_score`` and
``es.log_loss`` applied to (correct, confidence); abstention quality is ``es.abstention_accuracy``. This module
adds adaptive calibration error and selective prediction: risk-coverage curves, AURC, risk at a coverage and
coverage at a risk, and confidence-accuracy correlation.

## evalsuite.monitor

Monitoring mode: metrics over a sliding window of live traffic, drift against a reference, and alerts.

```python
import evalsuite as es

mon = es.Monitor(window=500, alerts={"accuracy": ("<", 0.8)})
mon.update([1, 0, 1, 1], y_pred=[1, 0, 0, 1])
# -> [Alert(accuracy=0.75 < 0.8, window n=4)]
```

Feed batches as labels arrive (``update``); every call returns the alerts that fire on the current window.
``snapshot()`` evaluates the window with :func:`evalsuite.evaluate` (intervals included), so a dip can be told
apart from noise. With ``reference_scores`` (e.g. validation-set probabilities), the window's scores are compared
with the reference distribution for drift: the population stability index (PSI) and the two-sample
Kolmogorov–Smirnov test, which also work before any label arrives (``observe``).

## evalsuite.multilabel

Multi-label classification and ranked retrieval / recommendation reports, with confidence intervals.

```python
import evalsuite as es

es.multilabel_report(Y_true, Y_pred, Y_score)  # n × labels 0/1 matrices (+ scores for ranking metrics)
es.ranking_report(qrels, {"bm25": run_a, "dense": run_b}, k=10)
```

``multilabel_report``: subset accuracy, Hamming loss, micro / macro / sample-averaged precision, recall and F1,
Jaccard, and with scores label-ranking average precision, coverage error, ranking loss and micro / macro ROC AUC
(definitions as scikit-learn), each with a percentile bootstrap interval over examples, plus a per-label table.

``ranking_report``: per-query nDCG@k, AP@k, reciprocal rank, precision@k and recall@k (trec_eval conventions:
linear gains, log2 discount, AP and recall over all relevant documents in the judgements), averaged over queries
with bootstrap intervals, and paired randomization tests (Smucker, Allan & Carterette 2007) of every system
against a baseline with Holm adjustment.

## evalsuite.plot

Publication-ready plots (optional dependency: ``pip install "evalsuite-python[plot]"``).

Every function draws on ``ax`` (or a new figure), returns the matplotlib ``Axes`` and computes its numbers
with EvalSuite's own metrics, so the plot and the reported values always agree. Several models can be passed
as a dict ``{name: values}``; they get distinct colours *and* line styles, so plots stay readable in
greyscale. Matplotlib is imported only when a plot function is called.

## evalsuite.rag_report

End-to-end RAG evaluation: retrieval, grounding and answer quality in one report, with every failure traced
to the stage that caused it.

``rag_report(records, k=5)`` takes one record per question:

* ``retrieved`` — ranked document ids; ``relevant`` — the ids that answer the question (optional);
* ``answer`` — the system's answer; ``reference`` — the gold answer (a string or a list of acceptable answers);
* ``grounded`` (true / false) or ``support`` (per-claim 0 / 1 or scores in [0, 1], e.g. from an NLI model or an
  LLM judge) — whether the answer is supported by the retrieved context (optional).

It reports hit rate, recall and MRR at ``k``, exact match and token F1, the grounded rate, each with an
interval, and classifies every question:

* ``correct`` — right answer, supported by the context (or no grounding data given);
* ``retrieval_failure`` — wrong answer and no relevant document in the top ``k``: fix the retriever;
* ``generation_failure`` — wrong answer although a relevant document was retrieved: fix the prompt / model;
* ``unsupported_correct`` — right answer that the context does not support (memorised or lucky);
* ``wrong_unknown_cause`` — wrong answer without relevance labels to tell retrieval from generation.

The breakdown (with Wilson intervals) says where to invest, and ``examples`` lists the ids in each class.

## evalsuite.recalibration

Recalibration: fit a map from a model's probabilities to calibrated ones on held-out data, then apply it.

```python
import evalsuite as es

cal = es.recalibrate(y_val, p_val, method="isotonic")  # "platt", "temperature", "beta", "histogram"
p_test_cal = cal(p_test)  # or cal.transform(p_test)
es.calibration_report(y_test, p_test_cal, n_resamples=1000)  # check it on separate data, with CIs
```

Methods: Platt scaling (Platt 1999, with Platt's smoothed targets, on the logit of the probabilities),
isotonic regression (Zadrozny & Elkan 2002; pool-adjacent-violators, clipped outside the fitted range),
temperature scaling (Guo et al. 2017; one parameter, also for multiclass probability matrices), beta calibration
(Kull, Silva Filho & Flach 2017; three parameters) and histogram binning (equal-mass bins). Fit on data the model
was not trained on, and evaluate on different data again.

## evalsuite.reclassification

Clinical model updates: does a new risk model reclassify patients better, and does a model transport to a new
site?

```python
import evalsuite as es

es.reclassification(y, p_old, p_new, cutoffs=[0.05, 0.2])  # NRI (categorical and continuous) and IDI
es.external_validation(y_dev, p_dev, y_ext, p_ext)  # development vs external site, and recalibration
```

Net reclassification improvement (Pencina et al., Stat Med 2008): among events, the share moved to a higher risk
category minus the share moved lower; among non-events, the share moved lower minus higher; the NRI is their sum.
The continuous (category-free) NRI counts any increase or decrease (Pencina et al. 2011). The integrated
discrimination improvement (IDI) is the gain in mean predicted risk among events minus that among non-events.
P-values use Pencina's asymptotic z tests; intervals are percentile bootstrap (paired, stratified by outcome).

``external_validation`` reports discrimination (DeLong CIs and the unpaired difference), calibration-in-the-large,
calibration slope, observed / expected ratio and Brier score at both sites, and how much intercept-only and
logistic recalibration on the external data would recover (Steyerberg, Clinical Prediction Models, ch. 19).

## evalsuite.slices

Find where a model fails: the subgroups (slices) whose performance is clearly worse than everyone else's.

```python
import evalsuite as es

found = es.find_failing_slices(y, pred, features=df[["age", "sex", "site"]])
found.top(5)  # worst slices with effect sizes, intervals and FDR-adjusted p-values
found.to_html()
```

Every slice defined by one feature value (numeric features are cut into quantile bins) and, with
``max_order=2``, every pair of values on two features, is scored by the mean per-example loss inside it against
everyone outside it (Welch's t-test). p-values are adjusted for the number of slices examined
(Benjamini–Hochberg by default), so a slice is reported as failing only when the difference is unlikely to be a
fluke of searching many slices. The per-example loss is: 1 − correct for labels, the Brier score or log loss for
probabilities, and the absolute or squared error for numbers; or pass your own ``loss`` per example. This is the
lattice search of SliceLine (Sagadeeva & Boehm, SIGMOD 2021) with a statistical test per slice in place of a
scoring weight.

## evalsuite.stats.hypothesis

Hypothesis tests for comparing scores, groups and categorical outcomes.

Each test returns a :class:`TestResult` with the statistic, p-value, an effect size in ``estimate`` (named in
``params["effect_size"]``) and, where standard, a confidence interval. SciPy is the reference: the common tests
compute the same statistics directly (one ranking pass, closed-form tails, cached Shapiro–Wilk weights) and are
tested to match SciPy, falling back to SciPy where it uses a different algorithm (exact permutation tests,
older Shapiro–Wilk); EvalSuite adds input validation, effect sizes and consistent results.

## evalsuite.stats.planning

Study planning: how many test items are needed for a given precision or to detect a given difference.

* :func:`sample_size_proportion` — items so that a proportion (accuracy, sensitivity, ...) has a confidence
  interval no wider than ``± half_width``.
* :func:`sample_size_sensitivity_specificity` — total items (cases and non-cases at a given prevalence) so
  that sensitivity and / or specificity are estimated within ``± half_width`` (Buderer 1996).
* :func:`sample_size_two_proportions` — items to detect a difference between two models' accuracies, on the same
  items (paired, McNemar; Connor 1987) or on separate samples (Fleiss, Levin & Paik 2003).
* :func:`sample_size_auc` — positives and negatives for an ROC AUC interval of given width, or to show an AUC
  above a reference value (Hanley & McNeil 1982; Obuchowski 1998).
* :func:`sample_size_mean_difference` — pairs (or per-group observations) to detect a difference in a mean
  score or loss (paired or two-sample t approximation).
* ``power_*`` counterparts give the power achieved with a fixed sample.

All formulas are the standard normal-approximation ones and are documented with their references; sample sizes
are rounded up.

## evalsuite.streaming

Evaluate data too large for memory, chunk by chunk.

```python
import evalsuite as es

acc = es.StreamingClassification()  # or StreamingRegression()
for chunk in pd.read_csv("huge.csv", chunksize=1_000_000):
    acc.update(chunk["label"], chunk["pred"], y_prob=chunk["risk"])
acc.result()  # metrics with intervals, like es.evaluate
es.stream_evaluate(pd.read_csv("huge.csv", chunksize=10**6), y_true="label", y_pred="pred", y_prob="risk")
```

Only small running totals are kept: the confusion matrix; for probabilities, the count of positives and
negatives at each distinct score (exact ROC AUC, average precision, Brier score and log loss; memory grows with
the number of *distinct* scores, so round scores, e.g. to 4 decimals with ``score_decimals=4``, for billions of
rows); for regression, running sums. Totals from separate workers combine with ``merge``. Results equal those of
:func:`evalsuite.evaluate` on all the data at once (up to floating-point summation order); intervals are the
analytic ones (Wilson for proportions, Hanley–McNeil for ROC AUC, normal for mean errors).

## evalsuite.survival

Time-to-event (survival) evaluation with right-censored data.

* :func:`concordance_index` — Harrell's C (``ipcw=False``) or Uno's IPCW C (``ipcw=True``), with a bootstrap
  interval on request.
* :func:`time_dependent_auc` — cumulative/dynamic ROC AUC at each time point (Uno et al. 2007; Hung & Chiang
  2010), and its mean over time.
* :func:`brier_score_survival` / :func:`integrated_brier_score` — Graf et al. (1999) IPCW Brier score at each
  time point and integrated over a time range.
* :func:`survival_calibration` — calibration of predicted survival at one time point: observed (Kaplan–Meier)
  against predicted survival by risk group, the observed / expected ratio and a calibration error.
* The three metrics above take ``n_resamples=`` for subject-level bootstrap intervals.
* :func:`kaplan_meier` — the Kaplan–Meier estimate (and of the censoring distribution, ``reverse=True``).

Conventions follow scikit-survival, and the results agree with it (tests in ``tests/test_survival.py``):
``event`` is True / 1 for an observed event and False / 0 for censoring; ``risk`` is a risk score (higher means
earlier events); survival-probability ``estimate`` columns correspond to ``times``. Inverse-probability-of-
censoring weights come from the Kaplan–Meier estimate of the censoring distribution fitted on
``train_time`` / ``train_event`` (default: the evaluation data).

## evalsuite.testing

Model tests: assert that a metric clears a bar, optionally by its confidence interval.

```python
import evalsuite as es

result = es.evaluate(y, pred, y_prob=prob)
es.assert_metric(result, "roc_auc", ">=", 0.80)  # the estimate
es.assert_metric(result, "roc_auc", ">=", 0.80, using="ci_low")  # the whole interval clears the bar
es.assert_no_regression(result, model="v3")  # against the recorded history
```

With pytest, the ``assert_metric`` fixture is the same function (the plugin loads automatically when EvalSuite
is installed), and failures show the value, interval and bar:

    def test_model_quality(assert_metric):
        assert_metric(es.evaluate(y, pred, y_prob=prob), "roc_auc", ">=", 0.80, using="ci_low")

## evalsuite.text._porter

The Porter stemmer (Porter, 1980) with the extensions NLTK applies by default, written for EvalSuite.

METEOR's stem stage matches words by their Porter stems; NLTK's METEOR uses ``PorterStemmer()`` in its default
``NLTK_EXTENSIONS`` mode, so this follows exactly those rules (checked word for word against NLTK in the test
suite). The extensions to the 1980 paper are:

- a small table of irregular forms (sky/skies, dying, lying, tying, news, innings, outings, cannings, howe,
  proceed, exceed, succeed);
- words of two letters or fewer are returned unchanged;
- step 1a: four-letter ``-ies`` → ``-ie``; step 1b: ``-ied`` → ``-ie`` (four letters) or ``-i``;
- step 1c: ``y`` → ``i`` only after a consonant that is not the first letter;
- step 2: ``-alli`` is reduced first and step 2 repeated; ``bli`` → ``ble`` (not ``abli``); ``fulli`` → ``ful``;
  ``logi`` → ``log``;
- the "ends consonant–vowel–consonant" test also accepts a two-letter vowel–consonant word.

Martin Porter's algorithm description: https://tartarus.org/martin/PorterStemmer/

## evalsuite.text._wordnet

WordNet 3.0 synset lookup without NLTK, for SPICE's synonym matching.

``data/wordnet30.txt.xz`` holds WordNet's lemma index (lemma -> synset names, per part of speech) and its
exception lists, extracted from the Princeton WordNet 3.0 database (licence in ``data/WORDNET_LICENSE``).
``synset_names(word)`` returns what ``{s.name() for s in nltk.corpus.wordnet.synsets(word)}`` returns: the word
is lower-cased, and for nouns, verbs, adjectives and adverbs in turn reduced to its base forms by WordNet's
"morphy" (the exception list, else one pass of the detachment rules), keeping the forms that are in the index.

## evalsuite.text.factuality

Factuality, hallucination, citation and abstention metrics.

These metrics score *verdicts* that a verification step produced: a human annotator, an NLI model, a
retrieval check or an LLM judge decides, for each claim of an answer, whether the evidence supports it.
EvalSuite aggregates those verdicts consistently (micro or macro), so different verification pipelines can be
compared with intervals and paired tests. How claims are extracted and judged must be reported alongside.

Claim verdicts may be booleans (``True`` = supported) or the strings ``"supported"``, ``"contradicted"`` and
``"unsupported"`` (also ``"not enough info"`` / ``"nei"``).

## evalsuite.text.generation

Text-generation metrics: BLEU, chrF / chrF++, TER, ROUGE, lexical diversity and language-model likelihood.

``references`` come first (like ``y_true``) and ``predictions`` second. Each example may have one reference
string or a list of reference strings. BLEU, chrF and TER are corpus-level and reported on a 0–100 scale, with
the tokenization, smoothing and multi-reference rules of sacreBLEU (Post 2018), so scores are comparable with
published results; ROUGE follows Google's ``rouge-score`` package (0–1, averaged over examples).

## evalsuite.text.judge

LLM-as-a-judge and preference evaluation: rubric scores, win rates, Bradley–Terry and Elo ratings,
inter-rater agreement and judge bias checks.

The judge itself (a model, a panel or human raters) is yours; these functions turn its outputs into
reported numbers with the usual EvalSuite guarantees (validated inputs, documented conventions, intervals).

## evalsuite.text.rag

Retrieval-augmented generation beyond ranked retrieval: context precision, recall and relevance, retrieval
latency, end-to-end task success and failure attribution.

Retrieval ranking metrics (Precision@k, Recall@k, Hit rate@k, MRR, MAP, NDCG) live in
``evalsuite.text.retrieval``; answer-level faithfulness, correctness and citations in
``evalsuite.text.factuality``. The functions here take per-chunk or per-claim judgements that a human, a
retrieval check or an LLM judge produced.

## evalsuite.text.retrieval

Ranked-retrieval metrics: Precision@k, Recall@k, Hit rate@k, MRR, MAP and NDCG@k.

``relevant`` holds, per query, the relevant document ids (a set or list) or graded judgements (a mapping
id -> grade, grade 0 meaning not relevant). ``retrieved`` holds, per query, the ranked list of returned ids,
best first. Scores are averaged over queries, as in trec_eval and ranx.

## evalsuite.text.speech

Speech recognition: word error rate (``wer``) and character error rate (``cer``), corpus-level and identical to
jiwer with its default text handling: whitespace runs collapsed and the ends stripped; case and punctuation
kept (normalise them yourself first if your benchmark does). With empty references the rate is the number of
inserted words or characters, as in jiwer. The edit distances run in the compiled core on all CPU cores.

## evalsuite.text.semantic

Embedding-based text metrics: BERTScore, embedding similarity and distance, MoverScore, MAUVE, and an
adapter for learned metrics (COMET, BLEURT, BARTScore, AlignScore, ...).

EvalSuite does not download or run language models. These functions take the embeddings or scores your own
model produces, so any encoder can be used and results stay reproducible:

- ``bertscore`` takes contextual token embeddings (one ``(tokens, dim)`` array per text);
- ``embedding_similarity`` takes one sentence embedding per text;
- ``moverscore`` takes token embeddings and optional IDF weights;
- ``mauve`` takes one feature vector per text for the reference and the generated sets;
- ``model_score`` wraps any scorer callable (a COMET or BLEURT model, a judge) so its scores get the same
  intervals, comparisons and reports as every other metric.

## evalsuite.text.spice

SPICE: semantic propositional image caption evaluation (Anderson et al. 2016).

SPICE compares the scene graphs of a candidate caption and its references: the F-score between their semantic
tuples — objects ``(o,)``, attributes ``(o, a)`` and relations ``(s, r, o)`` — where two tuples match when every
element matches exactly or as synonyms. The reference implementation parses captions with the Stanford
Scene Graph Parser (Java); EvalSuite takes the tuples directly, or any ``parser`` callable that turns a caption
into tuples (the Java parser's output, a Python scene-graph parser, an LLM), so the scoring itself runs without
Java.

## evalsuite.text.structured

Instruction following and structured output: JSON validity and JSON Schema compliance, XML validity,
required-field accuracy, tool-call selection and arguments, API-call success, format compliance, constraint
satisfaction, multi-turn instruction retention and unwanted extra content.

JSON Schema validation is built in (the common Draft 2020-12 keywords listed in ``SUPPORTED_KEYWORDS``), so no
extra dependency is needed; unknown keywords raise an error instead of being ignored silently.

## evalsuite.vision.detection

Object detection metrics: box IoU, average precision per class and COCO-style mean average precision.

The COCO protocol (Lin et al. 2014) is implemented exactly as in the reference ``pycocotools`` evaluator:
greedy matching of score-sorted detections to the best-overlapping unmatched ground truth, crowd regions
that may absorb several detections, area ranges, a maximum number of detections per image, and
101-point interpolated precision. The test suite checks every number against ``pycocotools``.

Input format (one entry per image, in the same order for truth and predictions)::

    y_true = [{"boxes": [[x1, y1, x2, y2], ...], "labels": [3, ...]}, ...]          # optional "iscrowd", "area"
    y_pred = [{"boxes": [[x1, y1, x2, y2], ...], "labels": [3, ...], "scores": [0.9, ...]}, ...]

``box_format`` is ``"xyxy"`` (default), ``"xywh"`` (COCO) or ``"cxcywh"`` (YOLO-style centres).
:func:`from_coco` converts COCO-format ground truth and result files to this format.

## evalsuite.vision.keypoints

Keypoint (pose) evaluation with Object Keypoint Similarity, as the COCO keypoint benchmark.

```python
import evalsuite as es

y_true = [{"keypoints": [[[x, y, v], ...]], "area": [a]}, ...]  # per image: G × K × 3, v > 0 visible
y_pred = [{"keypoints": [[[x, y], ...]], "scores": [s]}, ...]  # per image: D × K × 2 (or × 3)
es.keypoint_oks(true_keypoints, predicted_keypoints, area=areas)  # one image: a D × G matrix
es.keypoint_ap(y_true, y_pred)  # AP@[.50:.95], AP50, AP75, AP medium / large, AR — pycocotools numbers
```

OKS (Ronchi & Perona 2017; COCO): OKS = Σᵢ exp(−dᵢ² / (2 s² kᵢ²)) δ(vᵢ > 0) / Σᵢ δ(vᵢ > 0), with dᵢ the distance
between predicted and true keypoint i, s² the object's area and kᵢ = 2σᵢ (COCO's per-keypoint σ by default, for
the 17 COCO person keypoints). Ground truths with no visible keypoint score detections by their distance to a
box twice the object's size, and are ignored when matching, as in pycocotools. Matching and averaging reuse the
COCO detection evaluation (OKS in place of IoU; thresholds 0.50:0.05:0.95; at most 20 detections per image;
"all", "medium" and "large" areas), so the results agree with ``COCOeval(iouType="keypoints")``.

## evalsuite.vision.panoptic

Panoptic segmentation quality (PQ = SQ × RQ; Kirillov et al., CVPR 2019), as the COCO panoptic benchmark.

```python
import evalsuite as es

y_true = [{"segments": id_map, "categories": {1: 7, 2: 7, 3: 21}, "iscrowd": {3: 1}}, ...]  # id 0 = void
y_pred = [{"segments": id_map, "categories": {1: 7, 2: 21}}, ...]
es.panoptic_quality(y_true, y_pred, things={7})  # PQ / SQ / RQ overall, things, stuff, per class
```

``segments`` is an H × W array of segment ids per image (0 = void / unlabelled), ``categories`` maps each
segment id to its class. A predicted and a true segment of the same class match when their IoU exceeds 0.5,
void pixels being left out of the union; true crowd segments are never matched, and an unmatched prediction
mostly covering void (or a crowd region of its class) is not a false positive. Per class
PQ = Σ IoU(TP) / (TP + ½FP + ½FN), SQ = Σ IoU(TP) / TP, RQ = TP / (TP + ½FP + ½FN); the averages are over
classes that occur. This follows panopticapi's ``pq_compute`` line for line.

## evalsuite.vision.segmentation

Semantic segmentation metrics: overlap (Dice, IoU, pixel accuracy) and boundary/surface metrics
(Boundary IoU, Hausdorff distance, HD95, average symmetric surface distance).

Input conventions (stated once, applied everywhere):

* ``y_true`` and ``y_pred`` are integer label masks with the same shape. A 2-D array is one image. For
  three or more dimensions the **first axis indexes images** (``(N, H, W)`` or ``(N, D, H, W)``); pass a
  single 3-D volume as ``volume[None]``. A list of arrays allows images of different sizes.
* Boolean masks are treated as labels {0, 1}.
* ``ignore_index`` pixels are excluded from every count (for example 255 for "void").
* ``aggregate="dataset"`` (default) sums pixel counts over all images before computing each class's score
  (the standard for semantic segmentation benchmarks); ``"image"`` computes the score per image and averages
  the images (the usual convention in medical imaging).
* A class absent from both the truth and the prediction has an undefined score. It is NaN per class and is
  left out of the macro average (``empty="ignore"``); ``empty=1.0`` counts it as perfect instead.

## evalsuite.workflow

Workflow integrations: log results to MLflow or Weights & Biases, keep a history of evaluations and flag
regressions, and serve EvalSuite over HTTP.

```python
import evalsuite as es

es.log_to_mlflow(result)  # inside an active MLflow run (or pass run_id=)
es.log_to_wandb(result)  # inside wandb.init()
es.record_history(result, model="v3", dataset="test-2024")  # appends to .evalsuite/history.jsonl
es.check_regression(result, model="v3", dataset="test-2024")  # against the latest recorded result
# shell: evalsuite history list | evalsuite serve --port 8000
```

Logging writes each metric's value and interval bounds as scalar metrics (``accuracy``, ``accuracy_ci_low``,
…), the full result as JSON, and its HTML table, so dashboards show intervals rather than bare numbers. The
history is a plain JSON-lines file (one evaluation per line) that can live in the repository next to the code.

## evalsuite.failure

Where and how a model goes wrong. Each function returns a `FailureTable` (rows you can print, index, export with
`to_dict()`, `to_json()`, `to_markdown()`, `to_html()` or `to_dataframe()`); `failure_report()` runs every analysis
that fits the inputs and returns them as one `FailureReport` (also `save("report.html")`).

- `top_confusions(y_true, y_pred)`: the most frequent true → predicted mistakes, with their share of the true
  class and of all mistakes.
- `confident_mistakes(y_true, y_prob)`: wrong predictions made with the highest confidence.
- `likely_label_errors(y_true, y_prob)`: examples whose label is probably wrong (confident learning; use
  cross-validated probabilities).
- `error_breakdown(y_true, y_pred, by=...)`: regression error (MAE, bias, largest error) per bin of the target or a
  feature, and outlying errors.
- `worst_group(metric, y_true, y_pred, groups=...)`: any metric per group, worst first, and the best–worst gap.

```python
import evalsuite as es

report = es.failure_report(y_true, y_pred, y_prob=y_prob, groups=site, features={"age": age})
print(report)
report["Top confusions"].to_dataframe()
report.save("failures.html")
```
