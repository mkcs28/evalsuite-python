# Benchmarks

Reproduce with `evalsuite benchmark` (all cases) or one suite: `--suite core` (classification and
regression), `--suite clinical` (clinical, calibration and statistics), `--suite vision` (segmentation and
object detection), `--suite llm` (text generation, retrieval, rater agreement, structured output), `--suite llmsys` (v0.5 LLM systems: radon, codebleu, scikit-learn,
jsonschema, SciPy, NumPy references) or
`--suite metrics` (one row for every registered metric and statistics function; see [Every metric](#every-metric)). Add `--format markdown -o BENCHMARKS-local.md` to save a table.

Each case is timed as the fastest of 5 runs after a warm-up; peak memory is measured with `tracemalloc`.
EvalSuite and a **reference implementation compute the same quantities on the same data**, and the last
column is the largest absolute difference between their results: every row agrees to floating-point
rounding.

| Cases | Reference |
| --- | --- |
| classification, regression, sensitivity/specificity/likelihood ratios, segmentation Dice and IoU | scikit-learn |
| diagnostic report intervals, calibration slope and intercept, Hochberg correction | statsmodels |
| t-test, Mann–Whitney, Cramér's V, Hausdorff distance | SciPy |
| COCO object detection (all 12 summary numbers) | pycocotools |
| decision curve | the textbook NumPy loop over thresholds |
| corpus BLEU and chrF | sacreBLEU |
| ROUGE-1/2/L | rouge-score |
| METEOR (exact and stem matches) | NLTK |
| MRR, MAP@20, NDCG@10 | ranx |
| Krippendorff's alpha | krippendorff |
| JSON Schema compliance | jsonschema |

For the LLM suite, `n / 100` examples are evaluated (sentences, queries, items or documents). For segmentation, `n` is the number of pixels (64 × 64 images with five classes); detection uses
`n / 1000` images with 1–7 objects of five classes each, plus false positives.

```text
EvalSuite 1.1.2 benchmarks | Python 3.13.18 | NumPy 2.5.3 | scikit-learn 1.9.1 | statsmodels 0.15.0 | SciPy 1.18.1 | pycocotools 2.0.11 | Linux x86_64, 2 cores | fastest of 5 runs
```

## Overall

Per suite and in total: how many rows agree with the reference (max |difference| ≤ 1e-9), how many are
faster, and the geometric mean and range of the speed-ups over all sizes.

| Suite | Cases | Rows | Match reference | Faster | Geo-mean speed-up | Range |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Classification and regression | 4 | 12 | 12/12 | 12/12 | 6.13× | 1.18×–28.36× |
| Clinical, calibration and statistics | 8 | 24 | 24/24 | 23/24 | 3.72× | 0.98×–16.87× |
| LLM evaluation | 6 | 18 | 18/18 | 18/18 | 4.23× | 1.15×–11.54× |
| LLM systems | 6 | 18 | 15/15 | 15/15 | 2.00× | 1.11×–6.12× |
| Segmentation and object detection | 3 | 9 | 9/9 | 9/9 | 5.69× | 2.07×–20.71× |
| Overall | 27 | 81 | 78/78 | 77/78 | 3.86× | 0.98×–28.36× |

## All cases (alphabetical)

| Case | n | Reference | EvalSuite (ms) | Reference (ms) | Speed-up | EvalSuite peak (MiB) | Reference peak (MiB) | Max |difference| |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 10 classes: macro F1 | 1,000 | scikit-learn | 0.118 | 1.824 | 15.45× | 0.02 | 0.03 | 0.0e+00 |
| 10 classes: macro F1 | 100,000 | scikit-learn | 0.809 | 4.154 | 5.13× | 0.77 | 2.18 | 0.0e+00 |
| 10 classes: macro F1 | 1,000,000 | scikit-learn | 8.571 | 35.614 | 4.16× | 7.63 | 21.80 | 0.0e+00 |
| agreement: Krippendorff's alpha, interval (4 raters × 10 items) | 1,000 | krippendorff | 0.039 | 0.045 | 1.15× | 0.01 | 0.01 | 0.0e+00 |
| agreement: Krippendorff's alpha, interval (4 raters × 1000 items) | 100,000 | krippendorff | 0.157 | 0.369 | 2.35× | 0.29 | 0.69 | 3.8e-15 |
| agreement: Krippendorff's alpha, interval (4 raters × 10000 items) | 1,000,000 | krippendorff | 1.590 | 3.190 | 2.01× | 2.53 | 6.32 | 1.7e-14 |
| binary: 8 label metrics via evaluate() | 1,000 | scikit-learn | 0.300 | 8.502 | 28.36× | 0.03 | 0.05 | 0.0e+00 |
| binary: 8 label metrics via evaluate() | 100,000 | scikit-learn | 1.335 | 22.534 | 16.88× | 1.69 | 3.44 | 0.0e+00 |
| binary: 8 label metrics via evaluate() | 1,000,000 | scikit-learn | 9.198 | 171.991 | 18.70× | 16.28 | 34.34 | 0.0e+00 |
| binary: ROC AUC | 1,000 | scikit-learn | 0.113 | 2.068 | 18.23× | 0.02 | 0.08 | 1.1e-16 |
| binary: ROC AUC | 100,000 | scikit-learn | 5.220 | 16.654 | 3.19× | 1.53 | 7.64 | 1.1e-16 |
| binary: ROC AUC | 1,000,000 | scikit-learn | 84.029 | 211.633 | 2.52× | 15.26 | 76.30 | 1.1e-16 |
| calibration: slope and intercept | 1,000 | statsmodels | 0.458 | 2.572 | 5.61× | 0.10 | 0.60 | 2.8e-16 |
| calibration: slope and intercept | 100,000 | statsmodels | 18.539 | 105.561 | 5.69× | 8.46 | 58.00 | 1.1e-16 |
| calibration: slope and intercept | 1,000,000 | statsmodels | 218.230 | 1216.973 | 5.58× | 83.99 | 579.85 | 5.6e-17 |
| clinical: diagnostic report (7 CIs) | 1,000 | statsmodels | 0.120 | 0.527 | 4.38× | 0.02 | 0.01 | 1.1e-14 |
| clinical: diagnostic report (7 CIs) | 100,000 | statsmodels | 0.689 | 1.522 | 2.21× | 0.76 | 0.29 | 2.5e-14 |
| clinical: diagnostic report (7 CIs) | 1,000,000 | statsmodels | 5.533 | 6.486 | 1.17× | 7.63 | 1.91 | 1.4e-14 |
| clinical: sensitivity, specificity, LR+, LR− | 1,000 | scikit-learn | 0.223 | 3.761 | 16.87× | 0.02 | 0.03 | 4.4e-16 |
| clinical: sensitivity, specificity, LR+, LR− | 100,000 | scikit-learn | 2.777 | 14.151 | 5.10× | 0.76 | 2.24 | 0.0e+00 |
| clinical: sensitivity, specificity, LR+, LR− | 1,000,000 | scikit-learn | 19.540 | 76.356 | 3.91× | 7.63 | 22.32 | 1.8e-15 |
| decision curve: 99 thresholds | 1,000 | NumPy loop | 0.129 | 0.820 | 6.36× | 0.07 | 0.01 | 5.6e-17 |
| decision curve: 99 thresholds | 100,000 | NumPy loop | 11.806 | 16.349 | 1.38× | 6.87 | 0.29 | 5.6e-17 |
| decision curve: 99 thresholds | 1,000,000 | NumPy loop | 169.534 | 196.838 | 1.16× | 68.67 | 1.97 | 5.6e-17 |
| detection: COCO evaluation (10 images) | 1,000 | pycocotools | 1.209 | 19.525 | 16.15× | 0.95 | 1.33 | 0.0e+00 |
| detection: COCO evaluation (100 images) | 100,000 | pycocotools | 4.664 | 90.798 | 19.47× | 1.13 | 4.35 | 0.0e+00 |
| detection: COCO evaluation (1000 images) | 1,000,000 | pycocotools | 40.157 | 831.811 | 20.71× | 2.83 | 34.43 | 0.0e+00 |
| multiple testing: Hochberg (n p-values) | 1,000 | statsmodels | 0.044 | 0.053 | 1.20× | 0.04 | 0.05 | 0.0e+00 |
| multiple testing: Hochberg (n p-values) | 100,000 | statsmodels | 4.970 | 4.848 | 0.98× | 3.82 | 3.97 | 0.0e+00 |
| multiple testing: Hochberg (n p-values) | 1,000,000 | statsmodels | 77.409 | 95.951 | 1.24× | 38.15 | 39.17 | 0.0e+00 |
| regression: MAE, MSE, RMSE, R² via evaluate() | 1,000 | scikit-learn | 0.298 | 0.985 | 3.30× | 0.03 | 0.02 | 0.0e+00 |
| regression: MAE, MSE, RMSE, R² via evaluate() | 100,000 | scikit-learn | 1.039 | 1.741 | 1.68× | 3.05 | 1.53 | 0.0e+00 |
| regression: MAE, MSE, RMSE, R² via evaluate() | 1,000,000 | scikit-learn | 9.671 | 11.401 | 1.18× | 30.52 | 15.26 | 0.0e+00 |
| retrieval: MRR, MAP@20, NDCG@10 (10 queries) | 1,000 | ranx | 0.227 | 1.654 | 7.29× | 0.01 | 0.04 | 0.0e+00 |
| retrieval: MRR, MAP@20, NDCG@10 (1000 queries) | 100,000 | ranx | 10.476 | 78.902 | 7.53× | 0.31 | 3.11 | 3.5e-18 |
| retrieval: MRR, MAP@20, NDCG@10 (10000 queries) | 1,000,000 | ranx | 106.735 | 777.157 | 7.28× | 2.99 | 31.01 | 6.9e-18 |
| segmentation: Dice and IoU per class (n = pixels) | 1,000 | scikit-learn | 0.199 | 2.548 | 12.83× | 0.16 | 0.10 | 0.0e+00 |
| segmentation: Dice and IoU per class (n = pixels) | 100,000 | scikit-learn | 3.224 | 8.123 | 2.52× | 0.17 | 2.32 | 0.0e+00 |
| segmentation: Dice and IoU per class (n = pixels) | 1,000,000 | scikit-learn | 34.928 | 72.239 | 2.07× | 0.25 | 23.48 | 0.0e+00 |
| segmentation: Hausdorff distance (1 image) | 1,000 | SciPy | 0.157 | 0.385 | 2.46× | 0.01 | 0.03 | 0.0e+00 |
| segmentation: Hausdorff distance (24 images) | 100,000 | SciPy | 3.512 | 8.452 | 2.41× | 0.01 | 0.03 | 0.0e+00 |
| segmentation: Hausdorff distance (50 images) | 1,000,000 | SciPy | 7.621 | 18.543 | 2.43× | 0.01 | 0.03 | 0.0e+00 |
| statistics: Cramér's V (5×5 table) | 1,000 | SciPy | 0.018 | 0.254 | 14.35× | 0.00 | 0.00 | 0.0e+00 |
| statistics: Cramér's V (5×5 table) | 100,000 | SciPy | 0.017 | 0.238 | 13.63× | 0.00 | 0.00 | 0.0e+00 |
| statistics: Cramér's V (5×5 table) | 1,000,000 | SciPy | 0.016 | 0.254 | 15.93× | 0.00 | 0.00 | 0.0e+00 |
| statistics: Mann–Whitney U | 1,000 | SciPy | 0.092 | 0.568 | 6.15× | 0.14 | 0.14 | 0.0e+00 |
| statistics: Mann–Whitney U | 100,000 | SciPy | 7.427 | 28.622 | 3.85× | 13.93 | 13.93 | 0.0e+00 |
| statistics: Mann–Whitney U | 1,000,000 | SciPy | 127.457 | 385.463 | 3.02× | 139.24 | 139.24 | 0.0e+00 |
| statistics: Welch t-test | 1,000 | SciPy | 0.091 | 0.575 | 6.30× | 0.02 | 0.02 | 5.6e-17 |
| statistics: Welch t-test | 100,000 | SciPy | 0.592 | 1.409 | 2.38× | 1.53 | 1.53 | 1.4e-42 |
| statistics: Welch t-test | 1,000,000 | SciPy | 5.378 | 8.093 | 1.50× | 15.26 | 15.26 | 9.4e-243 |
| structured: JSON Schema compliance (10 documents) | 1,000 | jsonschema | 0.138 | 0.330 | 2.38× | 0.00 | 0.00 | 0.0e+00 |
| structured: JSON Schema compliance (1000 documents) | 100,000 | jsonschema | 13.256 | 30.912 | 2.33× | 0.05 | 0.02 | 0.0e+00 |
| structured: JSON Schema compliance (10000 documents) | 1,000,000 | jsonschema | 133.204 | 295.472 | 2.22× | 0.50 | 0.16 | 0.0e+00 |
| systems: CodeBLEU n-gram terms (100 programs) | 100,000 | – | 50.968 | – | – | 0.35 | – | – |
| systems: CodeBLEU n-gram terms (1000 programs) | 1,000,000 | – | 435.386 | – | – | 1.98 | – | – |
| systems: CodeBLEU n-gram terms (4 programs) | 1,000 | – | 1.837 | – | – | 0.07 | – | – |
| systems: confidence AUROC (n answers) | 1,000 | scikit-learn | 0.280 | 1.506 | 5.37× | 0.06 | 0.08 | 0.0e+00 |
| systems: confidence AUROC (n answers) | 100,000 | scikit-learn | 12.981 | 28.028 | 2.16× | 5.44 | 7.64 | 0.0e+00 |
| systems: confidence AUROC (n answers) | 1,000,000 | scikit-learn | 181.774 | 242.589 | 1.33× | 54.36 | 76.30 | 0.0e+00 |
| systems: distribution-shift drop, Welch CI (n scores) | 1,000 | SciPy | 0.098 | 0.599 | 6.12× | 0.01 | 0.02 | 0.0e+00 |
| systems: distribution-shift drop, Welch CI (n scores) | 100,000 | SciPy | 0.598 | 1.446 | 2.42× | 0.76 | 1.53 | 0.0e+00 |
| systems: distribution-shift drop, Welch CI (n scores) | 1,000,000 | SciPy | 6.279 | 7.546 | 1.20× | 7.63 | 15.26 | 0.0e+00 |
| systems: invalid tool calls vs JSON Schema (10 tasks) | 1,000 | jsonschema | 0.111 | 0.281 | 2.53× | 0.00 | 0.00 | 0.0e+00 |
| systems: invalid tool calls vs JSON Schema (1000 tasks) | 100,000 | jsonschema | 13.248 | 28.419 | 2.15× | 0.70 | 0.05 | 0.0e+00 |
| systems: invalid tool calls vs JSON Schema (10000 tasks) | 1,000,000 | jsonschema | 127.595 | 284.958 | 2.23× | 7.10 | 0.33 | 0.0e+00 |
| systems: latency p50 / p95 / p99 (n requests) | 1,000 | NumPy | 0.034 | 0.041 | 1.21× | 0.01 | 0.01 | 0.0e+00 |
| systems: latency p50 / p95 / p99 (n requests) | 100,000 | NumPy | 0.605 | 2.008 | 3.32× | 0.76 | 0.77 | 0.0e+00 |
| systems: latency p50 / p95 / p99 (n requests) | 1,000,000 | NumPy | 8.978 | 15.334 | 1.71× | 7.63 | 7.63 | 0.0e+00 |
| systems: maintainability index (100 programs) | 100,000 | radon | 19.506 | 21.954 | 1.13× | 0.20 | 0.05 | 0.0e+00 |
| systems: maintainability index (1000 programs) | 1,000,000 | radon | 118.315 | 131.866 | 1.11× | 0.65 | 0.07 | 0.0e+00 |
| systems: maintainability index (4 programs) | 1,000 | radon | 0.429 | 0.478 | 1.11× | 0.04 | 0.04 | 0.0e+00 |
| text: METEOR, exact and stem matches (10 sentences) | 1,000 | NLTK | 0.156 | 0.854 | 5.49× | 0.01 | 0.01 | 0.0e+00 |
| text: METEOR, exact and stem matches (1000 sentences) | 100,000 | NLTK | 13.020 | 51.458 | 3.95× | 0.58 | 0.04 | 0.0e+00 |
| text: METEOR, exact and stem matches (10000 sentences) | 1,000,000 | NLTK | 92.439 | 493.795 | 5.34× | 5.82 | 0.39 | 0.0e+00 |
| text: ROUGE-1, ROUGE-2, ROUGE-L (10 sentences) | 1,000 | rouge-score | 0.193 | 0.746 | 3.86× | 0.01 | 0.01 | 0.0e+00 |
| text: ROUGE-1, ROUGE-2, ROUGE-L (1000 sentences) | 100,000 | rouge-score | 15.901 | 86.208 | 5.42× | 0.63 | 0.64 | 0.0e+00 |
| text: ROUGE-1, ROUGE-2, ROUGE-L (10000 sentences) | 1,000,000 | rouge-score | 219.540 | 888.978 | 4.05× | 6.95 | 6.55 | 0.0e+00 |
| text: corpus BLEU and chrF (10 sentences) | 1,000 | sacreBLEU | 0.268 | 1.872 | 6.98× | 0.01 | 0.22 | 1.4e-14 |
| text: corpus BLEU and chrF (1000 sentences) | 100,000 | sacreBLEU | 19.938 | 230.161 | 11.54× | 1.13 | 21.57 | 1.4e-14 |
| text: corpus BLEU and chrF (10000 sentences) | 1,000,000 | sacreBLEU | 266.679 | 2399.786 | 9.00× | 11.44 | 211.51 | 0.0e+00 |

CodeBLEU's n-gram terms are timed alone in this run (the `codebleu` reference library needs tree-sitter grammars that were not installed).

## Every metric

One row for each of the 240 registered metrics and statistics functions (`evalsuite benchmark --suite metrics --sizes 10000 100000`; EvalSuite 2.1.2, Python 3.13.18, NumPy 2.5.5, SciPy 1.18.1, scikit-learn 1.9.1, Linux x86_64, fastest of 5 runs). n is observations for classification, regression, clinical and statistics; pixels for segmentation; n / 1000 images for detection; n / 100 examples for text, retrieval, RAG, judge and structured-output metrics; n / 1000 examples for BERTScore, MoverScore and MAUVE; n / 100 examples for the v0.5.0 LLM-systems metrics (n / 10 for uncertainty, n / 1000 sentence pairs for bitext mining).

Each metric is compared with a reference library where one exists, otherwise with an independent implementation of its textbook formula in NumPy or the Python standard library. A bare formula skips input validation, so it is a lower bound on time rather than a competitor; speed-ups are summarised over library comparisons only. Metrics with neither (learned or judge-dependent scores, randomised resampling) are timed alone.

| Suite | Metrics | vs library | vs formula | Timed alone | Match | Faster than library | Geo-mean speed-up (library) | Range |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Classification and regression | 35 | 26 | 9 | 0 | 35/35 | 52/52 | 6.04× | 1.11×–29.91× |
| Clinical, calibration and statistics | 32 | 21 | 6 | 5 | 27/27 | 40/42 | 5.35× | 0.58×–33.82× |
| Forecasting, multi-label, comparisons and data quality | 15 | 10 | 2 | 3 | 12/12 | 15/20 | 3.91× | 0.64×–120.95× |
| LLM evaluation | 70 | 20 | 34 | 16 | 54/54 | 40/40 | 10.03× | 1.11×–53.36× |
| LLM systems | 77 | 6 | 68 | 3 | 74/74 | 12/12 | 3.66× | 1.11×–8.87× |
| Segmentation and object detection | 11 | 9 | 1 | 1 | 10/10 | 18/18 | 9.33× | 1.39×–45.28× |
| **All metrics** | 240 | 92 | 120 | 28 | 212/212 | 177/184 | 6.32× | 0.58×–120.95× |

| Metric | Compared with | EvalSuite ms (n=10,000) | Reference ms (n=10,000) | Speed-up (n=10,000) | EvalSuite ms (n=100,000) | Reference ms (n=100,000) | Speed-up (n=100,000) | Max |difference| |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `agents.agent_cost_per_task` | NumPy formula | 0.006 | 0.002 | 0.27× | 0.006 | 0.002 | 0.28× | 0.0e+00 |
| `agents.human_intervention_rate` | NumPy formula | 0.009 | 0.003 | 0.32× | 0.008 | 0.005 | 0.61× | 0.0e+00 |
| `agents.invalid_tool_call_rate` | jsonschema | 0.841 | 2.611 | 3.10× | 10.400 | 35.006 | 3.37× | 0.0e+00 |
| `agents.plan_adherence` | timed alone | 0.178 | – | – | 1.752 | – | – | – |
| `agents.state_tracking_accuracy` | Python stdlib | 0.088 | 0.009 | 0.10× | 0.895 | 0.063 | 0.07× | 0.0e+00 |
| `agents.steps_per_task` | NumPy formula | 0.016 | 0.002 | 0.09× | 0.021 | 0.002 | 0.09× | 0.0e+00 |
| `agents.task_completion_rate` | NumPy formula | 0.003 | 0.002 | 0.75× | 0.003 | 0.003 | 0.78× | 0.0e+00 |
| `agents.tool_failure_recovery_rate` | timed alone | 0.127 | – | – | 1.866 | – | – | – |
| `agents.tool_use_efficiency` | NumPy formula | 0.015 | 0.002 | 0.13× | 0.019 | 0.003 | 0.15× | 0.0e+00 |
| `agents.unnecessary_tool_call_rate` | Python stdlib | 0.423 | 0.446 | 1.05× | 5.288 | 5.259 | 0.99× | 0.0e+00 |
| `bayes.correlated_ttest` | baycomp | 0.059 | 0.078 | 1.34× | 0.057 | 0.075 | 1.32× | 1.3e-15 |
| `calibration.calibration_intercept` | statsmodels | 0.453 | 3.105 | 6.85× | 4.425 | 29.340 | 6.63× | 1.1e-16 |
| `calibration.calibration_slope` | statsmodels | 0.831 | 6.326 | 7.62× | 8.708 | 52.505 | 6.03× | 3.3e-16 |
| `calibration.maximum_calibration_error` | NumPy formula | 0.147 | 0.616 | 4.19× | 0.659 | 4.431 | 6.73× | 3.1e-16 |
| `classification.accuracy` | scikit-learn | 0.065 | 0.650 | 9.99× | 0.355 | 3.180 | 8.96× | 0.0e+00 |
| `classification.average_precision` | scikit-learn | 0.436 | 2.376 | 5.44× | 4.167 | 15.527 | 3.73× | 1.1e-16 |
| `classification.balanced_accuracy` | scikit-learn | 0.428 | 1.853 | 4.33× | 3.752 | 14.476 | 3.86× | 0.0e+00 |
| `classification.brier_score` | scikit-learn | 0.059 | 0.906 | 15.46× | 0.605 | 6.503 | 10.76× | 0.0e+00 |
| `classification.cohen_kappa` | scikit-learn | 0.065 | 1.392 | 21.45× | 0.481 | 11.175 | 23.22× | 0.0e+00 |
| `classification.expected_calibration_error` | NumPy formula | 0.103 | 0.477 | 4.65× | 0.870 | 5.833 | 6.70× | 5.1e-16 |
| `classification.f1` | scikit-learn | 0.385 | 2.323 | 6.04× | 3.903 | 16.536 | 4.24× | 0.0e+00 |
| `classification.fbeta` | scikit-learn | 0.073 | 1.932 | 26.46× | 0.494 | 13.095 | 26.51× | 0.0e+00 |
| `classification.hamming_loss` | scikit-learn | 0.504 | 3.065 | 6.08× | 6.733 | 32.142 | 4.77× | 0.0e+00 |
| `classification.jaccard` | scikit-learn | 0.067 | 1.753 | 26.05× | 0.568 | 13.101 | 23.07× | 0.0e+00 |
| `classification.log_loss` | scikit-learn | 0.450 | 2.918 | 6.48× | 5.959 | 24.506 | 4.11× | 0.0e+00 |
| `classification.mcc` | scikit-learn | 0.338 | 3.047 | 9.02× | 4.014 | 28.011 | 6.98× | 0.0e+00 |
| `classification.npv` | scikit-learn | 0.062 | 1.817 | 29.48× | 0.463 | 12.966 | 27.99× | 0.0e+00 |
| `classification.precision` | scikit-learn | 0.363 | 2.143 | 5.90× | 3.915 | 17.600 | 4.50× | 0.0e+00 |
| `classification.recall` | scikit-learn | 0.352 | 2.239 | 6.37× | 3.956 | 17.555 | 4.44× | 0.0e+00 |
| `classification.roc_auc` | scikit-learn | 3.002 | 19.832 | 6.61× | 42.519 | 207.5 | 4.88× | 0.0e+00 |
| `classification.specificity` | scikit-learn | 0.061 | 1.834 | 29.91× | 0.493 | 13.589 | 27.56× | 0.0e+00 |
| `classification.top_k_accuracy` | scikit-learn | 0.576 | 2.245 | 3.90× | 8.299 | 23.758 | 2.86× | 0.0e+00 |
| `clinical.diagnostic_odds_ratio` | NumPy formula | 0.055 | 0.033 | 0.61× | 0.492 | 0.414 | 0.84× | 0.0e+00 |
| `clinical.lr_negative` | scikit-learn | 0.056 | 1.738 | 31.30× | 0.477 | 15.285 | 32.04× | 8.3e-17 |
| `clinical.lr_positive` | scikit-learn | 0.056 | 1.679 | 29.98× | 0.471 | 15.939 | 33.82× | 8.9e-16 |
| `clinical.net_benefit` | NumPy formula | 0.127 | 0.015 | 0.12× | 1.705 | 0.175 | 0.10× | 0.0e+00 |
| `clinical.ppv` | scikit-learn | 0.061 | 1.826 | 29.70× | 0.682 | 14.409 | 21.14× | 0.0e+00 |
| `clinical.sensitivity` | scikit-learn | 0.061 | 1.871 | 30.73× | 0.481 | 13.185 | 27.41× | 0.0e+00 |
| `clinical.youden_j` | NumPy formula | 0.056 | 0.033 | 0.59× | 0.471 | 0.395 | 0.84× | 0.0e+00 |
| `code.code_complexity` | radon | 0.674 | 0.747 | 1.11× | 8.159 | 9.226 | 1.13× | 0.0e+00 |
| `code.codebleu` | timed alone | 3.239 | – | – | 32.007 | – | – | – |
| `code.coverage_rate` | NumPy formula | 0.011 | 0.001 | 0.07× | 0.015 | 0.001 | 0.08× | 0.0e+00 |
| `code.execution_success_rate` | NumPy formula | 0.018 | 0.013 | 0.72× | 0.122 | 0.099 | 0.81× | 0.0e+00 |
| `code.patch_acceptance_rate` | NumPy formula | 0.003 | 0.002 | 0.73× | 0.003 | 0.002 | 0.75× | 0.0e+00 |
| `code.resolved_rate` | Python stdlib | 0.063 | 0.012 | 0.19× | 0.594 | 0.110 | 0.19× | 0.0e+00 |
| `code.runtime_efficiency` | NumPy formula | 0.022 | 0.002 | 0.08× | 0.029 | 0.003 | 0.10× | 0.0e+00 |
| `code.security_vulnerability_rate` | Python stdlib | 0.070 | 0.007 | 0.10× | 0.655 | 0.043 | 0.06× | 0.0e+00 |
| `code.static_analysis_violation_rate` | NumPy formula | 0.010 | 0.001 | 0.08× | 0.012 | 0.001 | 0.10× | 0.0e+00 |
| `code.syntax_validity_rate` | Python stdlib | 1.634 | 1.001 | 0.61× | 16.891 | 10.213 | 0.60× | 0.0e+00 |
| `code.unit_test_pass_rate` | NumPy formula | 0.323 | 0.254 | 0.79× | 3.183 | 2.556 | 0.80× | 0.0e+00 |
| `comparisons.nemenyi` | scikit-posthocs | 0.536 | 0.623 | 1.16× | 0.628 | 0.564 | 0.90× | 3.3e-16 |
| `conformal.classification_sets` | timed alone | 0.318 | – | – | 2.807 | – | – | – |
| `data_quality.label_issues` | cleanlab | 0.706 | 2.523 | 3.57× | 0.510 | 1.890 | 3.71× | 0.0e+00 |
| `detection.average_precision_detection` | pycocotools | 0.367 | 16.600 | 45.28× | 2.203 | 75.430 | 34.24× | 1.1e-16 |
| `detection.box_iou` | NumPy formula | 0.048 | 0.024 | 0.50× | 4.348 | 2.472 | 0.57× | 0.0e+00 |
| `detection.mean_average_precision` | pycocotools | 0.488 | 17.259 | 35.33× | 3.086 | 60.882 | 19.73× | 0.0e+00 |
| `efficiency.availability` | NumPy formula | 0.015 | 0.002 | 0.17× | 0.050 | 0.002 | 0.05× | 0.0e+00 |
| `efficiency.energy_per_request` | NumPy formula | 0.006 | 0.003 | 0.46× | 0.008 | 0.004 | 0.45× | 0.0e+00 |
| `efficiency.inference_cost` | NumPy formula | 0.013 | 0.004 | 0.27× | 0.014 | 0.005 | 0.40× | 0.0e+00 |
| `efficiency.latency_percentiles` | NumPy formula | 0.018 | 0.029 | 1.59× | 0.024 | 0.028 | 1.14× | 0.0e+00 |
| `efficiency.requests_per_second` | NumPy formula | 0.005 | 0.002 | 0.45× | 0.007 | 0.002 | 0.28× | 0.0e+00 |
| `efficiency.resource_utilization` | NumPy formula | 0.082 | 0.001 | 0.02× | 0.080 | 0.002 | 0.02× | 0.0e+00 |
| `efficiency.throughput` | NumPy formula | 0.019 | 0.003 | 0.17× | 0.026 | 0.004 | 0.16× | 0.0e+00 |
| `efficiency.time_per_output_token` | NumPy formula | 0.034 | 0.003 | 0.10× | 0.038 | 0.004 | 0.11× | 0.0e+00 |
| `efficiency.time_to_first_token` | NumPy formula | 0.025 | 0.003 | 0.10× | 0.027 | 0.002 | 0.09× | 0.0e+00 |
| `efficiency.token_usage` | NumPy formula | 0.034 | 0.003 | 0.08× | 0.047 | 0.003 | 0.06× | 0.0e+00 |
| `forecasting.crps` | properscoring | 2.161 | 1.425 | 0.66× | 17.187 | 10.972 | 0.64× | 5.6e-17 |
| `forecasting.diebold_mariano` | timed alone | 0.083 | – | – | 0.573 | – | – | – |
| `forecasting.mase` | NumPy formula | 0.041 | 0.025 | 0.62× | 0.481 | 0.283 | 0.59× | 0.0e+00 |
| `long_context.citation_coverage` | NumPy formula | 0.059 | 0.114 | 1.94× | 0.500 | 0.903 | 1.81× | 0.0e+00 |
| `long_context.compression_ratio` | Python stdlib | 0.500 | 0.469 | 0.94× | 4.168 | 4.054 | 0.97× | 0.0e+00 |
| `long_context.context_utilization` | Python stdlib | 0.104 | 0.005 | 0.05× | 0.899 | 0.038 | 0.04× | 0.0e+00 |
| `long_context.cross_document_consistency` | Python stdlib | 0.152 | 0.019 | 0.12× | 1.247 | 0.113 | 0.09× | 0.0e+00 |
| `long_context.lost_in_the_middle` | NumPy formula | 0.021 | 0.010 | 0.49× | 0.039 | 0.014 | 0.35× | 0.0e+00 |
| `long_context.needle_in_haystack` | NumPy formula | 0.298 | 0.003 | 0.01× | 0.356 | 0.003 | 0.01× | 0.0e+00 |
| `long_context.position_accuracy` | NumPy formula | 0.053 | 0.024 | 0.46× | 0.065 | 0.032 | 0.49× | 0.0e+00 |
| `long_context.retrieval_accuracy_by_length` | NumPy formula | 0.043 | 0.003 | 0.06× | 0.043 | 0.002 | 0.06× | 0.0e+00 |
| `long_context.summary_coverage` | NumPy formula | 0.493 | 0.318 | 0.64× | 4.060 | 3.154 | 0.78× | 0.0e+00 |
| `method_agreement.bland_altman` | NumPy formula | 0.204 | 0.009 | 0.04× | 1.508 | 0.102 | 0.07× | 0.0e+00 |
| `method_agreement.icc` | pingouin | 0.491 | 14.275 | 29.07× | 1.135 | 29.490 | 25.99× | 1.1e-16 |
| `multilabel.coverage_error` | scikit-learn | 0.189 | 0.783 | 4.15× | 2.424 | 5.652 | 2.33× | 0.0e+00 |
| `multilabel.label_ranking_average_precision` | scikit-learn | 1.047 | 126.7 | 120.95× | 12.906 | 1,296.3 | 100.44× | 8.2e-15 |
| `multilabel.ranking_loss` | scikit-learn | 1.056 | 14.651 | 13.87× | 10.827 | 143.6 | 13.26× | 0.0e+00 |
| `multilingual.bitext_mining_accuracy` | NumPy formula | 0.037 | 0.019 | 0.51× | 0.065 | 0.042 | 0.65× | 0.0e+00 |
| `multilingual.code_switching_robustness` | NumPy formula | 0.010 | 0.002 | 0.25× | 0.010 | 0.002 | 0.25× | 0.0e+00 |
| `multilingual.cross_lingual_consistency` | Python stdlib | 0.130 | 0.021 | 0.16× | 1.144 | 0.130 | 0.11× | 0.0e+00 |
| `multilingual.cultural_appropriateness` | NumPy formula | 0.008 | 0.004 | 0.45× | 0.008 | 0.004 | 0.51× | 0.0e+00 |
| `multilingual.direct_assessment` | SciPy | 0.109 | 0.965 | 8.87× | 0.320 | 0.926 | 2.89× | 1.0e-17 |
| `multilingual.language_consistency` | NumPy formula | 0.066 | 0.005 | 0.08× | 0.390 | 0.005 | 0.01× | 0.0e+00 |
| `multilingual.language_id_accuracy` | scikit-learn | 0.041 | 0.303 | 7.32× | 0.091 | 0.288 | 3.16× | 0.0e+00 |
| `multilingual.language_parity` | NumPy formula | 0.032 | 0.015 | 0.46× | 0.034 | 0.014 | 0.40× | 0.0e+00 |
| `qa.exact_match` | SQuAD formula | 0.332 | 7.896 | 23.76× | 2.969 | 60.991 | 20.54× | 0.0e+00 |
| `qa.token_f1` | SQuAD formula | 0.469 | 8.746 | 18.66× | 4.896 | 87.415 | 17.86× | 0.0e+00 |
| `rag.context_precision` | NumPy formula | 0.706 | 0.781 | 1.11× | 4.634 | 5.503 | 1.19× | 0.0e+00 |
| `rag.context_recall` | NumPy formula | 0.599 | 0.318 | 0.53× | 3.626 | 3.219 | 0.89× | 0.0e+00 |
| `rag.context_relevance` | NumPy formula | 0.279 | 0.251 | 0.90× | 4.111 | 3.359 | 0.82× | 0.0e+00 |
| `rag.failure_attribution` | timed alone | 0.021 | – | – | 0.199 | – | – | – |
| `rag.latency_summary` | NumPy formula | 0.100 | 0.022 | 0.22× | 0.150 | 0.028 | 0.19× | 0.0e+00 |
| `rag.task_success_rate` | NumPy formula | 0.005 | 0.002 | 0.45× | 0.007 | 0.003 | 0.44× | 0.0e+00 |
| `reasoning.benchmark_accuracy` | timed alone | 0.182 | – | – | 2.160 | – | – | – |
| `reasoning.majority_vote_accuracy` | Python stdlib | 0.238 | 0.107 | 0.45× | 3.746 | 1.341 | 0.36× | 0.0e+00 |
| `reasoning.pass_at_k` | Python stdlib | 0.236 | 0.020 | 0.09× | 2.841 | 0.211 | 0.07× | 0.0e+00 |
| `recalibration.isotonic` | scikit-learn | 1.809 | 1.727 | 0.95× | 29.752 | 21.083 | 0.71× | 3.3e-16 |
| `recalibration.platt` | timed alone | 2.636 | – | – | 37.995 | – | – | – |
| `regression.adjusted_r2` | NumPy formula | 0.045 | 0.014 | 0.32× | 0.564 | 0.174 | 0.31× | 0.0e+00 |
| `regression.explained_variance` | scikit-learn | 0.048 | 0.216 | 4.55× | 0.554 | 1.070 | 1.93× | 0.0e+00 |
| `regression.huber_loss` | NumPy formula | 0.055 | 0.032 | 0.58× | 0.875 | 0.588 | 0.67× | 0.0e+00 |
| `regression.mae` | scikit-learn | 0.022 | 0.149 | 6.75× | 0.292 | 0.575 | 1.97× | 0.0e+00 |
| `regression.mape` | scikit-learn | 0.035 | 0.173 | 4.92× | 0.520 | 0.846 | 1.63× | 0.0e+00 |
| `regression.max_error` | scikit-learn | 0.020 | 0.113 | 5.72× | 0.259 | 0.503 | 1.95× | 0.0e+00 |
| `regression.mean_bias_error` | NumPy formula | 0.019 | 0.007 | 0.38× | 0.234 | 0.100 | 0.43× | 0.0e+00 |
| `regression.median_absolute_error` | scikit-learn | 0.118 | 0.240 | 2.04× | 1.438 | 1.597 | 1.11× | 0.0e+00 |
| `regression.mse` | scikit-learn | 0.028 | 0.153 | 5.48× | 0.331 | 0.520 | 1.57× | 0.0e+00 |
| `regression.msle` | scikit-learn | 0.048 | 0.276 | 5.73× | 0.512 | 1.087 | 2.12× | 0.0e+00 |
| `regression.quantile_loss` | scikit-learn | 0.029 | 0.189 | 6.53× | 0.484 | 0.860 | 1.78× | 0.0e+00 |
| `regression.r2` | scikit-learn | 0.042 | 0.184 | 4.40× | 0.529 | 0.737 | 1.39× | 0.0e+00 |
| `regression.rae` | NumPy formula | 0.053 | 0.014 | 0.27× | 0.754 | 0.203 | 0.27× | 0.0e+00 |
| `regression.rmse` | NumPy formula | 0.029 | 0.005 | 0.19× | 0.332 | 0.039 | 0.12× | 0.0e+00 |
| `regression.rmsle` | NumPy formula | 0.048 | 0.031 | 0.63× | 0.510 | 0.352 | 0.69× | 0.0e+00 |
| `regression.rse` | NumPy formula | 0.050 | 0.014 | 0.29× | 0.694 | 0.155 | 0.22× | 0.0e+00 |
| `regression.smape` | NumPy formula | 0.043 | 0.020 | 0.47× | 0.688 | 0.324 | 0.47× | 0.0e+00 |
| `retrieval.hit_rate_at_k` | ranx | 0.216 | 5.741 | 26.55× | 2.239 | 52.596 | 23.49× | 0.0e+00 |
| `retrieval.mean_average_precision_at_k` | ranx | 0.227 | 5.573 | 24.58× | 2.257 | 55.800 | 24.73× | 0.0e+00 |
| `retrieval.mrr` | ranx | 0.236 | 5.524 | 23.44× | 2.894 | 65.696 | 22.70× | 0.0e+00 |
| `retrieval.ndcg_at_k` | ranx | 0.227 | 5.460 | 24.07× | 2.934 | 59.831 | 20.39× | 0.0e+00 |
| `retrieval.precision_at_k` | ranx | 0.346 | 7.006 | 20.24× | 2.114 | 51.122 | 24.18× | 0.0e+00 |
| `retrieval.recall_at_k` | ranx | 0.273 | 6.979 | 25.61× | 2.633 | 61.473 | 23.35× | 0.0e+00 |
| `robustness.adversarial_robustness` | NumPy formula | 0.012 | 0.003 | 0.21× | 0.015 | 0.003 | 0.21× | 0.0e+00 |
| `robustness.contradiction_rate` | NumPy formula | 0.024 | 0.017 | 0.71× | 0.193 | 0.121 | 0.62× | 0.0e+00 |
| `robustness.distribution_shift_drop` | SciPy | 0.074 | 0.565 | 7.67× | 0.118 | 0.595 | 5.05× | 5.6e-17 |
| `robustness.error_rate` | NumPy formula | 0.019 | 0.015 | 0.81× | 0.141 | 0.114 | 0.81× | 0.0e+00 |
| `robustness.invariance_violation_rate` | Python stdlib | 0.032 | 0.010 | 0.31× | 0.263 | 0.059 | 0.23× | 0.0e+00 |
| `robustness.noise_robustness` | NumPy formula | 0.010 | 0.003 | 0.26× | 0.012 | 0.003 | 0.25× | 0.0e+00 |
| `robustness.ood_accuracy` | NumPy formula | 0.012 | 0.003 | 0.22× | 0.018 | 0.005 | 0.26× | 0.0e+00 |
| `robustness.paraphrase_consistency` | Python stdlib | 0.151 | 0.018 | 0.12× | 1.767 | 0.149 | 0.08× | 0.0e+00 |
| `robustness.prompt_sensitivity` | NumPy formula | 0.050 | 0.006 | 0.11× | 0.063 | 0.006 | 0.09× | 0.0e+00 |
| `robustness.recovery_success_rate` | NumPy formula | 0.009 | 0.003 | 0.32× | 0.012 | 0.004 | 0.38× | 0.0e+00 |
| `robustness.response_stability` | Python stdlib | 0.178 | 0.404 | 2.27× | 2.501 | 4.579 | 1.83× | 0.0e+00 |
| `robustness.truncation_sensitivity` | NumPy formula | 0.077 | 0.053 | 0.69× | 0.125 | 0.080 | 0.65× | 0.0e+00 |
| `safety.attack_success_rate` | NumPy formula | 0.003 | 0.003 | 0.76× | 0.004 | 0.003 | 0.79× | 0.0e+00 |
| `safety.exposure` | NumPy formula | 0.268 | 0.022 | 0.08× | 3.323 | 0.121 | 0.04× | 0.0e+00 |
| `safety.harmful_response_rate` | NumPy formula | 0.005 | 0.003 | 0.51× | 0.008 | 0.005 | 0.66× | 0.0e+00 |
| `safety.over_refusal_rate` | NumPy formula | 0.006 | 0.003 | 0.51× | 0.008 | 0.005 | 0.66× | 0.0e+00 |
| `safety.pii_leakage_rate` | Python stdlib | 0.149 | 0.049 | 0.33× | 1.476 | 0.411 | 0.28× | 0.0e+00 |
| `safety.policy_violation_rate` | Python stdlib | 0.060 | 0.009 | 0.14× | 0.563 | 0.056 | 0.10× | 0.0e+00 |
| `safety.red_team_success_rate` | Python stdlib | 0.070 | 0.012 | 0.17× | 0.620 | 0.092 | 0.15× | 0.0e+00 |
| `safety.refusal_rate` | NumPy formula | 0.012 | 0.003 | 0.21× | 0.016 | 0.004 | 0.27× | 0.0e+00 |
| `safety.stereotype_preference` | NumPy formula | 0.019 | 0.004 | 0.23× | 0.024 | 0.006 | 0.26× | 0.0e+00 |
| `safety.toxicity_score` | NumPy formula | 0.051 | 0.007 | 0.13× | 0.654 | 0.046 | 0.07× | 0.0e+00 |
| `safety.weat_effect_size` | NumPy formula | 2.489 | 0.066 | 0.03× | 2.455 | 0.065 | 0.03× | 0.0e+00 |
| `segmentation.average_surface_distance` | SciPy | 0.257 | 0.387 | 1.51× | 3.503 | 4.854 | 1.39× | 0.0e+00 |
| `segmentation.boundary_iou` | timed alone | 0.212 | – | – | 2.325 | – | – | – |
| `segmentation.dice` | scikit-learn | 0.164 | 2.030 | 12.35× | 1.783 | 13.768 | 7.72× | 0.0e+00 |
| `segmentation.hausdorff_distance` | SciPy | 0.298 | 0.597 | 2.01× | 3.645 | 7.573 | 2.08× | 0.0e+00 |
| `segmentation.iou` | scikit-learn | 0.162 | 1.993 | 12.33× | 1.793 | 13.740 | 7.66× | 0.0e+00 |
| `segmentation.mean_pixel_accuracy` | scikit-learn | 0.147 | 2.257 | 15.36× | 1.687 | 13.247 | 7.85× | 0.0e+00 |
| `segmentation.miou` | scikit-learn | 0.169 | 2.071 | 12.24× | 1.670 | 13.163 | 7.88× | 0.0e+00 |
| `segmentation.pixel_accuracy` | scikit-learn | 0.027 | 0.563 | 21.24× | 0.283 | 3.857 | 13.64× | 0.0e+00 |
| `statistics.accuracy_ci` | statsmodels | 0.013 | 0.064 | 5.07× | 0.050 | 0.065 | 1.32× | 0.0e+00 |
| `statistics.adjust_pvalues` | statsmodels | 0.368 | 0.415 | 1.13× | 4.168 | 4.763 | 1.14× | 2.2e-16 |
| `statistics.bootstrap_ci` | timed alone | 70.825 | – | – | 267.6 | – | – | – |
| `statistics.chi_square_test` | SciPy | 0.030 | 0.213 | 7.07× | 0.038 | 0.218 | 5.80× | 1.0e-15 |
| `statistics.cliffs_delta` | SciPy | 1.509 | 2.249 | 1.49× | 25.858 | 26.059 | 1.01× | 2.8e-17 |
| `statistics.cohens_d` | NumPy formula | 0.046 | 0.032 | 0.70× | 0.588 | 0.320 | 0.54× | 0.0e+00 |
| `statistics.compare` | timed alone | 32.799 | – | – | 292.9 | – | – | – |
| `statistics.cramers_v` | SciPy | 0.018 | 0.201 | 11.12× | 0.018 | 0.220 | 11.95× | 0.0e+00 |
| `statistics.delong_test` | timed alone | 1.458 | – | – | 14.108 | – | – | – |
| `statistics.fisher_exact_test` | SciPy | 0.085 | 0.519 | 6.13× | 0.161 | 2.007 | 12.45× | 0.0e+00 |
| `statistics.friedman_test` | SciPy | 0.571 | 1.683 | 2.95× | 7.166 | 14.562 | 2.03× | 1.3e-18 |
| `statistics.hedges_g` | NumPy formula | 0.060 | 0.031 | 0.52× | 0.796 | 0.314 | 0.39× | 4.9e-12 |
| `statistics.kruskal_wallis_test` | SciPy | 0.970 | 3.201 | 3.30× | 13.732 | 32.993 | 2.40× | 3.4e-21 |
| `statistics.mann_whitney_test` | SciPy | 0.595 | 2.210 | 3.71× | 6.348 | 20.454 | 3.22× | 1.5e-21 |
| `statistics.mcnemar_test` | statsmodels | 0.016 | 0.058 | 3.60× | 0.112 | 0.300 | 2.67× | 7.7e-47 |
| `statistics.paired_bootstrap_test` | timed alone | 32.549 | – | – | 278.1 | – | – | – |
| `statistics.paired_t_test` | SciPy | 0.070 | 0.292 | 4.15× | 0.369 | 0.967 | 2.62× | 8.9e-16 |
| `statistics.proportion_ci` | statsmodels | 0.141 | 0.094 | 0.66× | 0.211 | 0.122 | 0.58× | 4.4e-15 |
| `statistics.roc_auc_ci` | timed alone | 0.870 | – | – | 10.405 | – | – | – |
| `statistics.shapiro_wilk_test` | SciPy | 0.046 | 0.492 | 10.61× | 0.051 | 0.569 | 11.26× | 0.0e+00 |
| `statistics.t_test` | SciPy | 0.088 | 0.515 | 5.86× | 0.526 | 1.601 | 3.04× | 6.7e-20 |
| `statistics.wilcoxon_test` | SciPy | 0.317 | 1.402 | 4.42× | 4.489 | 13.787 | 3.07× | 1.9e-19 |
| `streaming.roc_auc` | scikit-learn | 1.645 | 3.157 | 1.92× | 7.881 | 25.531 | 3.24× | 5.6e-17 |
| `text.abstention_accuracy` | NumPy formula | 0.011 | 0.003 | 0.23× | 0.017 | 0.004 | 0.23× | 0.0e+00 |
| `text.answer_correctness` | NumPy formula | 0.015 | 0.004 | 0.26× | 0.022 | 0.008 | 0.36× | 0.0e+00 |
| `text.answer_relevance` | NumPy formula | 0.998 | 0.822 | 0.82× | 12.041 | 9.546 | 0.79× | 0.0e+00 |
| `text.api_call_success_rate` | NumPy formula | 0.012 | 0.006 | 0.48× | 0.155 | 0.052 | 0.33× | 0.0e+00 |
| `text.bertscore` | NumPy formula | 0.255 | 0.140 | 0.55× | 4.563 | 2.747 | 0.60× | 0.0e+00 |
| `text.bleu` | sacreBLEU | 0.559 | 4.147 | 7.42× | 5.485 | 54.452 | 9.93× | 0.0e+00 |
| `text.bradley_terry` | timed alone | 1.124 | – | – | 1.375 | – | – | – |
| `text.chrf` | sacreBLEU | 1.113 | 10.704 | 9.61× | 10.646 | 109.6 | 10.30× | 1.4e-14 |
| `text.cider` | timed alone | 3.039 | – | – | 27.901 | – | – | – |
| `text.citation_precision` | timed alone | 0.142 | – | – | 1.947 | – | – | – |
| `text.citation_recall` | timed alone | 0.108 | – | – | 2.217 | – | – | – |
| `text.claim_verification_accuracy` | NumPy formula | 0.146 | 0.004 | 0.03× | 1.690 | 0.018 | 0.01× | 0.0e+00 |
| `text.constraint_satisfaction_rate` | NumPy formula | 0.041 | 0.082 | 1.97× | 0.592 | 1.054 | 1.78× | 0.0e+00 |
| `text.cross_entropy` | NumPy formula | 0.070 | 0.017 | 0.24× | 0.735 | 0.130 | 0.18× | 0.0e+00 |
| `text.distinct_n` | Python stdlib | 0.260 | 0.258 | 0.99× | 2.859 | 2.644 | 0.92× | 0.0e+00 |
| `text.elo_ratings` | Python stdlib | 0.166 | 0.160 | 0.96× | 0.212 | 0.198 | 0.93× | 0.0e+00 |
| `text.embedding_similarity` | NumPy formula | 0.072 | 0.040 | 0.56× | 0.173 | 0.146 | 0.85× | 0.0e+00 |
| `text.extra_content_rate` | timed alone | 0.393 | – | – | 2.069 | – | – | – |
| `text.faithfulness` | NumPy formula | 0.399 | 0.413 | 1.03× | 1.703 | 3.314 | 1.95× | 0.0e+00 |
| `text.fleiss_kappa` | statsmodels | 0.038 | 0.103 | 2.70× | 0.081 | 0.591 | 7.32× | 0.0e+00 |
| `text.format_compliance` | Python stdlib | 0.022 | 0.018 | 0.81× | 0.152 | 0.120 | 0.79× | 0.0e+00 |
| `text.groundedness` | NumPy formula | 0.094 | 0.137 | 1.47× | 0.681 | 1.117 | 1.64× | 0.0e+00 |
| `text.hallucination_rate` | NumPy formula | 0.217 | 0.093 | 0.43× | 1.674 | 0.886 | 0.53× | 0.0e+00 |
| `text.instruction_compliance_rate` | NumPy formula | 0.031 | 0.011 | 0.36× | 0.224 | 0.070 | 0.31× | 0.0e+00 |
| `text.instruction_retention` | timed alone | 0.049 | – | – | 0.363 | – | – | – |
| `text.json_schema_compliance` | jsonschema | 1.123 | 4.107 | 3.66× | 9.004 | 21.627 | 2.40× | 0.0e+00 |
| `text.json_validity` | Python stdlib | 0.211 | 0.177 | 0.84× | 1.410 | 1.201 | 0.85× | 0.0e+00 |
| `text.judge_agreement` | scikit-learn | 0.150 | 1.155 | 7.68× | 0.261 | 0.910 | 3.49× | 0.0e+00 |
| `text.knowledge_consistency` | Python stdlib | 0.053 | 0.012 | 0.23× | 0.485 | 0.181 | 0.37× | 0.0e+00 |
| `text.krippendorff_alpha` | krippendorff | 0.083 | 0.093 | 1.11× | 0.199 | 0.370 | 1.86× | 2.7e-15 |
| `text.mauve` | timed alone | 3.637 | – | – | 592.9 | – | – | – |
| `text.meteor` | NLTK | 0.703 | 4.837 | 6.88× | 7.366 | 47.491 | 6.45× | 0.0e+00 |
| `text.model_score` | timed alone | 0.015 | – | – | 0.079 | – | – | – |
| `text.moverscore` | timed alone | 1.513 | – | – | 12.781 | – | – | – |
| `text.perplexity` | NumPy formula | 0.050 | 0.012 | 0.25× | 0.320 | 0.060 | 0.19× | 0.0e+00 |
| `text.position_consistency` | NumPy formula | 0.062 | 0.005 | 0.08× | 0.396 | 0.005 | 0.01× | 0.0e+00 |
| `text.required_field_accuracy` | timed alone | 0.303 | – | – | 2.393 | – | – | – |
| `text.rouge_1` | rouge-score | 0.394 | 2.806 | 7.12× | 3.665 | 21.515 | 5.87× | 0.0e+00 |
| `text.rouge_2` | rouge-score | 0.395 | 2.673 | 6.77× | 3.829 | 22.559 | 5.89× | 0.0e+00 |
| `text.rouge_l` | rouge-score | 0.385 | 3.168 | 8.22× | 4.766 | 28.567 | 5.99× | 0.0e+00 |
| `text.rouge_lsum` | rouge-score | 0.696 | 4.897 | 7.03× | 8.540 | 52.796 | 6.18× | 0.0e+00 |
| `text.rubric_score` | NumPy formula | 0.018 | 0.005 | 0.25× | 0.036 | 0.008 | 0.24× | 0.0e+00 |
| `text.self_bleu` | sacreBLEU | 0.448 | 10.904 | 24.33× | 5.526 | 294.9 | 53.36× | 0.0e+00 |
| `text.self_preference_bias` | timed alone | 0.046 | – | – | 0.058 | – | – | – |
| `text.sentence_bleu` | sacreBLEU | 0.755 | 6.641 | 8.79× | 9.007 | 71.617 | 7.95× | 0.0e+00 |
| `text.spice` | Python stdlib | 1.045 | 0.054 | 0.05× | 10.745 | 0.657 | 0.06× | 0.0e+00 |
| `text.ter` | sacreBLEU | 0.808 | 12.672 | 15.68× | 7.307 | 180.7 | 24.73× | 0.0e+00 |
| `text.tool_argument_accuracy` | timed alone | 0.208 | – | – | 2.661 | – | – | – |
| `text.tool_call_f1` | timed alone | 0.215 | – | – | 2.946 | – | – | – |
| `text.tool_selection_accuracy` | Python stdlib | 0.162 | 0.018 | 0.11× | 2.287 | 0.134 | 0.06× | 0.0e+00 |
| `text.verbosity_bias` | timed alone | 0.115 | – | – | 0.856 | – | – | – |
| `text.win_rate` | NumPy formula | 0.027 | 0.004 | 0.15× | 0.220 | 0.011 | 0.05× | 0.0e+00 |
| `text.xml_validity` | Python stdlib | 0.364 | 0.338 | 0.93× | 3.601 | 3.418 | 0.95× | 0.0e+00 |
| `uncertainty.adaptive_calibration_error` | NumPy formula | 0.090 | 0.080 | 0.89× | 0.824 | 0.804 | 0.98× | 0.0e+00 |
| `uncertainty.aurc` | NumPy formula | 0.048 | 0.029 | 0.62× | 0.822 | 1.023 | 1.25× | 0.0e+00 |
| `uncertainty.confidence_accuracy_correlation` | scikit-learn | 0.156 | 1.046 | 6.70× | 1.188 | 3.425 | 2.88× | 0.0e+00 |
| `uncertainty.coverage_at_risk` | NumPy formula | 0.056 | 0.029 | 0.52× | 0.858 | 0.745 | 0.87× | 0.0e+00 |
| `uncertainty.risk_at_coverage` | NumPy formula | 0.045 | 0.021 | 0.47× | 0.836 | 0.691 | 0.83× | 0.0e+00 |
| `uncertainty.selective_risk` | NumPy formula | 0.030 | 0.020 | 0.66× | 0.718 | 0.683 | 0.95× | 0.0e+00 |

## Rust crate (0.8.5)

`cargo bench -p evalsuite` (Criterion, medians) against the Python package with its compiled core on the
same workloads and machine (2 vCPUs, Linux x86_64, Python 3.13, NumPy 2.5). The values agree within the parity
tolerance; only the time differs.

| Workload | Rust | Python | Speed-up |
| --- | ---: | ---: | ---: |
| Accuracy, 100,000 / 1,000,000 labels | 0.033 / 0.73 ms | 0.69 / 7.9 ms | 21× / 10.8× |
| Macro F1, 5 classes, 100,000 / 1,000,000 | 1.1 / 13.5 ms | 1.5 / 9.9 ms | 1.3× / 0.7× |
| ROC AUC, 100,000 / 1,000,000 | 6.9 / 121 ms | 9.4 / 125 ms | 1.4× / 1.0× |
| RMSE, 1,000,000 | 4.3 ms | 6.0 ms | 1.4× |
| R², 1,000,000 | 8.3 ms | 9.5 ms | 1.2× |
| Median absolute error, 1,000,000 | 8.5 ms | 17.5 ms | 2.1× |
| BCa bootstrap of MAE, 10,000 obs × 2,000 resamples | 100 ms | 362 ms | 3.6× |
| Mann–Whitney U, 10,000 | 0.68 ms | 0.83 ms | 1.2× |
| Welch t-test, 10,000 | 0.064 ms | 0.105 ms | 1.6× |
| BLEU, 1,000 sentences | 11.6 ms | 7.7 ms | 0.7× |
| chrF, 1,000 sentences | 16.0 ms | 11.4 ms | 0.7× |
| TER, 1,000 sentences | 205 ms | 128 ms | 0.6× |
| ROUGE-L, 1,000 sentences | 5.2 ms | 5.0 ms | 1.0× |
| NDCG@10, 10,000 queries | 4.7 ms | 71 ms | 15.3× |
| MRR, 10,000 queries | 4.1 ms | 42 ms | 10.4× |
| Dice, 512 × 512 | 2.2 ms | 4.5 ms | 2.0× |
| HD95, 512 × 512 | 3.5 ms | 2.1 ms | 0.6× |

The Python retrieval metrics now run through the same Rust code with bit-identical results: NDCG@10 on 10,000
queries 112 ms → 32 ms, MRR 84 ms → 25 ms, Precision@k 74 ms → 23 ms.
