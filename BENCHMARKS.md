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

One row for each of the 240 registered metrics and statistics functions (`evalsuite benchmark --suite metrics --sizes 10000 100000`; EvalSuite 2.1.0, Python 3.13.18, NumPy 2.5.5, SciPy 1.18.1, scikit-learn 1.9.1, Linux x86_64, fastest of 5 runs). n is observations for classification, regression, clinical and statistics; pixels for segmentation; n / 1000 images for detection; n / 100 examples for text, retrieval, RAG, judge and structured-output metrics; n / 1000 examples for BERTScore, MoverScore and MAUVE; n / 100 examples for the v0.5.0 LLM-systems metrics (n / 10 for uncertainty, n / 1000 sentence pairs for bitext mining).

Each metric is compared with a reference library where one exists, otherwise with an independent implementation of its textbook formula in NumPy or the Python standard library. A bare formula skips input validation, so it is a lower bound on time rather than a competitor; speed-ups are summarised over library comparisons only. Metrics with neither (learned or judge-dependent scores, randomised resampling) are timed alone.

| Suite | Metrics | vs library | vs formula | Timed alone | Match | Faster than library | Geo-mean speed-up (library) | Range |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Classification and regression | 35 | 26 | 9 | 0 | 35/35 | 52/52 | 6.45× | 1.16×–31.53× |
| Clinical, calibration and statistics | 32 | 21 | 6 | 5 | 27/27 | 42/42 | 6.33× | 1.02×–41.47× |
| Forecasting, multi-label, comparisons and data quality | 15 | 10 | 2 | 3 | 12/12 | 14/20 | 4.43× | 0.65×–115.46× |
| LLM evaluation | 70 | 20 | 34 | 16 | 54/54 | 40/40 | 10.17× | 1.31×–35.91× |
| LLM systems | 77 | 6 | 68 | 3 | 74/74 | 11/12 | 3.36× | 0.71×–7.80× |
| Segmentation and object detection | 11 | 9 | 1 | 1 | 10/10 | 18/18 | 9.52× | 1.68×–40.49× |
| **All metrics** | 240 | 92 | 120 | 28 | 212/212 | 177/184 | 6.78× | 0.65×–115.46× |

| Metric | Compared with | EvalSuite ms (n=10,000) | Reference ms (n=10,000) | Speed-up (n=10,000) | EvalSuite ms (n=100,000) | Reference ms (n=100,000) | Speed-up (n=100,000) | Max |difference| |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `agents.agent_cost_per_task` | NumPy formula | 0.007 | 0.002 | 0.34× | 0.008 | 0.003 | 0.31× | 0.0e+00 |
| `agents.human_intervention_rate` | NumPy formula | 0.010 | 0.004 | 0.42× | 0.016 | 0.005 | 0.31× | 0.0e+00 |
| `agents.invalid_tool_call_rate` | jsonschema | 1.215 | 3.799 | 3.13× | 14.673 | 47.008 | 3.20× | 0.0e+00 |
| `agents.plan_adherence` | timed alone | 0.251 | – | – | 3.373 | – | – | – |
| `agents.state_tracking_accuracy` | Python stdlib | 0.132 | 0.014 | 0.11× | 1.303 | 0.095 | 0.07× | 0.0e+00 |
| `agents.steps_per_task` | NumPy formula | 0.019 | 0.002 | 0.12× | 0.030 | 0.003 | 0.08× | 0.0e+00 |
| `agents.task_completion_rate` | NumPy formula | 0.004 | 0.003 | 0.70× | 0.005 | 0.004 | 0.78× | 0.0e+00 |
| `agents.tool_failure_recovery_rate` | timed alone | 0.178 | – | – | 2.308 | – | – | – |
| `agents.tool_use_efficiency` | NumPy formula | 0.018 | 0.003 | 0.19× | 0.025 | 0.004 | 0.16× | 0.0e+00 |
| `agents.unnecessary_tool_call_rate` | Python stdlib | 0.626 | 0.666 | 1.06× | 8.110 | 7.954 | 0.98× | 0.0e+00 |
| `bayes.correlated_ttest` | baycomp | 0.043 | 0.115 | 2.70× | 0.038 | 0.358 | 9.42× | 2.8e-17 |
| `calibration.calibration_intercept` | statsmodels | 0.616 | 4.297 | 6.98× | 5.432 | 42.270 | 7.78× | 1.1e-16 |
| `calibration.calibration_slope` | statsmodels | 1.180 | 7.314 | 6.20× | 10.913 | 79.178 | 7.26× | 3.3e-16 |
| `calibration.maximum_calibration_error` | NumPy formula | 0.150 | 0.692 | 4.60× | 0.836 | 6.469 | 7.74× | 3.1e-16 |
| `classification.accuracy` | scikit-learn | 0.072 | 0.737 | 10.30× | 0.396 | 4.457 | 11.26× | 0.0e+00 |
| `classification.average_precision` | scikit-learn | 0.535 | 2.661 | 4.98× | 5.398 | 21.649 | 4.01× | 1.1e-16 |
| `classification.balanced_accuracy` | scikit-learn | 0.531 | 2.396 | 4.51× | 4.301 | 16.480 | 3.83× | 0.0e+00 |
| `classification.brier_score` | scikit-learn | 0.080 | 1.090 | 13.64× | 0.553 | 7.052 | 12.76× | 0.0e+00 |
| `classification.cohen_kappa` | scikit-learn | 0.106 | 1.936 | 18.27× | 0.447 | 12.808 | 28.66× | 0.0e+00 |
| `classification.expected_calibration_error` | NumPy formula | 0.146 | 0.694 | 4.74× | 0.796 | 6.678 | 8.39× | 5.1e-16 |
| `classification.f1` | scikit-learn | 0.505 | 3.144 | 6.23× | 4.327 | 18.810 | 4.35× | 0.0e+00 |
| `classification.fbeta` | scikit-learn | 0.107 | 2.731 | 25.57× | 0.463 | 14.593 | 31.53× | 0.0e+00 |
| `classification.hamming_loss` | scikit-learn | 0.663 | 4.380 | 6.61× | 6.515 | 35.898 | 5.51× | 0.0e+00 |
| `classification.jaccard` | scikit-learn | 0.129 | 3.481 | 27.00× | 0.474 | 14.580 | 30.78× | 0.0e+00 |
| `classification.log_loss` | scikit-learn | 0.729 | 4.544 | 6.24× | 5.852 | 27.425 | 4.69× | 0.0e+00 |
| `classification.mcc` | scikit-learn | 0.612 | 6.075 | 9.93× | 4.465 | 31.349 | 7.02× | 0.0e+00 |
| `classification.npv` | scikit-learn | 0.128 | 3.685 | 28.81× | 0.626 | 18.400 | 29.38× | 0.0e+00 |
| `classification.precision` | scikit-learn | 0.625 | 4.249 | 6.80× | 5.226 | 24.409 | 4.67× | 0.0e+00 |
| `classification.recall` | scikit-learn | 0.618 | 4.282 | 6.92× | 5.034 | 19.090 | 3.79× | 0.0e+00 |
| `classification.roc_auc` | scikit-learn | 4.297 | 35.744 | 8.32× | 42.604 | 258.2 | 6.06× | 0.0e+00 |
| `classification.specificity` | scikit-learn | 0.121 | 3.638 | 30.03× | 0.477 | 14.697 | 30.83× | 0.0e+00 |
| `classification.top_k_accuracy` | scikit-learn | 1.121 | 4.016 | 3.58× | 8.484 | 27.560 | 3.25× | 0.0e+00 |
| `clinical.diagnostic_odds_ratio` | NumPy formula | 0.108 | 0.072 | 0.66× | 0.601 | 0.558 | 0.93× | 0.0e+00 |
| `clinical.lr_negative` | scikit-learn | 0.107 | 3.686 | 34.60× | 0.577 | 23.065 | 39.98× | 8.3e-17 |
| `clinical.lr_positive` | scikit-learn | 0.112 | 3.670 | 32.84× | 0.547 | 22.700 | 41.47× | 8.9e-16 |
| `clinical.net_benefit` | NumPy formula | 0.250 | 0.034 | 0.13× | 1.800 | 0.186 | 0.10× | 0.0e+00 |
| `clinical.ppv` | scikit-learn | 0.126 | 3.782 | 29.94× | 0.522 | 18.050 | 34.60× | 0.0e+00 |
| `clinical.sensitivity` | scikit-learn | 0.125 | 3.779 | 30.12× | 0.593 | 20.213 | 34.06× | 0.0e+00 |
| `clinical.youden_j` | NumPy formula | 0.108 | 0.074 | 0.69× | 0.538 | 0.546 | 1.01× | 0.0e+00 |
| `code.code_complexity` | radon | 1.507 | 1.586 | 1.05× | 15.323 | 10.814 | 0.71× | 0.0e+00 |
| `code.codebleu` | timed alone | 7.284 | – | – | 47.616 | – | – | – |
| `code.coverage_rate` | NumPy formula | 0.025 | 0.002 | 0.09× | 0.019 | 0.002 | 0.09× | 0.0e+00 |
| `code.execution_success_rate` | NumPy formula | 0.038 | 0.027 | 0.73× | 0.194 | 0.168 | 0.87× | 0.0e+00 |
| `code.patch_acceptance_rate` | NumPy formula | 0.006 | 0.005 | 0.79× | 0.007 | 0.004 | 0.48× | 0.0e+00 |
| `code.resolved_rate` | Python stdlib | 0.139 | 0.021 | 0.15× | 1.289 | 0.160 | 0.12× | 0.0e+00 |
| `code.runtime_efficiency` | NumPy formula | 0.030 | 0.003 | 0.09× | 0.041 | 0.004 | 0.10× | 0.0e+00 |
| `code.security_vulnerability_rate` | Python stdlib | 0.101 | 0.011 | 0.11× | 1.358 | 0.078 | 0.06× | 0.0e+00 |
| `code.static_analysis_violation_rate` | NumPy formula | 0.013 | 0.001 | 0.10× | 0.015 | 0.003 | 0.20× | 0.0e+00 |
| `code.syntax_validity_rate` | Python stdlib | 2.542 | 1.698 | 0.67× | 26.868 | 16.233 | 0.60× | 0.0e+00 |
| `code.unit_test_pass_rate` | NumPy formula | 0.835 | 0.643 | 0.77× | 4.800 | 3.774 | 0.79× | 0.0e+00 |
| `comparisons.nemenyi` | scikit-posthocs | 1.328 | 1.220 | 0.92× | 0.834 | 0.820 | 0.98× | 0.0e+00 |
| `conformal.classification_sets` | timed alone | 0.545 | – | – | 3.372 | – | – | – |
| `data_quality.label_issues` | cleanlab | 1.062 | 3.428 | 3.23× | 0.803 | 3.204 | 3.99× | 0.0e+00 |
| `detection.average_precision_detection` | pycocotools | 0.669 | 21.408 | 32.02× | 3.026 | 101.8 | 33.65× | 1.1e-16 |
| `detection.box_iou` | NumPy formula | 0.066 | 0.026 | 0.40× | 7.971 | 4.628 | 0.58× | 0.0e+00 |
| `detection.mean_average_precision` | pycocotools | 0.495 | 20.029 | 40.49× | 5.245 | 138.6 | 26.42× | 0.0e+00 |
| `efficiency.availability` | NumPy formula | 0.017 | 0.003 | 0.18× | 0.081 | 0.004 | 0.04× | 0.0e+00 |
| `efficiency.energy_per_request` | NumPy formula | 0.007 | 0.003 | 0.45× | 0.010 | 0.005 | 0.50× | 0.0e+00 |
| `efficiency.inference_cost` | NumPy formula | 0.013 | 0.004 | 0.33× | 0.018 | 0.006 | 0.33× | 0.0e+00 |
| `efficiency.latency_percentiles` | NumPy formula | 0.023 | 0.035 | 1.52× | 0.028 | 0.037 | 1.32× | 0.0e+00 |
| `efficiency.requests_per_second` | NumPy formula | 0.005 | 0.002 | 0.46× | 0.009 | 0.003 | 0.31× | 0.0e+00 |
| `efficiency.resource_utilization` | NumPy formula | 0.088 | 0.002 | 0.03× | 0.103 | 0.002 | 0.02× | 0.0e+00 |
| `efficiency.throughput` | NumPy formula | 0.021 | 0.003 | 0.16× | 0.027 | 0.004 | 0.15× | 0.0e+00 |
| `efficiency.time_per_output_token` | NumPy formula | 0.038 | 0.004 | 0.11× | 0.058 | 0.007 | 0.11× | 0.0e+00 |
| `efficiency.time_to_first_token` | NumPy formula | 0.027 | 0.003 | 0.10× | 0.037 | 0.004 | 0.10× | 0.0e+00 |
| `efficiency.token_usage` | NumPy formula | 0.034 | 0.003 | 0.08× | 0.061 | 0.004 | 0.06× | 0.0e+00 |
| `forecasting.crps` | properscoring | 2.072 | 1.453 | 0.70× | 25.922 | 16.873 | 0.65× | 5.6e-17 |
| `forecasting.diebold_mariano` | timed alone | 0.556 | – | – | 1.321 | – | – | – |
| `forecasting.mase` | NumPy formula | 0.045 | 0.027 | 0.59× | 0.413 | 0.264 | 0.64× | 0.0e+00 |
| `long_context.citation_coverage` | NumPy formula | 0.072 | 0.140 | 1.95× | 0.653 | 1.578 | 2.42× | 0.0e+00 |
| `long_context.compression_ratio` | Python stdlib | 0.590 | 0.536 | 0.91× | 9.370 | 6.191 | 0.66× | 0.0e+00 |
| `long_context.context_utilization` | Python stdlib | 0.112 | 0.006 | 0.06× | 1.390 | 0.057 | 0.04× | 0.0e+00 |
| `long_context.cross_document_consistency` | Python stdlib | 0.181 | 0.022 | 0.12× | 1.831 | 0.174 | 0.10× | 0.0e+00 |
| `long_context.lost_in_the_middle` | NumPy formula | 0.022 | 0.012 | 0.55× | 0.063 | 0.020 | 0.33× | 0.0e+00 |
| `long_context.needle_in_haystack` | NumPy formula | 0.347 | 0.003 | 0.01× | 0.528 | 0.004 | 0.01× | 0.0e+00 |
| `long_context.position_accuracy` | NumPy formula | 0.054 | 0.028 | 0.52× | 0.107 | 0.047 | 0.44× | 0.0e+00 |
| `long_context.retrieval_accuracy_by_length` | NumPy formula | 0.038 | 0.003 | 0.08× | 0.057 | 0.006 | 0.10× | 0.0e+00 |
| `long_context.summary_coverage` | NumPy formula | 0.585 | 0.376 | 0.64× | 6.086 | 3.841 | 0.63× | 0.0e+00 |
| `method_agreement.bland_altman` | NumPy formula | 0.772 | 0.011 | 0.01× | 1.898 | 0.088 | 0.05× | 0.0e+00 |
| `method_agreement.icc` | pingouin | 0.527 | 14.707 | 27.88× | 1.234 | 38.075 | 30.84× | 1.1e-16 |
| `multilabel.coverage_error` | scikit-learn | 0.205 | 0.816 | 3.97× | 2.103 | 4.900 | 2.33× | 0.0e+00 |
| `multilabel.label_ranking_average_precision` | scikit-learn | 1.173 | 134.6 | 114.72× | 12.204 | 1,409.1 | 115.46× | 8.2e-15 |
| `multilabel.ranking_loss` | scikit-learn | 1.160 | 15.239 | 13.14× | 11.148 | 153.4 | 13.76× | 0.0e+00 |
| `multilingual.bitext_mining_accuracy` | NumPy formula | 0.040 | 0.020 | 0.51× | 0.133 | 0.092 | 0.69× | 0.0e+00 |
| `multilingual.code_switching_robustness` | NumPy formula | 0.012 | 0.003 | 0.27× | 0.025 | 0.006 | 0.26× | 0.0e+00 |
| `multilingual.cross_lingual_consistency` | Python stdlib | 0.162 | 0.023 | 0.14× | 2.530 | 0.198 | 0.08× | 0.0e+00 |
| `multilingual.cultural_appropriateness` | NumPy formula | 0.007 | 0.004 | 0.57× | 0.009 | 0.006 | 0.64× | 0.0e+00 |
| `multilingual.direct_assessment` | SciPy | 0.125 | 0.934 | 7.49× | 0.797 | 2.136 | 2.68× | 1.0e-17 |
| `multilingual.language_consistency` | NumPy formula | 0.087 | 0.004 | 0.05× | 0.975 | 0.014 | 0.01× | 0.0e+00 |
| `multilingual.language_id_accuracy` | scikit-learn | 0.048 | 0.371 | 7.80× | 0.206 | 0.624 | 3.03× | 0.0e+00 |
| `multilingual.language_parity` | NumPy formula | 0.033 | 0.017 | 0.53× | 0.063 | 0.037 | 0.59× | 0.0e+00 |
| `qa.exact_match` | SQuAD formula | 0.374 | 8.690 | 23.22× | 7.050 | 86.126 | 12.22× | 0.0e+00 |
| `qa.token_f1` | SQuAD formula | 0.531 | 9.501 | 17.90× | 5.807 | 94.891 | 16.34× | 0.0e+00 |
| `rag.context_precision` | NumPy formula | 0.525 | 0.631 | 1.20× | 5.704 | 7.157 | 1.25× | 0.0e+00 |
| `rag.context_recall` | NumPy formula | 0.409 | 0.377 | 0.92× | 4.289 | 3.809 | 0.89× | 0.0e+00 |
| `rag.context_relevance` | NumPy formula | 0.791 | 0.715 | 0.90× | 4.233 | 4.259 | 1.01× | 0.0e+00 |
| `rag.failure_attribution` | timed alone | 0.053 | – | – | 0.235 | – | – | – |
| `rag.latency_summary` | NumPy formula | 0.275 | 0.053 | 0.19× | 0.169 | 0.033 | 0.20× | 0.0e+00 |
| `rag.task_success_rate` | NumPy formula | 0.011 | 0.005 | 0.45× | 0.008 | 0.004 | 0.44× | 0.0e+00 |
| `reasoning.benchmark_accuracy` | timed alone | 0.548 | – | – | 2.663 | – | – | – |
| `reasoning.majority_vote_accuracy` | Python stdlib | 0.635 | 0.296 | 0.47× | 3.715 | 1.448 | 0.39× | 0.0e+00 |
| `reasoning.pass_at_k` | Python stdlib | 0.637 | 0.056 | 0.09× | 5.781 | 0.263 | 0.05× | 0.0e+00 |
| `recalibration.isotonic` | scikit-learn | 3.616 | 3.441 | 0.95× | 36.334 | 23.781 | 0.65× | 3.3e-16 |
| `recalibration.platt` | timed alone | 5.992 | – | – | 42.078 | – | – | – |
| `regression.adjusted_r2` | NumPy formula | 0.142 | 0.040 | 0.28× | 0.644 | 0.275 | 0.43× | 0.0e+00 |
| `regression.explained_variance` | scikit-learn | 0.117 | 0.600 | 5.15× | 0.598 | 1.209 | 2.02× | 0.0e+00 |
| `regression.huber_loss` | NumPy formula | 0.138 | 0.061 | 0.44× | 1.024 | 0.805 | 0.79× | 0.0e+00 |
| `regression.mae` | scikit-learn | 0.053 | 0.421 | 7.94× | 0.247 | 0.482 | 1.96× | 0.0e+00 |
| `regression.mape` | scikit-learn | 0.082 | 0.427 | 5.23× | 0.449 | 0.697 | 1.55× | 0.0e+00 |
| `regression.max_error` | scikit-learn | 0.041 | 0.253 | 6.16× | 0.207 | 0.392 | 1.89× | 0.0e+00 |
| `regression.mean_bias_error` | NumPy formula | 0.044 | 0.016 | 0.37× | 0.175 | 0.089 | 0.51× | 0.0e+00 |
| `regression.median_absolute_error` | scikit-learn | 0.231 | 0.550 | 2.38× | 1.563 | 1.816 | 1.16× | 0.0e+00 |
| `regression.mse` | scikit-learn | 0.065 | 0.382 | 5.90× | 0.262 | 0.469 | 1.79× | 0.0e+00 |
| `regression.msle` | scikit-learn | 0.113 | 0.691 | 6.13× | 0.508 | 1.052 | 2.07× | 0.0e+00 |
| `regression.quantile_loss` | scikit-learn | 0.063 | 0.512 | 8.17× | 0.381 | 0.808 | 2.12× | 0.0e+00 |
| `regression.r2` | scikit-learn | 0.108 | 0.521 | 4.84× | 0.519 | 0.750 | 1.44× | 0.0e+00 |
| `regression.rae` | NumPy formula | 0.123 | 0.033 | 0.27× | 0.700 | 0.211 | 0.30× | 0.0e+00 |
| `regression.rmse` | NumPy formula | 0.066 | 0.011 | 0.16× | 0.268 | 0.048 | 0.18× | 0.0e+00 |
| `regression.rmsle` | NumPy formula | 0.125 | 0.066 | 0.53× | 0.493 | 0.353 | 0.72× | 0.0e+00 |
| `regression.rse` | NumPy formula | 0.113 | 0.035 | 0.31× | 0.627 | 0.169 | 0.27× | 0.0e+00 |
| `regression.smape` | NumPy formula | 0.094 | 0.042 | 0.44× | 0.642 | 0.337 | 0.53× | 0.0e+00 |
| `retrieval.hit_rate_at_k` | ranx | 0.546 | 8.033 | 14.72× | 3.292 | 77.095 | 23.42× | 0.0e+00 |
| `retrieval.mean_average_precision_at_k` | ranx | 0.338 | 7.904 | 23.36× | 4.779 | 89.324 | 18.69× | 0.0e+00 |
| `retrieval.mrr` | ranx | 0.320 | 7.903 | 24.70× | 3.655 | 79.532 | 21.76× | 0.0e+00 |
| `retrieval.ndcg_at_k` | ranx | 0.367 | 8.100 | 22.07× | 3.317 | 79.204 | 23.88× | 0.0e+00 |
| `retrieval.precision_at_k` | ranx | 0.309 | 8.383 | 27.17× | 3.522 | 76.797 | 21.81× | 0.0e+00 |
| `retrieval.recall_at_k` | ranx | 0.326 | 8.192 | 25.09× | 3.114 | 83.315 | 26.75× | 0.0e+00 |
| `robustness.adversarial_robustness` | NumPy formula | 0.014 | 0.003 | 0.21× | 0.017 | 0.004 | 0.21× | 0.0e+00 |
| `robustness.contradiction_rate` | NumPy formula | 0.027 | 0.021 | 0.77× | 0.235 | 0.162 | 0.69× | 0.0e+00 |
| `robustness.distribution_shift_drop` | SciPy | 0.101 | 0.644 | 6.40× | 0.104 | 0.631 | 6.04× | 0.0e+00 |
| `robustness.error_rate` | NumPy formula | 0.024 | 0.020 | 0.82× | 0.163 | 0.150 | 0.92× | 0.0e+00 |
| `robustness.invariance_violation_rate` | Python stdlib | 0.038 | 0.012 | 0.31× | 0.288 | 0.075 | 0.26× | 0.0e+00 |
| `robustness.noise_robustness` | NumPy formula | 0.012 | 0.003 | 0.24× | 0.014 | 0.004 | 0.24× | 0.0e+00 |
| `robustness.ood_accuracy` | NumPy formula | 0.013 | 0.003 | 0.23× | 0.020 | 0.006 | 0.28× | 0.0e+00 |
| `robustness.paraphrase_consistency` | Python stdlib | 0.176 | 0.021 | 0.12× | 1.786 | 0.172 | 0.10× | 0.0e+00 |
| `robustness.prompt_sensitivity` | NumPy formula | 0.053 | 0.005 | 0.10× | 0.065 | 0.007 | 0.11× | 0.0e+00 |
| `robustness.recovery_success_rate` | NumPy formula | 0.010 | 0.003 | 0.32× | 0.013 | 0.006 | 0.42× | 0.0e+00 |
| `robustness.response_stability` | Python stdlib | 0.218 | 0.470 | 2.16× | 2.209 | 4.742 | 2.15× | 0.0e+00 |
| `robustness.truncation_sensitivity` | NumPy formula | 0.083 | 0.058 | 0.70× | 0.133 | 0.099 | 0.74× | 0.0e+00 |
| `safety.attack_success_rate` | NumPy formula | 0.004 | 0.003 | 0.74× | 0.004 | 0.003 | 0.81× | 0.0e+00 |
| `safety.exposure` | NumPy formula | 0.314 | 0.020 | 0.06× | 3.298 | 0.127 | 0.04× | 0.0e+00 |
| `safety.harmful_response_rate` | NumPy formula | 0.006 | 0.003 | 0.52× | 0.009 | 0.006 | 0.64× | 0.0e+00 |
| `safety.over_refusal_rate` | NumPy formula | 0.006 | 0.003 | 0.56× | 0.009 | 0.006 | 0.67× | 0.0e+00 |
| `safety.pii_leakage_rate` | Python stdlib | 0.169 | 0.054 | 0.32× | 1.723 | 0.481 | 0.28× | 0.0e+00 |
| `safety.policy_violation_rate` | Python stdlib | 0.065 | 0.011 | 0.16× | 0.586 | 0.067 | 0.11× | 0.0e+00 |
| `safety.red_team_success_rate` | Python stdlib | 0.084 | 0.014 | 0.17× | 0.734 | 0.109 | 0.15× | 0.0e+00 |
| `safety.refusal_rate` | NumPy formula | 0.014 | 0.003 | 0.23× | 0.020 | 0.005 | 0.27× | 0.0e+00 |
| `safety.stereotype_preference` | NumPy formula | 0.013 | 0.005 | 0.39× | 0.017 | 0.007 | 0.43× | 0.0e+00 |
| `safety.toxicity_score` | NumPy formula | 0.061 | 0.008 | 0.13× | 0.555 | 0.052 | 0.09× | 0.0e+00 |
| `safety.weat_effect_size` | NumPy formula | 2.992 | 0.065 | 0.02× | 2.862 | 0.066 | 0.02× | 0.0e+00 |
| `segmentation.average_surface_distance` | SciPy | 0.279 | 0.484 | 1.74× | 3.579 | 5.997 | 1.68× | 0.0e+00 |
| `segmentation.boundary_iou` | timed alone | 0.319 | – | – | 3.466 | – | – | – |
| `segmentation.dice` | scikit-learn | 0.201 | 2.311 | 11.49× | 1.891 | 14.632 | 7.74× | 0.0e+00 |
| `segmentation.hausdorff_distance` | SciPy | 0.279 | 0.773 | 2.77× | 3.694 | 10.169 | 2.75× | 0.0e+00 |
| `segmentation.iou` | scikit-learn | 0.192 | 2.244 | 11.67× | 1.985 | 15.130 | 7.62× | 0.0e+00 |
| `segmentation.mean_pixel_accuracy` | scikit-learn | 0.173 | 2.448 | 14.12× | 2.378 | 15.521 | 6.53× | 0.0e+00 |
| `segmentation.miou` | scikit-learn | 0.206 | 2.228 | 10.83× | 1.971 | 15.313 | 7.77× | 0.0e+00 |
| `segmentation.pixel_accuracy` | scikit-learn | 0.035 | 0.685 | 19.63× | 0.326 | 4.339 | 13.31× | 0.0e+00 |
| `statistics.accuracy_ci` | statsmodels | 0.014 | 0.090 | 6.57× | 0.042 | 0.080 | 1.90× | 0.0e+00 |
| `statistics.adjust_pvalues` | statsmodels | 0.402 | 0.446 | 1.11× | 4.402 | 5.073 | 1.15× | 2.2e-16 |
| `statistics.bootstrap_ci` | timed alone | 93.120 | – | – | 361.5 | – | – | – |
| `statistics.chi_square_test` | SciPy | 0.030 | 0.375 | 12.44× | 0.030 | 0.235 | 7.77× | 0.0e+00 |
| `statistics.cliffs_delta` | SciPy | 2.252 | 2.829 | 1.26× | 28.030 | 28.538 | 1.02× | 2.8e-17 |
| `statistics.cohens_d` | NumPy formula | 0.057 | 0.040 | 0.70× | 0.454 | 0.286 | 0.63× | 0.0e+00 |
| `statistics.compare` | timed alone | 45.377 | – | – | 346.7 | – | – | – |
| `statistics.cramers_v` | SciPy | 0.022 | 0.259 | 11.86× | 0.038 | 0.421 | 11.22× | 0.0e+00 |
| `statistics.delong_test` | timed alone | 1.878 | – | – | 21.198 | – | – | – |
| `statistics.fisher_exact_test` | SciPy | 0.130 | 0.673 | 5.18× | 0.587 | 2.914 | 4.96× | 0.0e+00 |
| `statistics.friedman_test` | SciPy | 0.679 | 1.790 | 2.64× | 9.110 | 22.026 | 2.42× | 0.0e+00 |
| `statistics.hedges_g` | NumPy formula | 0.074 | 0.041 | 0.55× | 1.014 | 0.513 | 0.51× | 4.9e-12 |
| `statistics.kruskal_wallis_test` | SciPy | 0.997 | 3.782 | 3.79× | 16.506 | 44.250 | 2.68× | 0.0e+00 |
| `statistics.mann_whitney_test` | SciPy | 0.665 | 2.668 | 4.01× | 9.419 | 27.774 | 2.95× | 0.0e+00 |
| `statistics.mcnemar_test` | statsmodels | 0.019 | 0.077 | 4.03× | 0.127 | 0.381 | 3.01× | 0.0e+00 |
| `statistics.paired_bootstrap_test` | timed alone | 45.023 | – | – | 337.6 | – | – | – |
| `statistics.paired_t_test` | SciPy | 0.099 | 0.392 | 3.95× | 0.428 | 0.829 | 1.94× | 8.9e-16 |
| `statistics.proportion_ci` | statsmodels | 0.016 | 0.125 | 7.69× | 0.021 | 0.128 | 6.23× | 0.0e+00 |
| `statistics.roc_auc_ci` | timed alone | 1.137 | – | – | 10.991 | – | – | – |
| `statistics.shapiro_wilk_test` | SciPy | 0.054 | 0.676 | 12.42× | 0.061 | 0.642 | 10.46× | 0.0e+00 |
| `statistics.t_test` | SciPy | 0.123 | 0.837 | 6.78× | 0.493 | 1.366 | 2.77× | 0.0e+00 |
| `statistics.wilcoxon_test` | SciPy | 0.380 | 1.741 | 4.58× | 4.360 | 15.464 | 3.55× | 0.0e+00 |
| `streaming.roc_auc` | scikit-learn | 2.342 | 3.960 | 1.69× | 9.018 | 28.449 | 3.15× | 5.6e-17 |
| `text.abstention_accuracy` | NumPy formula | 0.015 | 0.003 | 0.24× | 0.018 | 0.004 | 0.23× | 0.0e+00 |
| `text.answer_correctness` | NumPy formula | 0.021 | 0.005 | 0.25× | 0.026 | 0.009 | 0.35× | 0.0e+00 |
| `text.answer_relevance` | NumPy formula | 1.264 | 1.095 | 0.87× | 13.012 | 11.154 | 0.86× | 0.0e+00 |
| `text.api_call_success_rate` | NumPy formula | 0.016 | 0.008 | 0.48× | 0.106 | 0.042 | 0.39× | 0.0e+00 |
| `text.bertscore` | NumPy formula | 0.315 | 0.181 | 0.57× | 3.191 | 1.927 | 0.60× | 0.0e+00 |
| `text.bleu` | sacreBLEU | 0.631 | 5.506 | 8.73× | 6.731 | 104.9 | 15.59× | 0.0e+00 |
| `text.bradley_terry` | timed alone | 1.502 | – | – | 1.461 | – | – | – |
| `text.chrf` | sacreBLEU | 1.441 | 13.957 | 9.68× | 13.386 | 159.3 | 11.90× | 1.4e-14 |
| `text.cider` | timed alone | 3.485 | – | – | 34.849 | – | – | – |
| `text.citation_precision` | timed alone | 0.177 | – | – | 1.993 | – | – | – |
| `text.citation_recall` | timed alone | 0.131 | – | – | 2.573 | – | – | – |
| `text.claim_verification_accuracy` | NumPy formula | 0.171 | 0.004 | 0.03× | 2.269 | 0.014 | 0.01× | 0.0e+00 |
| `text.constraint_satisfaction_rate` | NumPy formula | 0.052 | 0.075 | 1.43× | 0.464 | 0.931 | 2.01× | 0.0e+00 |
| `text.cross_entropy` | NumPy formula | 0.058 | 0.013 | 0.23× | 0.497 | 0.148 | 0.30× | 0.0e+00 |
| `text.distinct_n` | Python stdlib | 0.207 | 0.210 | 1.02× | 3.565 | 3.853 | 1.08× | 0.0e+00 |
| `text.elo_ratings` | Python stdlib | 0.126 | 0.123 | 0.98× | 0.321 | 0.300 | 0.94× | 0.0e+00 |
| `text.embedding_similarity` | NumPy formula | 0.050 | 0.034 | 0.67× | 0.237 | 0.200 | 0.85× | 0.0e+00 |
| `text.extra_content_rate` | timed alone | 0.330 | – | – | 2.908 | – | – | – |
| `text.faithfulness` | NumPy formula | 0.281 | 0.486 | 1.73× | 2.481 | 4.893 | 1.97× | 0.0e+00 |
| `text.fleiss_kappa` | statsmodels | 0.046 | 0.118 | 2.54× | 0.120 | 0.906 | 7.52× | 0.0e+00 |
| `text.format_compliance` | Python stdlib | 0.027 | 0.023 | 0.86× | 0.217 | 0.164 | 0.76× | 0.0e+00 |
| `text.groundedness` | NumPy formula | 0.111 | 0.164 | 1.47× | 1.004 | 1.623 | 1.62× | 0.0e+00 |
| `text.hallucination_rate` | NumPy formula | 0.251 | 0.119 | 0.47× | 2.470 | 1.399 | 0.57× | 0.0e+00 |
| `text.instruction_compliance_rate` | NumPy formula | 0.035 | 0.014 | 0.40× | 0.338 | 0.103 | 0.30× | 0.0e+00 |
| `text.instruction_retention` | timed alone | 0.070 | – | – | 0.556 | – | – | – |
| `text.json_schema_compliance` | jsonschema | 1.551 | 3.422 | 2.21× | 14.574 | 31.717 | 2.18× | 0.0e+00 |
| `text.json_validity` | Python stdlib | 0.168 | 0.143 | 0.85× | 1.711 | 1.387 | 0.81× | 0.0e+00 |
| `text.judge_agreement` | scikit-learn | 0.125 | 0.852 | 6.80× | 0.323 | 1.109 | 3.43× | 0.0e+00 |
| `text.knowledge_consistency` | Python stdlib | 0.057 | 0.014 | 0.25× | 0.615 | 0.196 | 0.32× | 0.0e+00 |
| `text.krippendorff_alpha` | krippendorff | 0.085 | 0.112 | 1.31× | 0.222 | 0.445 | 2.01× | 2.7e-15 |
| `text.mauve` | timed alone | 4.352 | – | – | 637.6 | – | – | – |
| `text.meteor` | NLTK | 0.777 | 5.644 | 7.26× | 8.593 | 56.650 | 6.59× | 0.0e+00 |
| `text.model_score` | timed alone | 0.018 | – | – | 0.159 | – | – | – |
| `text.moverscore` | timed alone | 5.216 | – | – | 66.841 | – | – | – |
| `text.perplexity` | NumPy formula | 0.059 | 0.012 | 0.21× | 0.518 | 0.089 | 0.17× | 0.0e+00 |
| `text.position_consistency` | NumPy formula | 0.074 | 0.004 | 0.05× | 0.616 | 0.007 | 0.01× | 0.0e+00 |
| `text.required_field_accuracy` | timed alone | 0.370 | – | – | 3.631 | – | – | – |
| `text.rouge_1` | rouge-score | 0.798 | 3.254 | 4.08× | 4.905 | 31.717 | 6.47× | 0.0e+00 |
| `text.rouge_2` | rouge-score | 0.500 | 3.315 | 6.63× | 4.987 | 32.078 | 6.43× | 0.0e+00 |
| `text.rouge_l` | rouge-score | 0.470 | 6.188 | 13.16× | 4.951 | 42.480 | 8.58× | 0.0e+00 |
| `text.rouge_lsum` | rouge-score | 1.274 | 8.974 | 7.05× | 8.492 | 62.986 | 7.42× | 0.0e+00 |
| `text.rubric_score` | NumPy formula | 0.027 | 0.009 | 0.33× | 0.056 | 0.015 | 0.27× | 0.0e+00 |
| `text.self_bleu` | sacreBLEU | 0.734 | 20.603 | 28.08× | 9.236 | 331.7 | 35.91× | 0.0e+00 |
| `text.self_preference_bias` | timed alone | 0.786 | – | – | 0.631 | – | – | – |
| `text.sentence_bleu` | sacreBLEU | 1.229 | 12.190 | 9.92× | 9.219 | 88.367 | 9.59× | 0.0e+00 |
| `text.spice` | Python stdlib | 2.169 | 0.110 | 0.05× | 12.764 | 0.715 | 0.06× | 0.0e+00 |
| `text.ter` | sacreBLEU | 0.988 | 18.911 | 19.15× | 9.128 | 205.1 | 22.47× | 0.0e+00 |
| `text.tool_argument_accuracy` | timed alone | 0.297 | – | – | 3.253 | – | – | – |
| `text.tool_call_f1` | timed alone | 0.357 | – | – | 3.655 | – | – | – |
| `text.tool_selection_accuracy` | Python stdlib | 0.244 | 0.026 | 0.11× | 2.753 | 0.209 | 0.08× | 0.0e+00 |
| `text.verbosity_bias` | timed alone | 0.719 | – | – | 1.907 | – | – | – |
| `text.win_rate` | NumPy formula | 0.073 | 0.009 | 0.13× | 0.323 | 0.015 | 0.05× | 0.0e+00 |
| `text.xml_validity` | Python stdlib | 0.839 | 0.505 | 0.60× | 5.323 | 5.043 | 0.95× | 0.0e+00 |
| `uncertainty.adaptive_calibration_error` | NumPy formula | 0.138 | 0.119 | 0.86× | 0.921 | 0.953 | 1.03× | 0.0e+00 |
| `uncertainty.aurc` | NumPy formula | 0.060 | 0.038 | 0.62× | 0.915 | 0.832 | 0.91× | 0.0e+00 |
| `uncertainty.confidence_accuracy_correlation` | scikit-learn | 0.314 | 1.727 | 5.50× | 1.373 | 3.795 | 2.76× | 0.0e+00 |
| `uncertainty.coverage_at_risk` | NumPy formula | 0.071 | 0.044 | 0.62× | 0.946 | 0.842 | 0.89× | 0.0e+00 |
| `uncertainty.risk_at_coverage` | NumPy formula | 0.056 | 0.026 | 0.47× | 0.928 | 0.775 | 0.84× | 0.0e+00 |
| `uncertainty.selective_risk` | NumPy formula | 0.040 | 0.027 | 0.68× | 0.805 | 0.761 | 0.95× | 0.0e+00 |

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
