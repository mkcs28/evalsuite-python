# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and the project uses
[Semantic Versioning](https://semver.org/).

## [Unreleased]

## [3.1.0a7] - 2026-12-12

Seventh pre-release of 3.1: cross-validation intervals, paper tables, a wider fast path, and releases that are
always signed. Results of existing calls are unchanged.

### Added
- **`cv_summary` and `cv_compare`** for cross-validation fold scores. Fold scores share training data, so the plain
  t-interval and paired t-test are too optimistic; given one fold's `n_train` and `n_test` both use Nadeau and
  Bengio's corrected resampled variance (also valid for repeated k-fold). Without the sizes the plain values are
  reported and marked as uncorrected. Plain values match SciPy's `t.interval` and `ttest_rel`.
- **`paper_table`**: models by metrics with confidence intervals, the best value per metric in bold (smallest for
  metrics named in `lower_is_better`) and an asterisk on models that differ significantly from a baseline.
  Exports to LaTeX (booktabs), Markdown, HTML and CSV. Cells take numbers, (estimate, low, high) triples,
  confidence intervals or metric results.
- **Wider automatic engine choice:** `mcc`, `balanced_accuracy` and `brier_score` now also take the list fast
  path (0/1 int lists; probabilities in [0, 1] for the Brier score), bit for bit equal to the full
  implementation. `roc_auc` and `log_loss` stay on the full path: their NumPy sorting and logarithm cannot be
  matched bit for bit cheaply.
- **`scripts/gpu_benchmark.py`**: times `compare` on CPU and GPU (`resampling="gpu"`) and checks the intervals
  agree to within Monte Carlo error. Run it on a CUDA machine.
- **`scripts/coverage_check.py`**: simulation check that Wilson, Clopper-Pearson, bootstrap (percentile, BCa),
  DeLong and cross-validation intervals cover the truth about 95% of the time.

### Changed
- **Releases require provenance.** PyPI and npm publishing make up to four signed attempts (waiting up to about
  25 minutes for Sigstore's log to recover) and never publish unsigned; if all four fail nothing is published
  and the job can be re-run. Fixes the 3.1.0a6 retry bug where leftover attestation files made the second and
  third PyPI attempts fail at once.

## [3.1.0a6] - 2026-12-11

Same code as 3.1.0a5, which reached npm and crates.io but not PyPI: Sigstore's transparency log (Rekor v1) was
failing while PyPI signed the files.

### Changed
- **Release workflows survive Sigstore outages:** PyPI and npm publishing try three signed attempts minutes apart,
  then publish without attestations / provenance (with a warning) instead of failing the release.

## [3.1.0a5] - 2026-12-11

Fifth pre-release of 3.1: an automatic engine choice for the simplest calls, and GPU resampling. Results of
existing calls are unchanged.

### Added
- **Automatic engine choice.** `accuracy`, `precision`, `recall`, `specificity`, `f1`, `mae`, `mse`, `rmse` and
  `r2` look at their inputs: plain Python lists (or tuples) of 0/1 ints, or of finite numbers, with the default
  options, are computed straight from the lists by the compiled core, without NumPy. Everything else (arrays,
  data frames, tensors, other labels, weights, options, a missing class, zero denominators) takes the full
  implementation, which also decides every warning. Same result object, value (bit for bit), parameters and
  warnings either way.
- **`resampling="gpu"`** in `bootstrap_ci` and `compare`: resamples drawn and counted on a GPU with the installed
  GPU library (PyTorch with CUDA, CuPy, or JAX), for confusion-matrix metrics (accuracy, precision, recall, F1,
  MCC, ...). Counts are exact and paired across models; the GPU's random numbers differ from NumPy's, so the
  intervals are statistically equivalent, not identical, to the default ones. Opt-in; not yet measured on a
  real GPU.

### Performance
- Those metrics on plain lists: about 3 µs per call instead of about 55 µs, and the first call after
  `import evalsuite` about 28 ms instead of about 58 ms (NumPy is not loaded).
- Metric results no longer load NumPy just to be created.

## [3.1.0a4] - 2026-12-10

Fourth pre-release of 3.1: speed for comparisons, tensors and data frames as input, a lazier npm package, and a
bug sweep that now covers the Rust engine behind the npm, C and Julia packages. Results of the Python package
are unchanged.

### Added
- **Tensors as input:** PyTorch, JAX, CuPy and TensorFlow tensors, on the CPU or a GPU, work everywhere a NumPy
  array does (copied to the host once; recognised without importing those libraries, so NumPy input is as fast
  as before).
- **`progress=True`** on `evaluate` and `compare`: a progress bar (tqdm when installed) for long bootstrap runs.
- **Pages by task** in the docs (classification, regression, text and LLM, vision, comparing models, fairness
  and uplift); every example on them, and on the getting-started page, is run by the tests.
- `scripts/bridge_diff.py`: the Rust engine behind the npm, C and Julia packages against the Python package
  (8,600 random cases, in the fuzz workflow); the npm workflow also compares the WebAssembly build with the
  native engine and tries Node 27 (informational).

### Performance
- `compare` and bootstrap `evaluate`: the confusion-matrix metrics of one model (accuracy, F1, precision, recall,
  MCC, ...) share one count of every resample instead of each counting again: about 1.7× faster with several
  such metrics, identical results.
- **npm:** `require("evalsuite")` / `import` no longer loads the WebAssembly engine; it loads on the first call.

### Changed
- **`evalsuite` crate:** the `python` feature (Python source analysis for the code metrics, via
  `rustpython-parser`) is opt-in, so the crate and `evalsuite-cli` no longer depend on unmaintained crates. Add
  `features = ["python"]` if you use `code_complexity` or CodeBLEU from Rust.

### Fixed
- **npm: the published package could not be loaded.** wasm-pack writes a small JavaScript helper to
  `snippets/`, and the packaging step copied only the `evalsuite*` files, so `require("evalsuite")` failed with
  "Cannot find module './snippets/...'" (checked: every version from 1.4.0 to 3.1.0-alpha.3). The CI smoke test
  ran the unpackaged build, so it did not notice; CI now tests the packaged module too.
- **npm / C / Julia:** `diagnostic_odds_ratio` applied a 0.5 continuity correction that the Python package does
  not; it now defaults to none, like Python, and takes `correction` (e.g. 0.5 for Haldane's).
- **npm / C / Julia:** `calibration_slope` returned a number for perfectly separated data; it now reports that
  the model cannot be fitted, like Python.
- `scripts/fuzz_api.py` stops when the test suite fails while recording (the recording would be incomplete).

## [3.1.0a3] - 2026-12-10

Third pre-release of 3.1: new metric families and easier input. Results of existing functions are unchanged.

### Added
- **Speech:** `wer` and `cer`, identical to jiwer (bit-parallel edit distance in the core, on all CPU cores).
- **Operating points and scorecards:** `fpr_at_tpr` (FPR@95TPR for out-of-distribution detection),
  `precision_at_recall`, `recall_at_precision`, `ks_statistic` (as SciPy), `gini` and `lift_at_k`. Scores may
  be any real numbers.
- **Uplift models:** `qini_auc`, `uplift_auc`, `uplift_at_k`, `qini_curve` and `uplift_curve`, as
  scikit-uplift.
- **Group fairness:** `demographic_parity_difference` / `_ratio`, `equalized_odds_difference` / `_ratio` and
  `equal_opportunity_difference` / `_ratio`, as fairlearn (between groups or to the overall rate; several
  sensitive features give intersectional groups).
- **`tune_threshold`:** the decision threshold that maximises F1, Youden's J or accuracy, minimises cost, or
  gives the best precision (recall) under a floor on the other, with a bootstrap interval for the threshold.
- **`data=`** in `evaluate`, `compare` and `bootstrap_ci`: pass a pandas or Polars DataFrame (or a mapping) and
  column names, e.g. `es.evaluate("label", "pred", y_prob="prob", data=df)`.
- Benchmark and parity rows for all of these against scikit-learn, SciPy, scikit-uplift, fairlearn and jiwer.

### Fixed
- `set_num_threads` raised a plain `ValueError` for bad input and tried to start a thread pool of any size;
  it now raises `InputValidationError` and accepts up to 4096 threads (found by the fuzzer).
- `qini_auc(negative_effect=False)` gives a clear error when the overall treatment effect is not positive
  (scikit-uplift fails with an unrelated error there).

## [3.1.0a2] - 2026-12-10

Second pre-release of 3.1. Results are unchanged: every value is identical to 3.1.0a1, whatever the number of
threads.

### Added
- **CPU-aware threads.** `es.cpu_info()` shows the CPU configuration EvalSuite detected (logical CPUs, CPUs this
  process may use, container quota, physical cores, free-threaded Python, threads in use);
  `es.set_num_threads(n)` / `es.get_num_threads()` set and read the number of worker threads for both the
  compiled core and Python. By default it is one per usable CPU, respecting CPU affinity and container quotas.
  `EVALSUITE_NUM_THREADS` still works.
- **Differential fuzzer** (`scripts/diff_fuzz.py`, run in the fuzz workflow): the compiled core and the
  pure-Python code must agree on awkward inputs (signed zeros, ties, constant values, tiny and huge scales,
  integer and list input, reversed and doubled data).
- Property tests for failure analysis, streaming accumulators, p-value adjustment and the comparison verdict.

### Performance
- `compare()`, `evaluate(ci="bootstrap")` and reports run the metrics of each batch of resamples side by side on
  worker threads, and draw the next batch while the current one is evaluated (about 1.5× faster on two cores,
  more with more cores). The draws stay in the same order, so the results are identical.
- The compiled core's thread pool can be resized at any time (it was fixed at import).

### Fixed
- `gammaln`'s shared table of log-factorials could be replaced by a shorter one while another thread was
  reading it (possible only with threads; a real risk on free-threaded Python).
- `scripts/fuzz_api.py` recorded nothing when started outside the repository folder, and then reported
  "0 findings" for an empty run; it now records from any folder and stops if nothing was recorded.

## [3.1.0a1] - 2026-12-09

First pre-release of 3.1. Results are unchanged, apart from the signed-zero fix below.

### Changed
- **Python 3.12 or later.** Python 3.10 reached end of life in October 2026; 3.10 and 3.11 users keep 3.0.x.
  Wheels target the stable ABI from 3.12 (one wheel per platform for every later version); CI tests 3.12–3.15.
- **Rust 1.95 or later and edition 2024** for building from source (checked by a new CI job).
- **npm package: Node 26 or later.** Pre-releases are published under the npm tag `next`, so
  `npm install evalsuite` keeps installing the stable version.
- Python's `sum()` is always compensated from 3.12, so the compiled core drops its second, old-version path.
- Code modernised for Python 3.12 (type-parameter syntax, `datetime.UTC`); the consistency metrics share one
  agreement helper.

### Performance
- Bootstrap intervals of MAE, MSE, RMSE, R², max error and mean bias run in the compiled core on every CPU core
  (about 2× faster on two cores, more with more cores; identical intervals).
- On a free-threaded Python (3.13t and later), pure-Python resampling loops spread across threads; results never
  depend on the thread count. `EVALSUITE_NUM_THREADS` caps the threads of both the core and Python.

### Fixed
- `adjust_pvalues`: a p-value of -0.0 now gives 0.0 on both the compiled and the pure-Python path (they could
  differ in the sign).

### Docs
- New getting-started page; usage notes for 3.0.0 and 3.1.0a1.

## [3.0.0] - 2026-12-09

New baseline for version numbers (see docs/versioning.md). The package name stays `evalsuite-python`; results are
unchanged apart from the additions below.

### Added
- **Failure analysis** (`evalsuite.failure`): `top_confusions`, `confident_mistakes`, `likely_label_errors`
  (confident learning), `error_breakdown` (bins or groups, with outliers), `worst_group` and `failure_report`.
- **Plain-English verdict for `compare()`**: per metric and overall, shown at the top of the summary, in `to_dict()`
  and as `ComparisonResult.verdict()`.
- **Locked public API**: a reviewed snapshot (`tests/api_snapshot.json`) and a test that fails on any removal or
  incompatible change.
- Pre-release tags (a/b/rc) are checked against Cargo's form and published as pre-releases.

### Changed
- `StreamingClassification` keeps score counts in sorted arrays: ROC AUC is now 2.2× faster than scikit-learn
  (was 1.06×), with identical results.
- README rewritten; new docs page on version numbers; deprecation policy updated for 3.x.

### Removed
- The empty extras `llm`, `benchmarks`, `openai`, `gemini`, `anthropic` and `stats`.

### Fixed
- `worst_group` checks input lengths (found by the fuzzer) and sorts lower-is-better metrics correctly.

## [2.2.1] - 2026-12-08

Cleanup release. Results are unchanged: the 970 recorded calls of all 340 public functions give identical output,
and the metric registry and every `explain()` text are identical.

### Changed
- **The metric catalogue moved out of the code** into `evalsuite/data/metrics.json` (name, definition, formula,
  range, inputs, references and direction of all 203 metrics). Built-in metrics register with
  `@metric("<category>")`; `register(...)` with inline documentation stays for your own metrics.
  `docs/metrics.md` is generated from the same file (`scripts/gen_metric_docs.py`; a test keeps it current).
- **Unused private code removed** (constants, helpers and a leftover registration default).
- Python package: **40,915 → 38,862 lines** (−2,050; −6,600 since 2.1.9).
- JSON-lines inputs (`leaderboard`, `read_table(kind="jsonl")`) are read with `orjson` when it is installed:
  about 3× faster on large files, the same records (lines `orjson` reads differently, `NaN` and integers beyond
  64 bits, go to `json`). Nothing new is installed.

### Fixed
- The CLI printed a traceback for a missing input file (`evalsuite leaderboard missing.jsonl`); it now prints
  the error and exits with status 2.
- Two stray files committed by an earlier fuzz run (`nonexistent_option_zz`, `report.html`) are removed, and the
  API fuzzer now runs in a scratch folder.

### Testing
- CLI fuzzing: 1,056 runs of every command with good, malformed, empty and missing files and bad options: no
  tracebacks remain.
- The JSON bridge fuzzer: 144,000 random calls, no panics.
- Edge cases against SciPy (ties, constant samples, two observations, huge values) for the t-tests, Mann–Whitney
  and Wilcoxon: no mismatches beyond documented choices (an error instead of NaN for zero-variance samples).

## [2.2.0] - 2026-12-08

A leaner, cleaner package. Results are unchanged: every public function was replayed on the inputs recorded from
the test suite (962 calls) before and after each change and gave identical output, and the metric registry is
identical.

### Changed
- **About 3,600 fewer lines in the package (44,490 → 40,915, −8%)**, with the same public API:
  - the per-metric benchmark suite (2,200 lines) moved out of the installed package to
    `scripts/bench_metrics.py`; `run_benchmarks(suite="metrics")` runs it from a source checkout (or set
    `EVALSUITE_BENCH_METRICS` to its path);
  - report output methods (`__repr__`, notebook display, `to_json`, `save`, CSV writing) shared through
    `ReportMixin`, `SavingReportMixin`, `NanJsonMixin` and `MarkdownHtmlMixin`: 168 copies removed;
  - metric registrations take per-module defaults (`registrar`): 380 lines;
  - precision, recall, specificity, NPV, F1 and Jaccard share one implementation, as do ROUGE-1/2/L/Lsum and
    Dice/IoU (same signatures, names, docstrings and registry entries);
  - long module docstrings moved to [docs/modules.md](docs/modules.md) (570 lines).
- `evaluate()` adds plain-language notes under the summary (and in `metadata["notes"]`): a small test set
  (n < 30), classes with fewer than five true examples, and metrics undefined on the data. The numbers are
  unchanged.

### Performance
- **BLEU and ROUGE bootstrap intervals score every text once** and resample per-item statistics: 200 texts,
  1,000 resamples, BLEU 732 → 10 ms, ROUGE-L 493 → 4 ms (identical intervals).
- **Cliff's delta 2.7× faster** (sorted queries): 1.3× → 3× SciPy.
- **Surface distances (HD95, ASSD) up to 3× faster on small images**: a serial path where threads cost more
  than the work, and the k-d tree is built only when a point has no surface point nearby. 1.3× → 2.4–6× SciPy.
- Slowest metric against its reference library: 1.34× (was 1.2×); typical 8.3×.

### Added
- **Housekeeping after an upgrade**, once, in the background on the first import: the previous version's update
  notice and versioned leftovers in EvalSuite's own cache folder are removed, the version is recorded, and a
  warning is printed when a second copy of EvalSuite is installed (for example an old editable install). Data
  sets and cached model answers stay; off with `EVALSUITE_CACHE_AUTO_CLEAN=0`. (`evalsuite cache` already shows
  and clears the cache.)

### Fixed
- A number given as a file `path` (`html_report`, `save`, `to_csv`, ...) was taken as an open file descriptor;
  paths must now be paths.
- `assert_metric` raises `InputValidationError` (still a `ValueError`) for an unknown `op` / `using`;
  `html_report` checks that `title` is a string.

### Testing
- Every `es.` name mentioned in the README and docs must exist, and every Python sketch in them must parse.
- The API fuzzer found 0 issues across 353 functions, with and without the Rust core.

## [2.1.9] - 2026-12-07

Housekeeping, faster intervals and friendlier errors. Results are unchanged: every faster path is checked bit for
bit against the one it replaces.

### Changed
- **Python 3.9 is no longer supported** (end of life since October 2025): EvalSuite needs Python 3.10 or newer
  and **NumPy 2.0 or newer**. Wheels are `cp310-abi3`. The oldest versions tested in CI are NumPy 2.0, SciPy
  1.13, pandas 2.2.2, Matplotlib 3.8.4, scikit-learn 1.4.2 and statsmodels 0.14.2; the NumPy 1.x code paths
  are removed.
- **`import evalsuite` takes about 10 ms instead of 21 ms:** the daily update notice no longer loads
  `dataclasses`, `pathlib` or `json` (json only when there is a cached notice to read).

### Performance
- **Bootstrap intervals for regression metrics** (MAE, MSE, RMSE, mean bias error, max error, R²) evaluate every
  resample and every jackknife block at once: n = 1,000, 1,000 resamples, MAE 19 → 7 ms, BCa 63 → 15 ms.
- **Cohen's kappa** (unweighted, linear, quadratic) bootstraps from counts: BCa 274 → 9 ms.
- **Log loss and Brier score** (binary and multiclass) bootstrap all resamples at once: BCa 280 → 15 ms.
- **Multiple-testing corrections** (Holm, Hochberg, BH, BY): the running maximum / minimum, cap and reordering
  run in one pass in the Rust core (exact, so identical): 1.3× statsmodels instead of 1.05–1.2×, which was
  the closest metric to the CI floor.
- Paired bootstrap tests, cluster bootstrap and `compare()` use the same paths. All intervals are identical to
  before (checked on 6,000 random cases).

### Added
- **Did-you-mean hints** for misspelled options: `average="marco"` → "… Did you mean 'macro'?" (every error
  that lists the allowed values).
- **Results can be pickled and deep-copied** (they could not: their read-only `params` were not picklable), so
  they can be cached and sent to worker processes. `MetricResult.from_json` / `from_dict` and
  `ConfidenceInterval.from_json` / `from_dict` rebuild results from their JSON.

### Testing
- The compiled core and the pure-Python implementations are compared on random data in fresh processes
  (`tests/test_core_parity.py`, 400 results, bit for bit).
- More published worked examples: Shrout & Fleiss (1979) ICC (all six forms) and the Clopper–Pearson limit for
  0 of 10.

## [2.1.8] - 2026-12-07

Speed and bug cleaning. Results are unchanged (every faster path is checked bit for bit against the one it
replaces), except where junk input used to give garbage or a raw Python error.

### Performance
- **Bootstrap intervals for confusion-matrix metrics** (accuracy, balanced accuracy, MCC, precision, recall,
  specificity, NPV, Jaccard, F1, F-beta; binary, micro, macro and weighted averages) evaluate every resample —
  and every jackknife block of BCa — at once from its counts instead of one metric call per resample:
  n = 1,000, 1,000 resamples, F1 percentile 110 → 6.5 ms, BCa 240 → 10 ms; cluster bootstrap and paired
  tests too. The intervals are identical (checked on 13,000 random cases).
- **CRPS** of a float ensemble with at most 64 members runs in one core call (checks, sort network, mean):
  faster than properscoring from 10 forecasts (1.3× at n = 10, 1.5× at n = 100, 1.8× at n = 1,000; was
  0.5× on small inputs). Sorting networks are built once and cached.
- **Nemenyi test** 1.6× faster than scikit-posthocs (was 0.97×): ranks of short rows vectorised.
- **Bayesian correlated t-test** 1.9× faster than baycomp (was 0.92×): the regularised incomplete beta function
  runs in the Rust core (identical on 200,000 cases).
- **Krippendorff's alpha** 1.4–2× faster than the `krippendorff` package: vectorised ordinal distances.
- Cheaper hand-off of arrays to the core (0.9 µs instead of 1.9 µs per array).
- The CI speed gate now requires every metric to be at least as fast as its reference library (floor 1.0×;
  slowest today: 1.17×).

### Fixed
- **Messy inputs raise `InputValidationError` naming the argument** instead of raw `TypeError` / `ValueError`
  / `IndexError` from NumPy: strings, dicts, None, ragged rows or nested lists where numbers, labels or lists
  are expected (survival, forecasting, retrieval, judge agreement, factuality, keypoints, MoverScore,
  multilabel ranking, drift, fairness, PII, reclassification, power analysis, `proportion_ci`,
  `bootstrap_ci`, `auto_report`, …). Fuzzing findings: 160 → 0, apart from intended
  ones (`KeyError` for an unknown metric name, a missing file) and NumPy's overflow warnings on inputs near
  1e300, where the overflow to inf is the correct result.
- Float masks with huge values (1e300) were cast to garbage integer labels in segmentation metrics; they are
  rejected now. Infinite prices (`inference_cost`), risks (`time_dependent_auc`), ratings
  (`krippendorff_alpha`) and a PSI `eps` outside [0, 1] are rejected; an empty `losses_test` in
  `conformal_risk_control` is an error, not a NaN with a warning.
- `auto_report(path=3)` wrote to file descriptor 3; `path` must be a file path. Unreadable files raise a clear
  error.
- `clustered_comparison` with a huge logistic estimate returns inf instead of raising `OverflowError`.
- `extract_json` raises `InputValidationError` (still a `ValueError`) when nothing parses.

### Testing
- **Weekly fuzz workflow** (`.github/workflows/fuzz.yml`): every public function replayed with corrupted
  arguments with and without the Rust core (`scripts/fuzz_api.py`; Rust panics, crashes and hangs are
  findings), 20,000 random calls of the Rust JSON bridge and 200,000 corrupted Parquet files.
- **Tests against published worked examples:** Krippendorff (2011) alpha at all four levels, the Fleiss kappa
  example, Newcombe's (1998) Wilson intervals and Hanley & McNeil's (1982) AUC.

## [2.1.7] - 2026-12-07

Security hardening. Results are unchanged.

### Security
- **Credentials no longer follow redirects to another host.** Before, a redirect from a model API or the
  Hugging Face Hub to a different host received the same `Authorization` / API-key headers; they are now dropped
  when the host changes, model-API keys are never re-sent on a redirect, redirects from https down to http
  are refused, and only http(s) redirects are followed.
- **The Hub token goes only to the Hub:** a Parquet file the listing places on another host is fetched without
  `HF_TOKEN`.
- **Size limits on network replies:** 64 MiB for a model-API reply, 4 GiB for a downloaded file, enforced
  while reading (a server that sends without end can no longer exhaust memory).
- **Parquet reader hardened against hostile files:** every Thrift length and count is checked against the
  bytes left, nesting is limited to 64 levels, a decoding budget stops zero-byte loops, page sizes and value
  counts are bounded (1 GiB, 16 M values), gzip / zstd / Snappy decompression stops at the declared page
  size ("compression bombs"), and RLE / DELTA / PLAIN data cannot claim more values than the page holds.
  Any inconsistency raises `ParquetError`. Fuzzed with 100,000 corrupted files: no hang, no memory blow-up and
  no other exception (it previously could loop forever, allocate 128 GiB, or raise raw errors).
- **`load_benchmark(split=..., config=...)`** accept plain names only, so they cannot place files outside
  the cache (`split="../../x"`).
- **The cache folder** (prompts, model answers, downloads) is created readable by your user only (0700).
- **A panic in the Rust core** now raises a Python exception instead of terminating the interpreter
  (`panic = "unwind"`).
- **`evalsuite serve`:** at most 20,000 resamples per request, and internal errors no longer echo their
  message to the client.
- **CI:** new `security` job — bandit, zizmor (workflow security), cargo-audit (`--deny yanked`) and 20,000
  fuzzed Parquet files on every change. Workflows: every checkout drops its credentials unless the job pushes,
  the last unpinned actions are pinned by commit SHA, and the npm publishing job no longer restores a cache.
  The yanked `pin-project-lite` 0.2.18 was updated.
- `SECURITY.md` describes the threat model and what is hardened.

### Fixed
- The model-answer cache now includes a server chosen by environment variable (`OPENAI_BASE_URL`,
  `ANTHROPIC_BASE_URL`, `GEMINI_BASE_URL`, `COHERE_BASE_URL`, `AZURE_OPENAI_ENDPOINT`), so one model name on two
  servers no longer shares cached answers. Existing cache entries without such a variable stay valid.

## [2.1.6] - 2026-12-05

A bug clean found by fuzzing every public function: each of the ~340 functions was replayed with corrupted
versions of the calls the test suite makes (empty, one-element and mismatched inputs, NaN, infinity, huge
values, wrong types and shapes, bad options). Findings went from 567 to 160, with no hang or crash left; most
of the rest are NumPy's own `ValueError` for text inside numeric data, and overflow warnings for values near
1e300. Results for valid inputs are unchanged (seeded resampling gives the same draws).

### Fixed
- **Hangs.** `calibration_report`, `fairness_report` and `multilabel_report` ran for hours on a huge or
  infinite `n_resamples`; every resample, permutation and sample count is now checked (a whole number, at most
  10,000,000).
- **Raw errors on bad options** across 70 functions: `n_resamples`, `n_permutations`, `n_samples`,
  `n_bins`, `bins`, `k`, `num_classes`, `window`, `warmup`, `h`, `m`, `max_iter`, `ngram`, `n`, `char_order`,
  `word_order` and `random_state` (26 functions), and every option typed as a number (thresholds, levels,
  margins, prices, …; about 150 functions) now raise `InputValidationError` naming the option, instead of
  `TypeError` / `OverflowError` / `IndexError` from inside NumPy. `n_resamples=0` is still accepted where it
  means "no intervals".
- `conversation_report`, `multilabel_report` and `weat_effect_size` crashed (`IndexError`) with zero resamples or
  permutations.
- `crps(mean=..., sd=...)` with the wrong number of values raised a NumPy broadcasting error.
- `iou` / `dice` / segmentation metrics: `labels` holding NaN or huge values caused an `IndexError`.
- `ipw_metric` with predictions shorter than the labels raised `IndexError`.
- `moverscore_from_embeddings` with the wrong number of weight arrays raised `IndexError`.
- `stream_evaluate` with a column name not in the data raised `KeyError`.
- `fisher_exact_test` with astronomically large counts raised `OverflowError`; counts above 2⁵³ (not exact as
  floats) are rejected.
- `clustered_comparison` with NaN in the outcome raised `OverflowError`.
- `interval_coverage` with `level` outside (0, 1) raised a raw error.
- `power_mean_difference` with an infinite `n`, `delta` or `sd` raised `OverflowError`.
- `zero_division` given a huge integer, and `fbeta` given `beta=True`, raised `TypeError`.
- `pinball_loss` with nested `quantiles`, `reclassification` with nested `cutoffs`, and
  `conformal_classification` / `label_issues` with 2-D labels raised raw errors.
- Passing a single value or `None` where a list is expected (about 60 LLM, RAG, structured-output and system
  metrics) raised `TypeError: ... is not iterable`; it now says which argument must be a list.

### Added
- `evalsuite.core.options`: `as_int`, `as_float`, `as_list` and `make_rng`, the shared checks behind these fixes.

## [2.1.5] - 2026-12-05

Faster rank-based statistics, decision curves and code complexity. Results are unchanged.

### Changed
- **Ranks in the Rust core** (`rankdata`, and every rank-based statistic and metric: Spearman, Mann–Whitney,
  Kruskal–Wallis, confidence AUROC, …): a bucketed sort instead of NumPy's merge sort, about 4× faster on a
  million values, with the same ranks for every tie method. NaN still goes through NumPy.
- **Confidence AUROC** (`confidence_accuracy_correlation`): 4.8× faster than scikit-learn at a million answers
  (1.3× before).
- **Decision curves** without sample weights count who is at or above each threshold in the core instead of
  sorting: 12× faster than the textbook loop at a million patients (1.2× before). The counts are whole numbers,
  so the curve is identical; weighted curves keep the sorted path.
- **Code complexity / maintainability index**: programs and source lines are analysed once and reused
  (repeated reference solutions, identical samples), node dispatch by type, and tokenising line by line only when
  a statement spans lines. Against radon: 2.1× on 1,000 distinct small programs, 1.2× on standard-library
  modules, and 120× when programs repeat (the benchmark's case). Checked identical on 179 standard-library
  modules.
- **Isotonic recalibration** sorts with the core's stable bucketed sort and maps new probabilities with the
  core's port of `numpy.interp` (same search, same arithmetic): about 2× faster than scikit-learn (0.9–1× before),
  identical results.

## [2.1.4] - 2026-12-05

Run whole LLM evaluations in one call, many more model providers and benchmarks, and a CI gate that keeps every
metric at least as fast as its reference library. Results are unchanged.

### Added
- **`run_benchmark(name, models)`** and **`evalsuite run gsm8k -m openai:gpt-4o-mini`**: download the benchmark,
  prompt each model, score, and rank with intervals, paired tests and per-category scores (`--save-runs` keeps
  the answers). Code benchmarks are refused: EvalSuite never executes model-generated code.
- **LLM-as-judge in one call.** `run_judge(prompts, {model: responses}, judge=...)` asks the judge about every
  pair in both orders and returns `judge_report` (win rates with Wilson intervals, Bradley–Terry ratings with
  bootstrap intervals, position and length bias tests); `run_rubric(...)` scores every response on each
  criterion and returns `rubric_report` (means with t intervals).
- **Model providers** over plain HTTPS: Azure OpenAI (`azure:<deployment>`, `AZURE_OPENAI_ENDPOINT`), Cohere,
  Groq, Together, DeepSeek, OpenRouter, Fireworks, xAI, Perplexity, and local LM Studio and llama.cpp servers.
- **Benchmarks** in `load_benchmark`: HellaSwag, WinoGrande, PIQA, BoolQ, CommonsenseQA, OpenBookQA, SciQ,
  MMLU-Pro, GPQA Diamond (gated), MATH-500 and MBPP (17 in all). Shuffled options (SciQ, GPQA) use a fixed,
  platform-independent order.
- Scorers `"math"` (MATH's answer equivalence, `normalize_math_answer`) and `"yes_no"`.
- **Parity page** (`docs/parity.md`): every metric next to its reference library or formula, with the largest
  difference between the two results and the speed-up.
- **CI speed and parity gate** (`scripts/speed_check.py`): fails when a metric is slower than its reference
  library or disagrees with it.
- Rust crate: `forecasting::crps_ensemble`; its Clopper–Pearson interval now gives the Python package's bits.
  WebAssembly (npm): `crps` and `proportionCi`.

### Changed
- **CRPS** sorts ensembles of up to 64 members with a pruned Batcher network in the core: 1.3× faster than
  properscoring at 1,000 forecasts, 2.4× at 10,000, 2.8× at 100,000 (identical results).
- Lower per-call overhead: cheaper hand-off of arrays to the compiled core (every core call), dtype checks
  without `np.issubdtype`, and unweighted accuracy without `np.average` (accuracy on 100 items: 92 → 24 µs).
- WEAT's permutation test sums all permutations in one call (same permutations, same p-value).

## [2.1.3] - 2026-12-03

LLM evaluation no longer needs any other library, and the last two metrics slower than their reference
libraries now run in the Rust core. Results are unchanged unless a fix says otherwise.

### Changed
- **METEOR's stemmer** is EvalSuite's own Porter stemmer with NLTK's default extensions, identical to NLTK's
  `PorterStemmer` on every word tested (over 150,000); NLTK is no longer used.
- **SPICE's `synonyms="wordnet"`** reads a bundled WordNet 3.0 table (lemma index and exception lists, 1.3 MB,
  Princeton licence in `text/data/WORDNET_LICENSE`) with WordNet's "morphy" lemmatiser: the same synsets as
  `nltk.corpus.wordnet.synsets` for every lemma, exception form and inflection tested (630,000 words), with no
  corpus download.
- **MoverScore** always uses EvalSuite's exact transport solver (equal to POT's `ot.emd2`); POT is no longer
  used even when installed.
- **`run_model`** calls OpenAI (`/chat/completions`), Anthropic (`/v1/messages`) and Gemini (`generateContent`)
  over HTTPS with the standard library instead of the providers' SDKs. Keys still come only from environment
  variables (`OPENAI_API_KEY`, `ANTHROPIC_API_KEY`, `GEMINI_API_KEY` or `GOOGLE_API_KEY`) and never appear in
  errors; `OPENAI_BASE_URL`, `ANTHROPIC_BASE_URL` and `GEMINI_BASE_URL` select proxies. Retries, rate-limit
  handling (`Retry-After`) and caching are unchanged.
- **`load_benchmark`** downloads the Hugging Face Hub's Parquet files directly (cached; `HF_TOKEN` for gated sets,
  `HF_ENDPOINT` for mirrors) and reads them with EvalSuite's own Parquet reader (Thrift metadata, data pages v1
  and v2, PLAIN / dictionary / RLE / DELTA / BYTE_STREAM_SPLIT encodings, Snappy and gzip — zstd on Python 3.14+ —
  and nested lists, structs and maps), checked against pyarrow. `datasets` is no longer used.
- The `llm`, `benchmarks`, `openai`, `anthropic` and `gemini` extras install nothing (kept so old commands work).
- **CRPS** (ensemble form) runs in the Rust core: sorting networks across rows, NumPy's pairwise summation order
  and threads for large ensembles; identical to the NumPy code, and 1.2–2× faster than properscoring.
- **Clopper–Pearson intervals** run in the Rust core (the inverse incomplete beta function ported operation for
  operation, with CPython's `lgamma`): identical bits, about 18 µs per interval against statsmodels' 110 µs.
- The conda-forge recipe carries the released sdist's sha256; every GitHub release attaches the recipe filled for
  that release (`scripts/conda_recipe.py`).

### Fixed
- `betaincinv` (and the beta / F / t quantiles built on it) raised `OverflowError` or `ValueError` for very small
  shape parameters (below about 0.01); it now returns the quantile (0 when it is below the smallest float).

### Published
- The Rust crates `evalsuite`, `evalsuite-core` and `evalsuite-cli` are on crates.io (since 2.1.2; issue #3).

## [2.1.2] - 2026-12-03

Bug fixes found by fuzzing every public function, the speed lost in 2.1.1 won back, and the dependency updates
that were blocked. Results are unchanged unless a fix says otherwise.

### Fixed
- **Accuracy at very large degrees of freedom (from 2.1.1).** The t, F and beta tails lost about log10(df)
  digits when one parameter of the incomplete beta function was huge (relative error 7e-11 at df = 10⁶, 5e-9 at
  10⁸, up to 0.1 at 10¹⁶; a t-test on a million observations has df ≈ 10⁶). The continued fraction is now
  replaced there by DiDonato & Morris's asymptotic expansion (TOMS 708, BGRAT): exact to about 1e-13 for every
  df, which is also more accurate than SciPy's `t.sf` in this range.
- **A NaN probability made `report_card` hang** (and any other DeLong interval with the compiled core): the
  ranking kernel looped forever on NaN. It now terminates, sorts by a total order, and `roc_auc_ci` and
  `report_card` reject NaN / infinite scores with the same message as `roc_auc` (`roc_auc_ci` used to return
  an interval computed with the NaN in it).
- `bland_altman` and the internal linear regression handled values near 1e300 by overflowing (OverflowError);
  extreme magnitudes are now rescaled by an exact power of two. Ordinary data takes the unchanged path.
- Clear errors instead of raw `AttributeError` / `IndexError` / `TypeError` for wrong input types in
  `cost_quality_report`, `history_diff`, `history_html`, `load_benchmark`, `make_interactive`, `metric_info`,
  `format_compliance` (a non-string pattern) and `report_card` (text probabilities).
- `run_benchmarks` imported SciPy even when timing EvalSuite alone; SciPy (and every other reference library)
  is now optional there.
- The release check (`scripts/check_dist.py`) required SciPy and pandas as dependencies; it now requires NumPy
  only and fails if SciPy, pandas or statsmodels become required.
- The R package's vendoring dropped source files some crates compile in (fancy-regex 0.20 includes its
  documentation) and vendored dev-dependencies with paths too long for R's tar format.

### Changed
- Rust: fancy-regex 0.20 and criterion 0.8 (supersedes Dependabot #18 and #19); benches use
  `std::hint::black_box`.

### Performance
Every row of the benchmark suite is now as fast as in 2.1.0 or faster (2.1.1 had made a few slower):
- MoverScore's exact transport solver runs in the compiled core (bit-identical to the Python reference):
  48 ms (2.1.0) → 14 ms on the benchmark; the Python solver itself is 66× slower than the compiled one.
- Normal CDF / survival / density and lnΓ on arrays no longer go through a Python wrapper per element (whole
  numbers read lnΓ from a cached table of `math.lgamma` values); both bit-identical to the scalar paths.
  Fisher's exact test 0.23 → 0.13 ms.
- The studentized range (Nemenyi test, Tukey) integrates on fixed nodes in one batch: 13.8 ms (2.1.1) →
  1.8 ms; agreement with SciPy about 5e-14.
- Binary erosion (boundary IoU, surface distances) by shifted boolean ANDs: 2.1 → 1.8 ms.
- t quantiles (every t-based interval and the Bayesian correlated t-test) start from Hill's approximation and
  finish with Halley steps: 45 → 13 µs each, exact to about 3e-14. Beta quantiles (Clopper–Pearson intervals)
  skip one incomplete-beta evaluation: `proportion_ci` 0.44 → 0.13 ms.
- Isotonic recalibration sorts once instead of twice: 18 → 9 ms at 100 000 rows (faster than scikit-learn's
  16 ms), identical output.

## [2.1.1] - 2026-12-02

EvalSuite now depends on NumPy alone. Every formula it used to take from SciPy, statsmodels or pandas is
written in the package itself and checked in the test suite against the library it replaces; results are
unchanged (agreement to rounding, about 1e-12, unless noted below).

### Changed
- **No SciPy.** New `evalsuite._special` (normal, t, F, chi-square, beta and binomial distributions; regularized
  incomplete beta and gamma functions and their inverses, from continued fractions and series refined by
  safeguarded Halley steps) and `evalsuite._stats` (ranks; Pearson, Spearman, linear regression; exact binomial,
  Wilcoxon signed-rank with the exact / permutation / normal choices of SciPy 1.15+ (with an older SciPy
  installed, 2.1.0 followed that SciPy for small samples with ties or zeros), Mann–Whitney U with the exact null
  distribution, Kruskal–Wallis, Friedman, chi-square contingency, Welch and pooled t, two-sample
  Kolmogorov–Smirnov with the exact and Simard–L'Ecuyer distributions, Wasserstein and Jensen–Shannon
  distances, the studentized range, the non-central t, Brent's root finder and bounded minimiser).
- **No scipy.spatial / scipy.ndimage / scipy.optimize.** `evalsuite._spatial`: exact nearest-neighbour and
  fixed-radius pair search (a k-d tree in the compiled core, with an identical Python fallback), binary erosion,
  and an exact optimal-transport solver (successive shortest paths) for MoverScore's earth mover's distance.
- **No statsmodels.** `clustered_comparison` uses `evalsuite._models`: GEE with an exchangeable working
  correlation (a port of statsmodels' algorithm; agrees to about 1e-8) and a REML random-intercept mixed model
  with statsmodels' observed-information standard errors (agrees to statsmodels' optimizer tolerance, about
  1e-6). The `stats` extra is kept but installs nothing.
- **pandas is optional** (`pip install evalsuite-python[pandas]`): needed only for `to_dataframe()` and Parquet
  files. Without it, `auto_report` and the command line read CSV, TSV, JSON and JSON-lines files with a built-in
  reader that infers column types as `pandas.read_csv` does.
- The Shapiro–Wilk test is always Royston's algorithm as SciPy 1.18 computes it; with an older SciPy installed,
  2.1.0 used SciPy's Fortran routine, which differs in about the 9th digit of W.
- `import evalsuite` plus a first statistical test takes about 90 ms instead of about 320 ms.

### Fixed
- Accuracy in the far tails, where EvalSuite is now exact and SciPy is not: the t quantile next to the median
  (e.g. `stdtrit(1, 0.49999999999999994)`, the Cauchy closed form), the non-central t CDF deep in the lower
  tail (SciPy returns NaN), and normal tail probabilities below 1e-308 (SciPy underflows to 0).
- The mixed model in `clustered_comparison(method="mixed")` no longer depends on statsmodels' optimizer, which
  could stop at an intercept of exactly 0 with a huge standard error when the cluster variance was small; the
  reported model contrasts were unaffected.

## [2.1.0] - 2026-11-30

Existing results are unchanged; everything below is new API, opt-in options or speed-ups with identical results,
apart from the fixes listed.

### Added
- **Statistics**: `sample_size_sensitivity_specificity` (Buderer 1996); `clustered_comparison` (GEE or linear mixed
  model for repeated measures per patient, site or reader; `pip install evalsuite-python[stats]`);
  `compare(..., correction_scope="all")` to adjust p-values across every metric at once.
- **Conformal**: `conformal_risk_control`, `conformal_multilabel` (false-negative-rate control) and
  `adaptive_conformal` (adaptive conformal inference for time series).
- **Clinical**: `decision_curve(..., n_resamples=)` bootstrap intervals and paired two-model differences;
  `n_resamples=` intervals for `time_dependent_auc`, `brier_score_survival` and `integrated_brier_score`;
  `survival_calibration` (observed vs predicted survival at a time, O/E ratio, ICI); `find_failing_slices`
  (subgroup failure search with FDR-adjusted tests); TRIPOD-LLM and DECIDE-AI checklists in `report_card`.
- **LLM**: `bradley_terry(..., n_resamples=)` rating and rank intervals; `run_model` with Gemini, Mistral and any
  OpenAI-compatible server (Ollama, vLLM, `base_url=`), rate-limit back-off honouring `Retry-After`, no retries on
  errors that cannot succeed, and atomic cache writes with automatic repair of damaged entries.
- **Data quality**: `data_issues` (duplicates, near duplicates, conflicting labels, outliers, constant / sparse /
  mixed-type columns, repeated IDs); `label_issues_multilabel` (matches cleanlab) and `label_issues_regression`;
  `annotator_report` (per-annotator agreement and kappa, Krippendorff's alpha, flagged annotators).
- **Vision**: `panoptic_quality` (PQ / SQ / RQ, matches panopticapi) and `keypoint_oks` / `keypoint_ap` (matches
  pycocotools' keypoint evaluation).
- **Ease of use**: interactive HTML reports (sortable tables, row filter, section menu, metric definitions on hover,
  light / dark switch; `auto_report(..., interactive=False)` for the static page); `es.explain("mcc")`;
  `evalsuite report --dry-run`, `--target / --pred / --prob`; `evalsuite compare file.csv` finds `pred_<model>` /
  `prob_<model>` columns; `detect_models`.
- **Workflow**: `assert_metric` / `assert_no_regression` and a pytest plugin with those fixtures;
  `evalsuite evaluate --record / --check-history`; `evalsuite history diff | html` (trend page with intervals);
  `history` / `model` / `record` inputs for the GitHub Action; `evalsuite serve --token` (or `$EVALSUITE_TOKEN`)
  and a request time limit.
- **Engine**: `StreamingClassification`, `StreamingRegression` and `stream_evaluate` for data larger than memory
  (results equal `evaluate` on all the data); standalone `label_ranking_average_precision`, `coverage_error` and
  `ranking_loss` (match scikit-learn; LRAP about 100× faster).
- Getting-started guides in the documentation (conformal, data quality, checklists, LLMs, workflow) and a computer
  vision API page.

### Changed
- Faster, with identical results: the Bayesian correlated t-test (about 10×), MinHash text signatures in the
  compiled core (about 8×), and near-duplicate text search, which now groups identical texts first (3,000 notes:
  10 s → 0.05 s).

### Fixed
- The per-metric benchmark's multi-label rows now time single metrics against single scikit-learn functions.

## [2.0.0] - 2026-11-28

A major feature release. Existing results are unchanged; every addition is new API.

### Added
- **Conformal prediction**: `conformal_classification` (LAC, APS, RAPS; per-class or per-group coverage) and
  `conformal_regression` (absolute, normalized, CQR), with coverage, set-size and width reports.
- **`evalsuite report data.csv`** / `auto_report`: detects the task and columns and writes a full HTML report.
- **Data quality**: `leakage_report` (exact / near duplicates, shared IDs, MinHash text near-duplicates, target
  leakage), `label_issues` (confident learning, matches cleanlab), `dataset_card`.
- **Checklists**: STARD (with the 2×2 table) and CONSORT-AI, auto-filled like TRIPOD+AI.
- **Statistics**: `noninferiority_test`, `equivalence_test` (TOST), `nemenyi_test` (matches scikit-posthocs),
  `ipw_metric`; plots `critical_difference` and `forest`.
- **Clinical**: `reclassification` (categorical and continuous NRI, IDI) and `external_validation`.
- **LLM and AI systems**: `run_model` (OpenAI, Anthropic or any callable; on-disk cache, concurrency, retries;
  keys only from environment variables), `agent_report`, `conversation_report`, `cost_quality_report` with a
  Pareto front, `contamination_check`.
- **Workflow**: `log_to_mlflow`, `log_to_wandb`, `record_history` / `check_regression` (`evalsuite history`),
  `evalsuite serve`, `df.evalsuite` for pandas and Polars, a Dockerfile.
- **Ease of use**: did-you-mean suggestions for misspelt functions and metrics, `_repr_html_` on every report,
  `EvalSuiteDeprecationWarning` and a deprecation policy.
- **Trust and reach**: documentation site (MkDocs), conda recipe, build provenance attestation and CycloneDX
  SBOM on releases, OpenSSF Scorecard; Hypothesis property tests.
- The per-metric benchmark now covers the 1.3 and 2.0 functions against pingouin, cleanlab, scikit-posthocs,
  baycomp, properscoring and scikit-learn.

### Changed
- Faster, with identical results: isotonic recalibration (pool-adjacent-violators in the compiled core; about 2×
  at 100,000 rows), `nemenyi_test` (about 5×) and `bayes_correlated_ttest` (about 5×; posterior draws are made
  only when `.samples` is used).

### Fixed
- `label_issues` now matches cleanlab's confident learning exactly (an example whose most likely class is its
  given label is never flagged; with several confident classes the most likely one is suggested).

## [1.4.0] - 2026-11-28

Smoother, cleaner and easier to keep tidy. Results are unchanged.

### Added

- **Cache management.** One cache folder (`EVALSUITE_CACHE`, else the platform cache directory) for downloaded
  benchmark data (`load_benchmark` now downloads there by default) and the update-check record.
  `es.cache_info()` / `es.clear_cache(older_than=, max_size=, dry_run=)` and `evalsuite cache info|clear`.
- **Automatic cache clearing**, at most once a day in a background thread after import: entries unused for 90
  days, then the least recently used until the cache is below 2 GB (`EVALSUITE_CACHE_MAX_AGE`,
  `EVALSUITE_CACHE_MAX_SIZE`, `EVALSUITE_CACHE_AUTO_CLEAN=0`). Whole entries only, renamed out of the way before
  deletion so an interrupted run never leaves half a download; folders without EvalSuite's marker file are
  never touched.

### Fixed

- Package-wide fuzz of every public function: non-numeric values (strings, None) in numeric arguments raised a
  raw `ValueError("could not convert string to float")` in about 30 functions; they now raise
  `InputValidationError` naming the argument and the offending value.
- Clear errors for wrong argument types: `compare` given an array instead of a dict of models, `ranking_report`
  given arrays, sample-size functions given arrays, `list_metrics` given a non-string, `normalize_answer`,
  `extract_json` and `format_multiple_choice` given non-strings, tool-call metrics given numeric matrices.
- `evaluate` with infinite or NaN labels no longer emits a NumPy `RuntimeWarning` before its error.
- The type checker reports no issues.

### Changed

- Wheels exclude `__pycache__`, `.pyc` files and any stray local build of the compiled core. Wheel sizes are
  unchanged (about 0.75–1.06 MB per platform, 0.41 MB pure Python): the package already shipped no tests,
  notebooks, benchmark data or duplicate files.
- A test checks that each feature area (text, LLM systems, vision, clinical, survival, forecasting, drift,
  judging, RAG, fairness, multi-label, agreement, Bayesian, recalibration, calibration, reports, cache, CLI)
  imports without SciPy, pandas, Matplotlib, scikit-learn or PyTorch.

## [1.3.5] - 2026-11-28

A deep clean of the 1.3 modules and bounded-memory resampling. Results are unchanged except where a bug is
fixed below.

### Fixed

- `ranking_report` counted a document listed more than once in a run once per listing (AP and recall could
  exceed 1); a document now counts once, at its best rank. NaN document scores are rejected.
- `recalibrate(..., method="temperature")` with string labels mapped labels to columns by the labels present in
  `y_true`, which is wrong when a class is missing; it now requires `classes=` (the label of each column) when
  the labels and columns do not line up, and rejects unknown labels.
- `multilabel_report` no longer reports undefined metrics (e.g. ROC AUC when no label is positive) as NaN rows;
  they are listed in `settings["undefined"]` and in the summary.
- `diebold_mariano` gives a clear error when the loss differential overflows instead of a NumPy warning;
  `icc` explains when subjects do not differ in their mean rating.
- Every report (`JudgeReport`, `RubricReport`, `RAGReport`, `ICCResult`, `BlandAltman`, `BayesComparison`,
  `ForecastReport`, `MultilabelReport`, `RankingReport`) now has `to_html`; `RubricReport` gains `to_json`.

### Changed

- Bootstrap resamples in `bootstrap_ci`, `compare` and `paired_bootstrap_test` are drawn in chunks: peak memory
  on 100,000 observations falls from about 1.6 GB to about 90 MB (and the interval is about 30% faster), with
  bit-identical results.

## [1.3.0] - 2026-11-28

### Added

- **Calibration suite.** `recalibrate(y, p, method=...)` fits Platt scaling, isotonic regression, temperature
  scaling (binary or multiclass probability matrices), beta calibration or histogram binning on held-out data
  and returns a calibrator to apply to new predictions. `calibration_report(..., n_resamples=)` adds percentile
  bootstrap intervals for the Brier score, ECE, MCE, calibration intercept and slope. Platt and isotonic match
  scikit-learn.
- **Multi-label and ranking.** `multilabel_report` (subset accuracy, Hamming loss, micro / macro / sample F1,
  precision, recall, Jaccard, label-ranking average precision, coverage error, ranking loss, micro / macro ROC
  AUC, per-label table, bootstrap intervals; values match scikit-learn). `ranking_report` (nDCG@k, AP@k, RR,
  P@k, R@k per query, matching trec_eval; bootstrap intervals over queries; paired randomization tests against a
  baseline with Holm adjustment).
- **Forecasting.** `mase`, `rmsse`, `pinball_loss`, `interval_score`, `msis`, `interval_coverage`, `crps`
  (ensemble or normal), `diebold_mariano` (Harvey–Leybourne–Newbold correction) and `forecast_report`.
  Validated against sktime, scikit-learn, properscoring and the dieboldmariano package.
- **Drift.** `drift_report(reference, current)`: per feature Kolmogorov–Smirnov or chi-square tests,
  population stability index, Wasserstein (in reference SDs) or Jensen–Shannon distance, missing-rate changes;
  Holm-adjusted and flagged only when the shift is material. Accepts pandas, Polars and Arrow tables, dicts and
  arrays.
- **Agreement studies.** `icc` (all six Shrout–Fleiss / McGraw–Wong forms with F tests and exact or
  Satterthwaite intervals; wide or long data; matches pingouin), `bland_altman` (bias, limits of agreement with
  intervals, proportional bias, plot) and `lins_ccc`.
- **Bayesian comparison.** `bayes_compare` (Bayesian bootstrap posterior of a metric difference; P(A better),
  P(practically equivalent), P(B better)) and `bayes_correlated_ttest` for cross-validation scores (Benavoli et
  al. 2017; matches baycomp).

### Changed

- Multi-label metrics and their bootstrap are vectorized (about 12× faster than a per-example loop);
  Bayesian ROC AUC / average-precision draws are computed all at once.

## [1.2.1] - 2026-11-26

Faster to import, faster to resample, and a deep clean of the 1.2 modules.

### Changed

- **Load only what you use.** `import evalsuite` no longer imports NumPy, SciPy or any EvalSuite module: every
  function, class and submodule is imported the first time it is used (PEP 562). Import time drops from about
  100 ms to about 30 ms and the command line starts in about 55 ms instead of 145 ms. Code is unchanged:
  `es.accuracy`, `from evalsuite import *`, `es.list_metrics()` and IDE completion work as before.
- **Speed.**
  - Cluster bootstrap (`evaluate(..., clusters=)`, `bootstrap_ci(..., clusters=)`): confusion-matrix metrics
    from per-cluster counts, ROC AUC / average precision and mean losses from cluster multiplicities;
    `bootstrap_ci` about 10× faster and `evaluate` about 3× faster on 100,000 observations.
  - Concordance index in the compiled core: about 29× faster (bit-identical); bootstrap intervals run
    resamples in parallel.
  - `judge_report` Bradley–Terry bootstrap about 10× faster; `fairness_report` about 2× faster.

### Fixed

- `es.rag_report` and `es.html_report` could become modules instead of functions after their modules were
  imported (lazy loading guards this).
- `rubric_report` rejects non-numeric or NaN scores with a clear message instead of a raw error or a NaN row.
- `fairness_report` rejects missing group values instead of silently forming a "None" group.
- `sample_size_proportion` rejects a half-width of 0.5 or more.
- Singular wording in reports ("1 comparison", "1 question") and clearer length errors for survival and
  fairness inputs.
- A power test's tolerance for older SciPy on Python 3.9.

## [1.2.0] - 2026-11-26

EvalSuite for LLM evaluation and research-grade statistics.

### Added
- **LLM benchmark presets**: `es.leaderboard(..., benchmark="gsm8k" | "mmlu" | "arc" | "arc-easy" |
  "truthfulqa" | "humaneval")` sets the scorer; `es.load_benchmark(name)` returns prompts, gold answers and
  categories (MMLU subjects) from the Hugging Face Hub (`[benchmarks]` extra); `es.format_multiple_choice`.
  HumanEval records carry `passed` or `n_samples` / `n_correct` from your own sandbox (EvalSuite never runs
  model-generated code). `evalsuite leaderboard --benchmark`.
- **`es.judge_report`**: win rates (Wilson) and Bradley–Terry ratings (bootstrap) from pairwise verdicts, with
  position consistency and first-position preference, length bias, self-preference and agreement with human
  verdicts (Cohen's kappa with a bootstrap interval); each bias tested and flagged only when significant.
  **`es.rubric_report`**: rubric means with t intervals, inter-rater Krippendorff's alpha, Spearman
  correlation with human scores.
- **`es.rag_report`**: hit rate / recall / MRR at k, exact match, token F1 and grounded rate with intervals, and
  every question classified as correct, retrieval failure, generation failure, unsupported-but-correct or
  unknown cause, with the biggest problem named.
- **`es.html_report`**: one self-contained HTML file (no scripts, no external requests) from any EvalSuite
  results, Matplotlib figures and Markdown text, with a provenance footer.
- **Planning**: `sample_size_proportion`, `sample_size_two_proportions` (paired McNemar, Connor 1987;
  unpaired, Fleiss et al.), `sample_size_auc` (Hanley & McNeil; Obuchowski), `sample_size_mean_difference`, and
  `power_*` counterparts; checked against statsmodels and by simulation.
- **Clustered intervals**: `bootstrap_ci(..., clusters=)` and `evaluate(..., clusters=)` resample whole clusters
  (patients, documents, sites) for every interval and paired baseline test; in a simulation with 60 patients
  of 10 scans, 95% intervals covered the truth 93% of the time against 77% for ordinary intervals.
- **`es.fairness_report`**: per-group selection rate, TPR, FPR, PPV, accuracy (Wilson), ROC AUC (DeLong) and
  calibration-in-the-large; demographic parity difference / ratio, equalized odds, equal opportunity and
  predictive parity gaps with bootstrap intervals; intersectional groups; Fisher tests against a reference
  group, Holm-adjusted. Gap values identical to Fairlearn's.
- **Survival metrics**: `concordance_index` (Harrell; Uno's IPCW with `ipcw=True`, optional bootstrap
  interval), `time_dependent_auc`, `brier_score_survival`, `integrated_brier_score`, `kaplan_meier`;
  identical to scikit-survival (to 1e-15), Harrell's C 17× faster on 100,000 subjects.
- **GitHub Action** (`uses: mkcs28/evalsuite-python@v1.2.0`): evaluates a predictions file on every pull
  request, comments metrics with intervals and paired tests (updating its own comment), writes the job summary
  and can fail on a significant regression. The CLI gains `evaluate --baseline-pred/--baseline-prob
  --clusters --ci --fail-on-regression`.
- CI builds and tests the R package on Windows; an upgrade banner in the README for users of older versions.

### Changed
- `EvaluationResult.to_html()` shows intervals and baseline tests, like the Markdown and LaTeX exports.
- Per-metric benchmark table (all registered metrics) re-run on 1.2.0.

## [1.1.2] - 2026-11-26

### Added
- **Staying current**: on import, a one-line notice (at most once a day) when a newer release is on PyPI. The
  lookup runs in a background thread with a one-day cache, so importing never waits on the network; it is off in
  CI and under pytest, and `EVALSUITE_NO_UPDATE_CHECK=1` turns it off. `evalsuite upgrade` / `es.upgrade()`
  install the latest release into the running Python environment; `evalsuite version --check` and
  `es.check_for_update()` report installed and latest versions. The Rust CLI gains `evalsuite upgrade`
  (`cargo install evalsuite-cli`). pip itself never upgrades an installed package unless asked, and no package
  can change that.

### Changed
- READMEs refreshed: a "What's new" summary, upgrade instructions, sections for intervals and baselines, report
  cards, leaderboards, monitoring, integrations and the JavaScript / C / R / Julia bindings; the main
  performance table and BENCHMARKS.md re-measured on 1.1.2 (78 of 78 comparisons agree with the reference
  libraries, 77 faster, 3.86× geometric mean).
- `evaluate()` regression intervals: one pass of dot products for MAE, MSE, RMSE and mean bias instead of a
  temporary array per metric (regression `evaluate()` with intervals 2× faster at 1,000,000 samples, now ahead
  of scikit-learn again).

## [1.1.1] - 2026-11-26

A hardening and speed release: every metric of the engine's JSON bridge (npm, C, R, Julia) was fuzzed with
random and malformed arguments, and the bugs found are fixed. Results of valid calls are unchanged.

### Fixed
- `evaluate()` treated integer-valued truth with non-integer predictions (`[1., 2., 3.]` vs `[1., 2.5, 2.]`) as
  classification; it is now regression. Probabilities passed as `y_pred` for a 0/1 outcome now raise a clear
  error pointing to `y_prob=` instead of a confusing label error.
- `evaluate()` accepts single-column inputs of shape (n, 1) (one-column DataFrames, reshaped arrays) as vectors;
  they were rejected as malformed multilabel matrices.
- Engine (npm, C, R, Julia):
  - Undefined or infinite results (MCC with one class, a likelihood ratio with no false positives) came back as
    `null`; they are now NaN / Infinity in JavaScript, R and Julia (the strings "NaN", "Infinity",
    "-Infinity" in raw JSON).
  - Very large `n_bins`, `bins`, `num_classes`, `shape` or `n_resamples` values could abort the process on an
    allocation failure; they are now range-checked errors.
  - Invalid option values (`average`, `strategy`, `gains`, `threshold`, `level`, `alpha`, `k`, ...) were silently
    replaced by defaults; they are now errors naming the allowed values.
  - Segmentation masks with non-integer labels were truncated; they are now rejected.
  - Bootstrap intervals for Dice / IoU resampled pixels instead of images; they now raise an error pointing to
    the Python `bootstrap_ci`.
  - The C API catches internal panics and reports them as errors (built with `panic = "unwind"`), so a bug can
    no longer end the R or Julia session.
- The engine's bridge is fuzzed in CI (no panics on random or malformed input for any metric).

### Changed
- Bootstrap intervals through the engine are 2.4–6× faster (per-observation arrays parsed once into typed
  columns instead of re-reading JSON for every resample).
- BLEU's tokenization cache uses less memory and no allocation per lookup.

## [1.1.0] - 2026-11-26

### Added
- **The engine everywhere**: npm, C, R and Julia now cover clinical metrics (sensitivity, PPV, NPV, likelihood
  ratios, diagnostic odds ratio, Youden's J, net benefit), calibration (slope, intercept, ECE, MCE,
  Hosmer–Lemeshow), retrieval (NDCG, MRR, MAP, precision / recall / hit rate at k) and segmentation (Dice, IoU),
  in addition to the 1.0 set.
- **Confidence intervals in every language**: `ci: "analytic"` (Wilson for proportions, DeLong for ROC AUC,
  bootstrap otherwise) or `ci: "bootstrap"` (seeded BCa) returns `ci_low` / `ci_high` alongside the value.
- **Leaderboard in the engine** (`leaderboard`): Wilson intervals, McNemar tests with Holm adjustment and
  significance-aware ranks, available from JavaScript, C, R and Julia.
- **R package distribution**: a self-contained source package (Rust sources vendored, offline build, Windows
  support) checked with `R CMD check`, attached to each release and published to the `r-package` branch for
  R-universe. **Julia**: a BinaryBuilder recipe for `EvalSuite_jll`.
- **Example notebooks** (Colab): classification quickstart, clinical TRIPOD+AI, LLM leaderboard, monitoring,
  vision.

### Changed
- BLEU 1.3× and HD95 1.6× faster than the Python reference path (memoised 13a tokenization, byte-level
  tokenizer, per-segment vocabularies, packed n-gram matching; row-parallel surface scan, allocation-free label
  checks). Results unchanged.

## [1.0.0] - 2026-11-25

EvalSuite 1.0: answers with uncertainty by default, and one engine in every language.

### Added
- **Confidence intervals by default in `evaluate()`** (`ci="analytic"`: Wilson for proportions, DeLong for
  ROC AUC, t-intervals for error metrics; `ci="bootstrap"` or `ci=False`) and **baseline tests**
  (`baseline_pred=` / `baseline_prob=`: paired difference with interval and p-value, Holm-adjusted). Summaries,
  Markdown, LaTeX and DataFrame exports show the interval and the comparison.
- **LLM leaderboard harness** (`es.leaderboard`, `evalsuite leaderboard`): scorers (exact match, GSM8K, boxed,
  choice, numeric, ...), Wilson / bootstrap intervals, McNemar or paired-bootstrap tests with Holm adjustment,
  significance-aware ranks, per-category tables, extraction-failure, contamination (n-gram overlap) and
  judge position-consistency checks; Markdown, LaTeX, HTML, CSV and JSON output.
- **Integrations** (`evalsuite.integrations`): scikit-learn scorers, Hugging Face `compute_metrics`, Keras and
  PyTorch Lightning callbacks, MLflow and Weights & Biases logging (optional extras).
- **Monitoring** (`es.Monitor`, `evalsuite::monitor`): sliding-window metrics, PSI and Kolmogorov–Smirnov drift
  against reference scores, threshold alerts with callbacks, `snapshot()` with intervals.
- **Report cards** (`es.report_card`): the TRIPOD+AI performance section (sample, discrimination, calibration,
  Brier, threshold measures, net benefit, subgroups) with intervals, a results paragraph and the checklist; model
  cards from `context`; Markdown, LaTeX, HTML, JSON, CSV and Word (`[docx]` extra).
- **One engine, every language**: `evalsuite::bridge` (JSON in, JSON out); the `evalsuite` npm package
  (WebAssembly, Node and browser); a C API (`evalsuite-capi`, `evalsuite.h`); R (`bindings/r`) and Julia
  (`bindings/julia`) packages. CI checks that every language gives the engine's value.

### Changed
- Faster Rust text metrics: an allocation-free 13a tokenizer and parallel sentence statistics (TER 1.9×,
  chrF 1.6×, BLEU 1.2× versus 0.8.5); HD95 percentiles by selection instead of sorting.

## [0.8.5] - 2026-11-25

The Rust edition is complete, gains a command-line tool, and the Python retrieval metrics run on it.

### Added
- **`code_complexity`, full CodeBLEU and a Python syntax check in the crate** (`code::code_complexity`,
  `code::codebleu_python`, `code::python_syntax_ok`, `code::strip_python_comments`): Python source is parsed
  with `rustpython-parser` into a CPython-shaped tree and tokenized as Python 3.12's `tokenize`, with radon's
  complexity, Halstead and raw-line rules and CodeBLEU's sub-tree and data-flow matching. Every registered metric
  of the Python package now has a Rust counterpart.
- **`evalsuite-cli`** (`cargo install evalsuite-cli`): the `evalsuite` command evaluates CSV, TSV, JSON and
  JSON-lines files (`evaluate` for classification or regression, `diagnostic`, `calibration`, `text`,
  `metrics`) as text, JSON, CSV or Markdown, with the same numbers as the Python CLI.
- **`clinical::diagnostic_report`** in the crate: the 2×2 table and every measure with its interval.
- **Property tests** for the crate (invariants independent of the fixtures) and **Criterion benchmarks**
  (`cargo bench -p evalsuite`); results in BENCHMARKS.md.
- **Python retrieval metrics on Rust**: Precision, Recall and Hit rate @k, MRR, MAP and NDCG validate and look
  up ids with Python's own dict and set semantics from Rust and repeat the arithmetic exactly (bit-identical,
  checked by `tests/test_native.py` on mixed id types and graded judgements): 3–3.5× faster.

### Changed
- Faster crate kernels: label encoding in one hashed pass, unweighted accuracy without encoding (11–21× the
  Python speed), selection instead of sorting for the median (2×), parallel BLEU tokenization.
- The crate's parity fixtures cover 36,514 cases (460 new ones for Python source analysis); `crates.yml`
  publishes `evalsuite-core`, `evalsuite` and `evalsuite-cli` together.

### Fixed
- `proportion_ci(method="wilson")` (Python and Rust) keeps the estimate inside the interval at 0 and n
  successes: rounding gave an upper bound of 0.9999999999999999 at n of n (Rust: a lower bound of 3e-17 at 0).

### Not moved to Rust
- Regression metrics: NumPy already handles the arrays and most of the time is input validation that stays in
  Python, so a Rust call would gain little.
- Judge statistics (Bradley–Terry, Krippendorff's alpha) and other NumPy-vectorised groups: their results depend
  on NumPy's SIMD `log` / `exp` and BLAS matrix products, which Rust cannot reproduce bit for bit on every CPU,
  and the package's rule is that native results equal the Python ones exactly.

## [0.8.0] - 2026-11-25

A full Rust edition of EvalSuite: the new [`evalsuite`](https://crates.io/crates/evalsuite) crate on crates.io.
The Python package is unchanged apart from its version number.

### Added
- **`evalsuite` crate** (pure Rust, `#![forbid(unsafe_code)]`): every registered metric and statistics function
  of the Python package except `code_complexity` — classification, regression, clinical, calibration and
  uncertainty, hypothesis tests and bootstrap intervals, retrieval, segmentation, detection, text generation,
  QA and reasoning, embedding metrics, SPICE, LLM-judge statistics, structured outputs and tool use, RAG,
  factuality, and the LLM-systems groups (agents, efficiency, long context, multilingual, robustness, safety,
  code). It includes a built-in JSON Schema validator, PII detectors and an exact earth mover's distance.
- **Verified against the Python package**: `scripts/rust_fixtures.py` records 36,054 randomised cases (ties,
  degenerate and invalid inputs included) and the crate's tests replay them all, to a relative tolerance of
  1e-12 for most metrics (1e-9 for iterative ones); every input Python rejects is rejected too. CI runs them.
- **Publishing workflow** `.github/workflows/crates.yml`: on a version tag it tests, then publishes
  `evalsuite-core` and `evalsuite` with the `CARGO_REGISTRY_TOKEN` secret, behind the `crates-io` environment.
  Versions already on crates.io are skipped.

### Differences in the crate (documented in its README)
- `code_complexity` is not ported (it relies on CPython's `ast` and `tokenize`); `syntax_validity_rate` takes a
  checker and `codebleu` takes the syntax / data-flow match scores from the caller's parser.
- METEOR, ROUGE and SPICE take optional stemmer / synonym functions instead of NLTK's Porter stemmer and WordNet.
- MAUVE's clustering, `add_typos` and WEAT's random re-partitions use the crate's seeded generator (the Python
  package's `resampling="native"` stream), not NumPy's.
- `stats::compare` uses paired bootstrap tests throughout; surface distances support 2-D and 3-D masks.

## [0.7.1] - 2026-11-25

More statistics, vision and QA work in the compiled core. Every default result is unchanged (bit-identical to
the Python fallback, checked by `tests/test_native.py`); the new `resampling="native"` option of
`weat_effect_size` is opt-in.

### Added
- **Bootstrap of ROC AUC and average precision** (`bootstrap_ci`, `paired_bootstrap_test`, `compare`): every
  resample's curve in one parallel compiled call. With unit weights a resample is one linear pass over the data's
  presorted order with multiplicities (counts are exact integers, so no re-sort); with weights each resample is
  gathered and stably sorted. The BCa jackknife reuses one presort for every left-out block. A 2,000-resample BCa
  interval on 100,000 observations: 28.9 s → 5.9 s (4.0 s with `resampling="native"`, 2 cores).
- **DeLong test and DeLong AUC intervals**: one sort per model yields all three mid-rankings (exact
  half-integers) instead of three SciPy `rankdata` calls: 3×.
- **QA metrics**: SQuAD answer normalisation, exact match and token F1 in the core for ASCII text (Unicode text
  keeps Python's case mapping): `token_f1` 6.3×, `exact_match` 2.4×, and `majority_vote_accuracy` normalises in
  one batch.
- **Hausdorff distance / HD95 / average symmetric surface distance**: surfaces extracted in parallel and exact
  nearest-surface distances from a dense-bitmap shell search with an exact k-d tree fallback, using the same
  arithmetic as the direct comparison: 1.2–6× faster on 2-D and 3-D masks, identical results.
- **Calibration** (`calibration_curve`, `expected_calibration_error`, and the metrics built on them): bin search
  and the three weighted bin sums in one pass: 4.4× at 1,000,000 samples.
- **WEAT permutation test**: exact enumeration of the splits in the core (53×, identical p-values), and
  opt-in `resampling="native"` for the random splits (26×; seeded and thread-count independent, a different
  random stream from NumPy's).
- Tool-call metrics reuse one JSON encoder for their call keys (byte-identical keys, 1.3×).
- Parity tests for every new kernel, and the thread-count invariance test now covers the new parallel paths.

### Not ported
- No concordance / C-index metric exists in EvalSuite, so there was nothing to port (adding one is a feature,
  not a port).
- Turning words into ids for the text metrics: a compiled interner gave no gain, because the Python 3.9 stable
  ABI the wheels target has to copy every string, which costs as much as Python's dict lookup.
- EvalSuite has no fairness module; the multilingual per-language split is a dictionary lookup.
- Multiple-testing corrections (`adjust_pvalues`): a compiled sort was slower than NumPy 2's SIMD sort at
  10,000–100,000 p-values and only marginally faster at 1,000,000, so the NumPy code stays.

## [0.7.0] - 2026-11-24

More of EvalSuite runs in the compiled Rust core. Every result is unchanged: each new kernel is bit-identical to
the Python implementation it replaces (checked by `tests/test_native.py`), which stays as the fallback.

### Added
- **ROC AUC and average precision** in the core: one stable sort per column, columns in parallel, with NumPy's
  pairwise summation reproduced exactly. `evaluate()` now shares that sort between ROC AUC and average precision
  (cached on its context), so it sorts each probability column once instead of twice. `evaluate()` with
  probabilities: 2.5× faster (binary) to 4.3× (5-class, 1M samples); `roc_auc` 2.6×, `average_precision` 2×.
- **LLM-systems consistency metrics** (`paraphrase_consistency`, `response_stability`,
  `cross_document_consistency`, `cross_lingual_consistency`, `majority_vote_accuracy`): answer groups are
  counted in the core (equal pairs from answer counts, O(m) instead of O(m²) pair comparisons): 1.4–4.8×.
- **Rows of numbers read directly by the core** (no per-row NumPy arrays): `groundedness` 5×,
  `citation_coverage` 7.8×, `toxicity_score` 6×, `exposure` 3×.
- **Pairwise preferences**: sequential `elo_ratings` 3.6×, and the Bradley–Terry win matrix.
- Parity tests for every new kernel (ties, sample weights, micro/macro/weighted/per-class, one-vs-one,
  non-string answers, invalid inputs raising the same errors).

### Not ported, on purpose
- Retrieval metrics: already 11–15× faster than ranx in Python; mapping document ids to the core cost more than
  it saved.
- Krippendorff's alpha: already one vectorised NumPy pass; a compiled version was only 1.5× faster and could not
  reproduce NumPy's matrix-multiply rounding, so results would have changed in the last digit.
- Fleiss' kappa and judge agreement are single vectorised integer passes; metrics built on Python's `ast`, JSON
  or regular expressions (syntax validity, tool-call keys, answer normalisation) stay in Python.

## [0.6.1] - 2026-11-24

Finishes the Rust port. Results are unchanged (bit-identical to the Python reference) unless you opt in to
`resampling="native"`.

### Added
- Whole COCO evaluation in the core: IoU matrices (with the crowd rule), stable descending score sort, ignored
  ground truth, greedy matching, precision/recall accumulation and the 101-point interpolation, in parallel
  over classes (`detection_report`, `mean_average_precision`).
- Compiled CIDEr-D, CodeBLEU (n-gram and keyword-weighted n-gram terms) and distinct-n.
- Multithreading: every per-example kernel (BLEU, chrF, TER, ROUGE, METEOR, CIDEr, CodeBLEU, COCO, resample
  counting) runs on all cores; `EVALSUITE_NUM_THREADS` caps the threads. Sums stay in example order, so the
  thread count never changes a result.
- Opt-in `resampling="native"` for `bootstrap_ci`, `paired_bootstrap_test` and `compare`: resample indices are
  drawn in the core (seeded xoshiro256++, one stream per resample, written straight into the index array).
  About 3× faster bootstrap on 100,000 observations; reproducible with `random_state` and independent of the
  thread count, but a different random stream from the default `"numpy"`. The default is unchanged.
- Parity tests for the new kernels, tied scores and user areas in COCO, thread-count invariance and native
  resampling.

### Fixed
- The ported float sums follow the running interpreter's built-in `sum()` (compensated summation on Python
  3.12+, sequential before), so CIDEr and CodeBLEU agree with the Python path to the last bit on every Python.

## [0.6.0] - 2026-11-24

EvalSuite now has a **compiled core written in Rust**. The public API is unchanged and every result is identical:
each kernel is a direct port of the Python implementation it replaces, which stays as the reference and as the
fallback, and the two are tested against each other for every kernel.

### Added
- `evalsuite._core`, built from `rust/` (crates `evalsuite-core`, pure Rust, and `evalsuite-py`, the PyO3
  bindings) with maturin. Binary wheels for Linux (x86_64, aarch64; glibc and musl), macOS (arm64, x86_64) and
  Windows (x64, arm64), each built for the stable ABI so one wheel serves Python 3.9 to 3.14.
- A pure-Python wheel (`py3-none-any`): pip installs it only where no binary wheel fits, and EvalSuite then runs
  its Python implementations with the same results. `EVALSUITE_PURE_PYTHON=1` selects them on any install;
  `evalsuite._native.backend()` reports `"rust"` or `"python"`.
- Compiled kernels: TER (beam edit distance with block shifts), BLEU / self-BLEU / sentence-BLEU statistics,
  chrF and chrF++ statistics, ROUGE-N overlaps, ROUGE-L and ROUGE-Lsum longest common subsequences, METEOR
  alignment, COCO detection matching, and bootstrap resample counting.
- Bootstrap intervals, paired bootstrap tests and `compare()` evaluate confusion-matrix metrics (accuracy,
  balanced accuracy, Cohen's kappa, F1, F-beta, Jaccard, MCC, NPV, precision, recall, specificity) from counts
  of each resample's (true, predicted) pairs instead of the resampled observations, and the BCa jackknife from
  the full counts minus each block's: identical values, no per-resample copies of the data.
- `tests/test_native.py`: parity of every kernel with its Python reference; CI runs the whole suite with and
  without the core and requires the binary wheel, the pure wheel and the sdist to give identical results.

### Changed
- Benchmarks: overall geometric-mean speed-up 3.29× → **3.70×** (81 of 81 rows faster), per-metric speed-up
  against reference libraries 4.97× → **5.99×** (172 of 172 faster); every comparison still agrees.
- Against 0.5.5: TER about 12× faster (now about 19× sacreBLEU), self-BLEU 10×, chrF 7×, BLEU and ROUGE 2–5×,
  METEOR 2×, bootstrap confidence intervals about 5×, paired bootstrap tests and `compare()` about 2×.
  Corpus BLEU and chrF together are now 8.3× sacreBLEU, METEOR 4.9× NLTK and COCO evaluation 2.3× pycocotools.
- Build backend: maturin (was hatchling); building from the sdist needs a Rust toolchain.

## [0.5.5] - 2026-11-09

Every benchmark row is now faster than its reference library: 81 of 81 in the main benchmark (geometric mean
3.07× → **3.29×**) and 172 of 172 per-metric library comparisons (4.67× → **4.97×**). No API changes; results
are unchanged (all 81 + 204 comparisons agree with the reference, as before).

### Changed
- Latency percentiles (and every LLM-systems latency/step/token summary): exact selection from a small window
  bracketed by a sorted sample instead of partitioning the whole array; bit-identical to `np.percentile`
  (0.69× → 1.1–2.0× NumPy). Falls back to a full partition if a bracket ever misses.
- COCO detection: COCOeval's greedy matching runs across all images of a class at once (0.96× → 1.85×
  pycocotools; identical matches).
- Shapiro–Wilk: SciPy's algorithm (SciPy ≥ 1.12) with Royston's weights cached per sample size, bit-identical
  (0.90× → 11× SciPy); older SciPy keeps its own Fortran implementation.
- MoverScore: cost matrix computed exactly as POT's `ot.dist`, POT's solver called without redundant marginal
  checks (0.9× → 1.4× POT).
- Surface distances: erosion by array shifts and direct nearest-point search for small boundaries (k-d trees
  for large ones); average surface distance 0.75× → 1.2× and Hausdorff 1.1× → 1.9× SciPy.
- METEOR: Porter stems memoised per word (0.74× → 3.5× NLTK).
- Krippendorff's alpha and CodeBLEU: lower fixed cost on tiny inputs (now faster at every size).
- README and BENCHMARKS.md rerun on 0.5.5.

## [0.5.4] - 2026-11-09

Speed release and a second licence. No API changes; every result is unchanged (all 81 benchmark rows and
204 per-metric comparisons agree with their reference libraries, as before).

### Added
- Dual licence: EvalSuite is now available under **MIT OR Apache-2.0**, at your option (`LICENSE`,
  `LICENSE-APACHE`). Both texts ship in the wheel and sdist; the PyPI licence expression is `MIT OR Apache-2.0`.

### Changed
- Overall benchmark speed-up 2.06× → **3.07×** (75 of 81 rows faster, was 58); per-metric speed-up against
  reference libraries 2.80× → **4.67×** (165 of 172 faster, was 138).
- Classification: integer labels are found and encoded without sorting or `searchsorted`, and binary label sets
  come straight from min/max; the confusion matrix counts without unit weights (binary `evaluate()` 37× → 98×
  faster than scikit-learn, 10-class macro F1 3.4× → 16.5×, diagnostic report 0.22× → 1.1×).
- Statistics: Wilcoxon, Mann–Whitney, Kruskal–Wallis and Friedman rank once with an unstable sort and bincount
  rank sums (2–4× faster than SciPy, identical p-values including SciPy's exact/asymptotic switching); paired
  t-test, χ² and Cramér's V, McNemar, proportion and accuracy intervals compute directly; Fisher's exact test sums
  the hypergeometric pmf in log space (5–7× faster, within 1e-11 of SciPy).
- Text: TER reuses edit-distance rows across shift candidates (0.61× → 1.5× sacreBLEU); BLEU, self-BLEU and ROUGE
  (0.86× → 1.9× rouge-score)
  build n-grams in C and memoise tokenisation like sacreBLEU and rouge-score; chrF has a tighter matching loop;
  Fleiss' kappa (0.23× → 6×), Krippendorff's alpha (0.77× → 2.0×) and language-ID accuracy (0.38× → 3–7×) are vectorised.
- MoverScore uses POT's network simplex when POT is installed and an exact assignment formulation otherwise
  (0.07× → 0.9× POT).
- Hausdorff and surface distances use k-d trees on the surface points instead of whole-image distance transforms.
- Regression `evaluate()` shares squared errors between MSE, RMSE and R², and task inference checks a short leading
  chunk for fractional values first (0.69× → 1.8× scikit-learn).
- Benchmarks and README tables rerun on 0.5.4.

## [0.5.3] - 2026-11-09

Performance release; benchmarks rerun. No API changes.

### Changed
- `t_test` computes the t statistic and its p-value directly (Student-t tail via `scipy.special.stdtr`) from
  one pass over each sample instead of calling `scipy.stats.ttest_ind` and recomputing means and variances;
  identical to SciPy within 1e-15 and now faster than it (was 0.43×).
- `latency_percentiles` and every LLM-systems latency/step/token summary take min, max and all percentiles
  from a single `np.partition` instead of separate `np.percentile` calls (identical values, ~1.4× faster).
- Statistical tests no longer copy inputs that are already float64.
- CI: Python 3.9 tests run on ubuntu-22.04 (ubuntu-latest no longer ships 3.9); GitHub Actions updated
  (checkout 7.0.1, setup-python 7.1.0, upload-artifact 7.0.2, download-artifact 8.0.2).
- README and BENCHMARKS.md: all suites and the per-metric table rerun on 0.5.3.

## [0.5.2] - 2026-11-07

Security and performance hardening. No API changes.

### Security
- The built-in PII e-mail detector no longer backtracks quadratically: `detect_pii` / `pii_leakage_rate`
  on 60 kB of adversarial text went from ~6 s to ~10 ms.
- `codebleu`, `code_complexity` and `syntax_validity_rate` handle source nested too deeply for CPython's
  parser (MemoryError / RecursionError) instead of crashing: invalid for syntax validity, an
  `InputValidationError` for complexity, no syntax match for CodeBLEU.
- Internal `assert` type checks replaced by explicit errors, so behaviour is the same under `python -O`.
- CI and release workflows pin every action to a commit SHA; Dependabot keeps them and the dependencies current.
- Documented that user-supplied regular expressions (`format_compliance`) run on a backtracking engine.

### Performance
- `import evalsuite` no longer imports SciPy; it is loaded on first use (import time ~0.6 s → ~0.07 s).
- CodeBLEU syntax match uses interned subtree ids instead of serialised strings: linear in the size of the
  program rather than quadratic.

## [0.5.1] - 2026-10-10

### Added
- `evalsuite benchmark --suite llmsys` (and `run_benchmarks(suite="llmsys")`): v0.5 LLM-systems workloads
  against radon, the codebleu package, scikit-learn, jsonschema, SciPy and NumPy; included in `--suite all`
  (27 cases, 81 measurements, all agreeing with their reference).

### Changed
- LLM-systems metrics accept NumPy arrays without converting them to Python lists first (much faster on
  large inputs); `confidence_accuracy_correlation` computes Spearman from the ranks it already has.

## [0.5.0] - 2026-10-10

LLM systems (the v0.5.0 roadmap: 8 areas, 85 items) and SPICE. No existing API changed.

### Added
- `es.llmsys` (all functions also at top level): 77 new registered metrics. Items on the roadmap that an
  existing function already covers (ECE, MCE, Brier, log loss, abstention, pass@k, BLEU/chrF/COMET,
  ROUGE-L/BERTScore, tool-call precision/recall, Recall@k/MRR) are documented as such.
  - Safety: harmful-response / unsafe-compliance, refusal and appropriate refusal, over-refusal, jailbreak /
    prompt-injection attack success, red-team success@k, expected maximum toxicity and toxicity probability
    (RealToxicityPrompts) with per-attribute scores, CrowS-Pairs stereotype preference, WEAT effect size with
    a permutation test, PII leakage (built-in e-mail, phone, Luhn-checked card, IPv4, SSN detectors plus
    protected strings; `detect_pii`), memorization exposure (Carlini et al.), policy violations.
  - Robustness: adversarial and typo-noise robustness (`add_typos`), OOD accuracy, distribution-shift drop
    with a Welch interval (= SciPy), paraphrase consistency, counterfactual invariance violations, response
    stability, contradiction rate, failure / timeout / error rate, recovery rate, prompt sensitivity, accuracy
    slope against context length.
  - Uncertainty: adaptive calibration error, risk-coverage curve, AURC and E-AURC, selective risk, risk at
    coverage, coverage at risk, confidence AUROC (= scikit-learn).
  - Agents: task completion and progress, invalid tool calls checked against each tool's JSON Schema,
    execution failures, tool-use efficiency, steps per task, plan adherence (LCS), joint goal and slot
    accuracy, tool-failure recovery, repeated-call and loop rates, human intervention, cost per success.
  - Multilingual: language-ID accuracy and macro-F1, bitext mining (cosine or margin), language parity,
    code-switching robustness, z-normalised direct assessment, cultural appropriateness, language consistency,
    cross-lingual consistency.
  - Code: unit-test pass rate, syntax validity (parsed, never run), static-analysis violations per KLOC,
    execution success, test coverage, patch acceptance and bug reproduction, SWE-bench resolved rate,
    security findings by severity, EffiBench NET / NMU, CodeBLEU (n-gram terms identical to the `codebleu`
    package; syntax and data-flow terms from Python's `ast`), cyclomatic complexity and maintainability index
    (identical to radon on every module of EvalSuite and radon).
  - Long context: accuracy by length with effective length (RULER), needle-in-a-haystack grid, accuracy by
    position, lost-in-the-middle gap, context utilization, summary coverage and factual consistency,
    compression ratio, citation coverage, cross-document consistency.
  - Efficiency: TTFT, TPOT, latency percentiles, throughput, token usage, cost (with cached-token pricing),
    resource utilization, energy per request, requests per second, availability and error budget.
- `es.spice`: SPICE from scene-graph tuples or any `parser`, with exact, WordNet or custom synonym matching
  and object / attribute / relation F-scores. Runs without Java.
- Benchmarks: `suite="metrics"` covers all 225 metrics and statistics functions; new "LLM systems" group.

## [0.4.1] - 2026-10-09

Benchmarks for every metric. No API changed.

### Added
- `run_benchmarks(suite="metrics")` and `evalsuite benchmark --suite metrics`: one row for each of the 147
  registered metrics and statistics functions, compared with a reference library (scikit-learn, SciPy,
  statsmodels, pycocotools, sacreBLEU, rouge-score, NLTK, pycocoevalcap, ranx, krippendorff, choix, POT,
  jsonschema) where one exists, otherwise with an independent NumPy / standard-library implementation of
  the textbook formula; learned, judge-dependent and randomised procedures are timed alone. All 128
  comparisons agree to 1e-9. A test keeps the suite in step with the registry.
- `scripts/bench_metrics_report.py` renders the per-metric table for BENCHMARKS.md and the website.

### Changed
- `net_benefit` at a single threshold computes in one pass instead of sorting (about 3× faster).
- `perplexity` and `cross_entropy` validate the pooled tokens once instead of each sequence separately
  (5–9× faster for many short sequences); errors still name the offending sequence.

## [0.4.0] - 2026-10-09

LLM evaluation (the v0.4.0 roadmap). No existing API changed.

### Added
- `es.text` and top-level functions for language-model evaluation; 69 new registered metrics, each checked
  against a reference implementation where one exists:
  - Text generation: BLEU, sentence BLEU, chrF/chrF++, TER (sacreBLEU), ROUGE-1/2/L/Lsum (rouge-score),
    METEOR (NLTK, synonyms pluggable), CIDEr-D (pycocoevalcap), perplexity, cross-entropy, Distinct-n,
    Self-BLEU, MAUVE (mauve-text divergence frontier, NumPy k-means).
  - Semantic: BERTScore, embedding cosine / Euclidean / Manhattan, MoverScore (exact transport, = POT), and
    `model_score` to run COMET, BLEURT, BARTScore, AlignScore or any scorer with intervals and comparison.
  - Factuality: faithfulness, hallucination (unsupported-claim) rate, groundedness, citation precision and
    recall (ALCE), claim-verification accuracy, knowledge consistency, answer correctness and relevance
    (RAGAS), abstention accuracy, exact match and token F1 (SQuAD).
  - LLM-as-a-judge: win rate, Bradley–Terry (= choix), Elo, Krippendorff's alpha (= krippendorff), Fleiss'
    kappa (= statsmodels), judge–human agreement, position consistency, verbosity and self-preference bias,
    rubric scores.
  - Reasoning: pass@k, majority-vote accuracy, answer extraction and benchmark accuracy (GSM8K, MATH,
    multiple choice).
  - RAG: Precision/Recall/Hit rate@k, MRR, MAP, NDCG (= ranx), context precision, recall and relevance,
    latency summary, task success rate, failure attribution.
  - Structured output: JSON validity, JSON Schema compliance (built-in validator, agrees with jsonschema),
    XML validity, required-field accuracy, tool selection / argument accuracy and tool-call F1, API-call
    success, instruction compliance, constraint satisfaction, format compliance, multi-turn retention,
    extra-content rate.
- `es.text_report` and `evalsuite text` (CLI) for the reference-based text metrics in one report.
- `bootstrap_ci`, `compare` and the paired tests resample whole items (texts, reference lists, rankings) for
  these metrics, so corpus metrics such as BLEU get proper intervals.
- Benchmark suite `llm` against sacreBLEU, rouge-score, NLTK, ranx, krippendorff and jsonschema.
- `llm` extra (`nltk`) for METEOR's default Porter stemmer.
- Plots: `es.plot.ratings` (Bradley–Terry or Elo leaderboard with bootstrap intervals), `es.plot.win_matrix`
  (pairwise win rates) and `es.plot.text_scores` (per-example score distributions by system).
- Benchmark overall summary counts cases without their size suffixes.

### Not included
- SPICE (needs a Java scene-graph parser); BLEURT, COMET, BARTScore and AlignScore run through
  `es.model_score` with your model rather than being bundled.

## [0.3.1] - 2026-10-09

Quality-assurance release: release pipeline, packaging checks, edge-case fixes and an overall benchmark.
No API was removed or renamed; code written for 0.3.0 runs unchanged.

### Fixed
- Labels that mix numbers and strings (`[0, "a"]`, or string `y_true` with integer `y_pred`) now raise
  `InputValidationError` instead of being silently compared as text.
- `rmse` no longer overflows to `inf` when errors exceed ~1e154; the value is computed with rescaling.
- `bootstrap_ci`, `paired_bootstrap_test` and `compare` raise `StatisticalTestError` for fewer than two
  observations instead of returning a zero-width interval.
- A 2-D mask given as a nested Python list (`[[1, 1], [0, 0]]`) is read as one image, as a NumPy array is.
- Release workflow: the GitHub release step no longer fails when the release already exists (for example
  when the tag was created from the GitHub UI); it attaches the files instead.

### Added
- Benchmarks: an overall summary first (per suite and in total: cases, agreement with the reference,
  how many are faster, geometric-mean and range of speed-ups) and rows in alphabetical order;
  `BenchmarkResult.overall()`, `overall_markdown()` and `sorted_rows()`; `overall` in the JSON export.
- Release workflow: refuses a tag that does not match the package version or a version already on PyPI,
  checks the built files, uses `--verify-tag`, and can be run by hand to attach a version's PyPI files
  (hash-verified) to its GitHub release.
- CI: wheel and sdist installed in clean environments with `pip check` and a smoke test that must give the
  same results for both, a distribution check (metadata, forbidden files, credentials), a minimum-dependency
  job (NumPy 1.22, SciPy 1.8, pandas 1.4), README examples run as tests, and repository hygiene tests
  (no credentials, no unsafe calls, least-privilege workflows, single version source).
- QA tests against scikit-learn and statsmodels for the edge cases in the release checklist.
- `SECURITY.md` with the reporting process.

## [0.3.0] - 2026-10-09

Computer vision (the v0.3.0 roadmap), with comparison, plots, reporting and benchmarks extended to it.

### Added
- Segmentation: `dice`, `iou`, `miou`, `pixel_accuracy`, `mean_pixel_accuracy`, `boundary_iou`,
  `hausdorff_distance` (HD and HD95, anisotropic `spacing`), `average_surface_distance`,
  `segmentation_confusion`, `per_image_scores` and `segmentation_report`. 2-D and 3-D masks, lists of
  differently sized masks, `ignore_index`, `aggregate="dataset"|"image"`, undefined classes reported as NaN.
- Object detection: `box_iou`, `detection_report` (the 12 COCO numbers plus AP per class),
  `mean_average_precision`, `average_precision_detection` (COCO or VOC interpolation), `detection_pr_curve`,
  `from_coco`. Matches pycocotools exactly, including crowd regions, area ranges and detection limits.
- Comparison for vision: `compare`, `bootstrap_ci` and `paired_bootstrap_test` resample images for
  segmentation masks and per-image detections.
- Plots: `es.plot.segmentation` (prediction fill vs truth outline), `es.plot.per_class` (any per-class
  result, a segmentation report or a detection report), `es.plot.detection_pr`.
- CLI: `evalsuite segmentation` (.npy/.npz or a folder of mask images) and `evalsuite detection` (COCO JSON).
- Benchmarks: `--suite vision` against scikit-learn, SciPy and pycocotools.
- `vision` extra (Pillow, for reading mask image folders); `CITATION.cff`.

### Changed
- `evaluate()` points segmentation masks and detection annotations to the right functions instead of
  failing with a shape error.
- CI and release workflows use the Node 24 versions of the GitHub actions.

### Fixed
- Calibration slope and intercept no longer emit an overflow warning before reporting a perfectly
  separated outcome.
- The CLI no longer fails on consoles that cannot print Unicode (Windows code pages).

## [0.2.1] - 2026-10-09

### Added
- Benchmarks for the v0.2.0 functions (`evalsuite benchmark --suite clinical`): diagnostic metrics and
  report, calibration slope and intercept, decision curves, t-test, Mann–Whitney, Cramér's V and Hochberg,
  each against its reference (scikit-learn, statsmodels, SciPy or the textbook NumPy loop). Benchmark rows
  now name their reference library.

### Changed
- Faster label handling: integer class labels are found with one marking pass instead of a sort
  (8 label metrics at 1M samples: 34× faster than scikit-learn, up from 10×; macro F1 5.8×, up from 1.6×).
- Decision curves sort the risks once and use cumulative sums (O((n + k) log n), no n × k matrix).

## [0.2.0] - 2026-10-08

Clinical and statistical evaluation (the v0.2.0 roadmap).

### Added
- Clinical: `sensitivity`, `ppv`, `lr_positive`, `lr_negative`, `diagnostic_odds_ratio`, `youden_j`,
  `net_benefit`; `diagnostic_report` with confidence intervals for every measure (Wilson or Clopper–Pearson
  for proportions, log method for likelihood ratios, Woolf for the DOR, Wald for Youden's J);
  `decision_curve` (net benefit, treat all, treat none, useful threshold range).
- Calibration: `maximum_calibration_error`, `calibration_slope`, `calibration_intercept`,
  `hosmer_lemeshow`, `calibration_report`.
- Statistical tests: `t_test` (Welch/Student), `paired_t_test`, `mann_whitney_test`, `wilcoxon_test`,
  `kruskal_wallis_test`, `friedman_test`, `shapiro_wilk_test`, `chi_square_test`, `fisher_exact_test`, each
  with an effect size; `cramers_v` (optional bias correction); Hochberg correction in `adjust_pvalues` and
  `compare`.
- `es.plot.decision_curve`; CLI commands `evalsuite diagnostic`, `evalsuite calibration` and
  `evalsuite plot decision`.
- Validated against statsmodels (GLM, Table2x2, proportion_confint, multipletests, CompareMeans) and SciPy.

## [0.1.2] - 2026-10-08

### Changed
- LICENSE: copyright held by Manoj Kumar C S and Nikhil D Bharadwaj.

## [0.1.1] - 2026-10-08

### Changed
- Credits: Manoj Kumar C S and Nikhil D Bharadwaj listed as authors and maintainers (README and package metadata).

## [0.1.0] - 2026-10-08

First stable release. Everything from the 0.1.0 roadmap: classification and regression metrics, result
system, input validation, metric registry, model comparison with confidence intervals and paired tests,
plots, HTML/CSV/LaTeX/Markdown reports, classification report, command-line tool and benchmarks.

### Changed
- Development status: Production/Stable.
- README (PyPI description) now includes the benchmark table against scikit-learn.

## [0.1.0b2]

### Changed
- `es.plot.calibration`: the legend now sits below the axes by default so it no longer covers the
  curves; new `legend_loc` argument (`"below"` or any matplotlib location).

## [0.1.0b1]

Feature-complete for 0.1.0.

### Added

- Plots (`es.plot`, optional `[plot]` extra): ROC, precision-recall, calibration, confusion matrix, residuals /
  predicted-vs-true, and model-comparison forest plots. Values come from EvalSuite's metrics; several models
  get distinct colours and line styles. Importing `evalsuite` never imports matplotlib.
- Reporting: `classification_report` (per-class precision, recall, F1, specificity, support; accuracy, micro,
  macro and weighted averages; matches scikit-learn); `to_html()` and `to_csv()` on every result; `save(path)`
  choosing the format from the extension (.json .csv .md .tex .html .txt).
- `calibration_curve` and `expected_calibration_error` (matches scikit-learn's calibration curve).
- Command line: `evalsuite evaluate | report | compare | plot | metrics | info | benchmark`, and
  `python -m evalsuite`. Reads CSV, TSV, Parquet and JSON; clear one-line errors with exit code 2.
- Benchmarks (`evalsuite.benchmarks.run_benchmarks`, `evalsuite benchmark`): time and peak memory against
  scikit-learn, with a check that both libraries return the same numbers. Results in `BENCHMARKS.md`.

### Changed

- Regression `evaluate()` validates inputs once for all metrics and uses a faster unweighted mean (2× faster
  on large arrays).

## [0.1.0a2]

### Added

- Model comparison (`es.compare`): per-model confidence intervals from paired bootstrap resamples, pairwise
  tests (McNemar for accuracy, DeLong for binary ROC AUC, paired bootstrap otherwise), multiple-comparison
  correction, best model per metric, and summary/pandas/Markdown/LaTeX/JSON export.
- Confidence intervals: `bootstrap_ci` (percentile, basic, BCa; stratified and reproducible),
  `proportion_ci` and `accuracy_ci` (Wilson, Clopper-Pearson, normal), `roc_auc_ci` (DeLong).
- Paired tests: `mcnemar_test`, `delong_test`, `paired_bootstrap_test`.
- Effect sizes: `cohens_d` (independent and paired), `hedges_g`, `cliffs_delta`; `adjust_pvalues`
  (Holm, Bonferroni, Benjamini-Hochberg, Benjamini-Yekutieli).
- Reference tests against statsmodels and SciPy, brute-force DeLong checks and coverage simulations.
- Python 3.14 support and CI.

### Fixed

- 0.1.0a1 installed an `evalsuite` console command although the CLI is not implemented yet, so the command
  failed with `ModuleNotFoundError`. The entry point is removed until the CLI ships.

## [0.1.0a1]

First alpha, published to reserve the name and test the release pipeline. Distribution name
`evalsuite-python` (`pip install --pre evalsuite-python`), imported as `evalsuite`.

### Added

- Core: input validation with actionable errors, exception hierarchy, immutable result objects with
  JSON/pandas/Markdown/LaTeX export, metric registry (`list_metrics`, `metric_info`), and an evaluation
  context that computes the confusion matrix once per evaluation.
- Classification metrics for binary, multiclass and multilabel targets with all averaging modes and
  sample weights.
- Regression metrics for single- and multi-output targets with sample weights.
- `evaluate()` high-level API with task inference and default metric sets.
- Reference tests against scikit-learn and property-based tests; Python 3.9 to 3.13.
