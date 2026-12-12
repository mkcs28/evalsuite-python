# EvalSuite

[![CI](https://github.com/mkcs28/evalsuite-python/actions/workflows/ci.yml/badge.svg)](https://github.com/mkcs28/evalsuite-python/actions/workflows/ci.yml)
[![PyPI](https://img.shields.io/pypi/v/evalsuite-python)](https://pypi.org/project/evalsuite-python/)
[![Python](https://img.shields.io/pypi/pyversions/evalsuite-python)](https://pypi.org/project/evalsuite-python/)
[![License](https://img.shields.io/badge/license-MIT%20OR%20Apache--2.0-blue.svg)](#license)

**Trustworthy model evaluation in one package: the right numbers, their uncertainty, and where the model fails.**

EvalSuite evaluates machine-learning, clinical, statistical, forecasting, vision and LLM models with one
consistent interface. Every result comes with a confidence interval, every metric is checked against its reference
library, and a compiled Rust core makes it faster than those libraries while giving the same numbers.

## Why EvalSuite

- **One package, about 200 metrics:** classification, regression, calibration, clinical and survival, statistical
  tests, forecasting, segmentation and detection, text, retrieval and LLM systems.
- **Uncertainty by default:** confidence intervals on every result, and model comparisons that say in plain words
  which model is better and how sure that is, including corrected intervals for cross-validation folds.
- **Ready for papers:** models by metrics tables with intervals, best values in bold and significance marks, in
  LaTeX, Markdown or HTML.
- **Failure analysis:** the most common confusions, confident mistakes, likely label errors, the worst group and
  the slices where the model fails.
- **Verified:** each metric matches its reference library, and the Rust core matches the pure-Python code bit for
  bit.
- **Light:** NumPy is the only requirement.

## Installation

Install with `pip install evalsuite-python` and import it as `evalsuite`. Prebuilt wheels with the Rust core cover
Linux, macOS and Windows on Python 3.12 and later; anywhere else, the pure-Python version installs and gives the same
results.

## Benchmarks

Each metric is timed against its reference library on the same data (EvalSuite 3.0.0, Python 3.13, Linux x86_64,
10,000 samples, fastest of five runs).

- **All 95 metrics with a reference library are faster than it:** 7.3× typical, 1.3× at the slowest.
- **All 95 agree with their reference.**
- **Confidence intervals in milliseconds:** a 1,000-resample interval on 1,000 samples takes 6.5 ms for F1 and
  other confusion-matrix metrics, 7 ms for MAE, RMSE and R², and 10 ms for BLEU on 200 texts.
- CI fails if any metric becomes slower than its reference or disagrees with it.

| Compared with | Metrics | Typical speed-up |
| --- | ---: | ---: |
| scikit-learn | 43 | 7.9× |
| SciPy | 15 | 4.6× |
| statsmodels | 7 | 4.1× |
| ranx | 6 | 23.7× |
| sacreBLEU | 5 | 14.1× |
| rouge-score | 4 | 7.1× |
| jsonschema | 2 | 2.8× |
| pycocotools | 2 | 40.8× |
| 11 other libraries (NLTK, POT, baycomp, choix, cleanlab, krippendorff, pingouin, properscoring, pycocoevalcap, radon, scikit-posthocs) | 11 | 4.7× |

Per-metric results: [parity table](https://github.com/mkcs28/evalsuite-python/blob/main/docs/parity.md).

## Learn more

- [Getting started](https://github.com/mkcs28/evalsuite-python/blob/main/docs/getting-started.md)
- [Usage guide](https://github.com/mkcs28/evalsuite-python/blob/main/docs/usage.md) and [module notes](https://github.com/mkcs28/evalsuite-python/blob/main/docs/modules.md)
- [Metric catalogue](https://github.com/mkcs28/evalsuite-python/blob/main/docs/metrics.md)
- [Version numbers](https://github.com/mkcs28/evalsuite-python/blob/main/docs/versioning.md) and [changelog](https://github.com/mkcs28/evalsuite-python/blob/main/CHANGELOG.md)
- [Documentation site](https://evalsuite-nine.vercel.app)

## Citation

If EvalSuite helps your research, please cite it using the metadata in [CITATION.cff](https://github.com/mkcs28/evalsuite-python/blob/main/CITATION.cff).

## License

Dual-licensed under the MIT license ([LICENSE](https://github.com/mkcs28/evalsuite-python/blob/main/LICENSE)) or the Apache License 2.0
([LICENSE-APACHE](https://github.com/mkcs28/evalsuite-python/blob/main/LICENSE-APACHE)), at your option.

Authors and maintainers: **Manoj Kumar C S** and **Nikhil D Bharadwaj**.
