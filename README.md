# EvalSuite

[![CI](https://github.com/mkcs28/evalsuite-python/actions/workflows/ci.yml/badge.svg)](https://github.com/mkcs28/evalsuite-python/actions/workflows/ci.yml)
[![PyPI](https://img.shields.io/pypi/v/evalsuite-python)](https://pypi.org/project/evalsuite-python/)
[![Python](https://img.shields.io/pypi/pyversions/evalsuite-python)](https://pypi.org/project/evalsuite-python/)
[![License: MIT OR Apache-2.0](https://img.shields.io/badge/License-MIT%20OR%20Apache--2.0-blue.svg)](#license)

**Unified, reproducible evaluation for machine learning, LLMs and research.**

EvalSuite brings classification, regression, clinical, statistical, calibration, survival, forecasting,
segmentation, object-detection and LLM evaluation into one consistent, validated package. Results come with
confidence intervals by default, every metric is checked against its reference library, and a compiled Rust
core makes it faster than those libraries while giving the same numbers.

## Installation

Install from PyPI with `pip install evalsuite-python` and import it as `evalsuite`. Prebuilt wheels with the
Rust core are available for Linux, macOS and Windows on Python 3.10 to 3.14, so no compiler is needed. On any
other platform a pure-Python version installs instead and gives exactly the same results, more slowly.

## Benchmarks

Every registered metric is run on the same data as its reference library, and the two results are compared.
On EvalSuite 2.2.0 (Python 3.13, Linux x86_64, 10,000 samples, fastest of 5 runs):

- **92 metrics compared with a reference library, all 92 faster.** The slowest is 1.3× and the typical
  (geometric-mean) speed-up is **8.3×**.
- **Every result agrees with its reference.** The largest difference is 1.4e-14.
- CI fails if any metric becomes slower than its reference library or disagrees with it.

### By reference library

| Reference library | Metrics compared | Slowest | Typical (geometric mean) | Fastest |
| --- | ---: | ---: | ---: | ---: |
| scikit-learn | 43 | 1.8× | 9.8× | 121.4× |
| SciPy | 15 | 2.3× | 5.5× | 13.1× |
| statsmodels | 7 | 1.4× | 4.5× | 12.0× |
| ranx | 6 | 20.2× | 24.9× | 27.9× |
| sacreBLEU | 5 | 8.7× | 13.9× | 31.7× |
| rouge-score | 4 | 7.0× | 7.2× | 7.5× |
| jsonschema | 2 | 2.6× | 2.8× | 3.0× |
| pycocotools | 2 | 42.0× | 44.8× | 47.8× |
| baycomp | 1 | 1.8× | 1.8× | 1.8× |
| radon | 1 | 2.4× | 2.4× | 2.4× |
| scikit-posthocs | 1 | 1.3× | 1.3× | 1.3× |
| cleanlab | 1 | 3.6× | 3.6× | 3.6× |
| properscoring | 1 | 2.4× | 2.4× | 2.4× |
| pingouin | 1 | 83.4× | 83.4× | 83.4× |
| krippendorff | 1 | 1.4× | 1.4× | 1.4× |
| NLTK | 1 | 5.3× | 5.3× | 5.3× |

### Highlights

| Metric | Compared with | Speed-up |
| --- | --- | ---: |
| Label ranking average precision | scikit-learn | 121.4× |
| Intraclass correlation (ICC) | pingouin | 83.4× |
| COCO mean average precision | pycocotools | 42.0× |
| Sensitivity | scikit-learn | 29.4× |
| Accuracy | scikit-learn | 20.1× |
| Cohen's kappa | scikit-learn | 23.3× |
| nDCG@k | ranx | 25.1× |
| TER | sacreBLEU | 15.8× |
| Dice | scikit-learn | 14.8× |
| Corpus BLEU | sacreBLEU | 12.9× |
| ROUGE-L | rouge-score | 7.5× |
| t-test | SciPy | 9.6× |
| Matthews correlation | scikit-learn | 8.8× |
| Proportion confidence interval | statsmodels | 9.9× |

### Confidence intervals

For 1,000 resamples of 1,000 samples, a bootstrap interval takes 6.5 ms for F1, accuracy, MCC and the other
confusion-matrix metrics (10 ms with BCa), 7 ms for MAE, RMSE and R² (15 ms with BCa), and 9–16 ms with BCa for
Cohen's kappa, log loss and Brier score. For 200 texts, a BLEU interval takes 10 ms and a ROUGE-L interval 4 ms.
Before 2.1.8 these took 110 ms to 730 ms. The intervals are identical.

The full per-metric table is in [docs/parity.md](https://github.com/mkcs28/evalsuite-python/blob/main/docs/parity.md), and more detail is in
[BENCHMARKS.md](https://github.com/mkcs28/evalsuite-python/blob/main/BENCHMARKS.md).

## Links

- PyPI: https://pypi.org/project/evalsuite-python/
- Module notes and usage sketches: [docs/modules.md](https://github.com/mkcs28/evalsuite-python/blob/main/docs/modules.md)
- Usage guide (examples for every area): [docs/usage.md](https://github.com/mkcs28/evalsuite-python/blob/main/docs/usage.md)
- Changelog: [CHANGELOG.md](https://github.com/mkcs28/evalsuite-python/blob/main/CHANGELOG.md)
- Example notebooks: [notebooks/README.md](https://github.com/mkcs28/evalsuite-python/blob/main/notebooks/README.md)
- Rust crate: https://crates.io/crates/evalsuite
- Documentation: https://evalsuite-nine.vercel.app

## Credits

Authors and maintainers: **Manoj Kumar C S** and **Nikhil D Bharadwaj**.

## License

Dual-licensed under either of the MIT license ([LICENSE](https://github.com/mkcs28/evalsuite-python/blob/main/LICENSE)) or the Apache License, Version 2.0
([LICENSE-APACHE](https://github.com/mkcs28/evalsuite-python/blob/main/LICENSE-APACHE)), at your option.
