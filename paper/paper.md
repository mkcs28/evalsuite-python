---
title: 'EvalSuite: one library for trustworthy evaluation of machine-learning, clinical and AI systems'
tags:
  - Python
  - Rust
  - machine learning
  - evaluation
  - confidence intervals
  - clinical prediction
  - large language models
authors:
  - name: Manoj Kumar C S
    orcid: 0000-0000-0000-0000  # TODO: replace with your ORCID before submitting
    affiliation: 1
affiliations:
  - name: Department of Computer Applications, JSS Science and Technology University, Mysuru, India
    index: 1
date: 30 November 2026
bibliography: paper.bib
---

# Summary

EvalSuite is a Python library, with a compiled Rust core, for evaluating predictive models and AI systems. A single
call such as `evaluate(y, pred, y_prob=risk)` returns every relevant metric together with a confidence interval, so
that results are reported with their uncertainty by default. The same interface covers classification and
regression, calibration, clinical prediction models (decision curves, net reclassification, survival metrics),
statistical comparison of models (paired bootstrap, McNemar, DeLong, Bayesian, non-inferiority and equivalence
tests), conformal prediction, data-quality and leakage checks, computer vision (segmentation, COCO detection,
keypoints and panoptic quality), and the evaluation of large language models and agents. Results can be written as
HTML, Markdown, LaTeX or JSON, and as filled-in reporting checklists (TRIPOD+AI, STARD, CONSORT-AI, TRIPOD-LLM,
DECIDE-AI) for papers.

# Statement of need

Model evaluation is commonly spread across several libraries, each with its own conventions: scikit-learn for
classification metrics [@pedregosa2011], separate packages for calibration, survival analysis, detection
[@lin2014] or label errors [@northcutt2021], and ad-hoc code for confidence intervals and model comparisons. Point
estimates without intervals, unpaired comparisons of models evaluated on the same test set, and leakage between
training and test data remain frequent problems in published work, and reporting guidelines such as TRIPOD+AI
[@collins2024] ask for exactly the uncertainty and calibration information that such workflows omit.

EvalSuite targets researchers and practitioners who need defensible numbers: clinicians and epidemiologists
validating prediction models, machine-learning researchers comparing systems, and teams that track model quality
over time. Its design principles are:

* **Uncertainty by default.** Every metric comes with an interval (Wilson, Hanley–McNeil / DeLong [@delong1988],
  percentile or BCa bootstrap, cluster bootstrap for repeated measures), and comparisons use paired tests with
  multiplicity correction.
* **Verified against reference implementations.** The test suite and a release benchmark compare results with
  established libraries or independent textbook formulas (scikit-learn, pycocotools, cleanlab, scikit-posthocs,
  pingouin, baycomp and others); all 212 benchmark comparisons agree.
* **Speed.** Hot paths (bootstrap resampling, COCO matching, rank statistics) run in Rust with results identical to
  the Python path, giving a geometric-mean speed-up of about 6.8× over the reference libraries in the benchmark.
* **One workflow from notebook to CI.** Interactive HTML reports, a command-line tool, a pytest plugin for model
  tests, an evaluation history with regression checks, and a GitHub Action that comments on pull requests.

Beyond metrics, EvalSuite includes methods that are rarely available together: conformal prediction with coverage
guarantees, including conformal risk control and adaptive conformal inference for time series
[@angelopoulos2023]; decision-curve analysis with bootstrap intervals [@vickers2006]; a statistically tested search
for subgroups where a model fails; streaming evaluation of data larger than memory; and checks for duplicates,
conflicting labels and train–test leakage before any metric is trusted.

# Acknowledgements

The author thanks Dr. V. N. Manjunath Aradhya for supervision.

# References
