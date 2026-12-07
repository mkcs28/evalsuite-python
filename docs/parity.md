# Parity with reference implementations

Every registered metric and statistics function, run on the same data as its reference library (or, where no library exists, the textbook formula in NumPy or the Python standard library). **Largest difference** is the biggest absolute difference between the two results; results that differ by at most 1e-09 count as identical. **Speed-up** is the reference's time divided by EvalSuite's (fastest of 5 runs; above 1 means EvalSuite is faster). Formula references skip input validation, so their speed-ups are not a fair comparison and are shown for completeness.

EvalSuite 2.1.9, Python 3.13.18, Linux x86_64; n = 10,000 (see `evalsuite benchmark --suite metrics`). On every change, CI fails if any metric is slower than its reference library or disagrees with it (`scripts/speed_check.py`, which also writes this page with `--parity-md`).

## Agents

| Metric | Reference | Largest difference | Speed-up |
|---|---|---|---|
| `agent_cost_per_task` | NumPy formula | identical | 0.25× |
| `human_intervention_rate` | NumPy formula | identical | 0.27× |
| `invalid_tool_call_rate` | jsonschema | identical | 3.20× |
| `plan_adherence` | — | — | — |
| `state_tracking_accuracy` | Python stdlib | identical | 0.11× |
| `steps_per_task` | NumPy formula | identical | 0.08× |
| `task_completion_rate` | NumPy formula | identical | 0.75× |
| `tool_failure_recovery_rate` | — | — | — |
| `tool_use_efficiency` | NumPy formula | identical | 0.12× |
| `unnecessary_tool_call_rate` | Python stdlib | identical | 1.30× |

## Bayes

| Metric | Reference | Largest difference | Speed-up |
|---|---|---|---|
| `correlated_ttest` | baycomp | 1.3e-15 | 1.89× |

## Calibration

| Metric | Reference | Largest difference | Speed-up |
|---|---|---|---|
| `calibration_intercept` | statsmodels | 1.1e-16 | 8.02× |
| `calibration_slope` | statsmodels | 3.3e-16 | 7.31× |
| `maximum_calibration_error` | NumPy formula | 3.1e-16 | 3.95× |

## Classification

| Metric | Reference | Largest difference | Speed-up |
|---|---|---|---|
| `accuracy` | scikit-learn | identical | 21.16× |
| `average_precision` | scikit-learn | identical | 5.84× |
| `balanced_accuracy` | scikit-learn | identical | 4.43× |
| `brier_score` | scikit-learn | identical | 15.82× |
| `cohen_kappa` | scikit-learn | identical | 23.66× |
| `expected_calibration_error` | NumPy formula | 2.8e-17 | 4.52× |
| `f1` | scikit-learn | identical | 6.17× |
| `fbeta` | scikit-learn | identical | 28.14× |
| `hamming_loss` | scikit-learn | identical | 5.48× |
| `jaccard` | scikit-learn | identical | 27.97× |
| `log_loss` | scikit-learn | identical | 6.29× |
| `mcc` | scikit-learn | identical | 9.61× |
| `npv` | scikit-learn | identical | 29.91× |
| `precision` | scikit-learn | identical | 6.66× |
| `recall` | scikit-learn | identical | 6.66× |
| `roc_auc` | scikit-learn | identical | 7.82× |
| `specificity` | scikit-learn | identical | 30.02× |
| `top_k_accuracy` | scikit-learn | identical | 4.35× |

## Clinical

| Metric | Reference | Largest difference | Speed-up |
|---|---|---|---|
| `diagnostic_odds_ratio` | NumPy formula | identical | 0.58× |
| `lr_negative` | scikit-learn | 8.3e-17 | 32.78× |
| `lr_positive` | scikit-learn | 8.9e-16 | 32.17× |
| `net_benefit` | NumPy formula | identical | 0.10× |
| `ppv` | scikit-learn | identical | 31.65× |
| `sensitivity` | scikit-learn | identical | 31.42× |
| `youden_j` | NumPy formula | identical | 0.62× |

## Code

| Metric | Reference | Largest difference | Speed-up |
|---|---|---|---|
| `code_complexity` | radon | identical | 2.35× |
| `codebleu` | — | — | — |
| `coverage_rate` | NumPy formula | identical | 0.07× |
| `execution_success_rate` | NumPy formula | identical | 0.68× |
| `patch_acceptance_rate` | NumPy formula | identical | 0.73× |
| `resolved_rate` | Python stdlib | identical | 0.17× |
| `runtime_efficiency` | NumPy formula | identical | 0.09× |
| `security_vulnerability_rate` | Python stdlib | identical | 0.10× |
| `static_analysis_violation_rate` | NumPy formula | identical | 0.08× |
| `syntax_validity_rate` | Python stdlib | identical | 0.42× |
| `unit_test_pass_rate` | NumPy formula | identical | 0.77× |

## Comparisons

| Metric | Reference | Largest difference | Speed-up |
|---|---|---|---|
| `nemenyi` | scikit-posthocs | 3.3e-16 | 1.61× |

## Conformal

| Metric | Reference | Largest difference | Speed-up |
|---|---|---|---|
| `classification_sets` | — | — | — |

## Data quality

| Metric | Reference | Largest difference | Speed-up |
|---|---|---|---|
| `label_issues` | cleanlab | identical | 3.94× |

## Detection

| Metric | Reference | Largest difference | Speed-up |
|---|---|---|---|
| `average_precision_detection` | pycocotools | identical | 29.28× |
| `box_iou` | NumPy formula | identical | 0.51× |
| `mean_average_precision` | pycocotools | identical | 28.92× |

## Efficiency

| Metric | Reference | Largest difference | Speed-up |
|---|---|---|---|
| `availability` | NumPy formula | identical | 0.23× |
| `energy_per_request` | NumPy formula | identical | 0.31× |
| `inference_cost` | NumPy formula | identical | 0.25× |
| `latency_percentiles` | NumPy formula | identical | 1.23× |
| `requests_per_second` | NumPy formula | identical | 0.47× |
| `resource_utilization` | NumPy formula | identical | 0.01× |
| `throughput` | NumPy formula | identical | 0.15× |
| `time_per_output_token` | NumPy formula | identical | 0.11× |
| `time_to_first_token` | NumPy formula | identical | 0.10× |
| `token_usage` | NumPy formula | identical | 0.07× |

## Forecasting

| Metric | Reference | Largest difference | Speed-up |
|---|---|---|---|
| `crps` | properscoring | 5.6e-17 | 2.20× |
| `diebold_mariano` | — | — | — |
| `mase` | NumPy formula | identical | 0.58× |

## Long context

| Metric | Reference | Largest difference | Speed-up |
|---|---|---|---|
| `citation_coverage` | NumPy formula | identical | 1.86× |
| `compression_ratio` | Python stdlib | identical | 0.95× |
| `context_utilization` | Python stdlib | identical | 0.05× |
| `cross_document_consistency` | Python stdlib | identical | 0.12× |
| `lost_in_the_middle` | NumPy formula | identical | 0.47× |
| `needle_in_haystack` | NumPy formula | identical | 0.01× |
| `position_accuracy` | NumPy formula | identical | 0.48× |
| `retrieval_accuracy_by_length` | NumPy formula | identical | 0.07× |
| `summary_coverage` | NumPy formula | identical | 0.67× |

## Method agreement

| Metric | Reference | Largest difference | Speed-up |
|---|---|---|---|
| `bland_altman` | NumPy formula | identical | 0.05× |
| `icc` | pingouin | identical | 83.27× |

## Multilabel

| Metric | Reference | Largest difference | Speed-up |
|---|---|---|---|
| `coverage_error` | scikit-learn | identical | 3.59× |
| `label_ranking_average_precision` | scikit-learn | 3.3e-16 | 123.11× |
| `ranking_loss` | scikit-learn | identical | 8.87× |

## Multilingual

| Metric | Reference | Largest difference | Speed-up |
|---|---|---|---|
| `bitext_mining_accuracy` | NumPy formula | identical | 0.46× |
| `code_switching_robustness` | NumPy formula | identical | 0.25× |
| `cross_lingual_consistency` | Python stdlib | identical | 0.16× |
| `cultural_appropriateness` | NumPy formula | identical | 0.41× |
| `direct_assessment` | SciPy | 1.0e-17 | 7.69× |
| `language_consistency` | NumPy formula | identical | 0.05× |
| `language_id_accuracy` | scikit-learn | identical | 7.24× |
| `language_parity` | NumPy formula | identical | 0.44× |

## Qa

| Metric | Reference | Largest difference | Speed-up |
|---|---|---|---|
| `exact_match` | SQuAD formula | identical | 24.86× |
| `token_f1` | SQuAD formula | identical | 19.05× |

## Rag

| Metric | Reference | Largest difference | Speed-up |
|---|---|---|---|
| `context_precision` | NumPy formula | identical | 1.63× |
| `context_recall` | NumPy formula | identical | 0.84× |
| `context_relevance` | NumPy formula | identical | 0.86× |
| `failure_attribution` | — | — | — |
| `latency_summary` | NumPy formula | identical | 0.22× |
| `task_success_rate` | NumPy formula | identical | 0.45× |

## Reasoning

| Metric | Reference | Largest difference | Speed-up |
|---|---|---|---|
| `benchmark_accuracy` | — | — | — |
| `majority_vote_accuracy` | Python stdlib | identical | 0.40× |
| `pass_at_k` | Python stdlib | identical | 0.08× |

## Recalibration

| Metric | Reference | Largest difference | Speed-up |
|---|---|---|---|
| `isotonic` | scikit-learn | 1.2e-16 | 1.76× |
| `platt` | — | — | — |

## Regression

| Metric | Reference | Largest difference | Speed-up |
|---|---|---|---|
| `adjusted_r2` | NumPy formula | identical | 0.36× |
| `explained_variance` | scikit-learn | identical | 4.77× |
| `huber_loss` | NumPy formula | identical | 0.58× |
| `mae` | scikit-learn | identical | 7.39× |
| `mape` | scikit-learn | identical | 5.78× |
| `max_error` | scikit-learn | identical | 5.92× |
| `mean_bias_error` | NumPy formula | identical | 0.37× |
| `median_absolute_error` | scikit-learn | identical | 2.16× |
| `mse` | scikit-learn | identical | 6.11× |
| `msle` | scikit-learn | identical | 5.69× |
| `quantile_loss` | scikit-learn | identical | 6.50× |
| `r2` | scikit-learn | identical | 4.90× |
| `rae` | NumPy formula | identical | 0.26× |
| `rmse` | NumPy formula | identical | 0.19× |
| `rmsle` | NumPy formula | identical | 0.59× |
| `rse` | NumPy formula | identical | 0.32× |
| `smape` | NumPy formula | identical | 0.48× |

## Retrieval

| Metric | Reference | Largest difference | Speed-up |
|---|---|---|---|
| `hit_rate_at_k` | ranx | identical | 24.55× |
| `mean_average_precision_at_k` | ranx | identical | 24.00× |
| `mrr` | ranx | identical | 24.27× |
| `ndcg_at_k` | ranx | identical | 24.91× |
| `precision_at_k` | ranx | identical | 26.40× |
| `recall_at_k` | ranx | identical | 26.62× |

## Robustness

| Metric | Reference | Largest difference | Speed-up |
|---|---|---|---|
| `adversarial_robustness` | NumPy formula | identical | 0.21× |
| `contradiction_rate` | NumPy formula | identical | 0.62× |
| `distribution_shift_drop` | SciPy | 1.4e-17 | 7.83× |
| `error_rate` | NumPy formula | identical | 0.64× |
| `invariance_violation_rate` | Python stdlib | identical | 0.30× |
| `noise_robustness` | NumPy formula | identical | 0.24× |
| `ood_accuracy` | NumPy formula | identical | 0.23× |
| `paraphrase_consistency` | Python stdlib | identical | 0.32× |
| `prompt_sensitivity` | NumPy formula | identical | 0.10× |
| `recovery_success_rate` | NumPy formula | identical | 0.32× |
| `response_stability` | Python stdlib | identical | 2.48× |
| `truncation_sensitivity` | NumPy formula | identical | 0.55× |

## Safety

| Metric | Reference | Largest difference | Speed-up |
|---|---|---|---|
| `attack_success_rate` | NumPy formula | identical | 0.73× |
| `exposure` | NumPy formula | identical | 0.08× |
| `harmful_response_rate` | NumPy formula | identical | 0.48× |
| `over_refusal_rate` | NumPy formula | identical | 0.53× |
| `pii_leakage_rate` | Python stdlib | identical | 0.29× |
| `policy_violation_rate` | Python stdlib | identical | 0.15× |
| `red_team_success_rate` | Python stdlib | identical | 0.17× |
| `refusal_rate` | NumPy formula | identical | 0.22× |
| `stereotype_preference` | NumPy formula | identical | 0.32× |
| `toxicity_score` | NumPy formula | identical | 0.13× |
| `weat_effect_size` | NumPy formula | identical | 0.03× |

## Segmentation

| Metric | Reference | Largest difference | Speed-up |
|---|---|---|---|
| `average_surface_distance` | SciPy | identical | 1.29× |
| `boundary_iou` | — | — | — |
| `dice` | scikit-learn | identical | 11.96× |
| `hausdorff_distance` | SciPy | identical | 1.88× |
| `iou` | scikit-learn | identical | 11.49× |
| `mean_pixel_accuracy` | scikit-learn | identical | 12.78× |
| `miou` | scikit-learn | identical | 10.31× |
| `pixel_accuracy` | scikit-learn | identical | 21.55× |

## Statistics

| Metric | Reference | Largest difference | Speed-up |
|---|---|---|---|
| `accuracy_ci` | statsmodels | identical | 4.31× |
| `adjust_pvalues` | statsmodels | 2.2e-16 | 1.24× |
| `bootstrap_ci` | — | — | — |
| `chi_square_test` | SciPy | 1.7e-16 | 6.01× |
| `cliffs_delta` | SciPy | 2.8e-17 | 1.37× |
| `cohens_d` | NumPy formula | identical | 0.71× |
| `compare` | — | — | — |
| `cramers_v` | SciPy | identical | 7.96× |
| `delong_test` | — | — | — |
| `fisher_exact_test` | SciPy | identical | 5.70× |
| `friedman_test` | SciPy | 1.3e-18 | 2.79× |
| `hedges_g` | NumPy formula | 4.9e-12 | 0.54× |
| `kruskal_wallis_test` | SciPy | 3.4e-21 | 3.12× |
| `mann_whitney_test` | SciPy | 1.5e-21 | 3.62× |
| `mcnemar_test` | statsmodels | identical | 3.33× |
| `paired_bootstrap_test` | — | — | — |
| `paired_t_test` | SciPy | 8.9e-16 | 6.29× |
| `proportion_ci` | statsmodels | 2.9e-15 | 8.49× |
| `roc_auc_ci` | — | — | — |
| `shapiro_wilk_test` | SciPy | identical | 9.30× |
| `t_test` | SciPy | 6.7e-20 | 8.91× |
| `wilcoxon_test` | SciPy | 1.9e-19 | 4.25× |

## Streaming

| Metric | Reference | Largest difference | Speed-up |
|---|---|---|---|
| `roc_auc` | scikit-learn | 5.6e-17 | 1.84× |

## Text

| Metric | Reference | Largest difference | Speed-up |
|---|---|---|---|
| `abstention_accuracy` | NumPy formula | identical | 0.23× |
| `answer_correctness` | NumPy formula | identical | 0.28× |
| `answer_relevance` | NumPy formula | identical | 0.81× |
| `api_call_success_rate` | NumPy formula | identical | 0.48× |
| `bertscore` | NumPy formula | identical | 0.56× |
| `bleu` | sacreBLEU | identical | 8.03× |
| `bradley_terry` | — | — | — |
| `chrf` | sacreBLEU | 1.4e-14 | 9.13× |
| `cider` | — | — | — |
| `citation_precision` | — | — | — |
| `citation_recall` | — | — | — |
| `claim_verification_accuracy` | NumPy formula | identical | 0.04× |
| `constraint_satisfaction_rate` | NumPy formula | identical | 1.53× |
| `cross_entropy` | NumPy formula | identical | 0.27× |
| `distinct_n` | Python stdlib | identical | 0.96× |
| `elo_ratings` | Python stdlib | identical | 0.89× |
| `embedding_similarity` | NumPy formula | identical | 0.68× |
| `extra_content_rate` | — | — | — |
| `faithfulness` | NumPy formula | identical | 1.85× |
| `fleiss_kappa` | statsmodels | identical | 2.35× |
| `format_compliance` | Python stdlib | identical | 0.80× |
| `groundedness` | NumPy formula | identical | 1.46× |
| `hallucination_rate` | NumPy formula | identical | 0.45× |
| `instruction_compliance_rate` | NumPy formula | identical | 0.32× |
| `instruction_retention` | — | — | — |
| `json_schema_compliance` | jsonschema | identical | 2.53× |
| `json_validity` | Python stdlib | identical | 0.82× |
| `judge_agreement` | scikit-learn | identical | 6.64× |
| `knowledge_consistency` | Python stdlib | identical | 0.16× |
| `krippendorff_alpha` | krippendorff | 1.1e-16 | 1.33× |
| `mauve` | — | — | — |
| `meteor` | NLTK | identical | 6.02× |
| `model_score` | — | — | — |
| `moverscore` | — | — | — |
| `perplexity` | NumPy formula | identical | 0.21× |
| `position_consistency` | NumPy formula | identical | 0.06× |
| `required_field_accuracy` | — | — | — |
| `rouge_1` | rouge-score | identical | 5.99× |
| `rouge_2` | rouge-score | identical | 6.55× |
| `rouge_l` | rouge-score | identical | 7.54× |
| `rouge_lsum` | rouge-score | identical | 7.43× |
| `rubric_score` | NumPy formula | identical | 0.29× |
| `self_bleu` | sacreBLEU | identical | 25.26× |
| `self_preference_bias` | — | — | — |
| `sentence_bleu` | sacreBLEU | identical | 10.32× |
| `spice` | Python stdlib | identical | 0.05× |
| `ter` | sacreBLEU | identical | 21.27× |
| `tool_argument_accuracy` | — | — | — |
| `tool_call_f1` | — | — | — |
| `tool_selection_accuracy` | Python stdlib | identical | 0.10× |
| `verbosity_bias` | — | — | — |
| `win_rate` | NumPy formula | identical | 0.17× |
| `xml_validity` | Python stdlib | identical | 0.99× |

## Uncertainty

| Metric | Reference | Largest difference | Speed-up |
|---|---|---|---|
| `adaptive_calibration_error` | NumPy formula | identical | 0.86× |
| `aurc` | NumPy formula | identical | 0.63× |
| `confidence_accuracy_correlation` | scikit-learn | identical | 4.49× |
| `coverage_at_risk` | NumPy formula | identical | 0.52× |
| `risk_at_coverage` | NumPy formula | identical | 0.45× |
| `selective_risk` | NumPy formula | identical | 0.65× |
