# Parity with reference implementations

Every registered metric and statistics function, run on the same data as its reference library (or, where no library exists, the textbook formula in NumPy or the Python standard library). **Largest difference** is the biggest absolute difference between the two results; results that differ by at most 1e-09 count as identical. **Speed-up** is the reference's time divided by EvalSuite's (fastest of 5 runs; above 1 means EvalSuite is faster). Formula references skip input validation, so their speed-ups are not a fair comparison and are shown for completeness.

EvalSuite 2.1.8, Python 3.13.18, Linux x86_64; n = 10,000 (see `evalsuite benchmark --suite metrics`). On every change, CI fails if any metric is slower than its reference library or disagrees with it (`scripts/speed_check.py`, which also writes this page with `--parity-md`).

## Agents

| Metric | Reference | Largest difference | Speed-up |
|---|---|---|---|
| `agent_cost_per_task` | NumPy formula | identical | 0.33× |
| `human_intervention_rate` | NumPy formula | identical | 0.36× |
| `invalid_tool_call_rate` | jsonschema | identical | 3.37× |
| `plan_adherence` | — | — | — |
| `state_tracking_accuracy` | Python stdlib | identical | 0.08× |
| `steps_per_task` | NumPy formula | identical | 0.09× |
| `task_completion_rate` | NumPy formula | identical | 0.78× |
| `tool_failure_recovery_rate` | — | — | — |
| `tool_use_efficiency` | NumPy formula | identical | 0.13× |
| `unnecessary_tool_call_rate` | Python stdlib | identical | 1.33× |

## Bayes

| Metric | Reference | Largest difference | Speed-up |
|---|---|---|---|
| `correlated_ttest` | baycomp | 1.3e-15 | 2.15× |

## Calibration

| Metric | Reference | Largest difference | Speed-up |
|---|---|---|---|
| `calibration_intercept` | statsmodels | 1.1e-16 | 6.59× |
| `calibration_slope` | statsmodels | 3.3e-16 | 8.01× |
| `maximum_calibration_error` | NumPy formula | 3.1e-16 | 3.18× |

## Classification

| Metric | Reference | Largest difference | Speed-up |
|---|---|---|---|
| `accuracy` | scikit-learn | identical | 29.24× |
| `average_precision` | scikit-learn | identical | 4.91× |
| `balanced_accuracy` | scikit-learn | identical | 4.88× |
| `brier_score` | scikit-learn | identical | 17.77× |
| `cohen_kappa` | scikit-learn | identical | 27.90× |
| `expected_calibration_error` | NumPy formula | 2.8e-17 | 4.51× |
| `f1` | scikit-learn | identical | 6.71× |
| `fbeta` | scikit-learn | identical | 29.15× |
| `hamming_loss` | scikit-learn | identical | 5.24× |
| `jaccard` | scikit-learn | identical | 29.37× |
| `log_loss` | scikit-learn | identical | 6.47× |
| `mcc` | scikit-learn | identical | 9.26× |
| `npv` | scikit-learn | identical | 30.28× |
| `precision` | scikit-learn | identical | 6.76× |
| `recall` | scikit-learn | identical | 6.69× |
| `roc_auc` | scikit-learn | identical | 6.90× |
| `specificity` | scikit-learn | identical | 28.87× |
| `top_k_accuracy` | scikit-learn | identical | 3.88× |

## Clinical

| Metric | Reference | Largest difference | Speed-up |
|---|---|---|---|
| `diagnostic_odds_ratio` | NumPy formula | identical | 0.59× |
| `lr_negative` | scikit-learn | 8.3e-17 | 31.56× |
| `lr_positive` | scikit-learn | 8.9e-16 | 30.52× |
| `net_benefit` | NumPy formula | identical | 0.13× |
| `ppv` | scikit-learn | identical | 28.33× |
| `sensitivity` | scikit-learn | identical | 28.40× |
| `youden_j` | NumPy formula | identical | 0.64× |

## Code

| Metric | Reference | Largest difference | Speed-up |
|---|---|---|---|
| `code_complexity` | radon | identical | 2.23× |
| `codebleu` | — | — | — |
| `coverage_rate` | NumPy formula | identical | 0.07× |
| `execution_success_rate` | NumPy formula | identical | 0.72× |
| `patch_acceptance_rate` | NumPy formula | identical | 0.73× |
| `resolved_rate` | Python stdlib | identical | 0.20× |
| `runtime_efficiency` | NumPy formula | identical | 0.08× |
| `security_vulnerability_rate` | Python stdlib | identical | 0.10× |
| `static_analysis_violation_rate` | NumPy formula | identical | 0.08× |
| `syntax_validity_rate` | Python stdlib | identical | 0.62× |
| `unit_test_pass_rate` | NumPy formula | identical | 0.96× |

## Comparisons

| Metric | Reference | Largest difference | Speed-up |
|---|---|---|---|
| `nemenyi` | scikit-posthocs | 3.3e-16 | 1.53× |

## Conformal

| Metric | Reference | Largest difference | Speed-up |
|---|---|---|---|
| `classification_sets` | — | — | — |

## Data quality

| Metric | Reference | Largest difference | Speed-up |
|---|---|---|---|
| `label_issues` | cleanlab | identical | 3.21× |

## Detection

| Metric | Reference | Largest difference | Speed-up |
|---|---|---|---|
| `average_precision_detection` | pycocotools | identical | 26.82× |
| `box_iou` | NumPy formula | identical | 0.47× |
| `mean_average_precision` | pycocotools | identical | 41.82× |

## Efficiency

| Metric | Reference | Largest difference | Speed-up |
|---|---|---|---|
| `availability` | NumPy formula | identical | 0.16× |
| `energy_per_request` | NumPy formula | identical | 0.48× |
| `inference_cost` | NumPy formula | identical | 0.23× |
| `latency_percentiles` | NumPy formula | identical | 1.55× |
| `requests_per_second` | NumPy formula | identical | 0.48× |
| `resource_utilization` | NumPy formula | identical | 0.02× |
| `throughput` | NumPy formula | identical | 0.15× |
| `time_per_output_token` | NumPy formula | identical | 0.09× |
| `time_to_first_token` | NumPy formula | identical | 0.11× |
| `token_usage` | NumPy formula | identical | 0.12× |

## Forecasting

| Metric | Reference | Largest difference | Speed-up |
|---|---|---|---|
| `crps` | properscoring | 5.6e-17 | 2.75× |
| `diebold_mariano` | — | — | — |
| `mase` | NumPy formula | identical | 0.48× |

## Long context

| Metric | Reference | Largest difference | Speed-up |
|---|---|---|---|
| `citation_coverage` | NumPy formula | identical | 1.97× |
| `compression_ratio` | Python stdlib | identical | 0.91× |
| `context_utilization` | Python stdlib | identical | 0.05× |
| `cross_document_consistency` | Python stdlib | identical | 0.12× |
| `lost_in_the_middle` | NumPy formula | identical | 0.49× |
| `needle_in_haystack` | NumPy formula | identical | 0.01× |
| `position_accuracy` | NumPy formula | identical | 0.71× |
| `retrieval_accuracy_by_length` | NumPy formula | identical | 0.09× |
| `summary_coverage` | NumPy formula | identical | 0.67× |

## Method agreement

| Metric | Reference | Largest difference | Speed-up |
|---|---|---|---|
| `bland_altman` | NumPy formula | identical | 0.05× |
| `icc` | pingouin | identical | 63.00× |

## Multilabel

| Metric | Reference | Largest difference | Speed-up |
|---|---|---|---|
| `coverage_error` | scikit-learn | identical | 3.61× |
| `label_ranking_average_precision` | scikit-learn | 3.3e-16 | 114.10× |
| `ranking_loss` | scikit-learn | identical | 15.28× |

## Multilingual

| Metric | Reference | Largest difference | Speed-up |
|---|---|---|---|
| `bitext_mining_accuracy` | NumPy formula | identical | 0.38× |
| `code_switching_robustness` | NumPy formula | identical | 0.19× |
| `cross_lingual_consistency` | Python stdlib | identical | 0.13× |
| `cultural_appropriateness` | NumPy formula | identical | 0.41× |
| `direct_assessment` | SciPy | 1.0e-17 | 7.86× |
| `language_consistency` | NumPy formula | identical | 0.04× |
| `language_id_accuracy` | scikit-learn | identical | 7.16× |
| `language_parity` | NumPy formula | identical | 0.70× |

## Qa

| Metric | Reference | Largest difference | Speed-up |
|---|---|---|---|
| `exact_match` | SQuAD formula | identical | 15.75× |
| `token_f1` | SQuAD formula | identical | 16.01× |

## Rag

| Metric | Reference | Largest difference | Speed-up |
|---|---|---|---|
| `context_precision` | NumPy formula | identical | 1.11× |
| `context_recall` | NumPy formula | identical | 0.86× |
| `context_relevance` | NumPy formula | identical | 0.82× |
| `failure_attribution` | — | — | — |
| `latency_summary` | NumPy formula | identical | 0.24× |
| `task_success_rate` | NumPy formula | identical | 0.47× |

## Reasoning

| Metric | Reference | Largest difference | Speed-up |
|---|---|---|---|
| `benchmark_accuracy` | — | — | — |
| `majority_vote_accuracy` | Python stdlib | identical | 0.35× |
| `pass_at_k` | Python stdlib | identical | 0.11× |

## Recalibration

| Metric | Reference | Largest difference | Speed-up |
|---|---|---|---|
| `isotonic` | scikit-learn | 1.2e-16 | 1.86× |
| `platt` | — | — | — |

## Regression

| Metric | Reference | Largest difference | Speed-up |
|---|---|---|---|
| `adjusted_r2` | NumPy formula | identical | 0.36× |
| `explained_variance` | scikit-learn | identical | 5.47× |
| `huber_loss` | NumPy formula | identical | 0.57× |
| `mae` | scikit-learn | identical | 8.16× |
| `mape` | scikit-learn | identical | 6.44× |
| `max_error` | scikit-learn | identical | 6.26× |
| `mean_bias_error` | NumPy formula | identical | 0.37× |
| `median_absolute_error` | scikit-learn | identical | 2.64× |
| `mse` | scikit-learn | identical | 7.57× |
| `msle` | scikit-learn | identical | 5.18× |
| `quantile_loss` | scikit-learn | identical | 8.88× |
| `r2` | scikit-learn | identical | 5.01× |
| `rae` | NumPy formula | identical | 0.27× |
| `rmse` | NumPy formula | identical | 0.20× |
| `rmsle` | NumPy formula | identical | 0.45× |
| `rse` | NumPy formula | identical | 0.30× |
| `smape` | NumPy formula | identical | 0.44× |

## Retrieval

| Metric | Reference | Largest difference | Speed-up |
|---|---|---|---|
| `hit_rate_at_k` | ranx | identical | 26.73× |
| `mean_average_precision_at_k` | ranx | identical | 24.69× |
| `mrr` | ranx | identical | 25.26× |
| `ndcg_at_k` | ranx | identical | 23.57× |
| `precision_at_k` | ranx | identical | 25.21× |
| `recall_at_k` | ranx | identical | 24.35× |

## Robustness

| Metric | Reference | Largest difference | Speed-up |
|---|---|---|---|
| `adversarial_robustness` | NumPy formula | identical | 0.23× |
| `contradiction_rate` | NumPy formula | identical | 0.64× |
| `distribution_shift_drop` | SciPy | 1.4e-17 | 10.48× |
| `error_rate` | NumPy formula | identical | 0.67× |
| `invariance_violation_rate` | Python stdlib | identical | 0.26× |
| `noise_robustness` | NumPy formula | identical | 0.25× |
| `ood_accuracy` | NumPy formula | identical | 0.24× |
| `paraphrase_consistency` | Python stdlib | identical | 0.11× |
| `prompt_sensitivity` | NumPy formula | identical | 0.09× |
| `recovery_success_rate` | NumPy formula | identical | 0.34× |
| `response_stability` | Python stdlib | identical | 2.02× |
| `truncation_sensitivity` | NumPy formula | identical | 0.69× |

## Safety

| Metric | Reference | Largest difference | Speed-up |
|---|---|---|---|
| `attack_success_rate` | NumPy formula | identical | 0.76× |
| `exposure` | NumPy formula | identical | 0.06× |
| `harmful_response_rate` | NumPy formula | identical | 0.54× |
| `over_refusal_rate` | NumPy formula | identical | 0.60× |
| `pii_leakage_rate` | Python stdlib | identical | 0.30× |
| `policy_violation_rate` | Python stdlib | identical | 0.13× |
| `red_team_success_rate` | Python stdlib | identical | 0.14× |
| `refusal_rate` | NumPy formula | identical | 0.21× |
| `stereotype_preference` | NumPy formula | identical | 0.34× |
| `toxicity_score` | NumPy formula | identical | 0.11× |
| `weat_effect_size` | NumPy formula | identical | 0.03× |

## Segmentation

| Metric | Reference | Largest difference | Speed-up |
|---|---|---|---|
| `average_surface_distance` | SciPy | identical | 1.48× |
| `boundary_iou` | — | — | — |
| `dice` | scikit-learn | identical | 12.85× |
| `hausdorff_distance` | SciPy | identical | 2.28× |
| `iou` | scikit-learn | identical | 12.66× |
| `mean_pixel_accuracy` | scikit-learn | identical | 14.45× |
| `miou` | scikit-learn | identical | 12.30× |
| `pixel_accuracy` | scikit-learn | identical | 21.90× |

## Statistics

| Metric | Reference | Largest difference | Speed-up |
|---|---|---|---|
| `accuracy_ci` | statsmodels | identical | 4.79× |
| `adjust_pvalues` | statsmodels | 2.2e-16 | 1.19× |
| `bootstrap_ci` | — | — | — |
| `chi_square_test` | SciPy | 1.7e-16 | 6.05× |
| `cliffs_delta` | SciPy | 2.8e-17 | 1.55× |
| `cohens_d` | NumPy formula | identical | 0.75× |
| `compare` | — | — | — |
| `cramers_v` | SciPy | identical | 12.00× |
| `delong_test` | — | — | — |
| `fisher_exact_test` | SciPy | identical | 5.24× |
| `friedman_test` | SciPy | 1.3e-18 | 2.70× |
| `hedges_g` | NumPy formula | 4.9e-12 | 0.58× |
| `kruskal_wallis_test` | SciPy | 3.4e-21 | 3.22× |
| `mann_whitney_test` | SciPy | 1.5e-21 | 3.42× |
| `mcnemar_test` | statsmodels | identical | 3.40× |
| `paired_bootstrap_test` | — | — | — |
| `paired_t_test` | SciPy | 8.9e-16 | 6.62× |
| `proportion_ci` | statsmodels | 2.9e-15 | 10.56× |
| `roc_auc_ci` | — | — | — |
| `shapiro_wilk_test` | SciPy | identical | 9.55× |
| `t_test` | SciPy | 6.7e-20 | 9.52× |
| `wilcoxon_test` | SciPy | 1.9e-19 | 3.47× |

## Streaming

| Metric | Reference | Largest difference | Speed-up |
|---|---|---|---|
| `roc_auc` | scikit-learn | 5.6e-17 | 1.61× |

## Text

| Metric | Reference | Largest difference | Speed-up |
|---|---|---|---|
| `abstention_accuracy` | NumPy formula | identical | 0.23× |
| `answer_correctness` | NumPy formula | identical | 0.28× |
| `answer_relevance` | NumPy formula | identical | 0.51× |
| `api_call_success_rate` | NumPy formula | identical | 0.51× |
| `bertscore` | NumPy formula | identical | 0.58× |
| `bleu` | sacreBLEU | identical | 8.35× |
| `bradley_terry` | — | — | — |
| `chrf` | sacreBLEU | 1.4e-14 | 10.04× |
| `cider` | — | — | — |
| `citation_precision` | — | — | — |
| `citation_recall` | — | — | — |
| `claim_verification_accuracy` | NumPy formula | identical | 0.04× |
| `constraint_satisfaction_rate` | NumPy formula | identical | 1.51× |
| `cross_entropy` | NumPy formula | identical | 0.26× |
| `distinct_n` | Python stdlib | identical | 1.04× |
| `elo_ratings` | Python stdlib | identical | 0.67× |
| `embedding_similarity` | NumPy formula | identical | 0.63× |
| `extra_content_rate` | — | — | — |
| `faithfulness` | NumPy formula | identical | 1.29× |
| `fleiss_kappa` | statsmodels | identical | 2.53× |
| `format_compliance` | Python stdlib | identical | 0.83× |
| `groundedness` | NumPy formula | identical | 1.37× |
| `hallucination_rate` | NumPy formula | identical | 0.46× |
| `instruction_compliance_rate` | NumPy formula | identical | 0.37× |
| `instruction_retention` | — | — | — |
| `json_schema_compliance` | jsonschema | identical | 2.34× |
| `json_validity` | Python stdlib | identical | 0.84× |
| `judge_agreement` | scikit-learn | identical | 8.40× |
| `knowledge_consistency` | Python stdlib | identical | 0.14× |
| `krippendorff_alpha` | krippendorff | 1.1e-16 | 1.32× |
| `mauve` | — | — | — |
| `meteor` | NLTK | identical | 7.89× |
| `model_score` | — | — | — |
| `moverscore` | — | — | — |
| `perplexity` | NumPy formula | identical | 0.21× |
| `position_consistency` | NumPy formula | identical | 0.06× |
| `required_field_accuracy` | — | — | — |
| `rouge_1` | rouge-score | identical | 6.91× |
| `rouge_2` | rouge-score | identical | 5.72× |
| `rouge_l` | rouge-score | identical | 8.61× |
| `rouge_lsum` | rouge-score | identical | 6.91× |
| `rubric_score` | NumPy formula | identical | 0.28× |
| `self_bleu` | sacreBLEU | identical | 26.04× |
| `self_preference_bias` | — | — | — |
| `sentence_bleu` | sacreBLEU | identical | 8.71× |
| `spice` | Python stdlib | identical | 0.05× |
| `ter` | sacreBLEU | identical | 18.88× |
| `tool_argument_accuracy` | — | — | — |
| `tool_call_f1` | — | — | — |
| `tool_selection_accuracy` | Python stdlib | identical | 0.11× |
| `verbosity_bias` | — | — | — |
| `win_rate` | NumPy formula | identical | 0.12× |
| `xml_validity` | Python stdlib | identical | 0.93× |

## Uncertainty

| Metric | Reference | Largest difference | Speed-up |
|---|---|---|---|
| `adaptive_calibration_error` | NumPy formula | identical | 0.85× |
| `aurc` | NumPy formula | identical | 0.58× |
| `confidence_accuracy_correlation` | scikit-learn | identical | 4.24× |
| `coverage_at_risk` | NumPy formula | identical | 0.59× |
| `risk_at_coverage` | NumPy formula | identical | 0.49× |
| `selective_risk` | NumPy formula | identical | 0.67× |
