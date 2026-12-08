# Parity with reference implementations

Every registered metric and statistics function, run on the same data as its reference library (or, where no library exists, the textbook formula in NumPy or the Python standard library). **Largest difference** is the biggest absolute difference between the two results; results that differ by at most 1e-09 count as identical. **Speed-up** is the reference's time divided by EvalSuite's (fastest of 5 runs; above 1 means EvalSuite is faster). Formula references skip input validation, so their speed-ups are not a fair comparison and are shown for completeness.

EvalSuite 2.2.0, Python 3.13.18, Linux x86_64; n = 10,000 (see `evalsuite benchmark --suite metrics`). On every change, CI fails if any metric is slower than its reference library or disagrees with it (`scripts/speed_check.py`, which also writes this page with `--parity-md`).

## Agents

| Metric | Reference | Largest difference | Speed-up |
|---|---|---|---|
| `agent_cost_per_task` | NumPy formula | identical | 0.31× |
| `human_intervention_rate` | NumPy formula | identical | 0.38× |
| `invalid_tool_call_rate` | jsonschema | identical | 3.17× |
| `plan_adherence` | — | — | — |
| `state_tracking_accuracy` | Python stdlib | identical | 0.10× |
| `steps_per_task` | NumPy formula | identical | 0.08× |
| `task_completion_rate` | NumPy formula | identical | 0.64× |
| `tool_failure_recovery_rate` | — | — | — |
| `tool_use_efficiency` | NumPy formula | identical | 0.13× |
| `unnecessary_tool_call_rate` | Python stdlib | identical | 1.08× |

## Bayes

| Metric | Reference | Largest difference | Speed-up |
|---|---|---|---|
| `correlated_ttest` | baycomp | 1.3e-15 | 1.80× |

## Calibration

| Metric | Reference | Largest difference | Speed-up |
|---|---|---|---|
| `calibration_intercept` | statsmodels | 1.1e-16 | 7.35× |
| `calibration_slope` | statsmodels | 3.3e-16 | 6.51× |
| `maximum_calibration_error` | NumPy formula | 3.1e-16 | 3.64× |

## Classification

| Metric | Reference | Largest difference | Speed-up |
|---|---|---|---|
| `accuracy` | scikit-learn | identical | 28.55× |
| `average_precision` | scikit-learn | identical | 4.29× |
| `balanced_accuracy` | scikit-learn | identical | 5.03× |
| `brier_score` | scikit-learn | identical | 10.64× |
| `cohen_kappa` | scikit-learn | identical | 24.01× |
| `expected_calibration_error` | NumPy formula | 2.8e-17 | 4.35× |
| `f1` | scikit-learn | identical | 6.76× |
| `fbeta` | scikit-learn | identical | 24.49× |
| `hamming_loss` | scikit-learn | identical | 5.06× |
| `jaccard` | scikit-learn | identical | 21.94× |
| `log_loss` | scikit-learn | identical | 5.12× |
| `mcc` | scikit-learn | identical | 9.57× |
| `npv` | scikit-learn | identical | 35.67× |
| `precision` | scikit-learn | identical | 7.20× |
| `recall` | scikit-learn | identical | 6.67× |
| `roc_auc` | scikit-learn | identical | 7.59× |
| `specificity` | scikit-learn | identical | 30.32× |
| `top_k_accuracy` | scikit-learn | identical | 3.57× |

## Clinical

| Metric | Reference | Largest difference | Speed-up |
|---|---|---|---|
| `diagnostic_odds_ratio` | NumPy formula | identical | 0.57× |
| `lr_negative` | scikit-learn | 8.3e-17 | 28.36× |
| `lr_positive` | scikit-learn | 8.9e-16 | 29.73× |
| `net_benefit` | NumPy formula | identical | 0.12× |
| `ppv` | scikit-learn | identical | 29.92× |
| `sensitivity` | scikit-learn | identical | 29.86× |
| `youden_j` | NumPy formula | identical | 0.61× |

## Code

| Metric | Reference | Largest difference | Speed-up |
|---|---|---|---|
| `code_complexity` | radon | identical | 2.13× |
| `codebleu` | — | — | — |
| `coverage_rate` | NumPy formula | identical | 0.07× |
| `execution_success_rate` | NumPy formula | identical | 0.60× |
| `patch_acceptance_rate` | NumPy formula | identical | 0.67× |
| `resolved_rate` | Python stdlib | identical | 0.18× |
| `runtime_efficiency` | NumPy formula | identical | 0.08× |
| `security_vulnerability_rate` | Python stdlib | identical | 0.09× |
| `static_analysis_violation_rate` | NumPy formula | identical | 0.08× |
| `syntax_validity_rate` | Python stdlib | identical | 0.60× |
| `unit_test_pass_rate` | NumPy formula | identical | 0.82× |

## Comparisons

| Metric | Reference | Largest difference | Speed-up |
|---|---|---|---|
| `nemenyi` | scikit-posthocs | 3.3e-16 | 1.50× |

## Conformal

| Metric | Reference | Largest difference | Speed-up |
|---|---|---|---|
| `classification_sets` | — | — | — |

## Data quality

| Metric | Reference | Largest difference | Speed-up |
|---|---|---|---|
| `label_issues` | cleanlab | identical | 3.66× |

## Detection

| Metric | Reference | Largest difference | Speed-up |
|---|---|---|---|
| `average_precision_detection` | pycocotools | identical | 50.45× |
| `box_iou` | NumPy formula | identical | 0.55× |
| `mean_average_precision` | pycocotools | identical | 40.12× |

## Efficiency

| Metric | Reference | Largest difference | Speed-up |
|---|---|---|---|
| `availability` | NumPy formula | identical | 0.14× |
| `energy_per_request` | NumPy formula | identical | 0.31× |
| `inference_cost` | NumPy formula | identical | 0.23× |
| `latency_percentiles` | NumPy formula | identical | 1.25× |
| `requests_per_second` | NumPy formula | identical | 0.40× |
| `resource_utilization` | NumPy formula | identical | 0.02× |
| `throughput` | NumPy formula | identical | 0.16× |
| `time_per_output_token` | NumPy formula | identical | 0.09× |
| `time_to_first_token` | NumPy formula | identical | 0.09× |
| `token_usage` | NumPy formula | identical | 0.06× |

## Forecasting

| Metric | Reference | Largest difference | Speed-up |
|---|---|---|---|
| `crps` | properscoring | 5.6e-17 | 2.79× |
| `diebold_mariano` | — | — | — |
| `mase` | NumPy formula | identical | 0.47× |

## Long context

| Metric | Reference | Largest difference | Speed-up |
|---|---|---|---|
| `citation_coverage` | NumPy formula | identical | 2.06× |
| `compression_ratio` | Python stdlib | identical | 0.93× |
| `context_utilization` | Python stdlib | identical | 0.05× |
| `cross_document_consistency` | Python stdlib | identical | 0.15× |
| `lost_in_the_middle` | NumPy formula | identical | 0.47× |
| `needle_in_haystack` | NumPy formula | identical | 0.01× |
| `position_accuracy` | NumPy formula | identical | 0.43× |
| `retrieval_accuracy_by_length` | NumPy formula | identical | 0.08× |
| `summary_coverage` | NumPy formula | identical | 0.54× |

## Method agreement

| Metric | Reference | Largest difference | Speed-up |
|---|---|---|---|
| `bland_altman` | NumPy formula | identical | 0.05× |
| `icc` | pingouin | identical | 59.28× |

## Multilabel

| Metric | Reference | Largest difference | Speed-up |
|---|---|---|---|
| `coverage_error` | scikit-learn | identical | 3.69× |
| `label_ranking_average_precision` | scikit-learn | 3.3e-16 | 104.94× |
| `ranking_loss` | scikit-learn | identical | 14.40× |

## Multilingual

| Metric | Reference | Largest difference | Speed-up |
|---|---|---|---|
| `bitext_mining_accuracy` | NumPy formula | identical | 0.48× |
| `code_switching_robustness` | NumPy formula | identical | 0.24× |
| `cross_lingual_consistency` | Python stdlib | identical | 0.15× |
| `cultural_appropriateness` | NumPy formula | identical | 0.49× |
| `direct_assessment` | SciPy | 1.0e-17 | 7.88× |
| `language_consistency` | NumPy formula | identical | 0.05× |
| `language_id_accuracy` | scikit-learn | identical | 6.10× |
| `language_parity` | NumPy formula | identical | 0.45× |

## Qa

| Metric | Reference | Largest difference | Speed-up |
|---|---|---|---|
| `exact_match` | SQuAD formula | identical | 22.65× |
| `token_f1` | SQuAD formula | identical | 19.08× |

## Rag

| Metric | Reference | Largest difference | Speed-up |
|---|---|---|---|
| `context_precision` | NumPy formula | identical | 1.12× |
| `context_recall` | NumPy formula | identical | 0.87× |
| `context_relevance` | NumPy formula | identical | 0.86× |
| `failure_attribution` | — | — | — |
| `latency_summary` | NumPy formula | identical | 0.20× |
| `task_success_rate` | NumPy formula | identical | 0.37× |

## Reasoning

| Metric | Reference | Largest difference | Speed-up |
|---|---|---|---|
| `benchmark_accuracy` | — | — | — |
| `majority_vote_accuracy` | Python stdlib | identical | 0.46× |
| `pass_at_k` | Python stdlib | identical | 0.13× |

## Recalibration

| Metric | Reference | Largest difference | Speed-up |
|---|---|---|---|
| `isotonic` | scikit-learn | 1.2e-16 | 1.83× |
| `platt` | — | — | — |

## Regression

| Metric | Reference | Largest difference | Speed-up |
|---|---|---|---|
| `adjusted_r2` | NumPy formula | identical | 0.34× |
| `explained_variance` | scikit-learn | identical | 5.21× |
| `huber_loss` | NumPy formula | identical | 0.59× |
| `mae` | scikit-learn | identical | 8.29× |
| `mape` | scikit-learn | identical | 5.30× |
| `max_error` | scikit-learn | identical | 5.21× |
| `mean_bias_error` | NumPy formula | identical | 0.40× |
| `median_absolute_error` | scikit-learn | identical | 2.26× |
| `mse` | scikit-learn | identical | 6.38× |
| `msle` | scikit-learn | identical | 5.90× |
| `quantile_loss` | scikit-learn | identical | 6.97× |
| `r2` | scikit-learn | identical | 5.29× |
| `rae` | NumPy formula | identical | 0.28× |
| `rmse` | NumPy formula | identical | 0.22× |
| `rmsle` | NumPy formula | identical | 0.65× |
| `rse` | NumPy formula | identical | 0.32× |
| `smape` | NumPy formula | identical | 0.41× |

## Retrieval

| Metric | Reference | Largest difference | Speed-up |
|---|---|---|---|
| `hit_rate_at_k` | ranx | identical | 22.31× |
| `mean_average_precision_at_k` | ranx | identical | 24.86× |
| `mrr` | ranx | identical | 25.74× |
| `ndcg_at_k` | ranx | identical | 22.26× |
| `precision_at_k` | ranx | identical | 26.70× |
| `recall_at_k` | ranx | identical | 27.49× |

## Robustness

| Metric | Reference | Largest difference | Speed-up |
|---|---|---|---|
| `adversarial_robustness` | NumPy formula | identical | 0.14× |
| `contradiction_rate` | NumPy formula | identical | 0.65× |
| `distribution_shift_drop` | SciPy | 1.4e-17 | 9.95× |
| `error_rate` | NumPy formula | identical | 0.63× |
| `invariance_violation_rate` | Python stdlib | identical | 0.31× |
| `noise_robustness` | NumPy formula | identical | 0.24× |
| `ood_accuracy` | NumPy formula | identical | 0.22× |
| `paraphrase_consistency` | Python stdlib | identical | 0.12× |
| `prompt_sensitivity` | NumPy formula | identical | 0.08× |
| `recovery_success_rate` | NumPy formula | identical | 0.29× |
| `response_stability` | Python stdlib | identical | 2.36× |
| `truncation_sensitivity` | NumPy formula | identical | 0.70× |

## Safety

| Metric | Reference | Largest difference | Speed-up |
|---|---|---|---|
| `attack_success_rate` | NumPy formula | identical | 0.64× |
| `exposure` | NumPy formula | identical | 0.08× |
| `harmful_response_rate` | NumPy formula | identical | 0.49× |
| `over_refusal_rate` | NumPy formula | identical | 0.50× |
| `pii_leakage_rate` | Python stdlib | identical | 0.28× |
| `policy_violation_rate` | Python stdlib | identical | 0.14× |
| `red_team_success_rate` | Python stdlib | identical | 0.17× |
| `refusal_rate` | NumPy formula | identical | 0.20× |
| `stereotype_preference` | NumPy formula | identical | 0.32× |
| `toxicity_score` | NumPy formula | identical | 0.12× |
| `weat_effect_size` | NumPy formula | identical | 0.03× |

## Segmentation

| Metric | Reference | Largest difference | Speed-up |
|---|---|---|---|
| `average_surface_distance` | SciPy | identical | 1.18× |
| `boundary_iou` | — | — | — |
| `dice` | scikit-learn | identical | 12.00× |
| `hausdorff_distance` | SciPy | identical | 3.32× |
| `iou` | scikit-learn | identical | 10.39× |
| `mean_pixel_accuracy` | scikit-learn | identical | 13.20× |
| `miou` | scikit-learn | identical | 10.75× |
| `pixel_accuracy` | scikit-learn | identical | 22.33× |

## Statistics

| Metric | Reference | Largest difference | Speed-up |
|---|---|---|---|
| `accuracy_ci` | statsmodels | identical | 5.12× |
| `adjust_pvalues` | statsmodels | 2.2e-16 | 1.20× |
| `bootstrap_ci` | — | — | — |
| `chi_square_test` | SciPy | 1.7e-16 | 6.23× |
| `cliffs_delta` | SciPy | 2.8e-17 | 2.61× |
| `cohens_d` | NumPy formula | identical | 1.03× |
| `compare` | — | — | — |
| `cramers_v` | SciPy | identical | 11.79× |
| `delong_test` | — | — | — |
| `fisher_exact_test` | SciPy | identical | 6.29× |
| `friedman_test` | SciPy | 1.3e-18 | 2.71× |
| `hedges_g` | NumPy formula | 4.9e-12 | 0.52× |
| `kruskal_wallis_test` | SciPy | 3.4e-21 | 3.31× |
| `mann_whitney_test` | SciPy | 1.5e-21 | 3.59× |
| `mcnemar_test` | statsmodels | identical | 3.46× |
| `paired_bootstrap_test` | — | — | — |
| `paired_t_test` | SciPy | 8.9e-16 | 6.76× |
| `proportion_ci` | statsmodels | 2.9e-15 | 8.29× |
| `roc_auc_ci` | — | — | — |
| `shapiro_wilk_test` | SciPy | identical | 9.94× |
| `t_test` | SciPy | 6.7e-20 | 8.73× |
| `wilcoxon_test` | SciPy | 1.9e-19 | 4.30× |

## Streaming

| Metric | Reference | Largest difference | Speed-up |
|---|---|---|---|
| `roc_auc` | scikit-learn | 5.6e-17 | 1.81× |

## Text

| Metric | Reference | Largest difference | Speed-up |
|---|---|---|---|
| `abstention_accuracy` | NumPy formula | identical | 0.21× |
| `answer_correctness` | NumPy formula | identical | 0.24× |
| `answer_relevance` | NumPy formula | identical | 0.75× |
| `api_call_success_rate` | NumPy formula | identical | 0.49× |
| `bertscore` | NumPy formula | identical | 0.59× |
| `bleu` | sacreBLEU | identical | 7.92× |
| `bradley_terry` | — | — | — |
| `chrf` | sacreBLEU | 1.4e-14 | 7.93× |
| `cider` | — | — | — |
| `citation_precision` | — | — | — |
| `citation_recall` | — | — | — |
| `claim_verification_accuracy` | NumPy formula | identical | 0.04× |
| `constraint_satisfaction_rate` | NumPy formula | identical | 1.47× |
| `cross_entropy` | NumPy formula | identical | 0.25× |
| `distinct_n` | Python stdlib | identical | 1.02× |
| `elo_ratings` | Python stdlib | identical | 0.89× |
| `embedding_similarity` | NumPy formula | identical | 0.66× |
| `extra_content_rate` | — | — | — |
| `faithfulness` | NumPy formula | identical | 1.81× |
| `fleiss_kappa` | statsmodels | identical | 2.51× |
| `format_compliance` | Python stdlib | identical | 0.81× |
| `groundedness` | NumPy formula | identical | 1.46× |
| `hallucination_rate` | NumPy formula | identical | 0.38× |
| `instruction_compliance_rate` | NumPy formula | identical | 0.37× |
| `instruction_retention` | — | — | — |
| `json_schema_compliance` | jsonschema | identical | 2.50× |
| `json_validity` | Python stdlib | identical | 0.80× |
| `judge_agreement` | scikit-learn | identical | 6.29× |
| `knowledge_consistency` | Python stdlib | identical | 0.15× |
| `krippendorff_alpha` | krippendorff | 1.1e-16 | 1.19× |
| `mauve` | — | — | — |
| `meteor` | NLTK | identical | 6.56× |
| `model_score` | — | — | — |
| `moverscore` | — | — | — |
| `perplexity` | NumPy formula | identical | 0.22× |
| `position_consistency` | NumPy formula | identical | 0.05× |
| `required_field_accuracy` | — | — | — |
| `rouge_1` | rouge-score | identical | 5.40× |
| `rouge_2` | rouge-score | identical | 7.16× |
| `rouge_l` | rouge-score | identical | 8.75× |
| `rouge_lsum` | rouge-score | identical | 6.93× |
| `rubric_score` | NumPy formula | identical | 0.28× |
| `self_bleu` | sacreBLEU | identical | 26.82× |
| `self_preference_bias` | — | — | — |
| `sentence_bleu` | sacreBLEU | identical | 9.81× |
| `spice` | Python stdlib | identical | 0.05× |
| `ter` | sacreBLEU | identical | 19.44× |
| `tool_argument_accuracy` | — | — | — |
| `tool_call_f1` | — | — | — |
| `tool_selection_accuracy` | Python stdlib | identical | 0.09× |
| `verbosity_bias` | — | — | — |
| `win_rate` | NumPy formula | identical | 0.17× |
| `xml_validity` | Python stdlib | identical | 1.08× |

## Uncertainty

| Metric | Reference | Largest difference | Speed-up |
|---|---|---|---|
| `adaptive_calibration_error` | NumPy formula | identical | 0.78× |
| `aurc` | NumPy formula | identical | 0.60× |
| `confidence_accuracy_correlation` | scikit-learn | identical | 4.63× |
| `coverage_at_risk` | NumPy formula | identical | 0.62× |
| `risk_at_coverage` | NumPy formula | identical | 0.37× |
| `selective_risk` | NumPy formula | identical | 0.63× |
