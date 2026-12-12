# Parity with reference implementations

Every registered metric and statistics function, run on the same data as its reference library (or, where no library exists, the textbook formula in NumPy or the Python standard library). **Largest difference** is the biggest absolute difference between the two results; results that differ by at most 1e-09 count as identical. **Speed-up** is the reference's time divided by EvalSuite's (fastest of 5 runs; above 1 means EvalSuite is faster). Formula references skip input validation, so their speed-ups are not a fair comparison and are shown for completeness.

EvalSuite 3.1.0a7, Python 3.13.18, Linux x86_64; n = 10,000 (see `evalsuite benchmark --suite metrics`). On every change, CI fails if any metric is slower than its reference library or disagrees with it (`scripts/speed_check.py`, which also writes this page with `--parity-md`).

## Agents

| Metric | Reference | Largest difference | Speed-up |
|---|---|---|---|
| `agent_cost_per_task` | NumPy formula | identical | 0.23× |
| `human_intervention_rate` | NumPy formula | identical | 0.29× |
| `invalid_tool_call_rate` | jsonschema | identical | 3.54× |
| `plan_adherence` | — | — | — |
| `state_tracking_accuracy` | Python stdlib | identical | 0.08× |
| `steps_per_task` | NumPy formula | identical | 0.09× |
| `task_completion_rate` | NumPy formula | identical | 0.62× |
| `tool_failure_recovery_rate` | — | — | — |
| `tool_use_efficiency` | NumPy formula | identical | 0.23× |
| `unnecessary_tool_call_rate` | Python stdlib | identical | 0.92× |

## Bayes

| Metric | Reference | Largest difference | Speed-up |
|---|---|---|---|
| `correlated_ttest` | baycomp | 1.3e-15 | 1.75× |

## Calibration

| Metric | Reference | Largest difference | Speed-up |
|---|---|---|---|
| `calibration_intercept` | statsmodels | identical | 7.62× |
| `calibration_slope` | statsmodels | 3.3e-16 | 7.31× |
| `maximum_calibration_error` | NumPy formula | 3.1e-16 | 1.19× |

## Classification

| Metric | Reference | Largest difference | Speed-up |
|---|---|---|---|
| `accuracy` | scikit-learn | identical | 9.67× |
| `average_precision` | scikit-learn | identical | 2.04× |
| `balanced_accuracy` | scikit-learn | identical | 2.57× |
| `brier_score` | scikit-learn | identical | 7.51× |
| `cohen_kappa` | scikit-learn | identical | 10.58× |
| `demographic_parity_difference` | fairlearn | identical | 74.06× |
| `demographic_parity_ratio` | fairlearn | identical | 84.96× |
| `equal_opportunity_difference` | fairlearn | identical | 91.58× |
| `equal_opportunity_ratio` | fairlearn | identical | 89.22× |
| `equalized_odds_difference` | fairlearn | identical | 140.31× |
| `equalized_odds_ratio` | fairlearn | identical | 142.48× |
| `expected_calibration_error` | NumPy formula | 2.8e-17 | 1.41× |
| `f1` | scikit-learn | identical | 4.04× |
| `fbeta` | scikit-learn | identical | 17.70× |
| `fpr_at_tpr` | scikit-learn | identical | 2.02× |
| `gini` | scikit-learn | 2.2e-16 | 5.13× |
| `hamming_loss` | scikit-learn | identical | 4.68× |
| `jaccard` | scikit-learn | identical | 14.72× |
| `ks_statistic` | SciPy | 5.6e-17 | 448.54× |
| `lift_at_k` | NumPy formula | identical | 1.28× |
| `log_loss` | scikit-learn | identical | 6.58× |
| `mcc` | scikit-learn | identical | 5.07× |
| `npv` | scikit-learn | identical | 18.20× |
| `precision` | scikit-learn | identical | 4.16× |
| `precision_at_recall` | scikit-learn | identical | 2.11× |
| `qini_auc` | scikit-uplift | identical | 2.01× |
| `recall` | scikit-learn | identical | 4.11× |
| `recall_at_precision` | scikit-learn | identical | 2.01× |
| `roc_auc` | scikit-learn | identical | 3.91× |
| `specificity` | scikit-learn | identical | 18.71× |
| `top_k_accuracy` | scikit-learn | identical | 6.67× |
| `uplift_at_k` | scikit-uplift | identical | 1.51× |
| `uplift_auc` | scikit-uplift | identical | 1.96× |

## Clinical

| Metric | Reference | Largest difference | Speed-up |
|---|---|---|---|
| `diagnostic_odds_ratio` | NumPy formula | identical | 0.65× |
| `lr_negative` | scikit-learn | 8.3e-17 | 15.61× |
| `lr_positive` | scikit-learn | 8.9e-16 | 15.37× |
| `net_benefit` | NumPy formula | identical | 0.16× |
| `ppv` | scikit-learn | identical | 19.26× |
| `sensitivity` | scikit-learn | identical | 18.86× |
| `youden_j` | NumPy formula | identical | 0.71× |

## Code

| Metric | Reference | Largest difference | Speed-up |
|---|---|---|---|
| `code_complexity` | radon | identical | 2.35× |
| `codebleu` | — | — | — |
| `coverage_rate` | NumPy formula | identical | 0.06× |
| `execution_success_rate` | NumPy formula | identical | 0.65× |
| `patch_acceptance_rate` | NumPy formula | identical | 0.64× |
| `resolved_rate` | Python stdlib | identical | 0.18× |
| `runtime_efficiency` | NumPy formula | identical | 0.08× |
| `security_vulnerability_rate` | Python stdlib | identical | 0.07× |
| `static_analysis_violation_rate` | NumPy formula | identical | 0.07× |
| `syntax_validity_rate` | Python stdlib | identical | 0.59× |
| `unit_test_pass_rate` | NumPy formula | identical | 0.77× |

## Comparisons

| Metric | Reference | Largest difference | Speed-up |
|---|---|---|---|
| `nemenyi` | scikit-posthocs | 3.3e-16 | 1.78× |

## Conformal

| Metric | Reference | Largest difference | Speed-up |
|---|---|---|---|
| `classification_sets` | — | — | — |

## Data quality

| Metric | Reference | Largest difference | Speed-up |
|---|---|---|---|
| `label_issues` | cleanlab | identical | 3.64× |

## Detection

| Metric | Reference | Largest difference | Speed-up |
|---|---|---|---|
| `average_precision_detection` | pycocotools | identical | 41.59× |
| `box_iou` | NumPy formula | identical | 0.54× |
| `mean_average_precision` | pycocotools | identical | 31.75× |

## Efficiency

| Metric | Reference | Largest difference | Speed-up |
|---|---|---|---|
| `availability` | NumPy formula | identical | 0.16× |
| `energy_per_request` | NumPy formula | identical | 0.25× |
| `inference_cost` | NumPy formula | identical | 0.22× |
| `latency_percentiles` | NumPy formula | identical | 1.20× |
| `requests_per_second` | NumPy formula | identical | 0.37× |
| `resource_utilization` | NumPy formula | identical | 0.02× |
| `throughput` | NumPy formula | identical | 0.17× |
| `time_per_output_token` | NumPy formula | identical | 0.09× |
| `time_to_first_token` | NumPy formula | identical | 0.10× |
| `token_usage` | NumPy formula | identical | 0.07× |

## Forecasting

| Metric | Reference | Largest difference | Speed-up |
|---|---|---|---|
| `crps` | properscoring | 5.6e-17 | 2.65× |
| `diebold_mariano` | — | — | — |
| `mase` | NumPy formula | identical | 0.54× |

## Long context

| Metric | Reference | Largest difference | Speed-up |
|---|---|---|---|
| `citation_coverage` | NumPy formula | identical | 1.48× |
| `compression_ratio` | Python stdlib | identical | 0.92× |
| `context_utilization` | Python stdlib | identical | 0.05× |
| `cross_document_consistency` | Python stdlib | identical | 0.10× |
| `lost_in_the_middle` | NumPy formula | identical | 0.41× |
| `needle_in_haystack` | NumPy formula | identical | 0.01× |
| `position_accuracy` | NumPy formula | identical | 0.44× |
| `retrieval_accuracy_by_length` | NumPy formula | identical | 0.07× |
| `summary_coverage` | NumPy formula | identical | 0.67× |

## Method agreement

| Metric | Reference | Largest difference | Speed-up |
|---|---|---|---|
| `bland_altman` | NumPy formula | identical | 0.05× |
| `icc` | pingouin | identical | 92.08× |

## Multilabel

| Metric | Reference | Largest difference | Speed-up |
|---|---|---|---|
| `coverage_error` | scikit-learn | identical | 4.94× |
| `label_ranking_average_precision` | scikit-learn | 3.3e-16 | 246.78× |
| `ranking_loss` | scikit-learn | identical | 21.61× |

## Multilingual

| Metric | Reference | Largest difference | Speed-up |
|---|---|---|---|
| `bitext_mining_accuracy` | NumPy formula | identical | 0.40× |
| `code_switching_robustness` | NumPy formula | identical | 0.23× |
| `cross_lingual_consistency` | Python stdlib | identical | 0.14× |
| `cultural_appropriateness` | NumPy formula | identical | 0.48× |
| `direct_assessment` | SciPy | 1.0e-17 | 9.60× |
| `language_consistency` | NumPy formula | identical | 0.06× |
| `language_id_accuracy` | scikit-learn | identical | 9.06× |
| `language_parity` | NumPy formula | identical | 0.50× |

## Qa

| Metric | Reference | Largest difference | Speed-up |
|---|---|---|---|
| `exact_match` | SQuAD formula | identical | 21.34× |
| `token_f1` | SQuAD formula | identical | 16.41× |

## Rag

| Metric | Reference | Largest difference | Speed-up |
|---|---|---|---|
| `context_precision` | NumPy formula | identical | 1.14× |
| `context_recall` | NumPy formula | identical | 0.87× |
| `context_relevance` | NumPy formula | identical | 0.84× |
| `failure_attribution` | — | — | — |
| `latency_summary` | NumPy formula | identical | 0.20× |
| `task_success_rate` | NumPy formula | identical | 0.38× |

## Reasoning

| Metric | Reference | Largest difference | Speed-up |
|---|---|---|---|
| `benchmark_accuracy` | — | — | — |
| `majority_vote_accuracy` | Python stdlib | identical | 0.44× |
| `pass_at_k` | Python stdlib | identical | 0.10× |

## Recalibration

| Metric | Reference | Largest difference | Speed-up |
|---|---|---|---|
| `isotonic` | scikit-learn | 1.2e-16 | 1.99× |
| `platt` | — | — | — |

## Regression

| Metric | Reference | Largest difference | Speed-up |
|---|---|---|---|
| `adjusted_r2` | NumPy formula | identical | 0.43× |
| `explained_variance` | scikit-learn | identical | 4.92× |
| `huber_loss` | NumPy formula | identical | 0.46× |
| `mae` | scikit-learn | identical | 7.03× |
| `mape` | scikit-learn | identical | 5.00× |
| `max_error` | scikit-learn | identical | 5.94× |
| `mean_bias_error` | NumPy formula | identical | 0.36× |
| `median_absolute_error` | scikit-learn | identical | 2.10× |
| `mse` | scikit-learn | identical | 5.48× |
| `msle` | scikit-learn | identical | 5.41× |
| `quantile_loss` | scikit-learn | identical | 6.67× |
| `r2` | scikit-learn | identical | 4.85× |
| `rae` | NumPy formula | identical | 0.31× |
| `rmse` | NumPy formula | identical | 0.20× |
| `rmsle` | NumPy formula | identical | 0.61× |
| `rse` | NumPy formula | identical | 0.33× |
| `smape` | NumPy formula | identical | 0.43× |

## Retrieval

| Metric | Reference | Largest difference | Speed-up |
|---|---|---|---|
| `hit_rate_at_k` | ranx | identical | 26.87× |
| `mean_average_precision_at_k` | ranx | identical | 25.34× |
| `mrr` | ranx | identical | 26.02× |
| `ndcg_at_k` | ranx | identical | 25.59× |
| `precision_at_k` | ranx | identical | 26.52× |
| `recall_at_k` | ranx | identical | 27.07× |

## Robustness

| Metric | Reference | Largest difference | Speed-up |
|---|---|---|---|
| `adversarial_robustness` | NumPy formula | identical | 0.20× |
| `contradiction_rate` | NumPy formula | identical | 0.71× |
| `distribution_shift_drop` | SciPy | 1.4e-17 | 10.65× |
| `error_rate` | NumPy formula | identical | 0.77× |
| `invariance_violation_rate` | Python stdlib | identical | 0.25× |
| `noise_robustness` | NumPy formula | identical | 0.23× |
| `ood_accuracy` | NumPy formula | identical | 0.18× |
| `paraphrase_consistency` | Python stdlib | identical | 0.11× |
| `prompt_sensitivity` | NumPy formula | identical | 0.08× |
| `recovery_success_rate` | NumPy formula | identical | 0.22× |
| `response_stability` | Python stdlib | identical | 1.87× |
| `truncation_sensitivity` | NumPy formula | identical | 0.66× |

## Safety

| Metric | Reference | Largest difference | Speed-up |
|---|---|---|---|
| `attack_success_rate` | NumPy formula | identical | 0.60× |
| `exposure` | NumPy formula | identical | 0.07× |
| `harmful_response_rate` | NumPy formula | identical | 0.31× |
| `over_refusal_rate` | NumPy formula | identical | 0.39× |
| `pii_leakage_rate` | Python stdlib | identical | 0.28× |
| `policy_violation_rate` | Python stdlib | identical | 0.11× |
| `red_team_success_rate` | Python stdlib | identical | 0.13× |
| `refusal_rate` | NumPy formula | identical | 0.18× |
| `stereotype_preference` | NumPy formula | identical | 0.29× |
| `toxicity_score` | NumPy formula | identical | 0.06× |
| `weat_effect_size` | NumPy formula | identical | 0.02× |

## Segmentation

| Metric | Reference | Largest difference | Speed-up |
|---|---|---|---|
| `average_surface_distance` | SciPy | identical | 2.23× |
| `boundary_iou` | — | — | — |
| `dice` | scikit-learn | identical | 9.49× |
| `hausdorff_distance` | SciPy | identical | 3.37× |
| `iou` | scikit-learn | identical | 9.93× |
| `mean_pixel_accuracy` | scikit-learn | identical | 10.81× |
| `miou` | scikit-learn | identical | 8.53× |
| `pixel_accuracy` | scikit-learn | identical | 13.09× |

## Statistics

| Metric | Reference | Largest difference | Speed-up |
|---|---|---|---|
| `accuracy_ci` | statsmodels | identical | 4.07× |
| `adjust_pvalues` | statsmodels | 2.2e-16 | 1.26× |
| `bootstrap_ci` | — | — | — |
| `chi_square_test` | SciPy | 1.7e-16 | 6.65× |
| `cliffs_delta` | SciPy | 2.8e-17 | 1.34× |
| `cohens_d` | NumPy formula | identical | 0.69× |
| `compare` | — | — | — |
| `cramers_v` | SciPy | identical | 14.98× |
| `delong_test` | — | — | — |
| `fisher_exact_test` | SciPy | identical | 6.26× |
| `friedman_test` | SciPy | 1.3e-18 | 3.54× |
| `hedges_g` | NumPy formula | 4.9e-12 | 0.52× |
| `kruskal_wallis_test` | SciPy | 3.4e-21 | 1.28× |
| `mann_whitney_test` | SciPy | 1.5e-21 | 1.61× |
| `mcnemar_test` | statsmodels | identical | 3.43× |
| `paired_bootstrap_test` | — | — | — |
| `paired_t_test` | SciPy | 8.9e-16 | 7.05× |
| `proportion_ci` | statsmodels | 2.9e-15 | 7.26× |
| `roc_auc_ci` | — | — | — |
| `shapiro_wilk_test` | SciPy | identical | 10.95× |
| `t_test` | SciPy | 6.7e-20 | 9.97× |
| `wilcoxon_test` | SciPy | 1.9e-19 | 2.21× |

## Streaming

| Metric | Reference | Largest difference | Speed-up |
|---|---|---|---|
| `roc_auc` | scikit-learn | 5.6e-17 | 2.13× |

## Text

| Metric | Reference | Largest difference | Speed-up |
|---|---|---|---|
| `abstention_accuracy` | NumPy formula | identical | 0.19× |
| `answer_correctness` | NumPy formula | identical | 0.25× |
| `answer_relevance` | NumPy formula | identical | 0.88× |
| `api_call_success_rate` | NumPy formula | identical | 0.19× |
| `bertscore` | NumPy formula | identical | 0.53× |
| `bleu` | sacreBLEU | identical | 8.87× |
| `bradley_terry` | choix | 3.9e-10 | 26.85× |
| `cer` | jiwer | identical | 1.40× |
| `chrf` | sacreBLEU | 1.4e-14 | 11.11× |
| `cider` | pycocoevalcap | identical | 7.74× |
| `citation_precision` | — | — | — |
| `citation_recall` | — | — | — |
| `claim_verification_accuracy` | NumPy formula | identical | 0.04× |
| `constraint_satisfaction_rate` | NumPy formula | identical | 1.65× |
| `cross_entropy` | NumPy formula | identical | 0.24× |
| `distinct_n` | Python stdlib | identical | 1.03× |
| `elo_ratings` | Python stdlib | identical | 0.88× |
| `embedding_similarity` | NumPy formula | identical | 0.64× |
| `extra_content_rate` | — | — | — |
| `faithfulness` | NumPy formula | identical | 1.50× |
| `fleiss_kappa` | statsmodels | identical | 2.35× |
| `format_compliance` | Python stdlib | identical | 0.64× |
| `groundedness` | NumPy formula | identical | 2.01× |
| `hallucination_rate` | NumPy formula | identical | 0.41× |
| `instruction_compliance_rate` | NumPy formula | identical | 0.24× |
| `instruction_retention` | — | — | — |
| `json_schema_compliance` | jsonschema | identical | 2.20× |
| `json_validity` | Python stdlib | identical | 0.84× |
| `judge_agreement` | scikit-learn | identical | 6.35× |
| `knowledge_consistency` | Python stdlib | identical | 0.14× |
| `krippendorff_alpha` | krippendorff | 1.1e-16 | 1.85× |
| `mauve` | — | — | — |
| `meteor` | NLTK | identical | 6.43× |
| `model_score` | — | — | — |
| `moverscore` | POT | 2.8e-17 | 1.65× |
| `perplexity` | NumPy formula | identical | 0.24× |
| `position_consistency` | NumPy formula | identical | 0.05× |
| `required_field_accuracy` | — | — | — |
| `rouge_1` | rouge-score | identical | 6.14× |
| `rouge_2` | rouge-score | identical | 5.95× |
| `rouge_l` | rouge-score | identical | 7.71× |
| `rouge_lsum` | rouge-score | identical | 6.78× |
| `rubric_score` | NumPy formula | identical | 0.29× |
| `self_bleu` | sacreBLEU | identical | 26.30× |
| `self_preference_bias` | — | — | — |
| `sentence_bleu` | sacreBLEU | identical | 9.47× |
| `spice` | Python stdlib | identical | 0.05× |
| `ter` | sacreBLEU | identical | 20.50× |
| `tool_argument_accuracy` | — | — | — |
| `tool_call_f1` | — | — | — |
| `tool_selection_accuracy` | Python stdlib | identical | 0.10× |
| `verbosity_bias` | — | — | — |
| `wer` | jiwer | identical | 1.58× |
| `win_rate` | NumPy formula | identical | 0.13× |
| `xml_validity` | Python stdlib | identical | 0.98× |

## Uncertainty

| Metric | Reference | Largest difference | Speed-up |
|---|---|---|---|
| `adaptive_calibration_error` | NumPy formula | identical | 0.85× |
| `aurc` | NumPy formula | identical | 0.63× |
| `confidence_accuracy_correlation` | scikit-learn | identical | 4.66× |
| `coverage_at_risk` | NumPy formula | identical | 0.59× |
| `risk_at_coverage` | NumPy formula | identical | 0.55× |
| `selective_risk` | NumPy formula | identical | 0.68× |
