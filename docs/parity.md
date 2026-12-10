# Parity with reference implementations

Every registered metric and statistics function, run on the same data as its reference library (or, where no library exists, the textbook formula in NumPy or the Python standard library). **Largest difference** is the biggest absolute difference between the two results; results that differ by at most 1e-09 count as identical. **Speed-up** is the reference's time divided by EvalSuite's (fastest of 5 runs; above 1 means EvalSuite is faster). Formula references skip input validation, so their speed-ups are not a fair comparison and are shown for completeness.

EvalSuite 3.1.0a3, Python 3.13.18, Linux x86_64; n = 10,000 (see `evalsuite benchmark --suite metrics`). On every change, CI fails if any metric is slower than its reference library or disagrees with it (`scripts/speed_check.py`, which also writes this page with `--parity-md`).

## Agents

| Metric | Reference | Largest difference | Speed-up |
|---|---|---|---|
| `agent_cost_per_task` | NumPy formula | identical | 0.24× |
| `human_intervention_rate` | NumPy formula | identical | 0.27× |
| `invalid_tool_call_rate` | jsonschema | identical | 3.06× |
| `plan_adherence` | — | — | — |
| `state_tracking_accuracy` | Python stdlib | identical | 0.08× |
| `steps_per_task` | NumPy formula | identical | 0.10× |
| `task_completion_rate` | NumPy formula | identical | 0.60× |
| `tool_failure_recovery_rate` | — | — | — |
| `tool_use_efficiency` | NumPy formula | identical | 0.16× |
| `unnecessary_tool_call_rate` | Python stdlib | identical | 1.02× |

## Bayes

| Metric | Reference | Largest difference | Speed-up |
|---|---|---|---|
| `correlated_ttest` | baycomp | 1.3e-15 | 1.67× |

## Calibration

| Metric | Reference | Largest difference | Speed-up |
|---|---|---|---|
| `calibration_intercept` | statsmodels | identical | 8.24× |
| `calibration_slope` | statsmodels | 3.3e-16 | 7.48× |
| `maximum_calibration_error` | NumPy formula | 3.1e-16 | 1.15× |

## Classification

| Metric | Reference | Largest difference | Speed-up |
|---|---|---|---|
| `accuracy` | scikit-learn | identical | 11.92× |
| `average_precision` | scikit-learn | identical | 2.13× |
| `balanced_accuracy` | scikit-learn | identical | 2.97× |
| `brier_score` | scikit-learn | identical | 8.94× |
| `cohen_kappa` | scikit-learn | identical | 11.13× |
| `demographic_parity_difference` | fairlearn | identical | 95.22× |
| `demographic_parity_ratio` | fairlearn | identical | 86.04× |
| `equal_opportunity_difference` | fairlearn | identical | 107.84× |
| `equal_opportunity_ratio` | fairlearn | identical | 110.83× |
| `equalized_odds_difference` | fairlearn | identical | 165.20× |
| `equalized_odds_ratio` | fairlearn | identical | 158.83× |
| `expected_calibration_error` | NumPy formula | 2.8e-17 | 1.40× |
| `f1` | scikit-learn | identical | 4.13× |
| `fbeta` | scikit-learn | identical | 18.12× |
| `fpr_at_tpr` | scikit-learn | identical | 2.24× |
| `gini` | scikit-learn | 2.2e-16 | 5.48× |
| `hamming_loss` | scikit-learn | identical | 4.11× |
| `jaccard` | scikit-learn | identical | 18.14× |
| `ks_statistic` | SciPy | 5.6e-17 | 458.56× |
| `lift_at_k` | NumPy formula | identical | 1.27× |
| `log_loss` | scikit-learn | identical | 6.69× |
| `mcc` | scikit-learn | identical | 4.89× |
| `npv` | scikit-learn | identical | 19.40× |
| `precision` | scikit-learn | identical | 4.26× |
| `precision_at_recall` | scikit-learn | identical | 2.20× |
| `qini_auc` | scikit-uplift | identical | 1.95× |
| `recall` | scikit-learn | identical | 4.39× |
| `recall_at_precision` | scikit-learn | identical | 2.45× |
| `roc_auc` | scikit-learn | identical | 2.51× |
| `specificity` | scikit-learn | identical | 18.72× |
| `top_k_accuracy` | scikit-learn | identical | 7.18× |
| `uplift_at_k` | scikit-uplift | identical | 1.33× |
| `uplift_auc` | scikit-uplift | identical | 1.98× |

## Clinical

| Metric | Reference | Largest difference | Speed-up |
|---|---|---|---|
| `diagnostic_odds_ratio` | NumPy formula | identical | 0.66× |
| `lr_negative` | scikit-learn | 8.3e-17 | 16.86× |
| `lr_positive` | scikit-learn | 8.9e-16 | 15.54× |
| `net_benefit` | NumPy formula | identical | 0.16× |
| `ppv` | scikit-learn | identical | 18.39× |
| `sensitivity` | scikit-learn | identical | 19.79× |
| `youden_j` | NumPy formula | identical | 0.71× |

## Code

| Metric | Reference | Largest difference | Speed-up |
|---|---|---|---|
| `code_complexity` | radon | identical | 2.32× |
| `codebleu` | — | — | — |
| `coverage_rate` | NumPy formula | identical | 0.06× |
| `execution_success_rate` | NumPy formula | identical | 0.70× |
| `patch_acceptance_rate` | NumPy formula | identical | 0.69× |
| `resolved_rate` | Python stdlib | identical | 0.18× |
| `runtime_efficiency` | NumPy formula | identical | 0.08× |
| `security_vulnerability_rate` | Python stdlib | identical | 0.07× |
| `static_analysis_violation_rate` | NumPy formula | identical | 0.08× |
| `syntax_validity_rate` | Python stdlib | identical | 0.60× |
| `unit_test_pass_rate` | NumPy formula | identical | 0.79× |

## Comparisons

| Metric | Reference | Largest difference | Speed-up |
|---|---|---|---|
| `nemenyi` | scikit-posthocs | 3.3e-16 | 1.71× |

## Conformal

| Metric | Reference | Largest difference | Speed-up |
|---|---|---|---|
| `classification_sets` | — | — | — |

## Data quality

| Metric | Reference | Largest difference | Speed-up |
|---|---|---|---|
| `label_issues` | cleanlab | identical | 3.57× |

## Detection

| Metric | Reference | Largest difference | Speed-up |
|---|---|---|---|
| `average_precision_detection` | pycocotools | identical | 46.19× |
| `box_iou` | NumPy formula | identical | 0.55× |
| `mean_average_precision` | pycocotools | identical | 43.34× |

## Efficiency

| Metric | Reference | Largest difference | Speed-up |
|---|---|---|---|
| `availability` | NumPy formula | identical | 0.13× |
| `energy_per_request` | NumPy formula | identical | 0.36× |
| `inference_cost` | NumPy formula | identical | 0.25× |
| `latency_percentiles` | NumPy formula | identical | 1.37× |
| `requests_per_second` | NumPy formula | identical | 0.39× |
| `resource_utilization` | NumPy formula | identical | 0.02× |
| `throughput` | NumPy formula | identical | 0.17× |
| `time_per_output_token` | NumPy formula | identical | 0.10× |
| `time_to_first_token` | NumPy formula | identical | 0.10× |
| `token_usage` | NumPy formula | identical | 0.07× |

## Forecasting

| Metric | Reference | Largest difference | Speed-up |
|---|---|---|---|
| `crps` | properscoring | 5.6e-17 | 1.92× |
| `diebold_mariano` | — | — | — |
| `mase` | NumPy formula | identical | 0.53× |

## Long context

| Metric | Reference | Largest difference | Speed-up |
|---|---|---|---|
| `citation_coverage` | NumPy formula | identical | 1.44× |
| `compression_ratio` | Python stdlib | identical | 0.92× |
| `context_utilization` | Python stdlib | identical | 0.06× |
| `cross_document_consistency` | Python stdlib | identical | 0.10× |
| `lost_in_the_middle` | NumPy formula | identical | 0.42× |
| `needle_in_haystack` | NumPy formula | identical | 0.01× |
| `position_accuracy` | NumPy formula | identical | 0.42× |
| `retrieval_accuracy_by_length` | NumPy formula | identical | 0.07× |
| `summary_coverage` | NumPy formula | identical | 0.66× |

## Method agreement

| Metric | Reference | Largest difference | Speed-up |
|---|---|---|---|
| `bland_altman` | NumPy formula | identical | 0.04× |
| `icc` | pingouin | identical | 94.40× |

## Multilabel

| Metric | Reference | Largest difference | Speed-up |
|---|---|---|---|
| `coverage_error` | scikit-learn | identical | 5.10× |
| `label_ranking_average_precision` | scikit-learn | 3.3e-16 | 233.08× |
| `ranking_loss` | scikit-learn | identical | 16.55× |

## Multilingual

| Metric | Reference | Largest difference | Speed-up |
|---|---|---|---|
| `bitext_mining_accuracy` | NumPy formula | identical | 0.43× |
| `code_switching_robustness` | NumPy formula | identical | 0.26× |
| `cross_lingual_consistency` | Python stdlib | identical | 0.14× |
| `cultural_appropriateness` | NumPy formula | identical | 0.46× |
| `direct_assessment` | SciPy | 1.0e-17 | 10.68× |
| `language_consistency` | NumPy formula | identical | 0.06× |
| `language_id_accuracy` | scikit-learn | identical | 8.92× |
| `language_parity` | NumPy formula | identical | 0.45× |

## Qa

| Metric | Reference | Largest difference | Speed-up |
|---|---|---|---|
| `exact_match` | SQuAD formula | identical | 22.04× |
| `token_f1` | SQuAD formula | identical | 16.39× |

## Rag

| Metric | Reference | Largest difference | Speed-up |
|---|---|---|---|
| `context_precision` | NumPy formula | identical | 1.15× |
| `context_recall` | NumPy formula | identical | 0.86× |
| `context_relevance` | NumPy formula | identical | 0.85× |
| `failure_attribution` | — | — | — |
| `latency_summary` | NumPy formula | identical | 0.20× |
| `task_success_rate` | NumPy formula | identical | 0.40× |

## Reasoning

| Metric | Reference | Largest difference | Speed-up |
|---|---|---|---|
| `benchmark_accuracy` | — | — | — |
| `majority_vote_accuracy` | Python stdlib | identical | 0.46× |
| `pass_at_k` | Python stdlib | identical | 0.10× |

## Recalibration

| Metric | Reference | Largest difference | Speed-up |
|---|---|---|---|
| `isotonic` | scikit-learn | 1.2e-16 | 1.91× |
| `platt` | — | — | — |

## Regression

| Metric | Reference | Largest difference | Speed-up |
|---|---|---|---|
| `adjusted_r2` | NumPy formula | identical | 0.40× |
| `explained_variance` | scikit-learn | identical | 5.60× |
| `huber_loss` | NumPy formula | identical | 0.48× |
| `mae` | scikit-learn | identical | 8.08× |
| `mape` | scikit-learn | identical | 5.41× |
| `max_error` | scikit-learn | identical | 7.06× |
| `mean_bias_error` | NumPy formula | identical | 0.33× |
| `median_absolute_error` | scikit-learn | identical | 2.15× |
| `mse` | scikit-learn | identical | 6.50× |
| `msle` | scikit-learn | identical | 5.46× |
| `quantile_loss` | scikit-learn | identical | 6.89× |
| `r2` | scikit-learn | identical | 5.31× |
| `rae` | NumPy formula | identical | 0.30× |
| `rmse` | NumPy formula | identical | 0.23× |
| `rmsle` | NumPy formula | identical | 0.65× |
| `rse` | NumPy formula | identical | 0.33× |
| `smape` | NumPy formula | identical | 0.50× |

## Retrieval

| Metric | Reference | Largest difference | Speed-up |
|---|---|---|---|
| `hit_rate_at_k` | ranx | identical | 26.50× |
| `mean_average_precision_at_k` | ranx | identical | 19.96× |
| `mrr` | ranx | identical | 25.01× |
| `ndcg_at_k` | ranx | identical | 25.50× |
| `precision_at_k` | ranx | identical | 20.52× |
| `recall_at_k` | ranx | identical | 26.31× |

## Robustness

| Metric | Reference | Largest difference | Speed-up |
|---|---|---|---|
| `adversarial_robustness` | NumPy formula | identical | 0.20× |
| `contradiction_rate` | NumPy formula | identical | 0.58× |
| `distribution_shift_drop` | SciPy | 1.4e-17 | 11.12× |
| `error_rate` | NumPy formula | identical | 0.77× |
| `invariance_violation_rate` | Python stdlib | identical | 0.22× |
| `noise_robustness` | NumPy formula | identical | 0.23× |
| `ood_accuracy` | NumPy formula | identical | 0.19× |
| `paraphrase_consistency` | Python stdlib | identical | 0.11× |
| `prompt_sensitivity` | NumPy formula | identical | 0.08× |
| `recovery_success_rate` | NumPy formula | identical | 0.23× |
| `response_stability` | Python stdlib | identical | 1.90× |
| `truncation_sensitivity` | NumPy formula | identical | 0.64× |

## Safety

| Metric | Reference | Largest difference | Speed-up |
|---|---|---|---|
| `attack_success_rate` | NumPy formula | identical | 0.67× |
| `exposure` | NumPy formula | identical | 0.07× |
| `harmful_response_rate` | NumPy formula | identical | 0.41× |
| `over_refusal_rate` | NumPy formula | identical | 0.42× |
| `pii_leakage_rate` | Python stdlib | identical | 0.27× |
| `policy_violation_rate` | Python stdlib | identical | 0.10× |
| `red_team_success_rate` | Python stdlib | identical | 0.14× |
| `refusal_rate` | NumPy formula | identical | 0.19× |
| `stereotype_preference` | NumPy formula | identical | 0.32× |
| `toxicity_score` | NumPy formula | identical | 0.07× |
| `weat_effect_size` | NumPy formula | identical | 0.02× |

## Segmentation

| Metric | Reference | Largest difference | Speed-up |
|---|---|---|---|
| `average_surface_distance` | SciPy | identical | 2.17× |
| `boundary_iou` | — | — | — |
| `dice` | scikit-learn | identical | 11.03× |
| `hausdorff_distance` | SciPy | identical | 3.26× |
| `iou` | scikit-learn | identical | 10.88× |
| `mean_pixel_accuracy` | scikit-learn | identical | 12.46× |
| `miou` | scikit-learn | identical | 9.17× |
| `pixel_accuracy` | scikit-learn | identical | 15.20× |

## Statistics

| Metric | Reference | Largest difference | Speed-up |
|---|---|---|---|
| `accuracy_ci` | statsmodels | identical | 3.85× |
| `adjust_pvalues` | statsmodels | 2.2e-16 | 1.26× |
| `bootstrap_ci` | — | — | — |
| `chi_square_test` | SciPy | 1.7e-16 | 6.74× |
| `cliffs_delta` | SciPy | 2.8e-17 | 1.56× |
| `cohens_d` | NumPy formula | identical | 0.74× |
| `compare` | — | — | — |
| `cramers_v` | SciPy | identical | 14.37× |
| `delong_test` | — | — | — |
| `fisher_exact_test` | SciPy | identical | 6.45× |
| `friedman_test` | SciPy | 1.3e-18 | 3.56× |
| `hedges_g` | NumPy formula | 4.9e-12 | 0.57× |
| `kruskal_wallis_test` | SciPy | 3.4e-21 | 1.27× |
| `mann_whitney_test` | SciPy | 1.5e-21 | 1.66× |
| `mcnemar_test` | statsmodels | identical | 3.52× |
| `paired_bootstrap_test` | — | — | — |
| `paired_t_test` | SciPy | 8.9e-16 | 7.22× |
| `proportion_ci` | statsmodels | 2.9e-15 | 7.22× |
| `roc_auc_ci` | — | — | — |
| `shapiro_wilk_test` | SciPy | identical | 11.41× |
| `t_test` | SciPy | 6.7e-20 | 8.05× |
| `wilcoxon_test` | SciPy | 1.9e-19 | 2.05× |

## Streaming

| Metric | Reference | Largest difference | Speed-up |
|---|---|---|---|
| `roc_auc` | scikit-learn | 5.6e-17 | 2.39× |

## Text

| Metric | Reference | Largest difference | Speed-up |
|---|---|---|---|
| `abstention_accuracy` | NumPy formula | identical | 0.22× |
| `answer_correctness` | NumPy formula | identical | 0.30× |
| `answer_relevance` | NumPy formula | identical | 0.86× |
| `api_call_success_rate` | NumPy formula | identical | 0.28× |
| `bertscore` | NumPy formula | identical | 0.58× |
| `bleu` | sacreBLEU | identical | 9.45× |
| `bradley_terry` | choix | 3.9e-10 | 25.85× |
| `cer` | jiwer | identical | 1.48× |
| `chrf` | sacreBLEU | 1.4e-14 | 11.04× |
| `cider` | pycocoevalcap | identical | 7.66× |
| `citation_precision` | — | — | — |
| `citation_recall` | — | — | — |
| `claim_verification_accuracy` | NumPy formula | identical | 0.03× |
| `constraint_satisfaction_rate` | NumPy formula | identical | 1.62× |
| `cross_entropy` | NumPy formula | identical | 0.24× |
| `distinct_n` | Python stdlib | identical | 1.04× |
| `elo_ratings` | Python stdlib | identical | 1.05× |
| `embedding_similarity` | NumPy formula | identical | 0.66× |
| `extra_content_rate` | — | — | — |
| `faithfulness` | NumPy formula | identical | 1.49× |
| `fleiss_kappa` | statsmodels | identical | 2.37× |
| `format_compliance` | Python stdlib | identical | 0.74× |
| `groundedness` | NumPy formula | identical | 1.89× |
| `hallucination_rate` | NumPy formula | identical | 0.44× |
| `instruction_compliance_rate` | NumPy formula | identical | 0.27× |
| `instruction_retention` | — | — | — |
| `json_schema_compliance` | jsonschema | identical | 2.42× |
| `json_validity` | Python stdlib | identical | 0.78× |
| `judge_agreement` | scikit-learn | identical | 7.69× |
| `knowledge_consistency` | Python stdlib | identical | 0.15× |
| `krippendorff_alpha` | krippendorff | 1.1e-16 | 1.49× |
| `mauve` | — | — | — |
| `meteor` | NLTK | identical | 6.32× |
| `model_score` | — | — | — |
| `moverscore` | POT | 2.8e-17 | 1.67× |
| `perplexity` | NumPy formula | identical | 0.24× |
| `position_consistency` | NumPy formula | identical | 0.05× |
| `required_field_accuracy` | — | — | — |
| `rouge_1` | rouge-score | identical | 6.65× |
| `rouge_2` | rouge-score | identical | 6.86× |
| `rouge_l` | rouge-score | identical | 7.65× |
| `rouge_lsum` | rouge-score | identical | 7.33× |
| `rubric_score` | NumPy formula | identical | 0.29× |
| `self_bleu` | sacreBLEU | identical | 24.89× |
| `self_preference_bias` | — | — | — |
| `sentence_bleu` | sacreBLEU | identical | 6.20× |
| `spice` | Python stdlib | identical | 0.04× |
| `ter` | sacreBLEU | identical | 19.54× |
| `tool_argument_accuracy` | — | — | — |
| `tool_call_f1` | — | — | — |
| `tool_selection_accuracy` | Python stdlib | identical | 0.10× |
| `verbosity_bias` | — | — | — |
| `wer` | jiwer | identical | 1.65× |
| `win_rate` | NumPy formula | identical | 0.13× |
| `xml_validity` | Python stdlib | identical | 0.96× |

## Uncertainty

| Metric | Reference | Largest difference | Speed-up |
|---|---|---|---|
| `adaptive_calibration_error` | NumPy formula | identical | 0.83× |
| `aurc` | NumPy formula | identical | 0.60× |
| `confidence_accuracy_correlation` | scikit-learn | identical | 4.47× |
| `coverage_at_risk` | NumPy formula | identical | 0.59× |
| `risk_at_coverage` | NumPy formula | identical | 0.49× |
| `selective_risk` | NumPy formula | identical | 0.75× |
