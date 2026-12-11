# Parity with reference implementations

Every registered metric and statistics function, run on the same data as its reference library (or, where no library exists, the textbook formula in NumPy or the Python standard library). **Largest difference** is the biggest absolute difference between the two results; results that differ by at most 1e-09 count as identical. **Speed-up** is the reference's time divided by EvalSuite's (fastest of 5 runs; above 1 means EvalSuite is faster). Formula references skip input validation, so their speed-ups are not a fair comparison and are shown for completeness.

EvalSuite 3.1.0a5, Python 3.13.18, Linux x86_64; n = 10,000 (see `evalsuite benchmark --suite metrics`). On every change, CI fails if any metric is slower than its reference library or disagrees with it (`scripts/speed_check.py`, which also writes this page with `--parity-md`).

## Agents

| Metric | Reference | Largest difference | Speed-up |
|---|---|---|---|
| `agent_cost_per_task` | NumPy formula | identical | 0.34× |
| `human_intervention_rate` | NumPy formula | identical | 0.43× |
| `invalid_tool_call_rate` | jsonschema | identical | 2.02× |
| `plan_adherence` | — | — | — |
| `state_tracking_accuracy` | Python stdlib | identical | 0.08× |
| `steps_per_task` | NumPy formula | identical | 0.08× |
| `task_completion_rate` | NumPy formula | identical | 0.58× |
| `tool_failure_recovery_rate` | — | — | — |
| `tool_use_efficiency` | NumPy formula | identical | 0.18× |
| `unnecessary_tool_call_rate` | Python stdlib | identical | 1.04× |

## Bayes

| Metric | Reference | Largest difference | Speed-up |
|---|---|---|---|
| `correlated_ttest` | baycomp | 1.3e-15 | 1.74× |

## Calibration

| Metric | Reference | Largest difference | Speed-up |
|---|---|---|---|
| `calibration_intercept` | statsmodels | identical | 8.23× |
| `calibration_slope` | statsmodels | 3.3e-16 | 7.38× |
| `maximum_calibration_error` | NumPy formula | 3.1e-16 | 1.06× |

## Classification

| Metric | Reference | Largest difference | Speed-up |
|---|---|---|---|
| `accuracy` | scikit-learn | identical | 10.02× |
| `average_precision` | scikit-learn | identical | 2.17× |
| `balanced_accuracy` | scikit-learn | identical | 2.90× |
| `brier_score` | scikit-learn | identical | 9.28× |
| `cohen_kappa` | scikit-learn | identical | 10.65× |
| `demographic_parity_difference` | fairlearn | identical | 90.01× |
| `demographic_parity_ratio` | fairlearn | identical | 88.22× |
| `equal_opportunity_difference` | fairlearn | identical | 92.93× |
| `equal_opportunity_ratio` | fairlearn | identical | 93.58× |
| `equalized_odds_difference` | fairlearn | identical | 138.59× |
| `equalized_odds_ratio` | fairlearn | identical | 133.97× |
| `expected_calibration_error` | NumPy formula | 2.8e-17 | 1.59× |
| `f1` | scikit-learn | identical | 3.97× |
| `fbeta` | scikit-learn | identical | 17.36× |
| `fpr_at_tpr` | scikit-learn | identical | 2.25× |
| `gini` | scikit-learn | 2.2e-16 | 5.29× |
| `hamming_loss` | scikit-learn | identical | 4.54× |
| `jaccard` | scikit-learn | identical | 15.37× |
| `ks_statistic` | SciPy | 5.6e-17 | 475.28× |
| `lift_at_k` | NumPy formula | identical | 1.27× |
| `log_loss` | scikit-learn | identical | 6.62× |
| `mcc` | scikit-learn | identical | 4.82× |
| `npv` | scikit-learn | identical | 23.59× |
| `precision` | scikit-learn | identical | 4.35× |
| `precision_at_recall` | scikit-learn | identical | 2.28× |
| `qini_auc` | scikit-uplift | identical | 1.96× |
| `recall` | scikit-learn | identical | 4.16× |
| `recall_at_precision` | scikit-learn | identical | 2.13× |
| `roc_auc` | scikit-learn | identical | 3.67× |
| `specificity` | scikit-learn | identical | 18.90× |
| `top_k_accuracy` | scikit-learn | identical | 7.07× |
| `uplift_at_k` | scikit-uplift | identical | 1.37× |
| `uplift_auc` | scikit-uplift | identical | 1.99× |

## Clinical

| Metric | Reference | Largest difference | Speed-up |
|---|---|---|---|
| `diagnostic_odds_ratio` | NumPy formula | identical | 0.67× |
| `lr_negative` | scikit-learn | 8.3e-17 | 15.21× |
| `lr_positive` | scikit-learn | 8.9e-16 | 15.04× |
| `net_benefit` | NumPy formula | identical | 0.16× |
| `ppv` | scikit-learn | identical | 19.31× |
| `sensitivity` | scikit-learn | identical | 18.33× |
| `youden_j` | NumPy formula | identical | 0.67× |

## Code

| Metric | Reference | Largest difference | Speed-up |
|---|---|---|---|
| `code_complexity` | radon | identical | 2.34× |
| `codebleu` | — | — | — |
| `coverage_rate` | NumPy formula | identical | 0.06× |
| `execution_success_rate` | NumPy formula | identical | 0.70× |
| `patch_acceptance_rate` | NumPy formula | identical | 0.59× |
| `resolved_rate` | Python stdlib | identical | 0.17× |
| `runtime_efficiency` | NumPy formula | identical | 0.08× |
| `security_vulnerability_rate` | Python stdlib | identical | 0.06× |
| `static_analysis_violation_rate` | NumPy formula | identical | 0.07× |
| `syntax_validity_rate` | Python stdlib | identical | 0.60× |
| `unit_test_pass_rate` | NumPy formula | identical | 0.78× |

## Comparisons

| Metric | Reference | Largest difference | Speed-up |
|---|---|---|---|
| `nemenyi` | scikit-posthocs | 3.3e-16 | 1.58× |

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
| `average_precision_detection` | pycocotools | identical | 42.31× |
| `box_iou` | NumPy formula | identical | 0.58× |
| `mean_average_precision` | pycocotools | identical | 41.95× |

## Efficiency

| Metric | Reference | Largest difference | Speed-up |
|---|---|---|---|
| `availability` | NumPy formula | identical | 0.13× |
| `energy_per_request` | NumPy formula | identical | 0.27× |
| `inference_cost` | NumPy formula | identical | 0.22× |
| `latency_percentiles` | NumPy formula | identical | 1.08× |
| `requests_per_second` | NumPy formula | identical | 0.35× |
| `resource_utilization` | NumPy formula | identical | 0.02× |
| `throughput` | NumPy formula | identical | 0.18× |
| `time_per_output_token` | NumPy formula | identical | 0.09× |
| `time_to_first_token` | NumPy formula | identical | 0.09× |
| `token_usage` | NumPy formula | identical | 0.07× |

## Forecasting

| Metric | Reference | Largest difference | Speed-up |
|---|---|---|---|
| `crps` | properscoring | 5.6e-17 | 2.75× |
| `diebold_mariano` | — | — | — |
| `mase` | NumPy formula | identical | 0.53× |

## Long context

| Metric | Reference | Largest difference | Speed-up |
|---|---|---|---|
| `citation_coverage` | NumPy formula | identical | 1.49× |
| `compression_ratio` | Python stdlib | identical | 0.95× |
| `context_utilization` | Python stdlib | identical | 0.05× |
| `cross_document_consistency` | Python stdlib | identical | 0.10× |
| `lost_in_the_middle` | NumPy formula | identical | 0.41× |
| `needle_in_haystack` | NumPy formula | identical | 0.01× |
| `position_accuracy` | NumPy formula | identical | 0.42× |
| `retrieval_accuracy_by_length` | NumPy formula | identical | 0.06× |
| `summary_coverage` | NumPy formula | identical | 0.65× |

## Method agreement

| Metric | Reference | Largest difference | Speed-up |
|---|---|---|---|
| `bland_altman` | NumPy formula | identical | 0.04× |
| `icc` | pingouin | identical | 98.75× |

## Multilabel

| Metric | Reference | Largest difference | Speed-up |
|---|---|---|---|
| `coverage_error` | scikit-learn | identical | 4.80× |
| `label_ranking_average_precision` | scikit-learn | 3.3e-16 | 226.08× |
| `ranking_loss` | scikit-learn | identical | 24.09× |

## Multilingual

| Metric | Reference | Largest difference | Speed-up |
|---|---|---|---|
| `bitext_mining_accuracy` | NumPy formula | identical | 0.44× |
| `code_switching_robustness` | NumPy formula | identical | 0.24× |
| `cross_lingual_consistency` | Python stdlib | identical | 0.15× |
| `cultural_appropriateness` | NumPy formula | identical | 0.37× |
| `direct_assessment` | SciPy | 1.0e-17 | 10.23× |
| `language_consistency` | NumPy formula | identical | 0.06× |
| `language_id_accuracy` | scikit-learn | identical | 8.76× |
| `language_parity` | NumPy formula | identical | 0.46× |

## Qa

| Metric | Reference | Largest difference | Speed-up |
|---|---|---|---|
| `exact_match` | SQuAD formula | identical | 22.67× |
| `token_f1` | SQuAD formula | identical | 17.32× |

## Rag

| Metric | Reference | Largest difference | Speed-up |
|---|---|---|---|
| `context_precision` | NumPy formula | identical | 1.15× |
| `context_recall` | NumPy formula | identical | 0.86× |
| `context_relevance` | NumPy formula | identical | 0.85× |
| `failure_attribution` | — | — | — |
| `latency_summary` | NumPy formula | identical | 0.20× |
| `task_success_rate` | NumPy formula | identical | 0.37× |

## Reasoning

| Metric | Reference | Largest difference | Speed-up |
|---|---|---|---|
| `benchmark_accuracy` | — | — | — |
| `majority_vote_accuracy` | Python stdlib | identical | 0.48× |
| `pass_at_k` | Python stdlib | identical | 0.10× |

## Recalibration

| Metric | Reference | Largest difference | Speed-up |
|---|---|---|---|
| `isotonic` | scikit-learn | 1.2e-16 | 2.08× |
| `platt` | — | — | — |

## Regression

| Metric | Reference | Largest difference | Speed-up |
|---|---|---|---|
| `adjusted_r2` | NumPy formula | identical | 0.39× |
| `explained_variance` | scikit-learn | identical | 5.21× |
| `huber_loss` | NumPy formula | identical | 0.48× |
| `mae` | scikit-learn | identical | 7.39× |
| `mape` | scikit-learn | identical | 5.43× |
| `max_error` | scikit-learn | identical | 6.29× |
| `mean_bias_error` | NumPy formula | identical | 0.35× |
| `median_absolute_error` | scikit-learn | identical | 2.11× |
| `mse` | scikit-learn | identical | 6.45× |
| `msle` | scikit-learn | identical | 4.98× |
| `quantile_loss` | scikit-learn | identical | 6.48× |
| `r2` | scikit-learn | identical | 4.66× |
| `rae` | NumPy formula | identical | 0.29× |
| `rmse` | NumPy formula | identical | 0.20× |
| `rmsle` | NumPy formula | identical | 0.61× |
| `rse` | NumPy formula | identical | 0.32× |
| `smape` | NumPy formula | identical | 0.47× |

## Retrieval

| Metric | Reference | Largest difference | Speed-up |
|---|---|---|---|
| `hit_rate_at_k` | ranx | identical | 28.15× |
| `mean_average_precision_at_k` | ranx | identical | 25.45× |
| `mrr` | ranx | identical | 26.65× |
| `ndcg_at_k` | ranx | identical | 25.61× |
| `precision_at_k` | ranx | identical | 27.41× |
| `recall_at_k` | ranx | identical | 26.91× |

## Robustness

| Metric | Reference | Largest difference | Speed-up |
|---|---|---|---|
| `adversarial_robustness` | NumPy formula | identical | 0.15× |
| `contradiction_rate` | NumPy formula | identical | 0.73× |
| `distribution_shift_drop` | SciPy | 1.4e-17 | 10.87× |
| `error_rate` | NumPy formula | identical | 0.72× |
| `invariance_violation_rate` | Python stdlib | identical | 0.23× |
| `noise_robustness` | NumPy formula | identical | 0.23× |
| `ood_accuracy` | NumPy formula | identical | 0.20× |
| `paraphrase_consistency` | Python stdlib | identical | 0.11× |
| `prompt_sensitivity` | NumPy formula | identical | 0.09× |
| `recovery_success_rate` | NumPy formula | identical | 0.24× |
| `response_stability` | Python stdlib | identical | 1.93× |
| `truncation_sensitivity` | NumPy formula | identical | 0.64× |

## Safety

| Metric | Reference | Largest difference | Speed-up |
|---|---|---|---|
| `attack_success_rate` | NumPy formula | identical | 0.55× |
| `exposure` | NumPy formula | identical | 0.07× |
| `harmful_response_rate` | NumPy formula | identical | 0.36× |
| `over_refusal_rate` | NumPy formula | identical | 0.41× |
| `pii_leakage_rate` | Python stdlib | identical | 0.28× |
| `policy_violation_rate` | Python stdlib | identical | 0.10× |
| `red_team_success_rate` | Python stdlib | identical | 0.14× |
| `refusal_rate` | NumPy formula | identical | 0.17× |
| `stereotype_preference` | NumPy formula | identical | 0.25× |
| `toxicity_score` | NumPy formula | identical | 0.06× |
| `weat_effect_size` | NumPy formula | identical | 0.02× |

## Segmentation

| Metric | Reference | Largest difference | Speed-up |
|---|---|---|---|
| `average_surface_distance` | SciPy | identical | 2.20× |
| `boundary_iou` | — | — | — |
| `dice` | scikit-learn | identical | 9.58× |
| `hausdorff_distance` | SciPy | identical | 3.04× |
| `iou` | scikit-learn | identical | 9.29× |
| `mean_pixel_accuracy` | scikit-learn | identical | 11.36× |
| `miou` | scikit-learn | identical | 8.45× |
| `pixel_accuracy` | scikit-learn | identical | 13.03× |

## Statistics

| Metric | Reference | Largest difference | Speed-up |
|---|---|---|---|
| `accuracy_ci` | statsmodels | identical | 3.73× |
| `adjust_pvalues` | statsmodels | 2.2e-16 | 1.23× |
| `bootstrap_ci` | — | — | — |
| `chi_square_test` | SciPy | 1.7e-16 | 7.17× |
| `cliffs_delta` | SciPy | 2.8e-17 | 1.51× |
| `cohens_d` | NumPy formula | identical | 0.70× |
| `compare` | — | — | — |
| `cramers_v` | SciPy | identical | 13.76× |
| `delong_test` | — | — | — |
| `fisher_exact_test` | SciPy | identical | 6.87× |
| `friedman_test` | SciPy | 1.3e-18 | 3.51× |
| `hedges_g` | NumPy formula | 4.9e-12 | 0.53× |
| `kruskal_wallis_test` | SciPy | 3.4e-21 | 1.45× |
| `mann_whitney_test` | SciPy | 1.5e-21 | 1.74× |
| `mcnemar_test` | statsmodels | identical | 3.36× |
| `paired_bootstrap_test` | — | — | — |
| `paired_t_test` | SciPy | 8.9e-16 | 6.90× |
| `proportion_ci` | statsmodels | 2.9e-15 | 7.39× |
| `roc_auc_ci` | — | — | — |
| `shapiro_wilk_test` | SciPy | identical | 9.89× |
| `t_test` | SciPy | 6.7e-20 | 9.78× |
| `wilcoxon_test` | SciPy | 1.9e-19 | 2.55× |

## Streaming

| Metric | Reference | Largest difference | Speed-up |
|---|---|---|---|
| `roc_auc` | scikit-learn | 5.6e-17 | 2.31× |

## Text

| Metric | Reference | Largest difference | Speed-up |
|---|---|---|---|
| `abstention_accuracy` | NumPy formula | identical | 0.20× |
| `answer_correctness` | NumPy formula | identical | 0.29× |
| `answer_relevance` | NumPy formula | identical | 0.87× |
| `api_call_success_rate` | NumPy formula | identical | 0.27× |
| `bertscore` | NumPy formula | identical | 0.56× |
| `bleu` | sacreBLEU | identical | 8.74× |
| `bradley_terry` | choix | 3.9e-10 | 26.00× |
| `cer` | jiwer | identical | 1.49× |
| `chrf` | sacreBLEU | 1.4e-14 | 11.21× |
| `cider` | pycocoevalcap | identical | 8.13× |
| `citation_precision` | — | — | — |
| `citation_recall` | — | — | — |
| `claim_verification_accuracy` | NumPy formula | identical | 0.03× |
| `constraint_satisfaction_rate` | NumPy formula | identical | 1.66× |
| `cross_entropy` | NumPy formula | identical | 0.25× |
| `distinct_n` | Python stdlib | identical | 0.98× |
| `elo_ratings` | Python stdlib | identical | 0.93× |
| `embedding_similarity` | NumPy formula | identical | 0.63× |
| `extra_content_rate` | — | — | — |
| `faithfulness` | NumPy formula | identical | 1.55× |
| `fleiss_kappa` | statsmodels | identical | 2.25× |
| `format_compliance` | Python stdlib | identical | 0.69× |
| `groundedness` | NumPy formula | identical | 1.98× |
| `hallucination_rate` | NumPy formula | identical | 0.42× |
| `instruction_compliance_rate` | NumPy formula | identical | 0.25× |
| `instruction_retention` | — | — | — |
| `json_schema_compliance` | jsonschema | identical | 2.36× |
| `json_validity` | Python stdlib | identical | 0.77× |
| `judge_agreement` | scikit-learn | identical | 7.78× |
| `knowledge_consistency` | Python stdlib | identical | 0.14× |
| `krippendorff_alpha` | krippendorff | 1.1e-16 | 1.57× |
| `mauve` | — | — | — |
| `meteor` | NLTK | identical | 6.75× |
| `model_score` | — | — | — |
| `moverscore` | POT | 2.8e-17 | 1.67× |
| `perplexity` | NumPy formula | identical | 0.24× |
| `position_consistency` | NumPy formula | identical | 0.05× |
| `required_field_accuracy` | — | — | — |
| `rouge_1` | rouge-score | identical | 6.37× |
| `rouge_2` | rouge-score | identical | 5.98× |
| `rouge_l` | rouge-score | identical | 8.25× |
| `rouge_lsum` | rouge-score | identical | 7.42× |
| `rubric_score` | NumPy formula | identical | 0.28× |
| `self_bleu` | sacreBLEU | identical | 24.64× |
| `self_preference_bias` | — | — | — |
| `sentence_bleu` | sacreBLEU | identical | 9.91× |
| `spice` | Python stdlib | identical | 0.05× |
| `ter` | sacreBLEU | identical | 21.63× |
| `tool_argument_accuracy` | — | — | — |
| `tool_call_f1` | — | — | — |
| `tool_selection_accuracy` | Python stdlib | identical | 0.09× |
| `verbosity_bias` | — | — | — |
| `wer` | jiwer | identical | 1.58× |
| `win_rate` | NumPy formula | identical | 0.14× |
| `xml_validity` | Python stdlib | identical | 0.95× |

## Uncertainty

| Metric | Reference | Largest difference | Speed-up |
|---|---|---|---|
| `adaptive_calibration_error` | NumPy formula | identical | 0.81× |
| `aurc` | NumPy formula | identical | 0.64× |
| `confidence_accuracy_correlation` | scikit-learn | identical | 4.38× |
| `coverage_at_risk` | NumPy formula | identical | 0.58× |
| `risk_at_coverage` | NumPy formula | identical | 0.46× |
| `selective_risk` | NumPy formula | identical | 0.74× |
