# Parity with reference implementations

Every registered metric and statistics function, run on the same data as its reference library (or, where no library exists, the textbook formula in NumPy or the Python standard library). **Largest difference** is the biggest absolute difference between the two results; results that differ by at most 1e-09 count as identical. **Speed-up** is the reference's time divided by EvalSuite's (fastest of 5 runs; above 1 means EvalSuite is faster). Formula references skip input validation, so their speed-ups are not a fair comparison and are shown for completeness.

EvalSuite 2.2.1, Python 3.13.18, Linux x86_64; n = 10,000 (see `evalsuite benchmark --suite metrics`). On every change, CI fails if any metric is slower than its reference library or disagrees with it (`scripts/speed_check.py`, which also writes this page with `--parity-md`).

## Agents

| Metric | Reference | Largest difference | Speed-up |
|---|---|---|---|
| `agent_cost_per_task` | NumPy formula | identical | 0.27× |
| `human_intervention_rate` | NumPy formula | identical | 0.39× |
| `invalid_tool_call_rate` | jsonschema | identical | 1.92× |
| `plan_adherence` | — | — | — |
| `state_tracking_accuracy` | Python stdlib | identical | 0.10× |
| `steps_per_task` | NumPy formula | identical | 0.09× |
| `task_completion_rate` | NumPy formula | identical | 0.64× |
| `tool_failure_recovery_rate` | — | — | — |
| `tool_use_efficiency` | NumPy formula | identical | 0.14× |
| `unnecessary_tool_call_rate` | Python stdlib | identical | 1.04× |

## Bayes

| Metric | Reference | Largest difference | Speed-up |
|---|---|---|---|
| `correlated_ttest` | baycomp | 1.3e-15 | 2.10× |

## Calibration

| Metric | Reference | Largest difference | Speed-up |
|---|---|---|---|
| `calibration_intercept` | statsmodels | 1.1e-16 | 7.44× |
| `calibration_slope` | statsmodels | 3.3e-16 | 6.94× |
| `maximum_calibration_error` | NumPy formula | 3.1e-16 | 4.02× |

## Classification

| Metric | Reference | Largest difference | Speed-up |
|---|---|---|---|
| `accuracy` | scikit-learn | identical | 20.68× |
| `average_precision` | scikit-learn | identical | 4.95× |
| `balanced_accuracy` | scikit-learn | identical | 5.11× |
| `brier_score` | scikit-learn | identical | 15.39× |
| `cohen_kappa` | scikit-learn | identical | 22.60× |
| `expected_calibration_error` | NumPy formula | 2.8e-17 | 4.55× |
| `f1` | scikit-learn | identical | 6.03× |
| `fbeta` | scikit-learn | identical | 27.50× |
| `hamming_loss` | scikit-learn | identical | 5.73× |
| `jaccard` | scikit-learn | identical | 28.28× |
| `log_loss` | scikit-learn | identical | 5.89× |
| `mcc` | scikit-learn | identical | 9.33× |
| `npv` | scikit-learn | identical | 29.71× |
| `precision` | scikit-learn | identical | 6.44× |
| `recall` | scikit-learn | identical | 6.62× |
| `roc_auc` | scikit-learn | identical | 7.63× |
| `specificity` | scikit-learn | identical | 26.94× |
| `top_k_accuracy` | scikit-learn | identical | 3.69× |

## Clinical

| Metric | Reference | Largest difference | Speed-up |
|---|---|---|---|
| `diagnostic_odds_ratio` | NumPy formula | identical | 0.59× |
| `lr_negative` | scikit-learn | 8.3e-17 | 33.86× |
| `lr_positive` | scikit-learn | 8.9e-16 | 32.21× |
| `net_benefit` | NumPy formula | identical | 0.12× |
| `ppv` | scikit-learn | identical | 30.54× |
| `sensitivity` | scikit-learn | identical | 30.46× |
| `youden_j` | NumPy formula | identical | 0.62× |

## Code

| Metric | Reference | Largest difference | Speed-up |
|---|---|---|---|
| `code_complexity` | radon | identical | 2.34× |
| `codebleu` | — | — | — |
| `coverage_rate` | NumPy formula | identical | 0.06× |
| `execution_success_rate` | NumPy formula | identical | 0.55× |
| `patch_acceptance_rate` | NumPy formula | identical | 0.76× |
| `resolved_rate` | Python stdlib | identical | 0.18× |
| `runtime_efficiency` | NumPy formula | identical | 0.08× |
| `security_vulnerability_rate` | Python stdlib | identical | 0.09× |
| `static_analysis_violation_rate` | NumPy formula | identical | 0.07× |
| `syntax_validity_rate` | Python stdlib | identical | 0.64× |
| `unit_test_pass_rate` | NumPy formula | identical | 0.77× |

## Comparisons

| Metric | Reference | Largest difference | Speed-up |
|---|---|---|---|
| `nemenyi` | scikit-posthocs | 3.3e-16 | 1.42× |

## Conformal

| Metric | Reference | Largest difference | Speed-up |
|---|---|---|---|
| `classification_sets` | — | — | — |

## Data quality

| Metric | Reference | Largest difference | Speed-up |
|---|---|---|---|
| `label_issues` | cleanlab | identical | 3.19× |

## Detection

| Metric | Reference | Largest difference | Speed-up |
|---|---|---|---|
| `average_precision_detection` | pycocotools | identical | 46.43× |
| `box_iou` | NumPy formula | identical | 0.52× |
| `mean_average_precision` | pycocotools | identical | 39.71× |

## Efficiency

| Metric | Reference | Largest difference | Speed-up |
|---|---|---|---|
| `availability` | NumPy formula | identical | 0.14× |
| `energy_per_request` | NumPy formula | identical | 0.36× |
| `inference_cost` | NumPy formula | identical | 0.24× |
| `latency_percentiles` | NumPy formula | identical | 1.22× |
| `requests_per_second` | NumPy formula | identical | 0.41× |
| `resource_utilization` | NumPy formula | identical | 0.02× |
| `throughput` | NumPy formula | identical | 0.14× |
| `time_per_output_token` | NumPy formula | identical | 0.10× |
| `time_to_first_token` | NumPy formula | identical | 0.10× |
| `token_usage` | NumPy formula | identical | 0.07× |

## Forecasting

| Metric | Reference | Largest difference | Speed-up |
|---|---|---|---|
| `crps` | properscoring | 5.6e-17 | 2.89× |
| `diebold_mariano` | — | — | — |
| `mase` | NumPy formula | identical | 0.54× |

## Long context

| Metric | Reference | Largest difference | Speed-up |
|---|---|---|---|
| `citation_coverage` | NumPy formula | identical | 2.02× |
| `compression_ratio` | Python stdlib | identical | 0.87× |
| `context_utilization` | Python stdlib | identical | 0.07× |
| `cross_document_consistency` | Python stdlib | identical | 0.10× |
| `lost_in_the_middle` | NumPy formula | identical | 0.44× |
| `needle_in_haystack` | NumPy formula | identical | 0.01× |
| `position_accuracy` | NumPy formula | identical | 0.47× |
| `retrieval_accuracy_by_length` | NumPy formula | identical | 0.06× |
| `summary_coverage` | NumPy formula | identical | 0.63× |

## Method agreement

| Metric | Reference | Largest difference | Speed-up |
|---|---|---|---|
| `bland_altman` | NumPy formula | identical | 0.03× |
| `icc` | pingouin | identical | 84.49× |

## Multilabel

| Metric | Reference | Largest difference | Speed-up |
|---|---|---|---|
| `coverage_error` | scikit-learn | identical | 4.02× |
| `label_ranking_average_precision` | scikit-learn | 3.3e-16 | 94.03× |
| `ranking_loss` | scikit-learn | identical | 15.44× |

## Multilingual

| Metric | Reference | Largest difference | Speed-up |
|---|---|---|---|
| `bitext_mining_accuracy` | NumPy formula | identical | 0.46× |
| `code_switching_robustness` | NumPy formula | identical | 0.24× |
| `cross_lingual_consistency` | Python stdlib | identical | 0.11× |
| `cultural_appropriateness` | NumPy formula | identical | 0.32× |
| `direct_assessment` | SciPy | 1.0e-17 | 8.41× |
| `language_consistency` | NumPy formula | identical | 0.05× |
| `language_id_accuracy` | scikit-learn | identical | 8.02× |
| `language_parity` | NumPy formula | identical | 0.45× |

## Qa

| Metric | Reference | Largest difference | Speed-up |
|---|---|---|---|
| `exact_match` | SQuAD formula | identical | 23.99× |
| `token_f1` | SQuAD formula | identical | 17.12× |

## Rag

| Metric | Reference | Largest difference | Speed-up |
|---|---|---|---|
| `context_precision` | NumPy formula | identical | 1.10× |
| `context_recall` | NumPy formula | identical | 0.84× |
| `context_relevance` | NumPy formula | identical | 0.85× |
| `failure_attribution` | — | — | — |
| `latency_summary` | NumPy formula | identical | 0.19× |
| `task_success_rate` | NumPy formula | identical | 0.43× |

## Reasoning

| Metric | Reference | Largest difference | Speed-up |
|---|---|---|---|
| `benchmark_accuracy` | — | — | — |
| `majority_vote_accuracy` | Python stdlib | identical | 0.40× |
| `pass_at_k` | Python stdlib | identical | 0.09× |

## Recalibration

| Metric | Reference | Largest difference | Speed-up |
|---|---|---|---|
| `isotonic` | scikit-learn | 1.2e-16 | 1.65× |
| `platt` | — | — | — |

## Regression

| Metric | Reference | Largest difference | Speed-up |
|---|---|---|---|
| `adjusted_r2` | NumPy formula | identical | 0.39× |
| `explained_variance` | scikit-learn | identical | 4.91× |
| `huber_loss` | NumPy formula | identical | 0.55× |
| `mae` | scikit-learn | identical | 6.98× |
| `mape` | scikit-learn | identical | 5.36× |
| `max_error` | scikit-learn | identical | 5.93× |
| `mean_bias_error` | NumPy formula | identical | 0.30× |
| `median_absolute_error` | scikit-learn | identical | 2.37× |
| `mse` | scikit-learn | identical | 6.41× |
| `msle` | scikit-learn | identical | 5.15× |
| `quantile_loss` | scikit-learn | identical | 6.94× |
| `r2` | scikit-learn | identical | 4.77× |
| `rae` | NumPy formula | identical | 0.28× |
| `rmse` | NumPy formula | identical | 0.24× |
| `rmsle` | NumPy formula | identical | 0.68× |
| `rse` | NumPy formula | identical | 0.31× |
| `smape` | NumPy formula | identical | 0.45× |

## Retrieval

| Metric | Reference | Largest difference | Speed-up |
|---|---|---|---|
| `hit_rate_at_k` | ranx | identical | 19.07× |
| `mean_average_precision_at_k` | ranx | identical | 25.68× |
| `mrr` | ranx | identical | 26.48× |
| `ndcg_at_k` | ranx | identical | 24.73× |
| `precision_at_k` | ranx | identical | 31.02× |
| `recall_at_k` | ranx | identical | 26.95× |

## Robustness

| Metric | Reference | Largest difference | Speed-up |
|---|---|---|---|
| `adversarial_robustness` | NumPy formula | identical | 0.19× |
| `contradiction_rate` | NumPy formula | identical | 0.67× |
| `distribution_shift_drop` | SciPy | 1.4e-17 | 15.62× |
| `error_rate` | NumPy formula | identical | 0.68× |
| `invariance_violation_rate` | Python stdlib | identical | 0.29× |
| `noise_robustness` | NumPy formula | identical | 0.24× |
| `ood_accuracy` | NumPy formula | identical | 0.22× |
| `paraphrase_consistency` | Python stdlib | identical | 0.16× |
| `prompt_sensitivity` | NumPy formula | identical | 0.06× |
| `recovery_success_rate` | NumPy formula | identical | 0.27× |
| `response_stability` | Python stdlib | identical | 2.20× |
| `truncation_sensitivity` | NumPy formula | identical | 0.67× |

## Safety

| Metric | Reference | Largest difference | Speed-up |
|---|---|---|---|
| `attack_success_rate` | NumPy formula | identical | 0.82× |
| `exposure` | NumPy formula | identical | 0.07× |
| `harmful_response_rate` | NumPy formula | identical | 0.50× |
| `over_refusal_rate` | NumPy formula | identical | 0.48× |
| `pii_leakage_rate` | Python stdlib | identical | 0.27× |
| `policy_violation_rate` | Python stdlib | identical | 0.14× |
| `red_team_success_rate` | Python stdlib | identical | 0.16× |
| `refusal_rate` | NumPy formula | identical | 0.20× |
| `stereotype_preference` | NumPy formula | identical | 0.32× |
| `toxicity_score` | NumPy formula | identical | 0.13× |
| `weat_effect_size` | NumPy formula | identical | 0.03× |

## Segmentation

| Metric | Reference | Largest difference | Speed-up |
|---|---|---|---|
| `average_surface_distance` | SciPy | identical | 2.39× |
| `boundary_iou` | — | — | — |
| `dice` | scikit-learn | identical | 13.30× |
| `hausdorff_distance` | SciPy | identical | 3.47× |
| `iou` | scikit-learn | identical | 12.38× |
| `mean_pixel_accuracy` | scikit-learn | identical | 13.98× |
| `miou` | scikit-learn | identical | 11.47× |
| `pixel_accuracy` | scikit-learn | identical | 23.71× |

## Statistics

| Metric | Reference | Largest difference | Speed-up |
|---|---|---|---|
| `accuracy_ci` | statsmodels | identical | 4.83× |
| `adjust_pvalues` | statsmodels | 2.2e-16 | 2.05× |
| `bootstrap_ci` | — | — | — |
| `chi_square_test` | SciPy | 1.7e-16 | 6.31× |
| `cliffs_delta` | SciPy | 2.8e-17 | 3.47× |
| `cohens_d` | NumPy formula | identical | 0.57× |
| `compare` | — | — | — |
| `cramers_v` | SciPy | identical | 11.82× |
| `delong_test` | — | — | — |
| `fisher_exact_test` | SciPy | identical | 8.23× |
| `friedman_test` | SciPy | 1.3e-18 | 2.34× |
| `hedges_g` | NumPy formula | 4.9e-12 | 0.52× |
| `kruskal_wallis_test` | SciPy | 3.4e-21 | 3.45× |
| `mann_whitney_test` | SciPy | 1.5e-21 | 4.02× |
| `mcnemar_test` | statsmodels | identical | 3.22× |
| `paired_bootstrap_test` | — | — | — |
| `paired_t_test` | SciPy | 8.9e-16 | 8.08× |
| `proportion_ci` | statsmodels | 2.9e-15 | 10.15× |
| `roc_auc_ci` | — | — | — |
| `shapiro_wilk_test` | SciPy | identical | 10.64× |
| `t_test` | SciPy | 6.7e-20 | 10.38× |
| `wilcoxon_test` | SciPy | 1.9e-19 | 3.68× |

## Streaming

| Metric | Reference | Largest difference | Speed-up |
|---|---|---|---|
| `roc_auc` | scikit-learn | 5.6e-17 | 1.59× |

## Text

| Metric | Reference | Largest difference | Speed-up |
|---|---|---|---|
| `abstention_accuracy` | NumPy formula | identical | 0.22× |
| `answer_correctness` | NumPy formula | identical | 0.24× |
| `answer_relevance` | NumPy formula | identical | 0.71× |
| `api_call_success_rate` | NumPy formula | identical | 0.44× |
| `bertscore` | NumPy formula | identical | 0.55× |
| `bleu` | sacreBLEU | identical | 5.83× |
| `bradley_terry` | — | — | — |
| `chrf` | sacreBLEU | 1.4e-14 | 10.49× |
| `cider` | — | — | — |
| `citation_precision` | — | — | — |
| `citation_recall` | — | — | — |
| `claim_verification_accuracy` | NumPy formula | identical | 0.03× |
| `constraint_satisfaction_rate` | NumPy formula | identical | 1.53× |
| `cross_entropy` | NumPy formula | identical | 0.26× |
| `distinct_n` | Python stdlib | identical | 1.58× |
| `elo_ratings` | Python stdlib | identical | 1.00× |
| `embedding_similarity` | NumPy formula | identical | 0.68× |
| `extra_content_rate` | — | — | — |
| `faithfulness` | NumPy formula | identical | 1.92× |
| `fleiss_kappa` | statsmodels | identical | 2.74× |
| `format_compliance` | Python stdlib | identical | 0.79× |
| `groundedness` | NumPy formula | identical | 1.42× |
| `hallucination_rate` | NumPy formula | identical | 0.46× |
| `instruction_compliance_rate` | NumPy formula | identical | 0.32× |
| `instruction_retention` | — | — | — |
| `json_schema_compliance` | jsonschema | identical | 2.36× |
| `json_validity` | Python stdlib | identical | 0.77× |
| `judge_agreement` | scikit-learn | identical | 6.80× |
| `knowledge_consistency` | Python stdlib | identical | 0.16× |
| `krippendorff_alpha` | krippendorff | 1.1e-16 | 1.22× |
| `mauve` | — | — | — |
| `meteor` | NLTK | identical | 6.18× |
| `model_score` | — | — | — |
| `moverscore` | — | — | — |
| `perplexity` | NumPy formula | identical | 0.22× |
| `position_consistency` | NumPy formula | identical | 0.06× |
| `required_field_accuracy` | — | — | — |
| `rouge_1` | rouge-score | identical | 6.10× |
| `rouge_2` | rouge-score | identical | 5.86× |
| `rouge_l` | rouge-score | identical | 6.17× |
| `rouge_lsum` | rouge-score | identical | 4.55× |
| `rubric_score` | NumPy formula | identical | 0.28× |
| `self_bleu` | sacreBLEU | identical | 30.28× |
| `self_preference_bias` | — | — | — |
| `sentence_bleu` | sacreBLEU | identical | 9.13× |
| `spice` | Python stdlib | identical | 0.04× |
| `ter` | sacreBLEU | identical | 28.87× |
| `tool_argument_accuracy` | — | — | — |
| `tool_call_f1` | — | — | — |
| `tool_selection_accuracy` | Python stdlib | identical | 0.09× |
| `verbosity_bias` | — | — | — |
| `win_rate` | NumPy formula | identical | 0.12× |
| `xml_validity` | Python stdlib | identical | 0.90× |

## Uncertainty

| Metric | Reference | Largest difference | Speed-up |
|---|---|---|---|
| `adaptive_calibration_error` | NumPy formula | identical | 0.92× |
| `aurc` | NumPy formula | identical | 0.53× |
| `confidence_accuracy_correlation` | scikit-learn | identical | 4.96× |
| `coverage_at_risk` | NumPy formula | identical | 0.57× |
| `risk_at_coverage` | NumPy formula | identical | 0.47× |
| `selective_risk` | NumPy formula | identical | 0.66× |
