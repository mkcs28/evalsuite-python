# Parity with reference implementations

Every registered metric and statistics function, run on the same data as its reference library (or, where no library exists, the textbook formula in NumPy or the Python standard library). **Largest difference** is the biggest absolute difference between the two results; results that differ by at most 1e-09 count as identical. **Speed-up** is the reference's time divided by EvalSuite's (fastest of 5 runs; above 1 means EvalSuite is faster). Formula references skip input validation, so their speed-ups are not a fair comparison and are shown for completeness.

EvalSuite 3.0.0, Python 3.13.18, Linux x86_64; n = 10,000 (see `evalsuite benchmark --suite metrics`). On every change, CI fails if any metric is slower than its reference library or disagrees with it (`scripts/speed_check.py`, which also writes this page with `--parity-md`).

## Agents

| Metric | Reference | Largest difference | Speed-up |
|---|---|---|---|
| `agent_cost_per_task` | NumPy formula | identical | 0.35× |
| `human_intervention_rate` | NumPy formula | identical | 0.35× |
| `invalid_tool_call_rate` | jsonschema | identical | 3.09× |
| `plan_adherence` | — | — | — |
| `state_tracking_accuracy` | Python stdlib | identical | 0.08× |
| `steps_per_task` | NumPy formula | identical | 0.09× |
| `task_completion_rate` | NumPy formula | identical | 0.56× |
| `tool_failure_recovery_rate` | — | — | — |
| `tool_use_efficiency` | NumPy formula | identical | 0.18× |
| `unnecessary_tool_call_rate` | Python stdlib | identical | 1.03× |

## Bayes

| Metric | Reference | Largest difference | Speed-up |
|---|---|---|---|
| `correlated_ttest` | baycomp | 1.3e-15 | 1.68× |

## Calibration

| Metric | Reference | Largest difference | Speed-up |
|---|---|---|---|
| `calibration_intercept` | statsmodels | identical | 8.66× |
| `calibration_slope` | statsmodels | 3.3e-16 | 7.76× |
| `maximum_calibration_error` | NumPy formula | 3.1e-16 | 1.09× |

## Classification

| Metric | Reference | Largest difference | Speed-up |
|---|---|---|---|
| `accuracy` | scikit-learn | identical | 10.71× |
| `average_precision` | scikit-learn | identical | 2.23× |
| `balanced_accuracy` | scikit-learn | identical | 3.01× |
| `brier_score` | scikit-learn | identical | 9.11× |
| `cohen_kappa` | scikit-learn | identical | 10.77× |
| `expected_calibration_error` | NumPy formula | 2.8e-17 | 1.43× |
| `f1` | scikit-learn | identical | 4.45× |
| `fbeta` | scikit-learn | identical | 17.65× |
| `hamming_loss` | scikit-learn | identical | 4.76× |
| `jaccard` | scikit-learn | identical | 16.25× |
| `log_loss` | scikit-learn | identical | 6.65× |
| `mcc` | scikit-learn | identical | 4.91× |
| `npv` | scikit-learn | identical | 19.25× |
| `precision` | scikit-learn | identical | 4.37× |
| `recall` | scikit-learn | identical | 4.46× |
| `roc_auc` | scikit-learn | identical | 3.65× |
| `specificity` | scikit-learn | identical | 18.42× |
| `top_k_accuracy` | scikit-learn | identical | 7.81× |

## Clinical

| Metric | Reference | Largest difference | Speed-up |
|---|---|---|---|
| `diagnostic_odds_ratio` | NumPy formula | identical | 0.69× |
| `lr_negative` | scikit-learn | 8.3e-17 | 16.09× |
| `lr_positive` | scikit-learn | 8.9e-16 | 16.19× |
| `net_benefit` | NumPy formula | identical | 0.15× |
| `ppv` | scikit-learn | identical | 19.65× |
| `sensitivity` | scikit-learn | identical | 18.95× |
| `youden_j` | NumPy formula | identical | 0.70× |

## Code

| Metric | Reference | Largest difference | Speed-up |
|---|---|---|---|
| `code_complexity` | radon | identical | 2.23× |
| `codebleu` | — | — | — |
| `coverage_rate` | NumPy formula | identical | 0.06× |
| `execution_success_rate` | NumPy formula | identical | 0.71× |
| `patch_acceptance_rate` | NumPy formula | identical | 0.65× |
| `resolved_rate` | Python stdlib | identical | 0.17× |
| `runtime_efficiency` | NumPy formula | identical | 0.08× |
| `security_vulnerability_rate` | Python stdlib | identical | 0.06× |
| `static_analysis_violation_rate` | NumPy formula | identical | 0.08× |
| `syntax_validity_rate` | Python stdlib | identical | 0.60× |
| `unit_test_pass_rate` | NumPy formula | identical | 0.76× |

## Comparisons

| Metric | Reference | Largest difference | Speed-up |
|---|---|---|---|
| `nemenyi` | scikit-posthocs | 3.3e-16 | 1.62× |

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
| `average_precision_detection` | pycocotools | identical | 43.23× |
| `box_iou` | NumPy formula | identical | 0.52× |
| `mean_average_precision` | pycocotools | identical | 38.58× |

## Efficiency

| Metric | Reference | Largest difference | Speed-up |
|---|---|---|---|
| `availability` | NumPy formula | identical | 0.17× |
| `energy_per_request` | NumPy formula | identical | 0.28× |
| `inference_cost` | NumPy formula | identical | 0.23× |
| `latency_percentiles` | NumPy formula | identical | 1.19× |
| `requests_per_second` | NumPy formula | identical | 0.40× |
| `resource_utilization` | NumPy formula | identical | 0.02× |
| `throughput` | NumPy formula | identical | 0.18× |
| `time_per_output_token` | NumPy formula | identical | 0.10× |
| `time_to_first_token` | NumPy formula | identical | 0.09× |
| `token_usage` | NumPy formula | identical | 0.08× |

## Forecasting

| Metric | Reference | Largest difference | Speed-up |
|---|---|---|---|
| `crps` | properscoring | 5.6e-17 | 3.04× |
| `diebold_mariano` | — | — | — |
| `mase` | NumPy formula | identical | 0.46× |

## Long context

| Metric | Reference | Largest difference | Speed-up |
|---|---|---|---|
| `citation_coverage` | NumPy formula | identical | 1.43× |
| `compression_ratio` | Python stdlib | identical | 0.93× |
| `context_utilization` | Python stdlib | identical | 0.05× |
| `cross_document_consistency` | Python stdlib | identical | 0.11× |
| `lost_in_the_middle` | NumPy formula | identical | 0.41× |
| `needle_in_haystack` | NumPy formula | identical | 0.01× |
| `position_accuracy` | NumPy formula | identical | 0.44× |
| `retrieval_accuracy_by_length` | NumPy formula | identical | 0.07× |
| `summary_coverage` | NumPy formula | identical | 0.67× |

## Method agreement

| Metric | Reference | Largest difference | Speed-up |
|---|---|---|---|
| `bland_altman` | NumPy formula | identical | 0.05× |
| `icc` | pingouin | identical | 96.99× |

## Multilabel

| Metric | Reference | Largest difference | Speed-up |
|---|---|---|---|
| `coverage_error` | scikit-learn | identical | 4.83× |
| `label_ranking_average_precision` | scikit-learn | 3.3e-16 | 235.61× |
| `ranking_loss` | scikit-learn | identical | 21.72× |

## Multilingual

| Metric | Reference | Largest difference | Speed-up |
|---|---|---|---|
| `bitext_mining_accuracy` | NumPy formula | identical | 0.41× |
| `code_switching_robustness` | NumPy formula | identical | 0.25× |
| `cross_lingual_consistency` | Python stdlib | identical | 0.14× |
| `cultural_appropriateness` | NumPy formula | identical | 0.49× |
| `direct_assessment` | SciPy | 1.0e-17 | 11.11× |
| `language_consistency` | NumPy formula | identical | 0.05× |
| `language_id_accuracy` | scikit-learn | identical | 8.50× |
| `language_parity` | NumPy formula | identical | 0.45× |

## Qa

| Metric | Reference | Largest difference | Speed-up |
|---|---|---|---|
| `exact_match` | SQuAD formula | identical | 21.70× |
| `token_f1` | SQuAD formula | identical | 17.10× |

## Rag

| Metric | Reference | Largest difference | Speed-up |
|---|---|---|---|
| `context_precision` | NumPy formula | identical | 1.16× |
| `context_recall` | NumPy formula | identical | 0.86× |
| `context_relevance` | NumPy formula | identical | 0.84× |
| `failure_attribution` | — | — | — |
| `latency_summary` | NumPy formula | identical | 0.22× |
| `task_success_rate` | NumPy formula | identical | 0.39× |

## Reasoning

| Metric | Reference | Largest difference | Speed-up |
|---|---|---|---|
| `benchmark_accuracy` | — | — | — |
| `majority_vote_accuracy` | Python stdlib | identical | 0.48× |
| `pass_at_k` | Python stdlib | identical | 0.10× |

## Recalibration

| Metric | Reference | Largest difference | Speed-up |
|---|---|---|---|
| `isotonic` | scikit-learn | 1.2e-16 | 2.14× |
| `platt` | — | — | — |

## Regression

| Metric | Reference | Largest difference | Speed-up |
|---|---|---|---|
| `adjusted_r2` | NumPy formula | identical | 0.40× |
| `explained_variance` | scikit-learn | identical | 5.25× |
| `huber_loss` | NumPy formula | identical | 0.41× |
| `mae` | scikit-learn | identical | 7.70× |
| `mape` | scikit-learn | identical | 5.08× |
| `max_error` | scikit-learn | identical | 6.35× |
| `mean_bias_error` | NumPy formula | identical | 0.37× |
| `median_absolute_error` | scikit-learn | identical | 2.11× |
| `mse` | scikit-learn | identical | 6.71× |
| `msle` | scikit-learn | identical | 5.59× |
| `quantile_loss` | scikit-learn | identical | 6.70× |
| `r2` | scikit-learn | identical | 5.07× |
| `rae` | NumPy formula | identical | 0.30× |
| `rmse` | NumPy formula | identical | 0.22× |
| `rmsle` | NumPy formula | identical | 0.60× |
| `rse` | NumPy formula | identical | 0.33× |
| `smape` | NumPy formula | identical | 0.49× |

## Retrieval

| Metric | Reference | Largest difference | Speed-up |
|---|---|---|---|
| `hit_rate_at_k` | ranx | identical | 23.75× |
| `mean_average_precision_at_k` | ranx | identical | 23.28× |
| `mrr` | ranx | identical | 23.53× |
| `ndcg_at_k` | ranx | identical | 21.00× |
| `precision_at_k` | ranx | identical | 24.83× |
| `recall_at_k` | ranx | identical | 26.08× |

## Robustness

| Metric | Reference | Largest difference | Speed-up |
|---|---|---|---|
| `adversarial_robustness` | NumPy formula | identical | 0.18× |
| `contradiction_rate` | NumPy formula | identical | 0.78× |
| `distribution_shift_drop` | SciPy | 1.4e-17 | 11.06× |
| `error_rate` | NumPy formula | identical | 0.68× |
| `invariance_violation_rate` | Python stdlib | identical | 0.24× |
| `noise_robustness` | NumPy formula | identical | 0.25× |
| `ood_accuracy` | NumPy formula | identical | 0.19× |
| `paraphrase_consistency` | Python stdlib | identical | 0.11× |
| `prompt_sensitivity` | NumPy formula | identical | 0.10× |
| `recovery_success_rate` | NumPy formula | identical | 0.26× |
| `response_stability` | Python stdlib | identical | 1.86× |
| `truncation_sensitivity` | NumPy formula | identical | 0.61× |

## Safety

| Metric | Reference | Largest difference | Speed-up |
|---|---|---|---|
| `attack_success_rate` | NumPy formula | identical | 0.64× |
| `exposure` | NumPy formula | identical | 0.07× |
| `harmful_response_rate` | NumPy formula | identical | 0.43× |
| `over_refusal_rate` | NumPy formula | identical | 0.42× |
| `pii_leakage_rate` | Python stdlib | identical | 0.29× |
| `policy_violation_rate` | Python stdlib | identical | 0.10× |
| `red_team_success_rate` | Python stdlib | identical | 0.14× |
| `refusal_rate` | NumPy formula | identical | 0.18× |
| `stereotype_preference` | NumPy formula | identical | 0.28× |
| `toxicity_score` | NumPy formula | identical | 0.06× |
| `weat_effect_size` | NumPy formula | identical | 0.02× |

## Segmentation

| Metric | Reference | Largest difference | Speed-up |
|---|---|---|---|
| `average_surface_distance` | SciPy | identical | 2.23× |
| `boundary_iou` | — | — | — |
| `dice` | scikit-learn | identical | 9.76× |
| `hausdorff_distance` | SciPy | identical | 3.38× |
| `iou` | scikit-learn | identical | 9.34× |
| `mean_pixel_accuracy` | scikit-learn | identical | 11.28× |
| `miou` | scikit-learn | identical | 8.55× |
| `pixel_accuracy` | scikit-learn | identical | 13.74× |

## Statistics

| Metric | Reference | Largest difference | Speed-up |
|---|---|---|---|
| `accuracy_ci` | statsmodels | identical | 3.91× |
| `adjust_pvalues` | statsmodels | 2.2e-16 | 1.27× |
| `bootstrap_ci` | — | — | — |
| `chi_square_test` | SciPy | 1.7e-16 | 6.99× |
| `cliffs_delta` | SciPy | 2.8e-17 | 1.51× |
| `cohens_d` | NumPy formula | identical | 0.72× |
| `compare` | — | — | — |
| `cramers_v` | SciPy | identical | 14.81× |
| `delong_test` | — | — | — |
| `fisher_exact_test` | SciPy | identical | 6.04× |
| `friedman_test` | SciPy | 1.3e-18 | 3.54× |
| `hedges_g` | NumPy formula | 4.9e-12 | 0.47× |
| `kruskal_wallis_test` | SciPy | 3.4e-21 | 1.31× |
| `mann_whitney_test` | SciPy | 1.5e-21 | 1.55× |
| `mcnemar_test` | statsmodels | identical | 3.40× |
| `paired_bootstrap_test` | — | — | — |
| `paired_t_test` | SciPy | 8.9e-16 | 6.65× |
| `proportion_ci` | statsmodels | 2.9e-15 | 7.26× |
| `roc_auc_ci` | — | — | — |
| `shapiro_wilk_test` | SciPy | identical | 10.55× |
| `t_test` | SciPy | 6.7e-20 | 9.09× |
| `wilcoxon_test` | SciPy | 1.9e-19 | 2.23× |

## Streaming

| Metric | Reference | Largest difference | Speed-up |
|---|---|---|---|
| `roc_auc` | scikit-learn | 5.6e-17 | 2.14× |

## Text

| Metric | Reference | Largest difference | Speed-up |
|---|---|---|---|
| `abstention_accuracy` | NumPy formula | identical | 0.21× |
| `answer_correctness` | NumPy formula | identical | 0.27× |
| `answer_relevance` | NumPy formula | identical | 0.86× |
| `api_call_success_rate` | NumPy formula | identical | 0.28× |
| `bertscore` | NumPy formula | identical | 0.55× |
| `bleu` | sacreBLEU | identical | 8.70× |
| `bradley_terry` | choix | 3.9e-10 | 26.49× |
| `chrf` | sacreBLEU | 1.4e-14 | 11.54× |
| `cider` | pycocoevalcap | identical | 7.70× |
| `citation_precision` | — | — | — |
| `citation_recall` | — | — | — |
| `claim_verification_accuracy` | NumPy formula | identical | 0.03× |
| `constraint_satisfaction_rate` | NumPy formula | identical | 1.63× |
| `cross_entropy` | NumPy formula | identical | 0.24× |
| `distinct_n` | Python stdlib | identical | 1.00× |
| `elo_ratings` | Python stdlib | identical | 0.86× |
| `embedding_similarity` | NumPy formula | identical | 0.65× |
| `extra_content_rate` | — | — | — |
| `faithfulness` | NumPy formula | identical | 1.58× |
| `fleiss_kappa` | statsmodels | identical | 2.43× |
| `format_compliance` | Python stdlib | identical | 0.68× |
| `groundedness` | NumPy formula | identical | 1.94× |
| `hallucination_rate` | NumPy formula | identical | 0.43× |
| `instruction_compliance_rate` | NumPy formula | identical | 0.26× |
| `instruction_retention` | — | — | — |
| `json_schema_compliance` | jsonschema | identical | 2.46× |
| `json_validity` | Python stdlib | identical | 0.78× |
| `judge_agreement` | scikit-learn | identical | 8.56× |
| `knowledge_consistency` | Python stdlib | identical | 0.15× |
| `krippendorff_alpha` | krippendorff | 1.1e-16 | 1.65× |
| `mauve` | — | — | — |
| `meteor` | NLTK | identical | 6.94× |
| `model_score` | — | — | — |
| `moverscore` | POT | 2.8e-17 | 1.69× |
| `perplexity` | NumPy formula | identical | 0.23× |
| `position_consistency` | NumPy formula | identical | 0.05× |
| `required_field_accuracy` | — | — | — |
| `rouge_1` | rouge-score | identical | 6.46× |
| `rouge_2` | rouge-score | identical | 6.31× |
| `rouge_l` | rouge-score | identical | 8.03× |
| `rouge_lsum` | rouge-score | identical | 7.72× |
| `rubric_score` | NumPy formula | identical | 0.25× |
| `self_bleu` | sacreBLEU | identical | 25.88× |
| `self_preference_bias` | — | — | — |
| `sentence_bleu` | sacreBLEU | identical | 9.98× |
| `spice` | Python stdlib | identical | 0.05× |
| `ter` | sacreBLEU | identical | 21.35× |
| `tool_argument_accuracy` | — | — | — |
| `tool_call_f1` | — | — | — |
| `tool_selection_accuracy` | Python stdlib | identical | 0.09× |
| `verbosity_bias` | — | — | — |
| `win_rate` | NumPy formula | identical | 0.15× |
| `xml_validity` | Python stdlib | identical | 0.94× |

## Uncertainty

| Metric | Reference | Largest difference | Speed-up |
|---|---|---|---|
| `adaptive_calibration_error` | NumPy formula | identical | 0.82× |
| `aurc` | NumPy formula | identical | 0.68× |
| `confidence_accuracy_correlation` | scikit-learn | identical | 4.58× |
| `coverage_at_risk` | NumPy formula | identical | 0.60× |
| `risk_at_coverage` | NumPy formula | identical | 0.57× |
| `selective_risk` | NumPy formula | identical | 0.70× |
