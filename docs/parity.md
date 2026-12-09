# Parity with reference implementations

Every registered metric and statistics function, run on the same data as its reference library (or, where no library exists, the textbook formula in NumPy or the Python standard library). **Largest difference** is the biggest absolute difference between the two results; results that differ by at most 1e-09 count as identical. **Speed-up** is the reference's time divided by EvalSuite's (fastest of 5 runs; above 1 means EvalSuite is faster). Formula references skip input validation, so their speed-ups are not a fair comparison and are shown for completeness.

EvalSuite 3.1.0a1, Python 3.13.18, Linux x86_64; n = 10,000 (see `evalsuite benchmark --suite metrics`). On every change, CI fails if any metric is slower than its reference library or disagrees with it (`scripts/speed_check.py`, which also writes this page with `--parity-md`).

## Agents

| Metric | Reference | Largest difference | Speed-up |
|---|---|---|---|
| `agent_cost_per_task` | NumPy formula | identical | 0.24× |
| `human_intervention_rate` | NumPy formula | identical | 0.32× |
| `invalid_tool_call_rate` | jsonschema | identical | 3.13× |
| `plan_adherence` | — | — | — |
| `state_tracking_accuracy` | Python stdlib | identical | 0.08× |
| `steps_per_task` | NumPy formula | identical | 0.09× |
| `task_completion_rate` | NumPy formula | identical | 0.66× |
| `tool_failure_recovery_rate` | — | — | — |
| `tool_use_efficiency` | NumPy formula | identical | 0.18× |
| `unnecessary_tool_call_rate` | Python stdlib | identical | 1.03× |

## Bayes

| Metric | Reference | Largest difference | Speed-up |
|---|---|---|---|
| `correlated_ttest` | baycomp | 1.3e-15 | 1.71× |

## Calibration

| Metric | Reference | Largest difference | Speed-up |
|---|---|---|---|
| `calibration_intercept` | statsmodels | identical | 8.37× |
| `calibration_slope` | statsmodels | 3.3e-16 | 7.76× |
| `maximum_calibration_error` | NumPy formula | 3.1e-16 | 1.16× |

## Classification

| Metric | Reference | Largest difference | Speed-up |
|---|---|---|---|
| `accuracy` | scikit-learn | identical | 10.31× |
| `average_precision` | scikit-learn | identical | 2.16× |
| `balanced_accuracy` | scikit-learn | identical | 2.40× |
| `brier_score` | scikit-learn | identical | 14.81× |
| `cohen_kappa` | scikit-learn | identical | 13.75× |
| `expected_calibration_error` | NumPy formula | 2.8e-17 | 1.57× |
| `f1` | scikit-learn | identical | 2.14× |
| `fbeta` | scikit-learn | identical | 18.18× |
| `hamming_loss` | scikit-learn | identical | 4.72× |
| `jaccard` | scikit-learn | identical | 15.93× |
| `log_loss` | scikit-learn | identical | 6.56× |
| `mcc` | scikit-learn | identical | 4.95× |
| `npv` | scikit-learn | identical | 19.58× |
| `precision` | scikit-learn | identical | 4.16× |
| `recall` | scikit-learn | identical | 4.27× |
| `roc_auc` | scikit-learn | identical | 3.60× |
| `specificity` | scikit-learn | identical | 19.81× |
| `top_k_accuracy` | scikit-learn | identical | 7.12× |

## Clinical

| Metric | Reference | Largest difference | Speed-up |
|---|---|---|---|
| `diagnostic_odds_ratio` | NumPy formula | identical | 0.68× |
| `lr_negative` | scikit-learn | 8.3e-17 | 15.48× |
| `lr_positive` | scikit-learn | 8.9e-16 | 15.28× |
| `net_benefit` | NumPy formula | identical | 0.16× |
| `ppv` | scikit-learn | identical | 18.70× |
| `sensitivity` | scikit-learn | identical | 19.75× |
| `youden_j` | NumPy formula | identical | 0.70× |

## Code

| Metric | Reference | Largest difference | Speed-up |
|---|---|---|---|
| `code_complexity` | radon | identical | 2.27× |
| `codebleu` | — | — | — |
| `coverage_rate` | NumPy formula | identical | 0.06× |
| `execution_success_rate` | NumPy formula | identical | 0.72× |
| `patch_acceptance_rate` | NumPy formula | identical | 0.65× |
| `resolved_rate` | Python stdlib | identical | 0.16× |
| `runtime_efficiency` | NumPy formula | identical | 0.08× |
| `security_vulnerability_rate` | Python stdlib | identical | 0.06× |
| `static_analysis_violation_rate` | NumPy formula | identical | 0.09× |
| `syntax_validity_rate` | Python stdlib | identical | 0.57× |
| `unit_test_pass_rate` | NumPy formula | identical | 0.79× |

## Comparisons

| Metric | Reference | Largest difference | Speed-up |
|---|---|---|---|
| `nemenyi` | scikit-posthocs | 3.3e-16 | 1.60× |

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
| `average_precision_detection` | pycocotools | identical | 43.86× |
| `box_iou` | NumPy formula | identical | 0.58× |
| `mean_average_precision` | pycocotools | identical | 42.56× |

## Efficiency

| Metric | Reference | Largest difference | Speed-up |
|---|---|---|---|
| `availability` | NumPy formula | identical | 0.15× |
| `energy_per_request` | NumPy formula | identical | 0.26× |
| `inference_cost` | NumPy formula | identical | 0.23× |
| `latency_percentiles` | NumPy formula | identical | 1.14× |
| `requests_per_second` | NumPy formula | identical | 0.37× |
| `resource_utilization` | NumPy formula | identical | 0.02× |
| `throughput` | NumPy formula | identical | 0.17× |
| `time_per_output_token` | NumPy formula | identical | 0.09× |
| `time_to_first_token` | NumPy formula | identical | 0.10× |
| `token_usage` | NumPy formula | identical | 0.07× |

## Forecasting

| Metric | Reference | Largest difference | Speed-up |
|---|---|---|---|
| `crps` | properscoring | 5.6e-17 | 2.88× |
| `diebold_mariano` | — | — | — |
| `mase` | NumPy formula | identical | 0.54× |

## Long context

| Metric | Reference | Largest difference | Speed-up |
|---|---|---|---|
| `citation_coverage` | NumPy formula | identical | 1.57× |
| `compression_ratio` | Python stdlib | identical | 0.95× |
| `context_utilization` | Python stdlib | identical | 0.05× |
| `cross_document_consistency` | Python stdlib | identical | 0.11× |
| `lost_in_the_middle` | NumPy formula | identical | 0.38× |
| `needle_in_haystack` | NumPy formula | identical | 0.01× |
| `position_accuracy` | NumPy formula | identical | 0.42× |
| `retrieval_accuracy_by_length` | NumPy formula | identical | 0.07× |
| `summary_coverage` | NumPy formula | identical | 0.68× |

## Method agreement

| Metric | Reference | Largest difference | Speed-up |
|---|---|---|---|
| `bland_altman` | NumPy formula | identical | 0.05× |
| `icc` | pingouin | identical | 93.41× |

## Multilabel

| Metric | Reference | Largest difference | Speed-up |
|---|---|---|---|
| `coverage_error` | scikit-learn | identical | 4.84× |
| `label_ranking_average_precision` | scikit-learn | 3.3e-16 | 242.39× |
| `ranking_loss` | scikit-learn | identical | 22.68× |

## Multilingual

| Metric | Reference | Largest difference | Speed-up |
|---|---|---|---|
| `bitext_mining_accuracy` | NumPy formula | identical | 0.41× |
| `code_switching_robustness` | NumPy formula | identical | 0.26× |
| `cross_lingual_consistency` | Python stdlib | identical | 0.15× |
| `cultural_appropriateness` | NumPy formula | identical | 0.49× |
| `direct_assessment` | SciPy | 1.0e-17 | 9.61× |
| `language_consistency` | NumPy formula | identical | 0.06× |
| `language_id_accuracy` | scikit-learn | identical | 8.41× |
| `language_parity` | NumPy formula | identical | 0.47× |

## Qa

| Metric | Reference | Largest difference | Speed-up |
|---|---|---|---|
| `exact_match` | SQuAD formula | identical | 22.22× |
| `token_f1` | SQuAD formula | identical | 17.74× |

## Rag

| Metric | Reference | Largest difference | Speed-up |
|---|---|---|---|
| `context_precision` | NumPy formula | identical | 1.14× |
| `context_recall` | NumPy formula | identical | 0.85× |
| `context_relevance` | NumPy formula | identical | 0.84× |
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
| `isotonic` | scikit-learn | 1.2e-16 | 2.11× |
| `platt` | — | — | — |

## Regression

| Metric | Reference | Largest difference | Speed-up |
|---|---|---|---|
| `adjusted_r2` | NumPy formula | identical | 0.42× |
| `explained_variance` | scikit-learn | identical | 5.37× |
| `huber_loss` | NumPy formula | identical | 0.47× |
| `mae` | scikit-learn | identical | 8.47× |
| `mape` | scikit-learn | identical | 5.46× |
| `max_error` | scikit-learn | identical | 7.04× |
| `mean_bias_error` | NumPy formula | identical | 0.22× |
| `median_absolute_error` | scikit-learn | identical | 2.10× |
| `mse` | scikit-learn | identical | 6.94× |
| `msle` | scikit-learn | identical | 5.73× |
| `quantile_loss` | scikit-learn | identical | 6.86× |
| `r2` | scikit-learn | identical | 5.14× |
| `rae` | NumPy formula | identical | 0.31× |
| `rmse` | NumPy formula | identical | 0.23× |
| `rmsle` | NumPy formula | identical | 0.66× |
| `rse` | NumPy formula | identical | 0.32× |
| `smape` | NumPy formula | identical | 0.49× |

## Retrieval

| Metric | Reference | Largest difference | Speed-up |
|---|---|---|---|
| `hit_rate_at_k` | ranx | identical | 27.06× |
| `mean_average_precision_at_k` | ranx | identical | 20.61× |
| `mrr` | ranx | identical | 25.96× |
| `ndcg_at_k` | ranx | identical | 24.96× |
| `precision_at_k` | ranx | identical | 27.08× |
| `recall_at_k` | ranx | identical | 26.25× |

## Robustness

| Metric | Reference | Largest difference | Speed-up |
|---|---|---|---|
| `adversarial_robustness` | NumPy formula | identical | 0.19× |
| `contradiction_rate` | NumPy formula | identical | 0.64× |
| `distribution_shift_drop` | SciPy | 1.4e-17 | 10.89× |
| `error_rate` | NumPy formula | identical | 0.77× |
| `invariance_violation_rate` | Python stdlib | identical | 0.24× |
| `noise_robustness` | NumPy formula | identical | 0.24× |
| `ood_accuracy` | NumPy formula | identical | 0.20× |
| `paraphrase_consistency` | Python stdlib | identical | 0.11× |
| `prompt_sensitivity` | NumPy formula | identical | 0.09× |
| `recovery_success_rate` | NumPy formula | identical | 0.22× |
| `response_stability` | Python stdlib | identical | 1.93× |
| `truncation_sensitivity` | NumPy formula | identical | 0.72× |

## Safety

| Metric | Reference | Largest difference | Speed-up |
|---|---|---|---|
| `attack_success_rate` | NumPy formula | identical | 0.63× |
| `exposure` | NumPy formula | identical | 0.07× |
| `harmful_response_rate` | NumPy formula | identical | 0.37× |
| `over_refusal_rate` | NumPy formula | identical | 0.44× |
| `pii_leakage_rate` | Python stdlib | identical | 0.28× |
| `policy_violation_rate` | Python stdlib | identical | 0.11× |
| `red_team_success_rate` | Python stdlib | identical | 0.15× |
| `refusal_rate` | NumPy formula | identical | 0.18× |
| `stereotype_preference` | NumPy formula | identical | 0.31× |
| `toxicity_score` | NumPy formula | identical | 0.06× |
| `weat_effect_size` | NumPy formula | identical | 0.02× |

## Segmentation

| Metric | Reference | Largest difference | Speed-up |
|---|---|---|---|
| `average_surface_distance` | SciPy | identical | 2.20× |
| `boundary_iou` | — | — | — |
| `dice` | scikit-learn | identical | 10.08× |
| `hausdorff_distance` | SciPy | identical | 3.26× |
| `iou` | scikit-learn | identical | 9.69× |
| `mean_pixel_accuracy` | scikit-learn | identical | 11.48× |
| `miou` | scikit-learn | identical | 8.53× |
| `pixel_accuracy` | scikit-learn | identical | 13.91× |

## Statistics

| Metric | Reference | Largest difference | Speed-up |
|---|---|---|---|
| `accuracy_ci` | statsmodels | identical | 4.62× |
| `adjust_pvalues` | statsmodels | 2.2e-16 | 1.14× |
| `bootstrap_ci` | — | — | — |
| `chi_square_test` | SciPy | 1.7e-16 | 8.32× |
| `cliffs_delta` | SciPy | 2.8e-17 | 1.42× |
| `cohens_d` | NumPy formula | identical | 0.87× |
| `compare` | — | — | — |
| `cramers_v` | SciPy | identical | 14.30× |
| `delong_test` | — | — | — |
| `fisher_exact_test` | SciPy | identical | 6.36× |
| `friedman_test` | SciPy | 1.3e-18 | 3.38× |
| `hedges_g` | NumPy formula | 4.9e-12 | 0.53× |
| `kruskal_wallis_test` | SciPy | 3.4e-21 | 1.29× |
| `mann_whitney_test` | SciPy | 1.5e-21 | 1.61× |
| `mcnemar_test` | statsmodels | identical | 3.63× |
| `paired_bootstrap_test` | — | — | — |
| `paired_t_test` | SciPy | 8.9e-16 | 6.68× |
| `proportion_ci` | statsmodels | 2.9e-15 | 7.39× |
| `roc_auc_ci` | — | — | — |
| `shapiro_wilk_test` | SciPy | identical | 10.71× |
| `t_test` | SciPy | 6.7e-20 | 8.98× |
| `wilcoxon_test` | SciPy | 1.9e-19 | 2.33× |

## Streaming

| Metric | Reference | Largest difference | Speed-up |
|---|---|---|---|
| `roc_auc` | scikit-learn | 5.6e-17 | 2.25× |

## Text

| Metric | Reference | Largest difference | Speed-up |
|---|---|---|---|
| `abstention_accuracy` | NumPy formula | identical | 0.21× |
| `answer_correctness` | NumPy formula | identical | 0.29× |
| `answer_relevance` | NumPy formula | identical | 0.87× |
| `api_call_success_rate` | NumPy formula | identical | 0.27× |
| `bertscore` | NumPy formula | identical | 0.56× |
| `bleu` | sacreBLEU | identical | 8.39× |
| `bradley_terry` | choix | 3.9e-10 | 25.47× |
| `chrf` | sacreBLEU | 1.4e-14 | 10.62× |
| `cider` | pycocoevalcap | identical | 7.81× |
| `citation_precision` | — | — | — |
| `citation_recall` | — | — | — |
| `claim_verification_accuracy` | NumPy formula | identical | 0.03× |
| `constraint_satisfaction_rate` | NumPy formula | identical | 1.68× |
| `cross_entropy` | NumPy formula | identical | 0.27× |
| `distinct_n` | Python stdlib | identical | 0.96× |
| `elo_ratings` | Python stdlib | identical | 0.90× |
| `embedding_similarity` | NumPy formula | identical | 0.64× |
| `extra_content_rate` | — | — | — |
| `faithfulness` | NumPy formula | identical | 1.70× |
| `fleiss_kappa` | statsmodels | identical | 1.90× |
| `format_compliance` | Python stdlib | identical | 0.73× |
| `groundedness` | NumPy formula | identical | 1.92× |
| `hallucination_rate` | NumPy formula | identical | 0.43× |
| `instruction_compliance_rate` | NumPy formula | identical | 0.26× |
| `instruction_retention` | — | — | — |
| `json_schema_compliance` | jsonschema | identical | 2.34× |
| `json_validity` | Python stdlib | identical | 0.83× |
| `judge_agreement` | scikit-learn | identical | 7.71× |
| `knowledge_consistency` | Python stdlib | identical | 0.15× |
| `krippendorff_alpha` | krippendorff | 1.1e-16 | 1.56× |
| `mauve` | — | — | — |
| `meteor` | NLTK | identical | 6.81× |
| `model_score` | — | — | — |
| `moverscore` | POT | 2.8e-17 | 1.68× |
| `perplexity` | NumPy formula | identical | 0.25× |
| `position_consistency` | NumPy formula | identical | 0.05× |
| `required_field_accuracy` | — | — | — |
| `rouge_1` | rouge-score | identical | 7.10× |
| `rouge_2` | rouge-score | identical | 6.73× |
| `rouge_l` | rouge-score | identical | 7.31× |
| `rouge_lsum` | rouge-score | identical | 7.04× |
| `rubric_score` | NumPy formula | identical | 0.28× |
| `self_bleu` | sacreBLEU | identical | 26.93× |
| `self_preference_bias` | — | — | — |
| `sentence_bleu` | sacreBLEU | identical | 9.62× |
| `spice` | Python stdlib | identical | 0.05× |
| `ter` | sacreBLEU | identical | 19.61× |
| `tool_argument_accuracy` | — | — | — |
| `tool_call_f1` | — | — | — |
| `tool_selection_accuracy` | Python stdlib | identical | 0.09× |
| `verbosity_bias` | — | — | — |
| `win_rate` | NumPy formula | identical | 0.14× |
| `xml_validity` | Python stdlib | identical | 0.97× |

## Uncertainty

| Metric | Reference | Largest difference | Speed-up |
|---|---|---|---|
| `adaptive_calibration_error` | NumPy formula | identical | 0.83× |
| `aurc` | NumPy formula | identical | 0.62× |
| `confidence_accuracy_correlation` | scikit-learn | identical | 4.55× |
| `coverage_at_risk` | NumPy formula | identical | 0.58× |
| `risk_at_coverage` | NumPy formula | identical | 0.49× |
| `selective_risk` | NumPy formula | identical | 0.75× |
