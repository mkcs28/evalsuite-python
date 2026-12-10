# Parity with reference implementations

Every registered metric and statistics function, run on the same data as its reference library (or, where no library exists, the textbook formula in NumPy or the Python standard library). **Largest difference** is the biggest absolute difference between the two results; results that differ by at most 1e-09 count as identical. **Speed-up** is the reference's time divided by EvalSuite's (fastest of 5 runs; above 1 means EvalSuite is faster). Formula references skip input validation, so their speed-ups are not a fair comparison and are shown for completeness.

EvalSuite 3.1.0a2, Python 3.13.18, Linux x86_64; n = 10,000 (see `evalsuite benchmark --suite metrics`). On every change, CI fails if any metric is slower than its reference library or disagrees with it (`scripts/speed_check.py`, which also writes this page with `--parity-md`).

## Agents

| Metric | Reference | Largest difference | Speed-up |
|---|---|---|---|
| `agent_cost_per_task` | NumPy formula | identical | 0.35× |
| `human_intervention_rate` | NumPy formula | identical | 0.36× |
| `invalid_tool_call_rate` | jsonschema | identical | 3.26× |
| `plan_adherence` | — | — | — |
| `state_tracking_accuracy` | Python stdlib | identical | 0.08× |
| `steps_per_task` | NumPy formula | identical | 0.09× |
| `task_completion_rate` | NumPy formula | identical | 0.65× |
| `tool_failure_recovery_rate` | — | — | — |
| `tool_use_efficiency` | NumPy formula | identical | 0.17× |
| `unnecessary_tool_call_rate` | Python stdlib | identical | 1.05× |

## Bayes

| Metric | Reference | Largest difference | Speed-up |
|---|---|---|---|
| `correlated_ttest` | baycomp | 1.3e-15 | 1.74× |

## Calibration

| Metric | Reference | Largest difference | Speed-up |
|---|---|---|---|
| `calibration_intercept` | statsmodels | identical | 8.37× |
| `calibration_slope` | statsmodels | 3.3e-16 | 7.08× |
| `maximum_calibration_error` | NumPy formula | 3.1e-16 | 1.15× |

## Classification

| Metric | Reference | Largest difference | Speed-up |
|---|---|---|---|
| `accuracy` | scikit-learn | identical | 10.86× |
| `average_precision` | scikit-learn | identical | 2.24× |
| `balanced_accuracy` | scikit-learn | identical | 2.04× |
| `brier_score` | scikit-learn | identical | 8.20× |
| `cohen_kappa` | scikit-learn | identical | 11.23× |
| `expected_calibration_error` | NumPy formula | 2.8e-17 | 1.41× |
| `f1` | scikit-learn | identical | 2.99× |
| `fbeta` | scikit-learn | identical | 19.07× |
| `hamming_loss` | scikit-learn | identical | 4.27× |
| `jaccard` | scikit-learn | identical | 13.96× |
| `log_loss` | scikit-learn | identical | 6.37× |
| `mcc` | scikit-learn | identical | 4.92× |
| `npv` | scikit-learn | identical | 19.10× |
| `precision` | scikit-learn | identical | 3.76× |
| `recall` | scikit-learn | identical | 4.36× |
| `roc_auc` | scikit-learn | identical | 3.40× |
| `specificity` | scikit-learn | identical | 19.18× |
| `top_k_accuracy` | scikit-learn | identical | 7.19× |

## Clinical

| Metric | Reference | Largest difference | Speed-up |
|---|---|---|---|
| `diagnostic_odds_ratio` | NumPy formula | identical | 0.65× |
| `lr_negative` | scikit-learn | 8.3e-17 | 16.32× |
| `lr_positive` | scikit-learn | 8.9e-16 | 15.97× |
| `net_benefit` | NumPy formula | identical | 0.15× |
| `ppv` | scikit-learn | identical | 19.76× |
| `sensitivity` | scikit-learn | identical | 19.14× |
| `youden_j` | NumPy formula | identical | 0.70× |

## Code

| Metric | Reference | Largest difference | Speed-up |
|---|---|---|---|
| `code_complexity` | radon | identical | 2.08× |
| `codebleu` | — | — | — |
| `coverage_rate` | NumPy formula | identical | 0.07× |
| `execution_success_rate` | NumPy formula | identical | 0.70× |
| `patch_acceptance_rate` | NumPy formula | identical | 0.69× |
| `resolved_rate` | Python stdlib | identical | 0.17× |
| `runtime_efficiency` | NumPy formula | identical | 0.08× |
| `security_vulnerability_rate` | Python stdlib | identical | 0.07× |
| `static_analysis_violation_rate` | NumPy formula | identical | 0.08× |
| `syntax_validity_rate` | Python stdlib | identical | 0.61× |
| `unit_test_pass_rate` | NumPy formula | identical | 0.75× |

## Comparisons

| Metric | Reference | Largest difference | Speed-up |
|---|---|---|---|
| `nemenyi` | scikit-posthocs | 3.3e-16 | 1.85× |

## Conformal

| Metric | Reference | Largest difference | Speed-up |
|---|---|---|---|
| `classification_sets` | — | — | — |

## Data quality

| Metric | Reference | Largest difference | Speed-up |
|---|---|---|---|
| `label_issues` | cleanlab | identical | 3.73× |

## Detection

| Metric | Reference | Largest difference | Speed-up |
|---|---|---|---|
| `average_precision_detection` | pycocotools | identical | 39.00× |
| `box_iou` | NumPy formula | identical | 0.51× |
| `mean_average_precision` | pycocotools | identical | 38.34× |

## Efficiency

| Metric | Reference | Largest difference | Speed-up |
|---|---|---|---|
| `availability` | NumPy formula | identical | 0.15× |
| `energy_per_request` | NumPy formula | identical | 0.34× |
| `inference_cost` | NumPy formula | identical | 0.23× |
| `latency_percentiles` | NumPy formula | identical | 1.34× |
| `requests_per_second` | NumPy formula | identical | 0.36× |
| `resource_utilization` | NumPy formula | identical | 0.02× |
| `throughput` | NumPy formula | identical | 0.17× |
| `time_per_output_token` | NumPy formula | identical | 0.11× |
| `time_to_first_token` | NumPy formula | identical | 0.10× |
| `token_usage` | NumPy formula | identical | 0.08× |

## Forecasting

| Metric | Reference | Largest difference | Speed-up |
|---|---|---|---|
| `crps` | properscoring | 5.6e-17 | 2.87× |
| `diebold_mariano` | — | — | — |
| `mase` | NumPy formula | identical | 0.56× |

## Long context

| Metric | Reference | Largest difference | Speed-up |
|---|---|---|---|
| `citation_coverage` | NumPy formula | identical | 1.47× |
| `compression_ratio` | Python stdlib | identical | 0.94× |
| `context_utilization` | Python stdlib | identical | 0.05× |
| `cross_document_consistency` | Python stdlib | identical | 0.10× |
| `lost_in_the_middle` | NumPy formula | identical | 0.41× |
| `needle_in_haystack` | NumPy formula | identical | 0.01× |
| `position_accuracy` | NumPy formula | identical | 0.42× |
| `retrieval_accuracy_by_length` | NumPy formula | identical | 0.08× |
| `summary_coverage` | NumPy formula | identical | 0.60× |

## Method agreement

| Metric | Reference | Largest difference | Speed-up |
|---|---|---|---|
| `bland_altman` | NumPy formula | identical | 0.04× |
| `icc` | pingouin | identical | 91.86× |

## Multilabel

| Metric | Reference | Largest difference | Speed-up |
|---|---|---|---|
| `coverage_error` | scikit-learn | identical | 5.29× |
| `label_ranking_average_precision` | scikit-learn | 3.3e-16 | 218.50× |
| `ranking_loss` | scikit-learn | identical | 22.96× |

## Multilingual

| Metric | Reference | Largest difference | Speed-up |
|---|---|---|---|
| `bitext_mining_accuracy` | NumPy formula | identical | 0.43× |
| `code_switching_robustness` | NumPy formula | identical | 0.25× |
| `cross_lingual_consistency` | Python stdlib | identical | 0.14× |
| `cultural_appropriateness` | NumPy formula | identical | 0.49× |
| `direct_assessment` | SciPy | 1.0e-17 | 9.47× |
| `language_consistency` | NumPy formula | identical | 0.05× |
| `language_id_accuracy` | scikit-learn | identical | 9.36× |
| `language_parity` | NumPy formula | identical | 0.42× |

## Qa

| Metric | Reference | Largest difference | Speed-up |
|---|---|---|---|
| `exact_match` | SQuAD formula | identical | 22.69× |
| `token_f1` | SQuAD formula | identical | 17.14× |

## Rag

| Metric | Reference | Largest difference | Speed-up |
|---|---|---|---|
| `context_precision` | NumPy formula | identical | 1.16× |
| `context_recall` | NumPy formula | identical | 0.87× |
| `context_relevance` | NumPy formula | identical | 0.86× |
| `failure_attribution` | — | — | — |
| `latency_summary` | NumPy formula | identical | 0.22× |
| `task_success_rate` | NumPy formula | identical | 0.37× |

## Reasoning

| Metric | Reference | Largest difference | Speed-up |
|---|---|---|---|
| `benchmark_accuracy` | — | — | — |
| `majority_vote_accuracy` | Python stdlib | identical | 0.46× |
| `pass_at_k` | Python stdlib | identical | 0.10× |

## Recalibration

| Metric | Reference | Largest difference | Speed-up |
|---|---|---|---|
| `isotonic` | scikit-learn | 1.2e-16 | 1.94× |
| `platt` | — | — | — |

## Regression

| Metric | Reference | Largest difference | Speed-up |
|---|---|---|---|
| `adjusted_r2` | NumPy formula | identical | 0.41× |
| `explained_variance` | scikit-learn | identical | 5.24× |
| `huber_loss` | NumPy formula | identical | 0.48× |
| `mae` | scikit-learn | identical | 8.37× |
| `mape` | scikit-learn | identical | 5.34× |
| `max_error` | scikit-learn | identical | 6.38× |
| `mean_bias_error` | NumPy formula | identical | 0.34× |
| `median_absolute_error` | scikit-learn | identical | 2.29× |
| `mse` | scikit-learn | identical | 6.56× |
| `msle` | scikit-learn | identical | 5.45× |
| `quantile_loss` | scikit-learn | identical | 7.88× |
| `r2` | scikit-learn | identical | 5.12× |
| `rae` | NumPy formula | identical | 0.30× |
| `rmse` | NumPy formula | identical | 0.22× |
| `rmsle` | NumPy formula | identical | 0.67× |
| `rse` | NumPy formula | identical | 0.32× |
| `smape` | NumPy formula | identical | 0.51× |

## Retrieval

| Metric | Reference | Largest difference | Speed-up |
|---|---|---|---|
| `hit_rate_at_k` | ranx | identical | 27.24× |
| `mean_average_precision_at_k` | ranx | identical | 25.69× |
| `mrr` | ranx | identical | 26.22× |
| `ndcg_at_k` | ranx | identical | 25.50× |
| `precision_at_k` | ranx | identical | 26.63× |
| `recall_at_k` | ranx | identical | 27.49× |

## Robustness

| Metric | Reference | Largest difference | Speed-up |
|---|---|---|---|
| `adversarial_robustness` | NumPy formula | identical | 0.18× |
| `contradiction_rate` | NumPy formula | identical | 0.74× |
| `distribution_shift_drop` | SciPy | 1.4e-17 | 10.70× |
| `error_rate` | NumPy formula | identical | 0.79× |
| `invariance_violation_rate` | Python stdlib | identical | 0.22× |
| `noise_robustness` | NumPy formula | identical | 0.24× |
| `ood_accuracy` | NumPy formula | identical | 0.18× |
| `paraphrase_consistency` | Python stdlib | identical | 0.11× |
| `prompt_sensitivity` | NumPy formula | identical | 0.08× |
| `recovery_success_rate` | NumPy formula | identical | 0.24× |
| `response_stability` | Python stdlib | identical | 1.95× |
| `truncation_sensitivity` | NumPy formula | identical | 0.65× |

## Safety

| Metric | Reference | Largest difference | Speed-up |
|---|---|---|---|
| `attack_success_rate` | NumPy formula | identical | 0.66× |
| `exposure` | NumPy formula | identical | 0.07× |
| `harmful_response_rate` | NumPy formula | identical | 0.35× |
| `over_refusal_rate` | NumPy formula | identical | 0.39× |
| `pii_leakage_rate` | Python stdlib | identical | 0.28× |
| `policy_violation_rate` | Python stdlib | identical | 0.11× |
| `red_team_success_rate` | Python stdlib | identical | 0.15× |
| `refusal_rate` | NumPy formula | identical | 0.19× |
| `stereotype_preference` | NumPy formula | identical | 0.46× |
| `toxicity_score` | NumPy formula | identical | 0.06× |
| `weat_effect_size` | NumPy formula | identical | 0.02× |

## Segmentation

| Metric | Reference | Largest difference | Speed-up |
|---|---|---|---|
| `average_surface_distance` | SciPy | identical | 2.30× |
| `boundary_iou` | — | — | — |
| `dice` | scikit-learn | identical | 10.53× |
| `hausdorff_distance` | SciPy | identical | 3.57× |
| `iou` | scikit-learn | identical | 9.95× |
| `mean_pixel_accuracy` | scikit-learn | identical | 11.48× |
| `miou` | scikit-learn | identical | 8.80× |
| `pixel_accuracy` | scikit-learn | identical | 13.30× |

## Statistics

| Metric | Reference | Largest difference | Speed-up |
|---|---|---|---|
| `accuracy_ci` | statsmodels | identical | 4.15× |
| `adjust_pvalues` | statsmodels | 2.2e-16 | 1.26× |
| `bootstrap_ci` | — | — | — |
| `chi_square_test` | SciPy | 1.7e-16 | 9.18× |
| `cliffs_delta` | SciPy | 2.8e-17 | 1.53× |
| `cohens_d` | NumPy formula | identical | 0.71× |
| `compare` | — | — | — |
| `cramers_v` | SciPy | identical | 14.33× |
| `delong_test` | — | — | — |
| `fisher_exact_test` | SciPy | identical | 6.51× |
| `friedman_test` | SciPy | 1.3e-18 | 4.08× |
| `hedges_g` | NumPy formula | 4.9e-12 | 0.50× |
| `kruskal_wallis_test` | SciPy | 3.4e-21 | 1.57× |
| `mann_whitney_test` | SciPy | 1.5e-21 | 2.36× |
| `mcnemar_test` | statsmodels | identical | 3.25× |
| `paired_bootstrap_test` | — | — | — |
| `paired_t_test` | SciPy | 8.9e-16 | 6.91× |
| `proportion_ci` | statsmodels | 2.9e-15 | 7.05× |
| `roc_auc_ci` | — | — | — |
| `shapiro_wilk_test` | SciPy | identical | 11.10× |
| `t_test` | SciPy | 6.7e-20 | 8.22× |
| `wilcoxon_test` | SciPy | 1.9e-19 | 2.14× |

## Streaming

| Metric | Reference | Largest difference | Speed-up |
|---|---|---|---|
| `roc_auc` | scikit-learn | 5.6e-17 | 2.18× |

## Text

| Metric | Reference | Largest difference | Speed-up |
|---|---|---|---|
| `abstention_accuracy` | NumPy formula | identical | 0.23× |
| `answer_correctness` | NumPy formula | identical | 0.27× |
| `answer_relevance` | NumPy formula | identical | 0.85× |
| `api_call_success_rate` | NumPy formula | identical | 0.27× |
| `bertscore` | NumPy formula | identical | 0.54× |
| `bleu` | sacreBLEU | identical | 8.63× |
| `bradley_terry` | choix | 3.9e-10 | 24.66× |
| `chrf` | sacreBLEU | 1.4e-14 | 11.60× |
| `cider` | pycocoevalcap | identical | 7.77× |
| `citation_precision` | — | — | — |
| `citation_recall` | — | — | — |
| `claim_verification_accuracy` | NumPy formula | identical | 0.03× |
| `constraint_satisfaction_rate` | NumPy formula | identical | 1.66× |
| `cross_entropy` | NumPy formula | identical | 0.26× |
| `distinct_n` | Python stdlib | identical | 0.98× |
| `elo_ratings` | Python stdlib | identical | 0.92× |
| `embedding_similarity` | NumPy formula | identical | 0.63× |
| `extra_content_rate` | — | — | — |
| `faithfulness` | NumPy formula | identical | 1.54× |
| `fleiss_kappa` | statsmodels | identical | 2.56× |
| `format_compliance` | Python stdlib | identical | 0.77× |
| `groundedness` | NumPy formula | identical | 2.35× |
| `hallucination_rate` | NumPy formula | identical | 0.41× |
| `instruction_compliance_rate` | NumPy formula | identical | 0.26× |
| `instruction_retention` | — | — | — |
| `json_schema_compliance` | jsonschema | identical | 2.52× |
| `json_validity` | Python stdlib | identical | 0.80× |
| `judge_agreement` | scikit-learn | identical | 10.31× |
| `knowledge_consistency` | Python stdlib | identical | 0.15× |
| `krippendorff_alpha` | krippendorff | 1.1e-16 | 1.55× |
| `mauve` | — | — | — |
| `meteor` | NLTK | identical | 6.05× |
| `model_score` | — | — | — |
| `moverscore` | POT | 2.8e-17 | 1.66× |
| `perplexity` | NumPy formula | identical | 0.25× |
| `position_consistency` | NumPy formula | identical | 0.05× |
| `required_field_accuracy` | — | — | — |
| `rouge_1` | rouge-score | identical | 6.35× |
| `rouge_2` | rouge-score | identical | 6.91× |
| `rouge_l` | rouge-score | identical | 8.19× |
| `rouge_lsum` | rouge-score | identical | 7.67× |
| `rubric_score` | NumPy formula | identical | 0.28× |
| `self_bleu` | sacreBLEU | identical | 26.13× |
| `self_preference_bias` | — | — | — |
| `sentence_bleu` | sacreBLEU | identical | 9.55× |
| `spice` | Python stdlib | identical | 0.05× |
| `ter` | sacreBLEU | identical | 21.11× |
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
| `aurc` | NumPy formula | identical | 0.57× |
| `confidence_accuracy_correlation` | scikit-learn | identical | 4.41× |
| `coverage_at_risk` | NumPy formula | identical | 0.59× |
| `risk_at_coverage` | NumPy formula | identical | 0.52× |
| `selective_risk` | NumPy formula | identical | 0.74× |
