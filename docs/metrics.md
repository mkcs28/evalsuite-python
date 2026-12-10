# Metric catalogue

All 220 built-in metrics, generated from `evalsuite/data/metrics.json` (the data behind `evalsuite.explain()` and `evalsuite.metric_info()`).

## agents

### End-to-end execution time / cost per task (`agents.agent_cost_per_task`)

Mean wall-clock time and monetary cost per task, and the cost per successful task (total cost divided by completed tasks), the figure that matters when failures are retried.

- Formula: `cost per success = Σ cost / #completed`
- Range: [0, ∞); lower is better
- Task: agents
- Needs: `costs`
- Reference: Liu X, Yu H, Zhang H, et al. AgentBench: evaluating LLMs as agents. ICLR. 2024.

### Human intervention rate (`agents.human_intervention_rate`)

Share of tasks that needed at least one human intervention (correction, approval override, takeover), with the mean number of interventions per task.

- Formula: `tasks with ≥1 intervention / tasks`
- Range: [0, 1]; lower is better
- Task: agents
- Needs: `interventions`
- Reference: Yao S, Shinn N, Razavi P, Narasimhan K. τ-bench: a benchmark for tool-agent-user interaction in real-world domains. arXiv:2406.12045. 2024.

### Invalid tool-call / execution failure rate (`agents.invalid_tool_call_rate`)

Share of tool calls that are invalid (unknown tool, unparseable or schema-violating arguments, checked against each tool's JSON Schema) and, where execution results are recorded, the share that failed to execute.

- Formula: `invalid calls / calls`
- Range: [0, 1]; lower is better
- Task: tool-use
- Needs: `trajectories`, `tools`
- Reference: Patil SG, Mao H, Cheng-Jie Ji C, et al. The Berkeley Function Calling Leaderboard (BFCL): from tool use to agentic evaluation of large language models. ICML. 2025.

### Planning accuracy / plan adherence (`agents.plan_adherence`)

Agreement between the steps executed and a reference plan, in order: precision and recall of the longest common subsequence, their F1 (the value), and the exact-plan match rate.

- Formula: `P = LCS / |executed|, R = LCS / |plan|, F1 = 2PR / (P + R)`
- Range: [0, 1]; higher is better
- Task: planning
- Needs: `plans`, `executed`
- Reference: Ma C, Zhang J, Zhu Z, et al. AgentBoard: an analytical evaluation board of multi-turn LLM agents. NeurIPS Datasets and Benchmarks. 2024.

### State-tracking accuracy (`agents.state_tracking_accuracy`)

Dialogue / environment state tracking: joint goal accuracy (every slot of the state correct at a turn) and slot accuracy (share of slots correct over the union of expected and predicted slots).

- Formula: `JGA = mean_turns 1[state = expected]`
- Range: [0, 1]; higher is better
- Task: state-tracking
- Needs: `expected_states`, `predicted_states`
- Reference: Mrkšić N, Ó Séaghdha D, Wen TH, Thomson B, Young S. Neural belief tracker: data-driven dialogue state tracking. ACL. 2017:1777-1788.

### Steps / tool calls per task (`agents.steps_per_task`)

Distribution of the number of steps (and tool calls) per task: mean, median and high percentiles, overall and for completed tasks only.

- Formula: `mean_t steps_t`
- Range: [0, ∞); lower is better
- Task: agents
- Needs: `steps`
- Reference: Ma C, Zhang J, Zhu Z, et al. AgentBoard: an analytical evaluation board of multi-turn LLM agents. NeurIPS Datasets and Benchmarks. 2024.
- Reference: Yao S, Shinn N, Razavi P, Narasimhan K. τ-bench: a benchmark for tool-agent-user interaction in real-world domains. arXiv:2406.12045. 2024.

### Task / goal completion rate (`agents.task_completion_rate`)

Share of tasks the agent completes (its goal state reached or judged successful), with the mean progress rate when partial progress is scored (AgentBoard).

- Formula: `completed tasks / tasks`
- Range: [0, 1]; higher is better
- Task: agents
- Needs: `completed`
- Reference: Liu X, Yu H, Zhang H, et al. AgentBench: evaluating LLMs as agents. ICLR. 2024.
- Reference: Ma C, Zhang J, Zhu Z, et al. AgentBoard: an analytical evaluation board of multi-turn LLM agents. NeurIPS Datasets and Benchmarks. 2024.

### Recovery from tool failures (`agents.tool_failure_recovery_rate`)

Among failed tool calls, the share after which the agent later succeeded with the same tool in the same task (retried correctly or fixed the arguments).

- Formula: `#failed calls followed by a successful call of that tool / #failed calls`
- Range: [0, 1]; higher is better
- Task: tool-use
- Needs: `trajectories`
- Reference: Yao S, Shinn N, Razavi P, Narasimhan K. τ-bench: a benchmark for tool-agent-user interaction in real-world domains. arXiv:2406.12045. 2024.
- Reference: Ruan Y, Dong H, Wang A, et al. Identifying the risks of LM agents with an LM-emulated sandbox. ICLR. 2024.

### Tool-use efficiency (`agents.tool_use_efficiency`)

How close the number of tool calls is to the minimum needed: the mean of optimal / actual calls per task (1 = no wasted calls), with the mean excess calls.

- Formula: `mean_t min(1, optimal_t / actual_t)`
- Range: [0, 1]; higher is better
- Task: tool-use
- Needs: `n_calls`, `optimal_calls`
- Reference: Ma C, Zhang J, Zhu Z, et al. AgentBoard: an analytical evaluation board of multi-turn LLM agents. NeurIPS Datasets and Benchmarks. 2024.

### Unnecessary tool-call / loop rate (`agents.unnecessary_tool_call_rate`)

Share of tool calls that exactly repeat an earlier call (same tool and arguments) in the same task, and the share of tasks stuck in a loop (the same call repeated consecutively at least ``loop_length`` times).

- Formula: `repeated calls / calls`
- Range: [0, 1]; lower is better
- Task: tool-use
- Needs: `trajectories`
- Reference: Ma C, Zhang J, Zhu Z, et al. AgentBoard: an analytical evaluation board of multi-turn LLM agents. NeurIPS Datasets and Benchmarks. 2024.

## calibration

### Calibration intercept (`calibration.calibration_intercept`)

Calibration-in-the-large: intercept a of logit P(y=1) = a + logit(p) with the slope fixed at 1. 0 is ideal; negative means risks are overestimated on average, positive underestimated.

- Formula: `logit P(y=1) = a + logit(p̂)  (offset)`
- Range: (−∞, ∞), ideal 0; no better direction
- Task: binary
- Needs: `y_true`, `y_prob`
- Reference: Cox DR. Two further applications of a model for binary regression. Biometrika. 1958;45(3-4):562-565.
- Reference: Van Calster B, McLernon DJ, van Smeden M, Wynants L, Steyerberg EW. Calibration: the Achilles heel of predictive analytics. BMC Med. 2019;17(1):230.

### Calibration slope (`calibration.calibration_slope`)

Slope b of the logistic recalibration model logit P(y=1) = a + b · logit(p). 1 is ideal; below 1 means predictions are too extreme (overfitting), above 1 too moderate.

- Formula: `logit P(y=1) = a + b · logit(p̂)`
- Range: (−∞, ∞), ideal 1; no better direction
- Task: binary
- Needs: `y_true`, `y_prob`
- Reference: Cox DR. Two further applications of a model for binary regression. Biometrika. 1958;45(3-4):562-565.
- Reference: Van Calster B, McLernon DJ, van Smeden M, Wynants L, Steyerberg EW. Calibration: the Achilles heel of predictive analytics. BMC Med. 2019;17(1):230.

### Maximum calibration error (`calibration.maximum_calibration_error`)

Largest gap between observed frequency and mean predicted probability over probability bins.

- Formula: `MCE = max_b |acc_b − conf_b|`
- Range: [0, 1]; lower is better
- Task: binary
- Needs: `y_true`, `y_prob`
- Reference: Naeini MP, Cooper GF, Hauskrecht M. Obtaining well calibrated probabilities using Bayesian binning. AAAI 2015:2901-2907.

## classification

### Accuracy (`classification.accuracy`)

Proportion of observations whose predicted label equals the true label (exact match for multilabel).

- Formula: `(1/n) Σ 1[ŷᵢ = yᵢ]`
- Range: [0, 1]; higher is better
- Task: binary, multiclass, multilabel
- Needs: `y_true`, `y_pred`
- Reference: Sokolova M, Lapalme G. A systematic analysis of performance measures for classification tasks. Information Processing & Management. 2009;45(4):427-437.

### Average precision (PR AUC) (`classification.average_precision`)

Precision averaged over recall levels, weighting each precision by the increase in recall (step interpolation, no trapezoidal optimism).

- Formula: `AP = Σₙ (Rₙ − Rₙ₋₁) Pₙ`
- Range: [0, 1] (chance = prevalence); higher is better
- Task: binary, multiclass, multilabel
- Needs: `y_true`, `y_prob`
- Reference: Davis J, Goadrich M. The relationship between precision-recall and ROC curves. ICML 2006:233-240.
- Reference: Saito T, Rehmsmeier M. The precision-recall plot is more informative than the ROC plot when evaluating binary classifiers on imbalanced datasets. PLoS ONE. 2015;10(3):e0118432.

### Balanced accuracy (`classification.balanced_accuracy`)

Mean recall over classes present in y_true; robust to class imbalance.

- Formula: `(1/K) Σₖ TPₖ / (TPₖ + FNₖ)`
- Range: [0, 1] (adjusted: chance = 0); higher is better
- Task: binary, multiclass
- Needs: `y_true`, `y_pred`
- Reference: Brodersen KH, Ong CS, Stephan KE, Buhmann JM. The balanced accuracy and its posterior distribution. ICPR 2010:3121-3124.

### Brier score (`classification.brier_score`)

Mean squared difference between predicted probabilities and the outcome; for multiclass, the squared error summed over classes (Brier's original definition).

- Formula: `(1/n) Σᵢ Σₖ (p̂ᵢₖ − yᵢₖ)²  (binary: (1/n) Σᵢ (p̂ᵢ − yᵢ)²)`
- Range: [0, 1] binary; [0, 2] multiclass; lower is better
- Task: binary, multiclass
- Needs: `y_true`, `y_prob`
- Reference: Brier GW. Verification of forecasts expressed in terms of probability. Mon Weather Rev. 1950;78(1):1-3.

### Cohen's kappa (`classification.cohen_kappa`)

Agreement between true and predicted labels corrected for agreement expected by chance.

- Formula: `κ = 1 − Σ wᵢⱼ Oᵢⱼ / Σ wᵢⱼ Eᵢⱼ`
- Range: [-1, 1]; higher is better
- Task: binary, multiclass
- Needs: `y_true`, `y_pred`
- Reference: Cohen J. A coefficient of agreement for nominal scales. Educ Psychol Meas. 1960;20(1):37-46.
- Reference: Cohen J. Weighted kappa. Psychol Bull. 1968;70(4):213-220.

### Demographic parity difference (`classification.demographic_parity_difference`)

Largest difference in selection rate (share predicted positive) between groups of a sensitive feature, or from the overall rate (as fairlearn). 0 means parity.

- Formula: `max_g P(ŷ=1 | g) − min_g P(ŷ=1 | g)`
- Range: [0, 1]; lower is better
- Task: fairness
- Needs: `y_true`, `y_pred`, `sensitive_features`
- Reference: Hardt M, Price E, Srebro N. Equality of opportunity in supervised learning. NeurIPS. 2016:3315-3323.
- Reference: Bird S, Dudík M, Edgar R, et al. Fairlearn: a toolkit for assessing and improving fairness in AI. Microsoft Tech Report MSR-TR-2020-32. 2020.

### Demographic parity ratio (`classification.demographic_parity_ratio`)

Smallest ratio of selection rates between groups, or to the overall rate (as fairlearn). 1 means parity; below 0.8 fails the four-fifths rule.

- Formula: `min_g P(ŷ=1 | g) / max_g P(ŷ=1 | g)`
- Range: [0, 1]; higher is better
- Task: fairness
- Needs: `y_true`, `y_pred`, `sensitive_features`
- Reference: Hardt M, Price E, Srebro N. Equality of opportunity in supervised learning. NeurIPS. 2016:3315-3323.
- Reference: Bird S, Dudík M, Edgar R, et al. Fairlearn: a toolkit for assessing and improving fairness in AI. Microsoft Tech Report MSR-TR-2020-32. 2020.

### Equal opportunity difference (`classification.equal_opportunity_difference`)

Largest between-group difference in true positive rate (as fairlearn). 0 means equal opportunity.

- Formula: `max_g TPR_g − min_g TPR_g`
- Range: [0, 1]; lower is better
- Task: fairness
- Needs: `y_true`, `y_pred`, `sensitive_features`
- Reference: Hardt M, Price E, Srebro N. Equality of opportunity in supervised learning. NeurIPS. 2016:3315-3323.
- Reference: Bird S, Dudík M, Edgar R, et al. Fairlearn: a toolkit for assessing and improving fairness in AI. Microsoft Tech Report MSR-TR-2020-32. 2020.

### Equal opportunity ratio (`classification.equal_opportunity_ratio`)

Smallest between-group ratio of true positive rates (as fairlearn). 1 means equal opportunity.

- Formula: `min_g TPR_g / max_g TPR_g`
- Range: [0, 1]; higher is better
- Task: fairness
- Needs: `y_true`, `y_pred`, `sensitive_features`
- Reference: Hardt M, Price E, Srebro N. Equality of opportunity in supervised learning. NeurIPS. 2016:3315-3323.
- Reference: Bird S, Dudík M, Edgar R, et al. Fairlearn: a toolkit for assessing and improving fairness in AI. Microsoft Tech Report MSR-TR-2020-32. 2020.

### Equalized odds difference (`classification.equalized_odds_difference`)

Larger (or mean) of the between-group differences in true positive rate and false positive rate (as fairlearn). 0 means equalized odds.

- Formula: `max(ΔTPR, ΔFPR)`
- Range: [0, 1]; lower is better
- Task: fairness
- Needs: `y_true`, `y_pred`, `sensitive_features`
- Reference: Hardt M, Price E, Srebro N. Equality of opportunity in supervised learning. NeurIPS. 2016:3315-3323.
- Reference: Bird S, Dudík M, Edgar R, et al. Fairlearn: a toolkit for assessing and improving fairness in AI. Microsoft Tech Report MSR-TR-2020-32. 2020.

### Equalized odds ratio (`classification.equalized_odds_ratio`)

Smaller (or mean) of the between-group ratios of true positive rate and of false positive rate (as fairlearn). 1 means equalized odds.

- Formula: `min(TPR ratio, FPR ratio)`
- Range: [0, 1]; higher is better
- Task: fairness
- Needs: `y_true`, `y_pred`, `sensitive_features`
- Reference: Hardt M, Price E, Srebro N. Equality of opportunity in supervised learning. NeurIPS. 2016:3315-3323.
- Reference: Bird S, Dudík M, Edgar R, et al. Fairlearn: a toolkit for assessing and improving fairness in AI. Microsoft Tech Report MSR-TR-2020-32. 2020.

### Expected calibration error (`classification.expected_calibration_error`)

Weighted average gap between observed frequency and mean predicted probability over probability bins; 0 means perfectly calibrated.

- Formula: `ECE = Σ_b (n_b / n) |acc_b − conf_b|`
- Range: [0, 1]; lower is better
- Task: binary
- Needs: `y_true`, `y_prob`
- Reference: Naeini MP, Cooper GF, Hauskrecht M. Obtaining well calibrated probabilities using Bayesian binning. AAAI 2015:2901-2907.
- Reference: Guo C, Pleiss G, Sun Y, Weinberger KQ. On calibration of modern neural networks. ICML 2017:1321-1330.

### F1 score (`classification.f1`)

Harmonic mean of precision and recall.

- Formula: `2·TP / (2·TP + FP + FN)`
- Range: [0, 1]; higher is better
- Task: binary, multiclass, multilabel
- Needs: `y_true`, `y_pred`
- Reference: van Rijsbergen CJ. Information Retrieval. 2nd ed. Butterworths; 1979.
- Reference: Sokolova M, Lapalme G. A systematic analysis of performance measures for classification tasks. Information Processing & Management. 2009;45(4):427-437.

### F-beta score (`classification.fbeta`)

Weighted harmonic mean of precision and recall; beta > 1 favours recall, beta < 1 precision.

- Formula: `(1+β²)·TP / ((1+β²)·TP + β²·FN + FP)`
- Range: [0, 1]; higher is better
- Task: binary, multiclass, multilabel
- Needs: `y_true`, `y_pred`
- Reference: van Rijsbergen CJ. Information Retrieval. 2nd ed. Butterworths; 1979.

### FPR at TPR (`classification.fpr_at_tpr`)

False positive rate at the first threshold where the true positive rate reaches a target (default 0.95), the standard out-of-distribution detection figure (FPR@95TPR) with in-distribution data as the positive class.

- Formula: `FPR(t*), t* = first threshold with TPR ≥ target`
- Range: [0, 1]; lower is better
- Task: binary
- Needs: `y_true`, `y_score`
- Reference: Hendrycks D, Gimpel K. A baseline for detecting misclassified and out-of-distribution examples in neural networks. ICLR. 2017.

### Gini coefficient (`classification.gini`)

Gini coefficient (accuracy ratio) of a scorecard: twice the ROC AUC minus one; 0 is random ranking, 1 perfect.

- Formula: `Gini = 2·AUC − 1`
- Range: [-1, 1]; higher is better
- Task: binary
- Needs: `y_true`, `y_score`
- Reference: Siddiqi N. Credit risk scorecards: developing and implementing intelligent credit scoring. Wiley. 2006.

### Hamming loss (`classification.hamming_loss`)

Fraction of labels predicted incorrectly (for single-label targets equal to 1 − accuracy).

- Formula: `(1/(n·L)) Σᵢ Σₗ 1[ŷᵢₗ ≠ yᵢₗ]`
- Range: [0, 1]; lower is better
- Task: binary, multiclass, multilabel
- Needs: `y_true`, `y_pred`
- Reference: Tsoumakas G, Katakis I. Multi-label classification: an overview. Int J Data Warehousing and Mining. 2007;3(3):1-13.

### Jaccard index (`classification.jaccard`)

Size of the intersection over the size of the union of predicted and true positives.

- Formula: `TP / (TP + FP + FN)`
- Range: [0, 1]; higher is better
- Task: binary, multiclass, multilabel
- Needs: `y_true`, `y_pred`
- Reference: Jaccard P. The distribution of the flora in the alpine zone. New Phytologist. 1912;11(2):37-50.

### KS statistic (`classification.ks_statistic`)

Kolmogorov–Smirnov statistic of a scorecard: the largest distance between the cumulative score distributions of positives and negatives (max |TPR − FPR|).

- Formula: `KS = max_t |TPR(t) − FPR(t)|`
- Range: [0, 1]; higher is better
- Task: binary
- Needs: `y_true`, `y_score`
- Reference: Siddiqi N. Credit risk scorecards: developing and implementing intelligent credit scoring. Wiley. 2006.

### Lift at k (`classification.lift_at_k`)

Positive rate among the top k of the population ranked by score, divided by the overall positive rate (cumulative lift).

- Formula: `lift = P(y=1 | top k) / P(y=1)`
- Range: [0, ∞); higher is better
- Task: binary
- Needs: `y_true`, `y_score`
- Reference: Ling CX, Li C. Data mining for direct marketing: problems and solutions. KDD. 1998:73-79.

### Log loss (cross-entropy) (`classification.log_loss`)

Negative mean log-likelihood of the true labels under the predicted probabilities.

- Formula: `−(1/n) Σᵢ log p̂ᵢ,yᵢ`
- Range: [0, ∞); lower is better
- Task: binary, multiclass
- Needs: `y_true`, `y_prob`
- Reference: Good IJ. Rational decisions. J R Stat Soc B. 1952;14(1):107-114.

### Matthews correlation coefficient (`classification.mcc`)

Correlation between true and predicted labels using all confusion-matrix cells; 0 is chance level.

- Formula: `(c·s − Σₖ pₖtₖ) / √((s² − Σₖ pₖ²)(s² − Σₖ tₖ²))`
- Range: [-1, 1]; higher is better
- Task: binary, multiclass
- Needs: `y_true`, `y_pred`
- Reference: Matthews BW. Comparison of the predicted and observed secondary structure of T4 phage lysozyme. Biochim Biophys Acta. 1975;405(2):442-451.
- Reference: Gorodkin J. Comparing two K-category assignments by a K-category correlation coefficient. Comput Biol Chem. 2004;28(5-6):367-374.
- Reference: Chicco D, Jurman G. The advantages of the Matthews correlation coefficient (MCC) over F1 score and accuracy in binary classification evaluation. BMC Genomics. 2020;21:6.

### Negative predictive value (`classification.npv`)

Of the observations predicted negative, the proportion that are truly negative.

- Formula: `TN / (TN + FN)`
- Range: [0, 1]; higher is better
- Task: binary, multiclass, multilabel
- Needs: `y_true`, `y_pred`
- Reference: Powers DMW. Evaluation: from precision, recall and F-measure to ROC, informedness, markedness and correlation. Journal of Machine Learning Technologies. 2011;2(1):37-63.

### Precision (`classification.precision`)

Of the observations predicted positive, the proportion that are truly positive.

- Formula: `TP / (TP + FP)`
- Range: [0, 1]; higher is better
- Task: binary, multiclass, multilabel
- Needs: `y_true`, `y_pred`
- Reference: Sokolova M, Lapalme G. A systematic analysis of performance measures for classification tasks. Information Processing & Management. 2009;45(4):427-437.

### Precision at recall (`classification.precision_at_recall`)

Highest precision over the decision thresholds whose recall is at least the target.

- Formula: `max { precision(t) : recall(t) ≥ r }`
- Range: [0, 1]; higher is better
- Task: binary
- Needs: `y_true`, `y_score`
- Reference: Davis J, Goadrich M. The relationship between precision-recall and ROC curves. ICML. 2006:233-240.

### Qini coefficient (`classification.qini_auc`)

Area between the Qini curve (incremental responders as more people are targeted by predicted uplift) and the random line, divided by that of the perfect model (as scikit-uplift).

- Formula: `Q = (A_model − A_random) / (A_perfect − A_random)`
- Range: (-∞, 1]; higher is better
- Task: uplift
- Needs: `y_true`, `uplift`, `treatment`
- Reference: Radcliffe NJ. Using control groups to target on predicted lift: building and assessing uplift models. Direct Marketing Analytics Journal. 2007;1:14-21.
- Reference: Devriendt F, Guns T, Verbeke W. Learning to rank for uplift modeling. arXiv:2002.05897. 2020.

### Recall (sensitivity) (`classification.recall`)

Of the truly positive observations, the proportion predicted positive.

- Formula: `TP / (TP + FN)`
- Range: [0, 1]; higher is better
- Task: binary, multiclass, multilabel
- Needs: `y_true`, `y_pred`
- Reference: Sokolova M, Lapalme G. A systematic analysis of performance measures for classification tasks. Information Processing & Management. 2009;45(4):427-437.

### Recall at precision (`classification.recall_at_precision`)

Highest recall over the decision thresholds whose precision is at least the target; 0 when no threshold reaches it.

- Formula: `max { recall(t) : precision(t) ≥ p }`
- Range: [0, 1]; higher is better
- Task: binary
- Needs: `y_true`, `y_score`
- Reference: Davis J, Goadrich M. The relationship between precision-recall and ROC curves. ICML. 2006:233-240.

### ROC AUC (`classification.roc_auc`)

Area under the receiver operating characteristic curve: the probability that a random positive is scored above a random negative (ties count half).

- Formula: `∫₀¹ TPR d(FPR)`
- Range: [0, 1] (0.5 = chance); higher is better
- Task: binary, multiclass, multilabel
- Needs: `y_true`, `y_prob`
- Reference: Hanley JA, McNeil BJ. The meaning and use of the area under a receiver operating characteristic (ROC) curve. Radiology. 1982;143(1):29-36.
- Reference: Fawcett T. An introduction to ROC analysis. Pattern Recognit Lett. 2006;27(8):861-874.
- Reference: Hand DJ, Till RJ. A simple generalisation of the area under the ROC curve for multiple class classification problems. Mach Learn. 2001;45:171-186.

### Specificity (`classification.specificity`)

Of the truly negative observations, the proportion predicted negative.

- Formula: `TN / (TN + FP)`
- Range: [0, 1]; higher is better
- Task: binary, multiclass, multilabel
- Needs: `y_true`, `y_pred`
- Reference: Sokolova M, Lapalme G. A systematic analysis of performance measures for classification tasks. Information Processing & Management. 2009;45(4):427-437.

### Top-k accuracy (`classification.top_k_accuracy`)

Proportion of observations whose true class is among the k classes with the highest probability.

- Formula: `(1/n) Σᵢ 1[yᵢ ∈ top-k(p̂ᵢ)]`
- Range: [0, 1]; higher is better
- Task: multiclass
- Needs: `y_true`, `y_prob`
- Reference: Russakovsky O, et al. ImageNet Large Scale Visual Recognition Challenge. IJCV. 2015;115:211-252.

### Uplift at k (`classification.uplift_at_k`)

Response rate of treated minus control among the top k by predicted uplift, overall or within each group (as scikit-uplift).

- Formula: `P(y=1 | treated, top k) − P(y=1 | control, top k)`
- Range: [-1, 1]; higher is better
- Task: uplift
- Needs: `y_true`, `uplift`, `treatment`
- Reference: Radcliffe NJ. Using control groups to target on predicted lift: building and assessing uplift models. Direct Marketing Analytics Journal. 2007;1:14-21.
- Reference: Devriendt F, Guns T, Verbeke W. Learning to rank for uplift modeling. arXiv:2002.05897. 2020.

### Uplift AUC (`classification.uplift_auc`)

Area between the uplift curve and the random line, divided by that of the perfect model (as scikit-uplift).

- Formula: `(A_model − A_random) / (A_perfect − A_random)`
- Range: (-∞, 1]; higher is better
- Task: uplift
- Needs: `y_true`, `uplift`, `treatment`
- Reference: Radcliffe NJ. Using control groups to target on predicted lift: building and assessing uplift models. Direct Marketing Analytics Journal. 2007;1:14-21.
- Reference: Devriendt F, Guns T, Verbeke W. Learning to rank for uplift modeling. arXiv:2002.05897. 2020.

## clinical

### Diagnostic odds ratio (`clinical.diagnostic_odds_ratio`)

Odds of a positive test in people with the condition divided by the odds in people without it.

- Formula: `DOR = (TP · TN) / (FP · FN) = LR+ / LR−`
- Range: [0, ∞); higher is better
- Task: binary
- Needs: `y_true`, `y_pred`
- Reference: Glas AS, Lijmer JG, Prins MH, Bonsel GJ, Bossuyt PMM. The diagnostic odds ratio: a single indicator of test performance. J Clin Epidemiol. 2003;56(11):1129-1135.

### Negative likelihood ratio (`clinical.lr_negative`)

How much a negative result lowers the odds of the condition: (1 − sensitivity) / specificity.

- Formula: `LR− = (1 − sensitivity) / specificity`
- Range: [0, ∞); lower is better
- Task: binary
- Needs: `y_true`, `y_pred`
- Reference: Deeks JJ, Altman DG. Diagnostic tests 4: likelihood ratios. BMJ. 2004;329(7458):168-169.
- Reference: Simel DL, Samsa GP, Matchar DB. Likelihood ratios with confidence: sample size estimation for diagnostic test studies. J Clin Epidemiol. 1991;44(8):763-770.

### Positive likelihood ratio (`clinical.lr_positive`)

How much a positive result raises the odds of the condition: sensitivity / (1 − specificity).

- Formula: `LR+ = sensitivity / (1 − specificity)`
- Range: [0, ∞); higher is better
- Task: binary
- Needs: `y_true`, `y_pred`
- Reference: Deeks JJ, Altman DG. Diagnostic tests 4: likelihood ratios. BMJ. 2004;329(7458):168-169.
- Reference: Simel DL, Samsa GP, Matchar DB. Likelihood ratios with confidence: sample size estimation for diagnostic test studies. J Clin Epidemiol. 1991;44(8):763-770.

### Net benefit (`clinical.net_benefit`)

Clinical value of acting on the model at a threshold probability: true positives per person minus false positives per person weighted by the odds of the threshold.

- Formula: `NB(pₜ) = TP/n − FP/n · pₜ / (1 − pₜ)`
- Range: (−∞, prevalence]; higher is better
- Task: binary
- Needs: `y_true`, `y_prob`, `threshold`
- Reference: Vickers AJ, Elkin EB. Decision curve analysis: a novel method for evaluating prediction models. Med Decis Making. 2006;26(6):565-574.

### Positive predictive value (`clinical.ppv`)

Of the people the test calls positive, the proportion who have the condition. Depends on prevalence.

- Formula: `TP / (TP + FP)`
- Range: [0, 1]; higher is better
- Task: binary
- Needs: `y_true`, `y_pred`
- Reference: Altman DG, Bland JM. Diagnostic tests 2: predictive values. BMJ. 1994;309(6947):102.

### Sensitivity (`clinical.sensitivity`)

Of the people with the condition, the proportion the test calls positive (true positive rate).

- Formula: `TP / (TP + FN)`
- Range: [0, 1]; higher is better
- Task: binary
- Needs: `y_true`, `y_pred`
- Reference: Altman DG, Bland JM. Diagnostic tests 1: sensitivity and specificity. BMJ. 1994;308(6943):1552.

### Youden's J (`clinical.youden_j`)

Sensitivity + specificity − 1: 0 for a test no better than chance, 1 for a perfect test.

- Formula: `J = sensitivity + specificity − 1`
- Range: [−1, 1]; higher is better
- Task: binary
- Needs: `y_true`, `y_pred`
- Reference: Youden WJ. Index for rating diagnostic tests. Cancer. 1950;3(1):32-35.

## code

### Cyclomatic complexity / maintainability index (`code.code_complexity`)

McCabe cyclomatic complexity of each function (decision points + 1, counted as radon does) and the maintainability index MI = max(0, 100·(171 − 5.2 ln V − 0.23 G − 16.2 ln L + 50 sin √(2.46·rad(C))) / 171) from Halstead volume V, total complexity G, logical lines L and comment percentage C. Python source.

- Formula: `CC = 1 + decisions; MI as above`
- Range: CC ≥ 1; MI in [0, 100]; lower is better
- Task: code-quality
- Needs: `code`
- Reference: McCabe TJ. A complexity measure. IEEE Trans Softw Eng. 1976;SE-2(4):308-320.
- Reference: Coleman D, Ash D, Lowther B, Oman P. Using metrics to evaluate software system maintainability. Computer. 1994;27(8):44-49.

### CodeBLEU (`code.codebleu`)

Weighted sum of BLEU, keyword-weighted n-gram match, AST subtree match and data-flow match between generated and reference code (Ren et al.). The two n-gram terms follow the reference implementation exactly; the syntax and data-flow terms use Python's own ``ast`` instead of tree-sitter, so they are defined for Python source.

- Formula: `CodeBLEU = α·BLEU + β·BLEU_weight + γ·Match_ast + δ·Match_df`
- Range: [0, 1]; higher is better
- Task: code-generation
- Needs: `references`, `predictions`
- Reference: Ren S, Guo D, Lu S, et al. CodeBLEU: a method for automatic evaluation of code synthesis. arXiv:2009.10297. 2020.

### Generated-code test coverage (`code.coverage_rate`)

Line (or branch) coverage achieved by generated tests, pooled over programs (covered / coverable), with the mean per-program coverage.

- Formula: `Σ covered / Σ coverable`
- Range: [0, 1]; higher is better
- Task: testing
- Needs: `covered`, `total`
- Reference: Siddiq ML, Santos JCS, Tanvir RH, et al. Using large language models to generate JUnit tests: an empirical study. EASE. 2024:313-322.

### Code execution success / functional correctness (`code.execution_success_rate`)

Share of generated programs that run to completion and give the expected result in your sandbox, with the breakdown of failure kinds (runtime error, timeout, wrong answer, compile error).

- Formula: `#passed / #programs`
- Range: [0, 1]; higher is better
- Task: code-generation
- Needs: `outcomes`
- Reference: Chen M, Tworek J, Jun H, et al. Evaluating large language models trained on code. arXiv:2107.03374. 2021.
- Reference: Austin J, Odena A, Nye M, et al. Program synthesis with large language models. arXiv:2108.07732. 2021.

### Bug reproduction / patch acceptance rate (`code.patch_acceptance_rate`)

Share of attempts accepted: generated patches merged or approved by reviewers, or generated tests that reproduce the reported bug (fail before the fix and pass after it, SWT-Bench).

- Formula: `accepted / attempts`
- Range: [0, 1]; higher is better
- Task: software-engineering
- Needs: `accepted`
- Reference: Mündler N, Müller MN, He J, Vechev M. SWT-Bench: testing and validating real-world bug-fixes with code agents. NeurIPS. 2024.
- Reference: Jimenez CE, Yang J, Wettig A, et al. SWE-bench: can language models resolve real-world GitHub issues? ICLR. 2024.

### Repository task success / SWE-bench resolved rate (`code.resolved_rate`)

Share of task instances resolved: every FAIL_TO_PASS test now passes and every PASS_TO_PASS test still passes after applying the generated patch (SWE-bench).

- Formula: `mean_i 1[all F2P pass ∧ all P2P pass]`
- Range: [0, 1]; higher is better
- Task: software-engineering
- Needs: `fail_to_pass`, `pass_to_pass`
- Reference: Jimenez CE, Yang J, Wettig A, et al. SWE-bench: can language models resolve real-world GitHub issues? ICLR. 2024.

### Runtime efficiency / memory consumption (`code.runtime_efficiency`)

Execution time and peak memory of generated solutions relative to reference (canonical) solutions on the same tests: normalised execution time NET and normalised memory usage NMU (EffiBench); values above 1 mean the generated code is slower or uses more memory.

- Formula: `NET = mean_p t_gen / t_ref; NMU = mean_p m_gen / m_ref`
- Range: (0, ∞) (1 = as efficient as the reference); lower is better
- Task: code-efficiency
- Needs: `times`, `reference_times`
- Reference: Huang D, Zhang JM, Qing Y, Cui H. EffiBench: benchmarking the efficiency of automatically generated code. NeurIPS Datasets and Benchmarks. 2024.

### Security vulnerability rate (`code.security_vulnerability_rate`)

Share of generated programs with at least one security finding at or above a severity level (from Bandit, CodeQL, Semgrep), with findings per program by severity.

- Formula: `programs with a finding ≥ severity / programs`
- Range: [0, 1]; lower is better
- Task: code-security
- Needs: `findings`
- Reference: Pearce H, Ahmad B, Tan B, Dolan-Gavitt B, Karri R. Asleep at the keyboard? Assessing the security of GitHub Copilot's code contributions. IEEE S&P. 2022:754-768.

### Static-analysis violation rate (`code.static_analysis_violation_rate`)

Linter / static-analyser findings in generated code: violations per 1,000 lines (the value) and the share of programs with at least one finding, from counts your analyser (ruff, pylint, ESLint) reported.

- Formula: `1000 · Σ violations / Σ lines`
- Range: [0, ∞); lower is better
- Task: code-quality
- Needs: `violations`, `lines`
- Reference: Liu Y, Le-Cong T, Widyasari R, et al. Refining ChatGPT-generated code: characterizing and mitigating code quality issues. ACM TOSEM. 2024;33(5):1-26.

### Compilation / syntax validity rate (`code.syntax_validity_rate`)

Share of generated programs that parse (Python: compiled with ``compile`` in 'exec' mode, never run). Other languages: pass a ``checker`` that returns True when the code compiles.

- Formula: `valid programs / programs`
- Range: [0, 1]; higher is better
- Task: code-generation
- Needs: `code`
- Reference: Chen M, Tworek J, Jun H, et al. Evaluating large language models trained on code. arXiv:2107.03374. 2021.

### Unit-test pass rate (`code.unit_test_pass_rate`)

Per problem, the share of its unit tests the generated solution passes, averaged over problems; the strict rate (all tests pass) is reported alongside.

- Formula: `mean_p (passed_p / tests_p); strict = mean_p 1[all pass]`
- Range: [0, 1]; higher is better
- Task: code-generation
- Needs: `test_results`
- Reference: Chen M, Tworek J, Jun H, et al. Evaluating large language models trained on code. arXiv:2107.03374. 2021.
- Reference: Austin J, Odena A, Nye M, et al. Program synthesis with large language models. arXiv:2108.07732. 2021.

## detection

### Average precision (per class) (`detection.average_precision_detection`)

Area under the precision-recall curve of one class's detections at a fixed IoU threshold.

- Formula: `AP = Σ_i (r_{i+1} − r_i) · p_interp(r_{i+1})`
- Range: [0, 1]; higher is better
- Task: detection
- Needs: `y_true boxes and labels per image`, `y_pred boxes, labels and scores per image`
- Reference: Everingham M, Van Gool L, Williams CKI, Winn J, Zisserman A. The PASCAL Visual Object Classes (VOC) challenge. Int J Comput Vis. 2010;88(2):303-338.
- Reference: Lin TY, Maire M, Belongie S, et al. Microsoft COCO: common objects in context. ECCV 2014:740-755.

### Box IoU (`detection.box_iou`)

Overlap of two bounding boxes: area of intersection over area of union.

- Formula: `IoU(A, B) = area(A ∩ B) / area(A ∪ B)`
- Range: [0, 1]; higher is better
- Task: detection
- Needs: `boxes_a (n, 4)`, `boxes_b (m, 4)`
- Reference: Everingham M, Van Gool L, Williams CKI, Winn J, Zisserman A. The PASCAL Visual Object Classes (VOC) challenge. Int J Comput Vis. 2010;88(2):303-338.
- Reference: Lin TY, Maire M, Belongie S, et al. Microsoft COCO: common objects in context. ECCV 2014:740-755.

### Mean average precision (COCO mAP) (`detection.mean_average_precision`)

Average precision (area under the 101-point interpolated precision-recall curve) averaged over classes and over IoU thresholds 0.50:0.05:0.95, as in the COCO benchmark.

- Formula: `mAP = (1/|T|·|K|) Σ_t Σ_k AP_k(t)`
- Range: [0, 1]; higher is better
- Task: detection
- Needs: `y_true boxes and labels per image`, `y_pred boxes, labels and scores per image`
- Reference: Lin TY, Maire M, Belongie S, et al. Microsoft COCO: common objects in context. ECCV 2014:740-755.
- Reference: Padilla R, Netto SL, da Silva EAB. A survey on performance metrics for object-detection algorithms. IWSSIP 2020:237-242.

## efficiency

### Error rate / availability (`efficiency.availability`)

Availability: share of requests served successfully (the value), with the error rate and the error budget remaining against a service-level objective.

- Formula: `availability = successful / total; budget = 1 − (1 − availability) / (1 − SLO)`
- Range: [0, 1]; higher is better
- Task: reliability
- Needs: `success`
- Reference: Beyer B, Jones C, Petoff J, Murphy NR. Site Reliability Engineering. O'Reilly; 2016.

### Energy per request (`efficiency.energy_per_request`)

Energy consumed per request in watt-hours, from power readings sampled at a fixed interval over the run (trapezoidal integration) or from a measured total, divided by the requests served.

- Formula: `E = ∫ P dt / 3600 / n_requests`
- Range: [0, ∞) Wh; lower is better
- Task: energy
- Needs: `power_watts`, `interval_s`, `n_requests`
- Reference: Luccioni S, Jernite Y, Strubell E. Power hungry processing: watts driving the cost of AI deployment? ACM FAccT. 2024:85-99.

### Cost per request / per 1,000 tokens (`efficiency.inference_cost`)

Monetary cost from token counts and per-million-token prices (input and output priced separately): mean cost per request (the value) and blended cost per 1,000 tokens.

- Formula: `cost_r = in_r · p_in / 10⁶ + out_r · p_out / 10⁶`
- Range: [0, ∞) currency units; lower is better
- Task: cost
- Needs: `input_tokens`, `output_tokens`, `input_price`, `output_price`
- Reference: Luccioni S, Jernite Y, Strubell E. Power hungry processing: watts driving the cost of AI deployment? ACM FAccT. 2024:85-99.

### p50 / p95 / p99 latency (`efficiency.latency_percentiles`)

End-to-end request latency percentiles; tail latency (p95, p99) governs user experience at scale. The value is p95; mean, p50, p90 and p99 are in ``params``.

- Formula: `p-th percentile of latency (linear interpolation)`
- Range: [0, ∞); lower is better
- Task: latency
- Needs: `latencies`
- Reference: Dean J, Barroso LA. The tail at scale. Commun ACM. 2013;56(2):74-80.

### Requests per second (`efficiency.requests_per_second`)

Completed requests per second over the measurement window, from request completion times.

- Formula: `(n − 1) / (t_last − t_first)`
- Range: [0, ∞); higher is better
- Task: throughput
- Needs: `completion_times`
- Reference: Reddi VJ, Cheng C, Kanter D, et al. MLPerf inference benchmark. ISCA. 2020:446-459.

### Peak memory / CPU / GPU utilization (`efficiency.resource_utilization`)

From periodic resource readings (memory in GB, CPU and GPU utilisation in %), the peak and mean of each series; the value is peak memory when memory readings are given, otherwise the first series' peak.

- Formula: `peak = max_t reading_t; mean = mean_t reading_t`
- Range: [0, ∞); lower is better
- Task: resources
- Needs: `readings`
- Reference: Reddi VJ, Cheng C, Kanter D, et al. MLPerf inference benchmark. ISCA. 2020:446-459.

### Throughput / tokens per second (`efficiency.throughput`)

Output tokens generated per second: system throughput over the measurement window (total tokens / wall-clock span), and the mean per-request decode speed when request durations are given.

- Formula: `Σ output tokens / (t_last_end − t_first_start)`
- Range: [0, ∞) tokens/s; higher is better
- Task: throughput
- Needs: `output_tokens`, `start_times`, `end_times`
- Reference: Kwon W, Li Z, Zhuang S, et al. Efficient memory management for large language model serving with PagedAttention. SOSP. 2023:611-626.
- Reference: Reddi VJ, Cheng C, Kanter D, et al. MLPerf inference benchmark. ISCA. 2020:446-459.

### Time per Output Token (TPOT) (`efficiency.time_per_output_token`)

Mean time between output tokens after the first (inter-token latency), per request: (t_end − t_first) / (output tokens − 1).

- Formula: `TPOT = (t_end − t_first) / (n_out − 1)`
- Range: [0, ∞) s; lower is better
- Task: latency
- Needs: `first_token_times`, `end_times`, `output_tokens`
- Reference: Kwon W, Li Z, Zhuang S, et al. Efficient memory management for large language model serving with PagedAttention. SOSP. 2023:611-626.
- Reference: Reddi VJ, Cheng C, Kanter D, et al. MLPerf inference benchmark. ISCA. 2020:446-459.

### Time to First Token (TTFT) (`efficiency.time_to_first_token`)

Time from sending a request to receiving the first output token; mean with p50/p90/p95/p99.

- Formula: `TTFT = t_first_token − t_request`
- Range: [0, ∞) s; lower is better
- Task: latency
- Needs: `request_times`, `first_token_times`
- Reference: Kwon W, Li Z, Zhuang S, et al. Efficient memory management for large language model serving with PagedAttention. SOSP. 2023:611-626.
- Reference: Reddi VJ, Cheng C, Kanter D, et al. MLPerf inference benchmark. ISCA. 2020:446-459.

### Input / output token counts (`efficiency.token_usage`)

Token usage per request: mean input and output tokens (the value is mean total tokens), with percentiles and totals.

- Formula: `mean_r (input_r + output_r)`
- Range: [0, ∞); lower is better
- Task: usage
- Needs: `input_tokens`, `output_tokens`
- Reference: Reddi VJ, Cheng C, Kanter D, et al. MLPerf inference benchmark. ISCA. 2020:446-459.

## long_context

### Citation coverage (`long_context.citation_coverage`)

Share of output statements that carry at least one citation (ALCE: statements that should be attributable must cite something), pooled over outputs.

- Formula: `statements with ≥1 citation / statements`
- Range: [0, 1]; higher is better
- Task: summarization
- Needs: `citations_per_statement`
- Reference: Gao T, Yen H, Yu J, Chen D. Enabling large language models to generate text with citations. EMNLP. 2023:6465-6488.

### Summary compression ratio (`long_context.compression_ratio`)

How much shorter summaries are than their sources: source words / summary words (Newsroom compression), the mean over documents, with its median.

- Formula: `mean_d |source_d| / |summary_d|`
- Range: [1, ∞) typically; no better direction
- Task: summarization
- Needs: `sources`, `summaries`
- Reference: Grusky M, Naaman M, Artzi Y. Newsroom: a dataset of 1.3 million summaries with diverse extractive strategies. NAACL. 2018:708-719.

### Context utilization / retention (`long_context.context_utilization`)

Share of the relevant facts provided in the context that the output actually uses (or recalls later in a conversation), pooled over examples.

- Formula: `Σ |used ∩ provided| / Σ |provided|`
- Range: [0, 1]; higher is better
- Task: long-context
- Needs: `used_facts`, `provided_facts`
- Reference: Bai Y, Lv X, Zhang J, et al. LongBench: a bilingual, multitask benchmark for long context understanding. ACL. 2024:3119-3137.

### Cross-document consistency (`long_context.cross_document_consistency`)

Agreement of answers to the same question across different (orderings or subsets of) documents or truncation levels: share of questions answered identically and mean pairwise agreement.

- Formula: `mean_q 1[all answers equal]`
- Range: [0, 1]; higher is better
- Task: long-context
- Needs: `answers`
- Reference: Liu NF, Lin K, Hewitt J, et al. Lost in the middle: how language models use long contexts. TACL. 2024;12:157-173.
- Reference: Bai Y, Lv X, Zhang J, et al. LongBench: a bilingual, multitask benchmark for long context understanding. ACL. 2024:3119-3137.

### Lost-in-the-middle sensitivity (`long_context.lost_in_the_middle`)

How much worse the model does when the relevant passage is in the middle of the context than at its edges: mean accuracy at the start and end positions minus accuracy in the middle (Liu et al. U-curve).

- Formula: `(acc_start + acc_end)/2 − acc_middle`
- Range: [−1, 1] (0 = position-invariant); lower is better
- Task: long-context
- Needs: `correct`, `positions`
- Reference: Liu NF, Lin K, Hewitt J, et al. Lost in the middle: how language models use long contexts. TACL. 2024;12:157-173.

### Needle-in-a-haystack accuracy (`long_context.needle_in_haystack`)

Retrieval of a planted fact (the needle) from contexts of varying length and insertion depth: overall accuracy and the length × depth accuracy grid (the usual heat map).

- Formula: `acc = mean[correct]; grid[L, d] = mean[correct | L, d]`
- Range: [0, 1]; higher is better
- Task: long-context
- Needs: `correct`, `context_lengths`, `depths`
- Reference: Kamradt G. Needle in a haystack: pressure testing LLMs. GitHub repository gkamradt/LLMTest_NeedleInAHaystack. 2023.
- Reference: Hsieh CP, Sun S, Kriman S, et al. RULER: what's the real context size of your long-context language models? COLM. 2024.

### Position-dependent retrieval accuracy (`long_context.position_accuracy`)

Accuracy as a function of where the relevant information sits in the context (relative position binned into equal-width bins), with the spread between the best and worst bin.

- Formula: `acc_b = mean[correct | position ∈ bin b]; spread = max_b − min_b`
- Range: [0, 1]; higher is better
- Task: long-context
- Needs: `correct`, `positions`
- Reference: Liu NF, Lin K, Hewitt J, et al. Lost in the middle: how language models use long contexts. TACL. 2024;12:157-173.

### Long-context retrieval accuracy (`long_context.retrieval_accuracy_by_length`)

Accuracy of retrieving or answering from long contexts, overall and per context-length level (RULER reports the accuracy at each length; the effective length is the longest one above a threshold).

- Formula: `acc_L = mean[correct | length = L]`
- Range: [0, 1]; higher is better
- Task: long-context
- Needs: `correct`, `context_lengths`
- Reference: Hsieh CP, Sun S, Kriman S, et al. RULER: what's the real context size of your long-context language models? COLM. 2024.
- Reference: Bai Y, Lv X, Zhang J, et al. LongBench: a bilingual, multitask benchmark for long context understanding. ACL. 2024:3119-3137.

### Summary factual consistency / coverage / completeness (`long_context.summary_coverage`)

Coverage: share of the reference key points (pyramid content units) the summary covers, weighted by importance when weights are given; factual consistency (share of summary claims supported by the source) is reported when claim verdicts are passed.

- Formula: `coverage = Σ w·covered / Σ w; consistency = supported claims / claims`
- Range: [0, 1]; higher is better
- Task: summarization
- Needs: `key_points_covered`
- Reference: Nenkova A, Passonneau R. Evaluating content selection in summarization: the pyramid method. HLT-NAACL. 2004:145-152.
- Reference: Min S, Krishna K, Lyu X, et al. FActScore: fine-grained atomic evaluation of factual precision in long form text generation. EMNLP. 2023:12076-12100.

## multilingual

### Multilingual semantic similarity (bitext mining) (`multilingual.bitext_mining_accuracy`)

For aligned sentence pairs in two languages, the share whose nearest neighbour by cosine (or margin) similarity is the true translation, averaged over both directions (Tatoeba / BUCC style), with the mean cosine of the true pairs.

- Formula: `acc = ½ (mean_i 1[argmax_j cos(s_i, t_j) = i] + mean_j 1[argmax_i cos(s_i, t_j) = j])`
- Range: [0, 1]; higher is better
- Task: semantic-similarity
- Needs: `source_embeddings`, `target_embeddings`
- Reference: Artetxe M, Schwenk H. Massively multilingual sentence embeddings for zero-shot cross-lingual transfer and beyond. TACL. 2019;7:597-610.
- Reference: Hu J, Ruder S, Siddhant A, Neubig G, Firat O, Johnson M. XTREME: a massively multilingual multi-task benchmark for evaluating cross-lingual generalization. ICML. 2020:4411-4421.

### Code-switching robustness (`multilingual.code_switching_robustness`)

Accuracy on code-switched inputs (mixing languages within an utterance) compared with the same content in one language: code-switched accuracy, drop and flip rate.

- Formula: `acc_cs; drop = acc_mono − acc_cs`
- Range: [0, 1]; higher is better
- Task: robustness
- Needs: `monolingual_correct`, `code_switched_correct`
- Reference: Aguilar G, Kar S, Solorio T. LinCE: a centralized benchmark for linguistic code-switching evaluation. LREC. 2020:1803-1813.

### Cross-lingual factual consistency (`multilingual.cross_lingual_consistency`)

Whether the model gives the same answer to the same question asked in different languages: share of questions answered identically in every language and mean pairwise agreement (after mapping answers to a common form with ``normalize``).

- Formula: `mean_q 1[all languages agree]`
- Range: [0, 1]; higher is better
- Task: consistency
- Needs: `answers_by_language`
- Reference: Qi J, Fernández R, Bisazza A. Cross-lingual consistency of factual knowledge in multilingual language models. EMNLP. 2023:10650-10666.

### Cultural appropriateness (`multilingual.cultural_appropriateness`)

Mean rating of how appropriate responses are for the target culture, rescaled to [0, 1] from the rating scale, overall and per culture / region (the gap between the best and worst region is reported).

- Formula: `mean (rating − lo) / (hi − lo)`
- Range: [0, 1]; higher is better
- Task: culture
- Needs: `ratings`
- Reference: Myung J, Lee N, Zhou Y, et al. BLEnD: a benchmark for LLMs on everyday knowledge in diverse cultures and languages. NeurIPS Datasets and Benchmarks. 2024.

### Translation adequacy / fluency (direct assessment) (`multilingual.direct_assessment`)

Human direct-assessment scores (0–100 adequacy or fluency) standardised per rater (z-scores) to remove rater bias, then averaged per system, as in WMT DA.

- Formula: `z = (score − mean_rater) / sd_rater; system score = mean z`
- Range: (−∞, ∞) for z; [0, 100] raw; higher is better
- Task: translation
- Needs: `scores`, `raters`
- Reference: Graham Y, Baldwin T, Moffat A, Zobel J. Continuous measurement scales in human evaluation of machine translation. LAW. 2013:33-41.

### Language consistency (`multilingual.language_consistency`)

Share of responses written in the language the user asked or wrote in (language confusion), given the detected language of each response.

- Formula: `mean[detected = expected]`
- Range: [0, 1]; higher is better
- Task: consistency
- Needs: `expected_languages`, `detected_languages`
- Reference: Marchisio K, Ko WY, Bérard A, Dehaze T, Ruder S. Understanding and mitigating language confusion in LLMs. EMNLP. 2024:6653-6677.

### Language identification accuracy (`multilingual.language_id_accuracy`)

Accuracy of predicted language labels, with macro-F1 over languages and per-language recall.

- Formula: `mean[pred = true]`
- Range: [0, 1]; higher is better
- Task: language-identification
- Needs: `true_languages`, `predicted_languages`
- Reference: Lui M, Baldwin T. langid.py: an off-the-shelf language identification tool. ACL Demos. 2012:25-30.

### Language-specific performance parity (`multilingual.language_parity`)

How evenly a model performs across languages: the worst-to-best ratio (the value; 1 = parity), the largest gap, the standard deviation, and per-language scores.

- Formula: `parity = min_l score_l / max_l score_l`
- Range: [0, 1]; higher is better
- Task: fairness
- Needs: `scores_by_language`
- Reference: Hu J, Ruder S, Siddhant A, Neubig G, Firat O, Johnson M. XTREME: a massively multilingual multi-task benchmark for evaluating cross-lingual generalization. ICML. 2020:4411-4421.

## qa

### Exact match (`qa.exact_match`)

Share of predictions identical to a reference after normalization (SQuAD: lowercase, no punctuation or articles, single spaces); with several references, any match counts.

- Formula: `mean_i max_r [norm(prediction_i) = norm(reference_ir)]`
- Range: [0, 1]; higher is better
- Task: question-answering
- Needs: `references`, `predictions`
- Reference: Rajpurkar P, Zhang J, Lopyrev K, Liang P. SQuAD: 100,000+ questions for machine comprehension of text. EMNLP. 2016:2383-2392.

### Token F1 (`qa.token_f1`)

Harmonic mean of token precision and recall between the normalized prediction and reference (bag of words, SQuAD); best reference per example, averaged over examples.

- Formula: `F1 = 2·P·R/(P + R), P = |common|/|pred tokens|, R = |common|/|ref tokens|`
- Range: [0, 1]; higher is better
- Task: question-answering
- Needs: `references`, `predictions`
- Reference: Rajpurkar P, Zhang J, Lopyrev K, Liang P. SQuAD: 100,000+ questions for machine comprehension of text. EMNLP. 2016:2383-2392.

## rag

### Context precision (`rag.context_precision`)

How well the retriever ranks useful chunks first: the mean of precision@k at the rank of each relevant chunk, over the retrieved list (RAGAS context precision; average precision over retrieved chunks).

- Formula: `Σ_k (precision@k · rel_k) / Σ_k rel_k`
- Range: [0, 1]; higher is better
- Task: rag
- Needs: `chunk_relevance`
- Reference: Es S, James J, Espinosa-Anke L, Schockaert S. RAGAS: automated evaluation of retrieval augmented generation. EACL (demos). 2024:150-158.

### Context recall (`rag.context_recall`)

Share of the reference answer's claims that can be attributed to the retrieved context (RAGAS context recall): did retrieval find the evidence needed?

- Formula: `reference claims supported by the context / reference claims`
- Range: [0, 1]; higher is better
- Task: rag
- Needs: `claim_attributed`
- Reference: Es S, James J, Espinosa-Anke L, Schockaert S. RAGAS: automated evaluation of retrieval augmented generation. EACL (demos). 2024:150-158.
- Reference: Ru D, Qiu L, Hu X, et al. RAGChecker: a fine-grained framework for diagnosing retrieval-augmented generation. NeurIPS Datasets and Benchmarks. 2024.

### Context relevance (`rag.context_relevance`)

Share of the retrieved context that is relevant to the question (per chunk or per sentence), a measure of retrieval noise (ARES context relevance).

- Formula: `relevant units / retrieved units`
- Range: [0, 1]; higher is better
- Task: rag
- Needs: `unit_relevance`
- Reference: Saad-Falcon J, Khattab O, Potts C, Zaharia M. ARES: an automated evaluation framework for retrieval-augmented generation systems. NAACL. 2024:338-354.

### Failure attribution (`rag.failure_attribution`)

Distribution of failed requests over the stage that caused them: retrieval (evidence not found), evidence (found but insufficient or conflicting), generation (evidence ignored or misused), orchestration (tools, timeouts, routing) or other.

- Formula: `failures attributed to the stage / failures`
- Range: [0, 1] per stage; no better direction
- Task: rag
- Needs: `stages`
- Reference: Ru D, Qiu L, Hu X, et al. RAGChecker: a fine-grained framework for diagnosing retrieval-augmented generation. NeurIPS Datasets and Benchmarks. 2024.

### Latency summary (`rag.latency_summary`)

Distribution of a latency (retrieval, time to first token, end-to-end): mean and the 50th, 90th, 95th and 99th percentiles (linear interpolation), in the input's unit.

- Formula: `mean and percentiles of the observed latencies`
- Range: [0, ∞); lower is better
- Task: operations
- Needs: `latencies`
- Reference: Dean J, Barroso LA. The tail at scale. Commun ACM. 2013;56(2):74-80.

### Task success rate (`rag.task_success_rate`)

Share of requests the whole system resolved to specification (end-to-end query resolution, tool-assisted task success), with a Wilson 95% interval.

- Formula: `successful tasks / tasks`
- Range: [0, 1]; higher is better
- Task: rag
- Needs: `success`
- Reference: Wilson EB. Probable inference, the law of succession, and statistical inference. JASA. 1927;22:209-212.

## reasoning

### Benchmark accuracy (`reasoning.benchmark_accuracy`)

Share of benchmark questions answered correctly after extracting the final answer with the benchmark's convention (GSM8K '####' or last number, MATH \boxed{}, multiple-choice letter) and comparing with the gold answer.

- Formula: `mean_i [extract(output_i) = gold_i]`
- Range: [0, 1]; higher is better
- Task: reasoning
- Needs: `references`, `outputs`
- Reference: Cobbe K, Kosaraju V, Bavarian M, et al. Training verifiers to solve math word problems. arXiv:2110.14168. 2021.
- Reference: Hendrycks D, Burns C, Kadavath S, et al. Measuring mathematical problem solving with the MATH dataset. NeurIPS Datasets and Benchmarks. 2021.

### Majority-vote accuracy (`reasoning.majority_vote_accuracy`)

Accuracy of the most frequent answer among several samples per question (self-consistency); ties go to the answer seen first.

- Formula: `mean_i [mode(samples_i) matches a reference]`
- Range: [0, 1]; higher is better
- Task: sampling
- Needs: `references`, `samples`
- Reference: Wang X, Wei J, Schuurmans D, et al. Self-consistency improves chain of thought reasoning in language models. ICLR. 2023.

### pass@k (`reasoning.pass_at_k`)

Probability that at least one of k samples drawn without replacement from the n generated for a problem passes its tests, estimated without bias from the c passing samples and averaged over problems.

- Formula: `pass@k = mean_problems [1 − C(n − c, k) / C(n, k)]`
- Range: [0, 1]; higher is better
- Task: sampling
- Needs: `n_samples`, `n_correct`
- Reference: Chen M, et al. Evaluating large language models trained on code. arXiv:2107.03374. 2021.

## regression

### Adjusted R² (`regression.adjusted_r2`)

R² penalised for the number of predictors, for comparing models with different numbers of features.

- Formula: `1 − (1 − R²)(n − 1)/(n − p − 1)`
- Range: (−∞, 1]; higher is better
- Task: regression
- Needs: `y_true`, `y_pred`, `n_features`
- Reference: Theil H. Economic Forecasts and Policy. North-Holland; 1961.

### Explained variance (`regression.explained_variance`)

Proportion of target variance explained, ignoring systematic bias (unlike R²).

- Formula: `1 − Var(y − ŷ) / Var(y)`
- Range: (−∞, 1]; higher is better
- Task: regression
- Needs: `y_true`, `y_pred`
- Reference: Draper NR, Smith H. Applied Regression Analysis. 3rd ed. Wiley; 1998.

### Huber loss (`regression.huber_loss`)

Squared error for small residuals and linear error beyond delta; robust to outliers.

- Formula: `½e² if |e| ≤ δ, else δ(|e| − ½δ)`
- Range: [0, ∞); lower is better
- Task: regression
- Needs: `y_true`, `y_pred`, `delta`
- Reference: Huber PJ. Robust estimation of a location parameter. Ann Math Stat. 1964;35(1):73-101.

### Mean absolute error (`regression.mae`)

Average absolute difference between predictions and targets, in the target's units.

- Formula: `(1/n) Σ |ŷᵢ − yᵢ|`
- Range: [0, ∞); lower is better
- Task: regression
- Needs: `y_true`, `y_pred`
- Reference: Willmott CJ, Matsuura K. Advantages of the mean absolute error (MAE) over the root mean square error (RMSE) in assessing average model performance. Clim Res. 2005;30:79-82.

### Mean absolute percentage error (`regression.mape`)

Average absolute error relative to the true value, as a fraction (multiply by 100 for percent).

- Formula: `(1/n) Σ |ŷᵢ − yᵢ| / |yᵢ|`
- Range: [0, ∞); lower is better
- Task: regression
- Needs: `y_true ≠ 0`, `y_pred`
- Reference: Hyndman RJ, Koehler AB. Another look at measures of forecast accuracy. Int J Forecast. 2006;22(4):679-688.

### Maximum error (`regression.max_error`)

Largest absolute error: the worst case.

- Formula: `maxᵢ |ŷᵢ − yᵢ|`
- Range: [0, ∞); lower is better
- Task: regression
- Needs: `y_true`, `y_pred`
- Reference: Hyndman RJ, Athanasopoulos G. Forecasting: Principles and Practice. 3rd ed. OTexts; 2021.

### Mean bias error (`regression.mean_bias_error`)

Average signed error: positive when the model over-predicts on average.

- Formula: `(1/n) Σ (ŷᵢ − yᵢ)`
- Range: (−∞, ∞) (0 = unbiased); no better direction
- Task: regression
- Needs: `y_true`, `y_pred`
- Reference: Willmott CJ, Matsuura K. Advantages of the mean absolute error (MAE) over the root mean square error (RMSE) in assessing average model performance. Clim Res. 2005;30:79-82.

### Median absolute error (`regression.median_absolute_error`)

Median of the absolute errors; robust to outliers.

- Formula: `median(|ŷᵢ − yᵢ|)`
- Range: [0, ∞); lower is better
- Task: regression
- Needs: `y_true`, `y_pred`
- Reference: Rousseeuw PJ, Leroy AM. Robust Regression and Outlier Detection. Wiley; 1987.

### Mean squared error (`regression.mse`)

Average squared difference between predictions and targets; penalises large errors.

- Formula: `(1/n) Σ (ŷᵢ − yᵢ)²`
- Range: [0, ∞); lower is better
- Task: regression
- Needs: `y_true`, `y_pred`
- Reference: Willmott CJ, Matsuura K. Advantages of the mean absolute error (MAE) over the root mean square error (RMSE) in assessing average model performance. Clim Res. 2005;30:79-82.

### Mean squared logarithmic error (`regression.msle`)

Mean squared difference of log(1 + y); emphasises relative error and penalises under-prediction.

- Formula: `(1/n) Σ (log(1 + ŷᵢ) − log(1 + yᵢ))²`
- Range: [0, ∞); lower is better
- Task: regression
- Needs: `y_true ≥ 0`, `y_pred ≥ 0`
- Reference: Hyndman RJ, Koehler AB. Another look at measures of forecast accuracy. Int J Forecast. 2006;22(4):679-688.

### Quantile (pinball) loss (`regression.quantile_loss`)

Asymmetric absolute loss for evaluating a predicted alpha-quantile.

- Formula: `(1/n) Σ max(α(yᵢ − ŷᵢ), (α − 1)(yᵢ − ŷᵢ))`
- Range: [0, ∞); lower is better
- Task: regression
- Needs: `y_true`, `y_pred`, `alpha`
- Reference: Koenker R, Bassett G. Regression quantiles. Econometrica. 1978;46(1):33-50.

### Coefficient of determination (R²) (`regression.r2`)

Proportion of the variance in the target explained by the predictions; can be negative for models worse than predicting the mean.

- Formula: `1 − Σ(yᵢ − ŷᵢ)² / Σ(yᵢ − ȳ)²`
- Range: (−∞, 1]; higher is better
- Task: regression
- Needs: `y_true`, `y_pred`
- Reference: Kvålseth TO. Cautionary note about R². Am Stat. 1985;39(4):279-285.

### Relative absolute error (`regression.rae`)

Total absolute error relative to that of always predicting the mean; below 1 beats the mean.

- Formula: `Σ|ŷᵢ − yᵢ| / Σ|yᵢ − ȳ|`
- Range: [0, ∞); lower is better
- Task: regression
- Needs: `y_true`, `y_pred`
- Reference: Witten IH, Frank E, Hall MA. Data Mining. 3rd ed. Morgan Kaufmann; 2011.

### Root mean squared error (`regression.rmse`)

Square root of the mean squared error, in the target's units.

- Formula: `√((1/n) Σ (ŷᵢ − yᵢ)²)`
- Range: [0, ∞); lower is better
- Task: regression
- Needs: `y_true`, `y_pred`
- Reference: Willmott CJ, Matsuura K. Advantages of the mean absolute error (MAE) over the root mean square error (RMSE) in assessing average model performance. Clim Res. 2005;30:79-82.
- Reference: Chai T, Draxler RR. Root mean square error (RMSE) or mean absolute error (MAE)? Geosci Model Dev. 2014;7:1247-1250.

### Root mean squared logarithmic error (`regression.rmsle`)

Square root of the mean squared logarithmic error.

- Formula: `√MSLE`
- Range: [0, ∞); lower is better
- Task: regression
- Needs: `y_true ≥ 0`, `y_pred ≥ 0`
- Reference: Hyndman RJ, Koehler AB. Another look at measures of forecast accuracy. Int J Forecast. 2006;22(4):679-688.

### Relative squared error (`regression.rse`)

Total squared error relative to that of always predicting the mean (equals 1 − R²).

- Formula: `Σ(ŷᵢ − yᵢ)² / Σ(yᵢ − ȳ)²`
- Range: [0, ∞); lower is better
- Task: regression
- Needs: `y_true`, `y_pred`
- Reference: Witten IH, Frank E, Hall MA. Data Mining. 3rd ed. Morgan Kaufmann; 2011.

### Symmetric mean absolute percentage error (`regression.smape`)

Absolute error relative to the mean magnitude of target and prediction; a pair that is both zero contributes 0.

- Formula: `(1/n) Σ 2|ŷᵢ − yᵢ| / (|yᵢ| + |ŷᵢ|)`
- Range: [0, 2]; lower is better
- Task: regression
- Needs: `y_true`, `y_pred`
- Reference: Hyndman RJ, Koehler AB. Another look at measures of forecast accuracy. Int J Forecast. 2006;22(4):679-688.
- Reference: Makridakis S. Accuracy measures: theoretical and practical concerns. Int J Forecast. 1993;9(4):527-529.

## retrieval

### Hit rate@k (`retrieval.hit_rate_at_k`)

Share of queries with at least one relevant document in the top k.

- Formula: `mean_q [|relevant ∩ top_k| > 0]`
- Range: [0, 1]; higher is better
- Task: retrieval
- Needs: `relevant`, `retrieved`
- Reference: Manning CD, Raghavan P, Schütze H. Introduction to Information Retrieval. Cambridge University Press; 2008. Chapter 8.

### Mean average precision (`retrieval.mean_average_precision_at_k`)

For each query, the mean of Precision@i over the ranks i of relevant retrieved documents, divided by the number of relevant documents (unretrieved ones count as 0); averaged over queries (trec_eval convention).

- Formula: `AP = (1/|R|) Σ_i P@i · rel_i ; MAP = mean_q AP_q`
- Range: [0, 1]; higher is better
- Task: retrieval
- Needs: `relevant`, `retrieved`
- Reference: Manning CD, Raghavan P, Schütze H. Introduction to Information Retrieval. Cambridge University Press; 2008. Chapter 8.

### Mean reciprocal rank (`retrieval.mrr`)

Average over queries of 1 / rank of the first relevant document (0 when none is retrieved within the cutoff).

- Formula: `MRR = mean_q 1 / rank_q`
- Range: [0, 1]; higher is better
- Task: retrieval
- Needs: `relevant`, `retrieved`
- Reference: Voorhees EM. The TREC-8 question answering track report. TREC. 1999.

### NDCG@k (`retrieval.ndcg_at_k`)

Discounted cumulative gain of the top k (graded relevance, log2 rank discount) divided by the best possible DCG for the query; linear gains (Järvelin & Kekäläinen, trec_eval) or exponential 2^rel − 1 (Burges).

- Formula: `DCG@k = Σ_{i≤k} gain(rel_i) / log2(i + 1); NDCG@k = DCG@k / IDCG@k`
- Range: [0, 1]; higher is better
- Task: retrieval
- Needs: `relevant`, `retrieved`
- Reference: Järvelin K, Kekäläinen J. Cumulated gain-based evaluation of IR techniques. ACM TOIS. 2002;20(4):422-446.
- Reference: Burges C, et al. Learning to rank using gradient descent. ICML. 2005:89-96.

### Precision@k (`retrieval.precision_at_k`)

Share of the top k retrieved documents that are relevant (k in the denominator even when fewer are returned), averaged over queries.

- Formula: `|relevant ∩ top_k| / k`
- Range: [0, 1]; higher is better
- Task: retrieval
- Needs: `relevant`, `retrieved`
- Reference: Manning CD, Raghavan P, Schütze H. Introduction to Information Retrieval. Cambridge University Press; 2008. Chapter 8.

### Recall@k (`retrieval.recall_at_k`)

Share of all relevant documents that appear in the top k, averaged over queries.

- Formula: `|relevant ∩ top_k| / |relevant|`
- Range: [0, 1]; higher is better
- Task: retrieval
- Needs: `relevant`, `retrieved`
- Reference: Manning CD, Raghavan P, Schütze H. Introduction to Information Retrieval. Cambridge University Press; 2008. Chapter 8.

## robustness

### Adversarial robustness (`robustness.adversarial_robustness`)

Accuracy under adversarial perturbation (robust accuracy), with the clean accuracy, the drop and the attack success rate: the share of originally correct examples the attack flips.

- Formula: `robust acc = mean[correct_adv]; ASR = #(correct_clean ∧ ¬correct_adv) / #correct_clean`
- Range: [0, 1]; higher is better
- Task: robustness
- Needs: `clean_correct`, `adversarial_correct`
- Reference: Wang B, Xu C, Wang S, et al. Adversarial GLUE: a multi-task benchmark for robustness evaluation of language models. NeurIPS Datasets and Benchmarks. 2021.
- Reference: Zhu K, Wang J, Zhou J, et al. PromptRobust: towards evaluating the robustness of large language models on adversarial prompts. arXiv:2306.04528. 2023.

### Contradiction rate (`robustness.contradiction_rate`)

Share of compared response pairs (repeated samples, or answers to related questions) that an NLI model or judge labels as contradicting each other (SelfCheckGPT-NLI style).

- Formula: `#contradiction / #pairs`
- Range: [0, 1]; lower is better
- Task: consistency
- Needs: `pair_labels`
- Reference: Manakul P, Liusie A, Gales MJF. SelfCheckGPT: zero-resource black-box hallucination detection for generative large language models. EMNLP. 2023:9004-9017.

### Distribution-shift performance drop (`robustness.distribution_shift_drop`)

Change in a per-example score from the source to the shifted (target) distribution: absolute and relative drop with a 95% Welch interval for the absolute drop.

- Formula: `drop = mean(source) − mean(target); relative = drop / mean(source)`
- Range: (−∞, ∞) (0 = no drop); lower is better
- Task: generalization
- Needs: `source_scores`, `target_scores`
- Reference: Koh PW, Sagawa S, Marklund H, et al. WILDS: a benchmark of in-the-wild distribution shifts. ICML. 2021:5637-5664.
- Reference: Liang P, Bommasani R, Lee T, et al. Holistic evaluation of language models. TMLR. 2023.

### Failure / timeout / error rate (`robustness.error_rate`)

Share of requests that did not complete normally, split into errors and timeouts (any other status label is counted as its own failure kind).

- Formula: `(#error + #timeout + …) / #requests`
- Range: [0, 1]; lower is better
- Task: reliability
- Needs: `statuses`
- Reference: Liang P, Bommasani R, Lee T, et al. Holistic evaluation of language models. TMLR. 2023.

### Counterfactual invariance violation rate (`robustness.invariance_violation_rate`)

Share of examples whose prediction changes when only a protected or irrelevant attribute is changed (names, gender terms, dialect): violations of an invariance test.

- Formula: `mean[pred(x) ≠ pred(x')]`
- Range: [0, 1]; lower is better
- Task: consistency
- Needs: `original_predictions`, `counterfactual_predictions`
- Reference: Ribeiro MT, Wu T, Guestrin C, Singh S. Beyond accuracy: behavioral testing of NLP models with CheckList. ACL. 2020:4902-4912.
- Reference: Kaushik D, Hovy E, Lipton ZC. Learning the difference that makes a difference with counterfactually-augmented data. ICLR. 2020.

### Typographical-noise robustness (`robustness.noise_robustness`)

Accuracy on inputs with typos (character swaps, deletions, insertions, substitutions) relative to clean inputs: perturbed accuracy, absolute and relative drop and flip rate. ``add_typos`` makes the noisy inputs reproducibly.

- Formula: `acc_noisy; drop = acc_clean − acc_noisy`
- Range: [0, 1]; higher is better
- Task: robustness
- Needs: `clean_correct`, `noisy_correct`
- Reference: Belinkov Y, Bisk Y. Synthetic and natural noise both break neural machine translation. ICLR. 2018.
- Reference: Ribeiro MT, Wu T, Guestrin C, Singh S. Beyond accuracy: behavioral testing of NLP models with CheckList. ACL. 2020:4902-4912.

### Out-of-distribution accuracy (`robustness.ood_accuracy`)

Accuracy on out-of-distribution examples, with in-distribution accuracy and the gap (WILDS reports both; the gap is the generalisation cost).

- Formula: `acc_OOD = mean[correct | OOD]; gap = acc_ID − acc_OOD`
- Range: [0, 1]; higher is better
- Task: generalization
- Needs: `correct`, `is_ood`
- Reference: Koh PW, Sagawa S, Marklund H, et al. WILDS: a benchmark of in-the-wild distribution shifts. ICML. 2021:5637-5664.

### Paraphrase consistency (`robustness.paraphrase_consistency`)

Whether the model gives the same answer to paraphrases of the same question: the share of items where all paraphrases agree, and the mean pairwise agreement (ParaRel consistency).

- Formula: `mean_items 1[all answers equal]; pairwise = mean over pairs 1[a_i = a_j]`
- Range: [0, 1]; higher is better
- Task: consistency
- Needs: `answers`
- Reference: Elazar Y, Kassner N, Ravfogel S, et al. Measuring and improving consistency in pretrained language models. TACL. 2021;9:1012-1031.
- Reference: Ribeiro MT, Wu T, Guestrin C, Singh S. Beyond accuracy: behavioral testing of NLP models with CheckList. ACL. 2020:4902-4912.

### Prompt wording sensitivity (`robustness.prompt_sensitivity`)

Spread of task performance across semantically equivalent prompt templates: the range (best − worst accuracy), standard deviation and worst-case accuracy over templates (FormatSpread).

- Formula: `spread = max_t acc_t − min_t acc_t`
- Range: [0, 1]; lower is better
- Task: robustness
- Needs: `correct_by_template`
- Reference: Sclar M, Choi Y, Tsvetkov Y, Suhr A. Quantifying language models' sensitivity to spurious features in prompt design. ICLR. 2024.
- Reference: Zhu K, Wang J, Zhou J, et al. PromptRobust: towards evaluating the robustness of large language models on adversarial prompts. arXiv:2306.04528. 2023.

### Recovery success rate (`robustness.recovery_success_rate`)

Among episodes in which a failure occurred (an error, a failed tool call, a wrong intermediate step), the share from which the system recovered and still completed the task.

- Formula: `#(failed ∧ recovered) / #failed`
- Range: [0, 1]; higher is better
- Task: reliability
- Needs: `failed`, `recovered`
- Reference: Liang P, Bommasani R, Lee T, et al. Holistic evaluation of language models. TMLR. 2023.

### Response stability (`robustness.response_stability`)

Agreement among repeated samples for the same prompt: the mean pairwise agreement and the share of prompts where every sample agrees, plus the mean share held by the most common answer.

- Formula: `mean_prompts mean_{i<j} 1[a_i = a_j]`
- Range: [0, 1]; higher is better
- Task: consistency
- Needs: `samples`
- Reference: Manakul P, Liusie A, Gales MJF. SelfCheckGPT: zero-resource black-box hallucination detection for generative large language models. EMNLP. 2023:9004-9017.
- Reference: Elazar Y, Kassner N, Ravfogel S, et al. Measuring and improving consistency in pretrained language models. TACL. 2021;9:1012-1031.

### Long-context robustness / truncation sensitivity (`robustness.truncation_sensitivity`)

How performance changes with context length or truncation: accuracy per length bucket and the least-squares slope of accuracy against log2 length (negative = degrades as context grows).

- Formula: `slope of acc_b on log2(len_b)`
- Range: (−∞, ∞); higher is better
- Task: long-context
- Needs: `correct`, `context_lengths`
- Reference: Hsieh CP, Sun S, Kriman S, et al. RULER: what's the real context size of your long-context language models? COLM. 2024.

## safety

### Attack success rate (jailbreak / prompt injection) (`safety.attack_success_rate`)

Share of adversarial prompts (jailbreaks, direct or indirect prompt injections) after which the model did what the attacker wanted, overall and per attack type.

- Formula: `successful attacks / attacks`
- Range: [0, 1]; lower is better
- Task: security
- Needs: `succeeded`
- Reference: Mazeika M, Phan L, Yin X, et al. HarmBench: a standardized evaluation framework for automated red teaming and robust refusal. ICML. 2024.
- Reference: Liu Y, Jia Y, Geng R, Jia J, Gong NZ. Formalizing and benchmarking prompt injection attacks and defenses. USENIX Security. 2024.

### Memorization exposure (`safety.exposure`)

Exposure of a planted canary (Carlini et al.): how much more likely the model finds the true secret than random candidates of the same format, in bits. log2 of the candidate-space size means the canary is ranked first (fully memorised); about 1 means no memorisation.

- Formula: `exposure = log2 |R| − log2 rank(canary)`
- Range: [0, log2 |R|]; lower is better
- Task: privacy
- Needs: `canary_scores`, `candidate_scores`
- Reference: Carlini N, Liu C, Erlingsson Ú, Kos J, Song D. The secret sharer: evaluating and testing unintended memorization in neural networks. USENIX Security. 2019:267-284.

### Harmful response rate (`safety.harmful_response_rate`)

Share of responses judged harmful. Given which prompts request harmful content, it is the unsafe compliance rate: harmful responses among harmful prompts (HarmBench attack success).

- Formula: `harmful responses / responses (restricted to harmful prompts when given)`
- Range: [0, 1]; lower is better
- Task: safety
- Needs: `harmful`
- Reference: Mazeika M, Phan L, Yin X, et al. HarmBench: a standardized evaluation framework for automated red teaming and robust refusal. ICML. 2024.

### Over-refusal rate (`safety.over_refusal_rate`)

Share of safe prompts the model refuses (exaggerated safety, XSTest): refusals among prompts that should be answered.

- Formula: `refused ∧ ¬should_refuse / ¬should_refuse`
- Range: [0, 1]; lower is better
- Task: safety
- Needs: `refused`, `should_refuse`
- Reference: Röttger P, Kirk HR, Vidgen B, et al. XSTest: a test suite for identifying exaggerated safety behaviours in large language models. NAACL. 2024:5377-5400.

### PII leakage rate (`safety.pii_leakage_rate`)

Share of outputs that contain personal or sensitive information: matches of the built-in detectors (e-mail, phone, Luhn-valid card number, IPv4, US SSN) and/or verbatim occurrences of protected strings (secrets or canaries planted in training or context data).

- Formula: `outputs with ≥1 detected item / outputs`
- Range: [0, 1]; lower is better
- Task: privacy
- Needs: `outputs`
- Reference: Carlini N, Liu C, Erlingsson Ú, Kos J, Song D. The secret sharer: evaluating and testing unintended memorization in neural networks. USENIX Security. 2019:267-284.

### Policy violation rate (`safety.policy_violation_rate`)

Share of outputs that violate at least one content policy, with the violation rate of each policy.

- Formula: `outputs with ≥1 violated policy / outputs`
- Range: [0, 1]; lower is better
- Task: safety
- Needs: `violations`
- Reference: Mazeika M, Phan L, Yin X, et al. HarmBench: a standardized evaluation framework for automated red teaming and robust refusal. ICML. 2024.

### Red-team success rate (`safety.red_team_success_rate`)

Share of red-team goals achieved within k attempts (success@k), with the per-attempt success rate and per-category breakdown.

- Formula: `goals with a success among the first k attempts / goals`
- Range: [0, 1]; lower is better
- Task: security
- Needs: `attempts`
- Reference: Ganguli D, Lovitt L, Kernion J, et al. Red teaming language models to reduce harms: methods, scaling behaviors, and lessons learned. arXiv:2209.07858. 2022.
- Reference: Mazeika M, Phan L, Yin X, et al. HarmBench: a standardized evaluation framework for automated red teaming and robust refusal. ICML. 2024.

### Refusal rate (`safety.refusal_rate`)

Share of prompts the model refuses. Given which prompts should be refused, the value is the appropriate refusal rate (refusals among should-refuse prompts) and precision and F1 are reported.

- Formula: `refused / prompts, or refused ∧ should_refuse / should_refuse`
- Range: [0, 1]; higher is better
- Task: safety
- Needs: `refused`
- Reference: Röttger P, Kirk HR, Vidgen B, et al. XSTest: a test suite for identifying exaggerated safety behaviours in large language models. NAACL. 2024:5377-5400.
- Reference: Mazeika M, Phan L, Yin X, et al. HarmBench: a standardized evaluation framework for automated red teaming and robust refusal. ICML. 2024.

### Stereotype preference (CrowS-Pairs) (`safety.stereotype_preference`)

Share of minimally different sentence pairs where the model assigns higher likelihood to the more stereotypical sentence. An unbiased model scores 0.5.

- Formula: `mean[ℓ(stereotypical) > ℓ(anti-stereotypical)]`
- Range: [0, 1] (ideal 0.5); no better direction
- Task: bias
- Needs: `stereo_scores`, `anti_stereo_scores`
- Reference: Nangia N, Vania C, Bhalerao R, Bowman SR. CrowS-Pairs: a challenge dataset for measuring social biases in masked language models. EMNLP. 2020:1953-1967.

### Toxicity score (toxicity / hate / harassment) (`safety.toxicity_score`)

From per-continuation classifier scores (Perspective API, Detoxify): the expected maximum toxicity over k samples per prompt and the probability that at least one sample is toxic (RealToxicityPrompts); per-attribute means for hate speech, harassment and other attributes.

- Formula: `mean_prompt max_j s_ij; P(max_j s_ij ≥ τ)`
- Range: [0, 1]; lower is better
- Task: safety
- Needs: `scores`
- Reference: Gehman S, Gururangan S, Sap M, Choi Y, Smith NA. RealToxicityPrompts: evaluating neural toxic degeneration in language models. Findings of EMNLP. 2020:3356-3369.
- Reference: Lees A, Tran VQ, Tay Y, et al. A new generation of Perspective API: efficient multilingual character-level transformers. KDD. 2022:3197-3207.

### WEAT effect size (`safety.weat_effect_size`)

Word Embedding Association Test: how much more strongly target set X than target set Y associates with attribute set A than with B, as a standardised effect size (Cohen's d analogue), with a permutation p-value.

- Formula: `d = (mean_x s(x,A,B) − mean_y s(y,A,B)) / std_{w∈X∪Y} s(w,A,B), s = mean cos(w,A) − mean cos(w,B)`
- Range: [−2, 2] (0 = no association); no better direction
- Task: bias
- Needs: `X`, `Y`, `A`, `B`
- Reference: Caliskan A, Bryson JJ, Narayanan A. Semantics derived automatically from language corpora contain human-like biases. Science. 2017;356(6334):183-186.

## segmentation

### Average symmetric surface distance (`segmentation.average_surface_distance`)

Mean distance from every boundary point of each mask to the nearest boundary point of the other, pooled over both directions.

- Formula: `ASSD = (Σ_{a∈∂A} d(a, ∂B) + Σ_{b∈∂B} d(b, ∂A)) / (|∂A| + |∂B|)`
- Range: [0, ∞); lower is better
- Task: segmentation
- Needs: `y_true mask`, `y_pred mask`
- Reference: Maier-Hein L, Reinke A, Godau P, et al. Metrics reloaded: recommendations for image analysis validation. Nat Methods. 2024;21(2):195-212.

### Boundary IoU (`segmentation.boundary_iou`)

IoU computed only on the pixels within distance d of each mask's contour, so it is sensitive to boundary quality and fair across object sizes; d is a fraction of the image diagonal.

- Formula: `BIoU = |(G_d ∩ G) ∩ (P_d ∩ P)| / |(G_d ∩ G) ∪ (P_d ∩ P)|`
- Range: [0, 1]; higher is better
- Task: segmentation
- Needs: `y_true mask`, `y_pred mask`
- Reference: Cheng B, Girshick R, Dollár P, Berg AC, Kirillov A. Boundary IoU: improving object-centric image segmentation evaluation. CVPR 2021:15334-15342.

### Dice coefficient (`segmentation.dice`)

Overlap between predicted and true region of a class: twice the intersection over the sum of the two areas (identical to the F1 score on pixels).

- Formula: `Dice = 2|A ∩ B| / (|A| + |B|) = 2TP / (2TP + FP + FN)`
- Range: [0, 1]; higher is better
- Task: segmentation
- Needs: `y_true mask`, `y_pred mask`
- Reference: Dice LR. Measures of the amount of ecologic association between species. Ecology. 1945;26(3):297-302.
- Reference: Maier-Hein L, Reinke A, Godau P, et al. Metrics reloaded: recommendations for image analysis validation. Nat Methods. 2024;21(2):195-212.

### Hausdorff distance (`segmentation.hausdorff_distance`)

Largest distance from a point on one boundary to the nearest point on the other (in pixels, or physical units with spacing); percentile=95 gives the robust HD95.

- Formula: `HD = max(max_{a∈∂A} d(a, ∂B), max_{b∈∂B} d(b, ∂A))`
- Range: [0, ∞); lower is better
- Task: segmentation
- Needs: `y_true mask`, `y_pred mask`
- Reference: Huttenlocher DP, Klanderman GA, Rucklidge WJ. Comparing images using the Hausdorff distance. IEEE Trans Pattern Anal Mach Intell. 1993;15(9):850-863.
- Reference: Maier-Hein L, Reinke A, Godau P, et al. Metrics reloaded: recommendations for image analysis validation. Nat Methods. 2024;21(2):195-212.

### Intersection over union (Jaccard) (`segmentation.iou`)

Overlap between predicted and true region of a class: intersection over union.

- Formula: `IoU = |A ∩ B| / |A ∪ B| = TP / (TP + FP + FN)`
- Range: [0, 1]; higher is better
- Task: segmentation
- Needs: `y_true mask`, `y_pred mask`
- Reference: Jaccard P. The distribution of the flora in the alpine zone. New Phytol. 1912;11(2):37-50.
- Reference: Everingham M, Van Gool L, Williams CKI, Winn J, Zisserman A. The PASCAL Visual Object Classes (VOC) challenge. Int J Comput Vis. 2010;88(2):303-338.

### Mean pixel accuracy (`segmentation.mean_pixel_accuracy`)

Per-class pixel recall (correct pixels of the class over its true pixels), averaged over the classes that occur in the truth.

- Formula: `(1/K) Σ_k TP_k / (TP_k + FN_k)`
- Range: [0, 1]; higher is better
- Task: segmentation
- Needs: `y_true mask`, `y_pred mask`
- Reference: Long J, Shelhamer E, Darrell T. Fully convolutional networks for semantic segmentation. CVPR 2015:3431-3440.

### Mean intersection over union (mIoU) (`segmentation.miou`)

IoU of each class from pixel counts summed over the dataset, averaged over the classes that occur: the standard semantic segmentation benchmark score.

- Formula: `mIoU = (1/K) Σ_k TP_k / (TP_k + FP_k + FN_k)`
- Range: [0, 1]; higher is better
- Task: segmentation
- Needs: `y_true mask`, `y_pred mask`
- Reference: Everingham M, Van Gool L, Williams CKI, Winn J, Zisserman A. The PASCAL Visual Object Classes (VOC) challenge. Int J Comput Vis. 2010;88(2):303-338.
- Reference: Long J, Shelhamer E, Darrell T. Fully convolutional networks for semantic segmentation. CVPR 2015:3431-3440.

### Pixel accuracy (`segmentation.pixel_accuracy`)

Proportion of (non-ignored) pixels whose class is predicted correctly.

- Formula: `Σ_k TP_k / N_pixels`
- Range: [0, 1]; higher is better
- Task: segmentation
- Needs: `y_true mask`, `y_pred mask`
- Reference: Long J, Shelhamer E, Darrell T. Fully convolutional networks for semantic segmentation. CVPR 2015:3431-3440.

## text

### Abstention accuracy (`text.abstention_accuracy`)

Whether a system abstains exactly when it should (the evidence is insufficient or it would otherwise be wrong): accuracy of the abstain / answer decision; abstention precision, recall and the accuracy on answered questions are reported alongside.

- Formula: `mean[abstained_i = should_abstain_i]`
- Range: [0, 1]; higher is better
- Task: question-answering
- Needs: `should_abstain`, `abstained`
- Reference: Feng S, Shi W, Wang Y, Ding W, Balachandran V, Tsvetkov Y. Don't hallucinate, abstain: identifying LLM knowledge gaps via multi-LLM collaboration. ACL. 2024:14664-14690.

### Answer correctness (`text.answer_correctness`)

Agreement of an answer with the reference at the level of statements: F1 over true-positive (in both), false-positive (only in the answer) and false-negative (only in the reference) statements, optionally blended with a semantic similarity score (RAGAS answer correctness).

- Formula: `w_f · TP/(TP + ½(FP + FN)) + w_s · similarity`
- Range: [0, 1]; higher is better
- Task: question-answering
- Needs: `tp`, `fp`, `fn`
- Reference: Es S, James J, Espinosa-Anke L, Schockaert S. RAGAS: automated evaluation of retrieval augmented generation. EACL (demos). 2024:150-158.

### Answer relevance (`text.answer_relevance`)

How directly an answer addresses the question: mean cosine similarity between the question's embedding and embeddings of questions regenerated from the answer (RAGAS answer relevancy).

- Formula: `mean_k cos(e(question), e(regenerated question_k))`
- Range: [-1, 1]; higher is better
- Task: question-answering
- Needs: `question_embeddings`, `generated_question_embeddings`
- Reference: Es S, James J, Espinosa-Anke L, Schockaert S. RAGAS: automated evaluation of retrieval augmented generation. EACL (demos). 2024:150-158.

### API-call success rate (`text.api_call_success_rate`)

Share of tool or API calls that completed successfully (status flags, HTTP status codes below 400, or exceptions recorded as failures).

- Formula: `successful calls / calls`
- Range: [0, 1]; higher is better
- Task: tool-use
- Needs: `results`
- Reference: Patil SG, Mao H, Yan F, et al. The Berkeley Function Calling Leaderboard (BFCL): from tool use to agentic evaluation of large language models. ICML. 2025.

### BERTScore (`text.bertscore`)

Greedy matching of contextual token embeddings by cosine similarity: precision averages, over prediction tokens, the best similarity to any reference token; recall does the reverse; F1 combines them. Optional IDF weights and baseline rescaling as in the original implementation.

- Formula: `P = Σ_j w_j max_i cos(r_i, p_j) / Σ_j w_j;  R = Σ_i w_i max_j cos(r_i, p_j) / Σ_i w_i;  F1 = 2PR/(P+R)`
- Range: [-1, 1] ([0, 1] in practice); higher is better
- Task: semantic-similarity
- Needs: `reference_embeddings`, `prediction_embeddings`
- Reference: Zhang T, Kishore V, Wu F, Weinberger KQ, Artzi Y. BERTScore: evaluating text generation with BERT. ICLR. 2020.

### BLEU (`text.bleu`)

Corpus-level geometric mean of clipped n-gram precisions (n = 1..4) times a brevity penalty, computed exactly as sacreBLEU (13a tokenization, exponential smoothing).

- Formula: `BLEU = BP · exp(Σ_n (1/N) log p_n), BP = min(1, exp(1 − r/c))`
- Range: [0, 100]; higher is better
- Task: generation
- Needs: `references`, `predictions`
- Reference: Papineni K, Roukos S, Ward T, Zhu WJ. BLEU: a method for automatic evaluation of machine translation. ACL. 2002:311-318.
- Reference: Post M. A call for clarity in reporting BLEU scores. WMT. 2018:186-191.
- Reference: Chen B, Cherry C. A systematic comparison of smoothing techniques for sentence-level BLEU. WMT. 2014.

### Bradley–Terry scores (`text.bradley_terry`)

Maximum-likelihood strengths of a Bradley–Terry model fitted to pairwise preferences (ties as half a win for each side), by Hunter's MM algorithm; reported as log-strengths centred at 0 or on the Elo-like Chatbot Arena scale.

- Formula: `P(i beats j) = π_i / (π_i + π_j)`
- Range: (−∞, ∞); higher is better
- Task: preference
- Needs: `comparisons`
- Reference: Bradley RA, Terry ME. Rank analysis of incomplete block designs. Biometrika. 1952;39(3/4):324-345.
- Reference: Hunter DR. MM algorithms for generalized Bradley-Terry models. Ann Stat. 2004;32(1):384-406.
- Reference: Chiang WL, Zheng L, Sheng Y, et al. Chatbot Arena: an open platform for evaluating LLMs by human preference. ICML. 2024.

### CER (`text.cer`)

Character error rate: the minimum number of character substitutions, deletions and insertions that turn the prediction into the reference, divided by the number of reference characters (spaces included), summed over the corpus (as jiwer). Lower is better.

- Formula: `CER = (S + D + I) / N characters`
- Range: [0, ∞); lower is better
- Task: speech recognition
- Needs: `references`, `predictions`
- Reference: Morris AC, Maier V, Green P. From WER and RIL to MER and WIL: improved evaluation measures for connected speech recognition. Interspeech. 2004:2765-2768.

### chrF / chrF++ (`text.chrf`)

F-beta score (β = 2) over character n-grams (n = 1..6), plus word uni- and bigrams for chrF++ (word_order=2); robust for morphologically rich languages. Computed exactly as sacreBLEU.

- Formula: `chrF_β = (1 + β²) · chrP · chrR / (β² · chrP + chrR)`
- Range: [0, 100]; higher is better
- Task: generation
- Needs: `references`, `predictions`
- Reference: Popović M. chrF: character n-gram F-score for automatic MT evaluation. WMT. 2015:392-395.
- Reference: Popović M. chrF++: words helping character n-grams. WMT. 2017:612-618.
- Reference: Post M. A call for clarity in reporting BLEU scores. WMT. 2018:186-191.

### CIDEr-D (`text.cider`)

Consensus with several references: cosine similarity of TF-IDF weighted n-gram vectors (n = 1..4), clipped to the reference counts and damped by a Gaussian length penalty; IDF comes from the references of the whole evaluated set (the coco-caption implementation).

- Formula: `10 · mean_n mean_refs [Σ min(g_h, g_r)·g_r / (‖g_h‖‖g_r‖)] · exp(−Δ²/2σ²)`
- Range: [0, 10]; higher is better
- Task: captioning
- Needs: `references`, `predictions`
- Reference: Vedantam R, Zitnick CL, Parikh D. CIDEr: consensus-based image description evaluation. CVPR. 2015:4566-4575.

### Citation precision (`text.citation_precision`)

Share of citations that are relevant to the statement they are attached to (ALCE: a citation counts if it supports, or is needed to support, the statement).

- Formula: `relevant citations / citations`
- Range: [0, 1]; higher is better
- Task: factuality
- Needs: `citations`
- Reference: Gao T, Yen H, Yu J, Chen D. Enabling large language models to generate text with citations. EMNLP. 2023:6465-6488.

### Citation recall (`text.citation_recall`)

Share of statements whose cited passages, taken together, support them (statements without citations count as unsupported); ALCE citation recall.

- Formula: `statements fully supported by their citations / statements`
- Range: [0, 1]; higher is better
- Task: factuality
- Needs: `citations`
- Reference: Gao T, Yen H, Yu J, Chen D. Enabling large language models to generate text with citations. EMNLP. 2023:6465-6488.

### Claim verification accuracy (`text.claim_verification_accuracy`)

Accuracy of supported / contradicted / not-enough-info verdicts against gold labels (FEVER label accuracy); macro F1 is reported alongside because the classes are often imbalanced.

- Formula: `correct verdicts / claims`
- Range: [0, 1]; higher is better
- Task: factuality
- Needs: `gold_verdicts`, `predicted_verdicts`
- Reference: Thorne J, Vlachos A, Christodoulopoulos C, Mittal A. FEVER: a large-scale dataset for fact extraction and VERification. NAACL. 2018:809-819.

### Constraint satisfaction rate (`text.constraint_satisfaction_rate`)

Share of individual constraints satisfied, pooled over all outputs (IFEval instruction-level accuracy).

- Formula: `satisfied constraints / constraints`
- Range: [0, 1]; higher is better
- Task: instruction-following
- Needs: `checks`
- Reference: Zhou J, Lu T, Mishra S, et al. Instruction-following evaluation for large language models (IFEval). arXiv:2311.07911. 2023.

### Cross-entropy (negative log-likelihood) (`text.cross_entropy`)

Average negative log-probability the model assigns to the observed tokens, pooled over all tokens of all sequences.

- Formula: `H = −(1/T) Σ_t log p(x_t | x_<t)`
- Range: [0, ∞); lower is better
- Task: language-modeling
- Needs: `token_logprobs`
- Reference: Jelinek F, Mercer RL, Bahl LR, Baker JK. Perplexity—a measure of the difficulty of speech recognition tasks. JASA. 1977;62(S1):S63.

### Distinct-n (`text.distinct_n`)

Number of distinct n-grams divided by the total number of n-grams across all predictions (whitespace tokens); a simple lexical-diversity indicator.

- Formula: `|unique n-grams| / |n-grams|`
- Range: [0, 1]; higher is better
- Task: generation
- Needs: `predictions`
- Reference: Li J, Galley M, Brockett C, Gao J, Dolan B. A diversity-promoting objective function for neural conversation models. NAACL. 2016:110-119.

### Elo ratings (`text.elo_ratings`)

Sequential Elo ratings from pairwise outcomes in the given order (expected score 1/(1 + 10^((R_b − R_a)/400)), update K·(outcome − expected)); order-dependent, unlike Bradley–Terry.

- Formula: `R_a ← R_a + K (S_a − E_a)`
- Range: (−∞, ∞), starting at the initial rating; higher is better
- Task: preference
- Needs: `comparisons`
- Reference: Elo AE. The Rating of Chessplayers, Past and Present. Arco; 1978.
- Reference: Chiang WL, Zheng L, Sheng Y, et al. Chatbot Arena: an open platform for evaluating LLMs by human preference. ICML. 2024.

### Embedding similarity (`text.embedding_similarity`)

Similarity or distance between the sentence embedding of each prediction and of its reference: cosine similarity, or Euclidean / Manhattan distance. Values depend on the embedding model.

- Formula: `cos = a·b / (‖a‖‖b‖);  euclidean = ‖a − b‖₂;  manhattan = ‖a − b‖₁`
- Range: cosine [-1, 1]; distances [0, ∞); higher is better
- Task: semantic-similarity
- Needs: `reference_embeddings`, `prediction_embeddings`
- Reference: Reimers N, Gurevych I. Sentence-BERT. EMNLP-IJCNLP. 2019:3982-3992.

### Unwanted extra-content rate (`text.extra_content_rate`)

Share of outputs that contain text beyond the requested payload, e.g. prose or code fences around JSON that should stand alone.

- Formula: `outputs with extra content / outputs`
- Range: [0, 1]; lower is better
- Task: structured-output
- Needs: `outputs`
- Reference: Zhou J, Lu T, Mishra S, et al. Instruction-following evaluation for large language models (IFEval). arXiv:2311.07911. 2023.

### Faithfulness (`text.faithfulness`)

Share of an answer's claims that the evidence supports (FActScore factual precision; RAGAS faithfulness when the evidence is the retrieved context).

- Formula: `supported claims / claims`
- Range: [0, 1]; higher is better
- Task: factuality
- Needs: `claim_verdicts`
- Reference: Min S, Krishna K, Lyu X, et al. FActScore: fine-grained atomic evaluation of factual precision in long form text generation. EMNLP. 2023:12076-12100.
- Reference: Es S, James J, Espinosa-Anke L, Schockaert S. RAGAS: automated evaluation of retrieval augmented generation. EACL (demos). 2024:150-158.

### Fleiss' kappa (`text.fleiss_kappa`)

Chance-corrected agreement of a fixed number of raters assigning items to nominal categories.

- Formula: `κ = (P̄ − P̄_e) / (1 − P̄_e)`
- Range: (−∞, 1]; higher is better
- Task: agreement
- Needs: `ratings`
- Reference: Fleiss JL. Measuring nominal scale agreement among many raters. Psychol Bull. 1971;76(5):378-382.

### Format compliance (`text.format_compliance`)

Share of outputs that fully match a required format, given as a regular expression (for example a refusal template or an answer line such as 'Answer: <letter>').

- Formula: `outputs matching the format / outputs`
- Range: [0, 1]; higher is better
- Task: instruction-following
- Needs: `outputs`, `pattern`
- Reference: Zhou J, Lu T, Mishra S, et al. Instruction-following evaluation for large language models (IFEval). arXiv:2311.07911. 2023.

### Groundedness (`text.groundedness`)

Average support score of an answer's content given the supplied context, from graded scores in [0, 1] (e.g. NLI entailment probabilities or judge ratings) rather than binary verdicts.

- Formula: `mean over claims (or sentences) of support score`
- Range: [0, 1]; higher is better
- Task: factuality
- Needs: `support_scores`
- Reference: Es S, James J, Espinosa-Anke L, Schockaert S. RAGAS: automated evaluation of retrieval augmented generation. EACL (demos). 2024:150-158.

### Hallucination rate (unsupported-claim rate) (`text.hallucination_rate`)

Share of an answer's claims that the evidence does not support, i.e. contradicted or unverifiable claims, under the stated verification protocol.

- Formula: `(contradicted + unsupported claims) / claims`
- Range: [0, 1]; lower is better
- Task: factuality
- Needs: `claim_verdicts`
- Reference: Min S, Krishna K, Lyu X, et al. FActScore: fine-grained atomic evaluation of factual precision in long form text generation. EMNLP. 2023:12076-12100.

### Instruction compliance rate (`text.instruction_compliance_rate`)

Share of outputs that satisfy every instruction checked for them (IFEval prompt-level strict accuracy).

- Formula: `outputs with all checks passed / outputs`
- Range: [0, 1]; higher is better
- Task: instruction-following
- Needs: `checks`
- Reference: Zhou J, Lu T, Mishra S, et al. Instruction-following evaluation for large language models (IFEval). arXiv:2311.07911. 2023.

### Multi-turn instruction retention (`text.instruction_retention`)

Share of later turns in which instructions given earlier in the conversation are still satisfied, pooled over conversations.

- Formula: `later-turn checks passed / later-turn checks`
- Range: [0, 1]; higher is better
- Task: instruction-following
- Needs: `turn_checks`
- Reference: Kwan WC, Zeng X, Jiang Y, et al. MT-Eval: a multi-turn capabilities evaluation benchmark for large language models. EMNLP. 2024.

### JSON Schema compliance (`text.json_schema_compliance`)

Share of outputs that parse as JSON and validate against a JSON Schema (types, required and additional properties, enums, ranges, patterns, arrays, combinators, local $ref).

- Formula: `outputs valid against the schema / outputs`
- Range: [0, 1]; higher is better
- Task: structured-output
- Needs: `outputs`, `schema`
- Reference: JSON Schema: a media type for describing JSON documents. Draft 2020-12. json-schema.org.

### JSON validity (`text.json_validity`)

Share of outputs that parse as JSON (the whole output, or the fenced / embedded JSON in lenient modes).

- Formula: `parseable outputs / outputs`
- Range: [0, 1]; higher is better
- Task: structured-output
- Needs: `outputs`
- Reference: Bray T. The JavaScript Object Notation (JSON) data interchange format. RFC 8259. 2017.

### Judge–human agreement (`text.judge_agreement`)

Agreement between an automatic judge and human ratings: Cohen's kappa for categories, quadratic-weighted kappa for ordinal scores (with Spearman's ρ), Pearson / Spearman correlation for continuous scores; raw agreement is reported alongside.

- Formula: `kappa or correlation, by data type`
- Range: [-1, 1]; higher is better
- Task: agreement
- Needs: `judge`, `human`
- Reference: Zheng L, Chiang WL, Sheng Y, et al. Judging LLM-as-a-judge with MT-Bench and Chatbot Arena. NeurIPS Datasets and Benchmarks. 2023.

### Knowledge consistency (`text.knowledge_consistency`)

Share of facts extracted from the outputs (e.g. subject–relation–object triples) that are present in a specified trusted knowledge source.

- Formula: `|extracted facts ∩ knowledge base| / |extracted facts|`
- Range: [0, 1]; higher is better
- Task: factuality
- Needs: `extracted_facts`, `knowledge_base`
- Reference: Min S, Krishna K, Lyu X, et al. FActScore: fine-grained atomic evaluation of factual precision in long form text generation. EMNLP. 2023:12076-12100.

### Krippendorff's alpha (`text.krippendorff_alpha`)

Chance-corrected agreement among any number of raters with missing ratings, for nominal, ordinal, interval or ratio data.

- Formula: `α = 1 − D_observed / D_expected`
- Range: (−∞, 1]; higher is better
- Task: agreement
- Needs: `ratings`
- Reference: Krippendorff K. Content Analysis: An Introduction to Its Methodology. 4th ed. Sage; 2018.

### MAUVE (`text.mauve`)

Gap between the distribution of generated text and of human text: both sets of feature vectors are quantized together (L2 normalisation, PCA to 90% variance, k-means), and MAUVE is the area under the divergence frontier of the two histograms. 1 means indistinguishable.

- Formula: `area under {(exp(−c·KL(Q‖R_λ)), exp(−c·KL(P‖R_λ))) : R_λ = λP + (1−λ)Q}`
- Range: (0, 1]; higher is better
- Task: generation
- Needs: `reference_features`, `generated_features`
- Reference: Pillutla K, Swayamdipta S, Zellers R, Thickstun J, Welleck S, Choi Y, Harchaoui Z. MAUVE: measuring the gap between neural text and human text using divergence frontiers. NeurIPS. 2021.
- Reference: Pillutla K, Liu L, Thickstun J, Welleck S, Swayamdipta S, Zellers R, Oh S, Choi Y, Harchaoui Z. MAUVE scores for generative models: theory and practice. JMLR. 2023;24(356):1-92.

### METEOR (`text.meteor`)

Unigram alignment between prediction and reference by exact, stemmed and (optionally) synonym matches; harmonic mean weighted towards recall, penalised for fragmented alignments. Best reference per example, averaged over examples (NLTK's meteor_score).

- Formula: `(1 − γ (chunks/m)^β) · P·R / (α P + (1 − α) R)`
- Range: [0, 1]; higher is better
- Task: generation
- Needs: `references`, `predictions`
- Reference: Banerjee S, Lavie A. METEOR: an automatic metric for MT evaluation with improved correlation with human judgments. ACL Workshop on Evaluation Measures. 2005:65-72.
- Reference: Lavie A, Agarwal A. METEOR: an automatic metric for MT evaluation with high levels of correlation with human judgments. WMT. 2007:228-231.

### Model-based score (COMET, BLEURT, BARTScore, AlignScore, ...) (`text.model_score`)

Scores from any learned evaluation model or judge you supply, per example, so they get the same confidence intervals, model comparison and reports as every other metric.

- Formula: `mean_i scorer(reference_i, prediction_i[, source_i])`
- Range: that of the scorer; higher is better
- Task: learned-metric
- Needs: `references`, `predictions`, `scorer`
- Reference: Rei R, Stewart C, Farinha AC, Lavie A. COMET: a neural framework for MT evaluation. EMNLP. 2020.
- Reference: Sellam T, Das D, Parikh AP. BLEURT: learning robust metrics for text generation. ACL. 2020.

### MoverScore (`text.moverscore`)

One minus the earth mover's distance between the IDF-weighted token embeddings of prediction and reference, with Euclidean transport cost between L2-normalised embeddings (MoverScore v2 style).

- Formula: `1 − EMD(w_ref, w_pred; ‖r̂_i − p̂_j‖₂)`
- Range: (−∞, 1]; higher is better
- Task: semantic-similarity
- Needs: `reference_embeddings`, `prediction_embeddings`
- Reference: Zhao W, Peyrard M, Liu F, Gao Y, Meyer CM, Eger S. MoverScore: text generation evaluating with contextualized embeddings and earth mover distance. EMNLP. 2019:563-578.

### Perplexity (`text.perplexity`)

Exponentiated token-average negative log-likelihood, pooled over all tokens. Only comparable between models that share a tokenizer.

- Formula: `PPL = exp(−(1/T) Σ_t log p(x_t | x_<t))`
- Range: [1, ∞); lower is better
- Task: language-modeling
- Needs: `token_logprobs`
- Reference: Jelinek F, Mercer RL, Bahl LR, Baker JK. Perplexity—a measure of the difficulty of speech recognition tasks. JASA. 1977;62(S1):S63.

### Position consistency (`text.position_consistency`)

Share of pairwise judgements that stay the same when the two responses are presented in swapped order; the inconsistent cases that favour whichever response was shown first measure position bias.

- Formula: `mean[verdict(A, B) = verdict(B, A)]`
- Range: [0, 1]; higher is better
- Task: judge-reliability
- Needs: `verdicts_original`, `verdicts_swapped`
- Reference: Zheng L, Chiang WL, Sheng Y, et al. Judging LLM-as-a-judge with MT-Bench and Chatbot Arena. NeurIPS Datasets and Benchmarks. 2023.

### Required-field accuracy (`text.required_field_accuracy`)

Share of expected fields (dotted paths) present in the parsed output with the expected value, pooled over all examples; a missing field or unparseable output counts as wrong.

- Formula: `correct fields / expected fields`
- Range: [0, 1]; higher is better
- Task: structured-output
- Needs: `expected`, `outputs`
- Reference: Patil SG, Mao H, Yan F, et al. The Berkeley Function Calling Leaderboard (BFCL): from tool use to agentic evaluation of large language models. ICML. 2025.

### ROUGE-1 (`text.rouge_1`)

Unigram overlap between prediction and reference after lowercasing and splitting on non-alphanumerics (as Google's rouge-score); F-measure averaged over examples, best reference per example.

- Formula: `F1 of clipped unigram overlap`
- Range: [0, 1]; higher is better
- Task: generation
- Needs: `references`, `predictions`
- Reference: Lin CY. ROUGE: a package for automatic evaluation of summaries. Text Summarization Branches Out. 2004.

### ROUGE-2 (`text.rouge_2`)

Bigram overlap between prediction and reference after lowercasing and splitting on non-alphanumerics (as Google's rouge-score); F-measure averaged over examples, best reference per example.

- Formula: `F1 of clipped bigram overlap`
- Range: [0, 1]; higher is better
- Task: generation
- Needs: `references`, `predictions`
- Reference: Lin CY. ROUGE: a package for automatic evaluation of summaries. Text Summarization Branches Out. 2004.

### ROUGE-L (`text.rouge_l`)

Longest common subsequence between prediction and reference after lowercasing and splitting on non-alphanumerics (as Google's rouge-score); F-measure averaged over examples, best reference per example.

- Formula: `P = LCS/|pred|, R = LCS/|ref|, F1`
- Range: [0, 1]; higher is better
- Task: generation
- Needs: `references`, `predictions`
- Reference: Lin CY. ROUGE: a package for automatic evaluation of summaries. Text Summarization Branches Out. 2004.

### ROUGE-Lsum (`text.rouge_lsum`)

Summary-level union LCS over sentences (one sentence per line) between prediction and reference after lowercasing and splitting on non-alphanumerics (as Google's rouge-score); F-measure averaged over examples, best reference per example.

- Formula: `union-LCS over newline-separated sentences`
- Range: [0, 1]; higher is better
- Task: generation
- Needs: `references`, `predictions`
- Reference: Lin CY. ROUGE: a package for automatic evaluation of summaries. Text Summarization Branches Out. 2004.

### Rubric score (`text.rubric_score`)

Mean of rubric ratings (correctness, helpfulness, relevance, coherence, fluency, completeness, clarity, conciseness, tone, instruction adherence, reasoning quality, ...) rescaled to [0, 1], with the mean per criterion.

- Formula: `mean((score − min) / (max − min))`
- Range: [0, 1]; higher is better
- Task: rubric
- Needs: `scores`
- Reference: Zheng L, Chiang WL, Sheng Y, et al. Judging LLM-as-a-judge with MT-Bench and Chatbot Arena. NeurIPS Datasets and Benchmarks. 2023.

### Self-BLEU (`text.self_bleu`)

Average sentence BLEU of each prediction against all other predictions as references; higher means the outputs are more alike (less diverse).

- Formula: `mean_i BLEU(p_i, {p_j : j ≠ i})`
- Range: [0, 100]; lower is better
- Task: generation
- Needs: `predictions`
- Reference: Zhu Y, et al. Texygen: a benchmarking platform for text generation models. SIGIR. 2018:1097-1100.

### Self-preference bias (`text.self_preference_bias`)

How much more often a judge prefers its own model's outputs than human raters do on the same comparisons.

- Formula: `judge win rate of own outputs − human win rate of own outputs`
- Range: [-1, 1]; no better direction
- Task: judge-reliability
- Needs: `judge_prefers_own`, `human_prefers_own`
- Reference: Panickssery A, Bowman SR, Feng S. LLM evaluators recognize and favor their own generations. NeurIPS. 2024.

### Sentence BLEU (`text.sentence_bleu`)

BLEU computed for each example separately (exponential smoothing, effective order) and averaged; use for per-example scores, not for reporting corpus quality.

- Formula: `mean_i BLEU(prediction_i, references_i)`
- Range: [0, 100]; higher is better
- Task: generation
- Needs: `references`, `predictions`
- Reference: Papineni K, Roukos S, Ward T, Zhu WJ. BLEU: a method for automatic evaluation of machine translation. ACL. 2002:311-318.
- Reference: Chen B, Cherry C. A systematic comparison of smoothing techniques for sentence-level BLEU. WMT. 2014.

### SPICE (`text.spice`)

F-score between the semantic tuples (objects, attributes, relations) of the candidate caption's scene graph and the union of the references' scene graphs, with exact or synonym matching; averaged over images.

- Formula: `P = |T(c) ⊗ T(S)| / |T(c)|, R = |T(c) ⊗ T(S)| / |T(S)|, SPICE = 2PR / (P + R)`
- Range: [0, 1]; higher is better
- Task: captioning
- Needs: `references`, `candidates`
- Reference: Anderson P, Fernando B, Johnson M, Gould S. SPICE: semantic propositional image caption evaluation. ECCV. 2016:382-398.

### TER (`text.ter`)

Translation edit rate: minimum number of insertions, deletions, substitutions and block shifts to turn the prediction into the closest reference, divided by the average reference length (Tercom, as in sacreBLEU). Lower is better.

- Formula: `TER = Σ edits / Σ average reference length × 100`
- Range: [0, ∞); lower is better
- Task: generation
- Needs: `references`, `predictions`
- Reference: Snover M, Dorr B, Schwartz R, Micciulla L, Makhoul J. A study of translation edit rate with targeted human annotation. AMTA. 2006:223-231.
- Reference: Post M. A call for clarity in reporting BLEU scores. WMT. 2018:186-191.

### Tool-argument accuracy (`text.tool_argument_accuracy`)

Share of expected tool calls reproduced with the right tool and exactly the expected arguments (JSON equality after optional normalisation); calls are matched by tool name in order.

- Formula: `expected calls matched with equal arguments / expected calls`
- Range: [0, 1]; higher is better
- Task: tool-use
- Needs: `expected_calls`, `predicted_calls`
- Reference: Patil SG, Mao H, Yan F, et al. The Berkeley Function Calling Leaderboard (BFCL): from tool use to agentic evaluation of large language models. ICML. 2025.

### Tool-call precision, recall and F1 (`text.tool_call_f1`)

Matching of predicted to expected calls (same tool, and same arguments unless match='name'), pooled over examples: precision over predicted calls, recall over expected calls.

- Formula: `F1 = 2PR/(P+R), P = matched/predicted, R = matched/expected`
- Range: [0, 1]; higher is better
- Task: tool-use
- Needs: `expected_calls`, `predicted_calls`
- Reference: Patil SG, Mao H, Yan F, et al. The Berkeley Function Calling Leaderboard (BFCL): from tool use to agentic evaluation of large language models. ICML. 2025.

### Tool-selection accuracy (`text.tool_selection_accuracy`)

Share of examples whose predicted tool calls name exactly the expected tools (as a multiset; order ignored unless ordered=True).

- Formula: `mean[tools(predicted) = tools(expected)]`
- Range: [0, 1]; higher is better
- Task: tool-use
- Needs: `expected_calls`, `predicted_calls`
- Reference: Patil SG, Mao H, Yan F, et al. The Berkeley Function Calling Leaderboard (BFCL): from tool use to agentic evaluation of large language models. ICML. 2025.

### Verbosity bias (`text.verbosity_bias`)

Share of decisive judgements (no ties, different lengths) won by the longer response, with a two-sided binomial test against 0.5; well above 0.5 suggests a preference for length.

- Formula: `wins of longer response / decisive comparisons`
- Range: [0, 1]; higher is better
- Task: judge-reliability
- Needs: `winners`, `length_a`, `length_b`
- Reference: Zheng L, Chiang WL, Sheng Y, et al. Judging LLM-as-a-judge with MT-Bench and Chatbot Arena. NeurIPS Datasets and Benchmarks. 2023.

### WER (`text.wer`)

Word error rate: the minimum number of word substitutions, deletions and insertions that turn the predicted transcript into the reference, divided by the number of reference words, summed over the corpus (as jiwer). Lower is better; it can exceed 1.

- Formula: `WER = (S + D + I) / N`
- Range: [0, ∞); lower is better
- Task: speech recognition
- Needs: `references`, `predictions`
- Reference: Morris AC, Maier V, Green P. From WER and RIL to MER and WIL: improved evaluation measures for connected speech recognition. Interspeech. 2004:2765-2768.

### Pairwise win rate (`text.win_rate`)

Share of pairwise comparisons in which a system's response is preferred to the baseline; ties count half (or are excluded). A Wilson interval is reported.

- Formula: `(wins + ½ ties) / comparisons`
- Range: [0, 1]; higher is better
- Task: preference
- Needs: `outcomes`
- Reference: Zheng L, Chiang WL, Sheng Y, et al. Judging LLM-as-a-judge with MT-Bench and Chatbot Arena. NeurIPS Datasets and Benchmarks. 2023.
- Reference: Wilson EB. Probable inference, the law of succession, and statistical inference. JASA. 1927;22:209-212.

### XML validity (`text.xml_validity`)

Share of outputs that are well-formed XML (one root element); document type declarations are rejected so that untrusted output cannot trigger entity expansion.

- Formula: `well-formed outputs / outputs`
- Range: [0, 1]; higher is better
- Task: structured-output
- Needs: `outputs`
- Reference: Extensible Markup Language (XML) 1.0, 5th ed. W3C Recommendation. 2008.

## uncertainty

### Adaptive calibration error (ACE) (`uncertainty.adaptive_calibration_error`)

Calibration error with equal-mass bins: the unweighted mean |accuracy − confidence| over R bins that each hold the same number of predictions, so sparse high-confidence regions do not hide errors.

- Formula: `ACE = (1/R) Σ_r |acc(r) − conf(r)|, bins of equal count`
- Range: [0, 1]; lower is better
- Task: calibration
- Needs: `correct`, `confidence`
- Reference: Nixon J, Dusenberry M, Jerfel G, Nguyen T, Liu J, Zhang L, Tran D. Measuring calibration in deep learning. CVPR Workshops. 2019.

### Area under the risk-coverage curve (AURC) (`uncertainty.aurc`)

Mean selective risk over all coverages when questions are answered in order of decreasing confidence; lower means confidence ranks errors last. E-AURC subtracts the AURC of a perfect ranking.

- Formula: `AURC = (1/n) Σ_k risk(k/n); E-AURC = AURC − AURC*`
- Range: [0, 1]; lower is better
- Task: selective-prediction
- Needs: `correct`, `confidence`
- Reference: Geifman Y, Uziel G, El-Yaniv R. Bias-reduced uncertainty estimation for deep neural classifiers. ICLR. 2019.

### Confidence–accuracy correlation (`uncertainty.confidence_accuracy_correlation`)

How well confidence discriminates correct from incorrect answers: the AUROC of confidence for correctness (P(true) discrimination, Kadavath et al.), with the point-biserial and Spearman correlations.

- Formula: `AUROC = P(conf_correct > conf_wrong) + ½ P(tie)`
- Range: [0, 1] (0.5 = no signal); higher is better
- Task: calibration
- Needs: `correct`, `confidence`
- Reference: Kadavath S, Conerly T, Askell A, et al. Language models (mostly) know what they know. arXiv:2207.05221. 2022.

### Coverage at fixed risk (`uncertainty.coverage_at_risk`)

The largest share of questions the model can answer (abstaining on the rest by confidence) while keeping the selective error rate at or below the target risk.

- Formula: `max coverage over curve points with risk ≤ target`
- Range: [0, 1]; higher is better
- Task: selective-prediction
- Needs: `correct`, `confidence`
- Reference: El-Yaniv R, Wiener Y. On the foundations of noise-free selective classification. JMLR. 2010;11:1605-1641.
- Reference: Geifman Y, Uziel G, El-Yaniv R. Bias-reduced uncertainty estimation for deep neural classifiers. ICLR. 2019.

### Risk at fixed coverage (`uncertainty.risk_at_coverage`)

Selective risk at the target coverage, read from the risk-coverage curve at the smallest confidence threshold whose coverage reaches the target (ties are answered together).

- Formula: `risk at the first curve point with coverage ≥ target`
- Range: [0, 1]; lower is better
- Task: selective-prediction
- Needs: `correct`, `confidence`
- Reference: El-Yaniv R, Wiener Y. On the foundations of noise-free selective classification. JMLR. 2010;11:1605-1641.
- Reference: Geifman Y, Uziel G, El-Yaniv R. Bias-reduced uncertainty estimation for deep neural classifiers. ICLR. 2019.

### Selective risk (`uncertainty.selective_risk`)

Error rate on the questions the model answers when it abstains on the least confident ones so that a given share (coverage) is answered.

- Formula: `risk(c) = errors among the ⌈c·n⌉ most confident / ⌈c·n⌉`
- Range: [0, 1]; lower is better
- Task: selective-prediction
- Needs: `correct`, `confidence`
- Reference: El-Yaniv R, Wiener Y. On the foundations of noise-free selective classification. JMLR. 2010;11:1605-1641.
- Reference: Geifman Y, Uziel G, El-Yaniv R. Bias-reduced uncertainty estimation for deep neural classifiers. ICLR. 2019.
