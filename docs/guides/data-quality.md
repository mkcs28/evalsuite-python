# Data quality and leakage

Check the data before trusting any metric.

```python
import evalsuite as es

# inside one data set: duplicates, near duplicates, conflicting labels, outliers, constant / sparse columns
es.data_issues(df, target="label", id_column="patient_id", text_columns=["note"])

# between training and test data: shared rows, shared IDs, near-duplicate texts, target leakage
es.leakage_report(train, test, target="label", id_column="patient_id", text_columns=["note"])

# likely label errors (confident learning; the same results as cleanlab)
es.label_issues(y, out_of_fold_probs)
es.label_issues_multilabel(Y, out_of_fold_probs)
es.label_issues_regression(y, out_of_fold_predictions)

# annotators: agreement with the others, kappa, Krippendorff's alpha, and who disagrees most
es.annotator_report(ratings_table)

# a short description of the data set
es.dataset_card(df, target="label", groups=["sex", "site"])
```

Label-issue checks need **out-of-sample** probabilities or predictions (for example from cross-validation);
in-sample predictions hide the very errors you are looking for.
