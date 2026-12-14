# Bug Fix Report - ml_utils.py

| # | Function | What goes wrong | Cause in code | Fix | How I found it |
|---|---|---|---|---|---|
| 1 | encode_labels | Uppercase letters and extra spaces cause KeyError. | Labels were used without normalization. | Used strip() and lower(). | Test with "Yes", " no ", and "YES". |
| 2 | split_and_scale | Test data affects the scaler. | Scaler was fitted before splitting the data. | Split first, fit scaler only on training data, then transform test data. | Compared scaler mean with training data mean. |
| 3 | apply_threshold | A probability equal to the threshold is incorrectly classified as 0. | Used > instead of >=. | Changed the condition to >=. | Tested probability 0.5 with threshold 0.5. |
| 4 | confusion_counts | False positives and false negatives are counted incorrectly. | FP and FN conditions were reversed. | Corrected the conditions for FP and FN. | Tested with different FP and FN counts. |
| 5 | precision_recall | Division by zero occurs when there are no positive predictions or actual positives. | No zero-denominator check. | Added conditional checks returning 0.0. | Tested with all-zero predictions. |
| 6 | f1 | F1 score is calculated incorrectly. | Used arithmetic mean instead of harmonic mean. | Applied the harmonic mean formula. | Tested precision 0.5 and recall 1.0. |