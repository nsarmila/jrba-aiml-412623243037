# Task 4 - Debugging and Testing Report

## 1. Bugs Fixed
Six bugs were identified and fixed in ml_utils.py:
1. Label normalization
2. Data leakage during scaling
3. Incorrect classification threshold
4. Incorrect confusion matrix counts
5. Division by zero in precision and recall
6. Incorrect F1 score calculation

## 2. Testing
Created tests for ml_utils.py, prep.py, train.py and tickets.py.

Total tests: 15
Passed: 15
Failed: 0

Command used:
python -m pytest -v

Result: 15 passed.

## 3. Hardest Bug
The hardest bug was data leakage during scaling.
The scaler was fitted before splitting the dataset.
I identified it by checking whether the scaler used
only the training data. I fixed it by splitting first,
fitting on training data and transforming test data.

## 4. GitHub Actions
Created a GitHub Actions workflow to run pytest
automatically whenever code is pushed to main.

Screenshot of successful GitHub Actions run:
![alt text](<Screenshot (121).png>)

## 5. Conclusion
All 15 local tests passed successfully.
The bug fixes and testing files were pushed to GitHub.