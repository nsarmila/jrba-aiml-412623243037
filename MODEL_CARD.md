# 1. What the model does

This project builds a machine learning model to predict whether a customer may leave the service (churn). The model helps the business identify customers who may need retention support. Four models were evaluated: Dummy Classifier, Logistic Regression, Balanced Logistic Regression, and Decision Tree.

# 2. Data

The dataset contains 600 cleaned customer records. The data was divided into 450 training rows and 150 testing rows using stratified splitting with random_state=42. Numerical features were processed using median imputation and standard scaling. Categorical features were processed using One-Hot Encoding. The customer ID, area, and area type were not used as model features.

# 3. Results

| Model | Accuracy | Precision | Recall | F1 |
|---|---:|---:|---:|---:|
| Baseline | 0.733 | 0.000 | 0.000 | 0.000 |
| Logistic Regression | 0.800 | 0.750 | 0.375 | 0.500 |
| Balanced Logistic Regression | 0.680 | 0.429 | 0.600 | 0.500 |
| Decision Tree | 0.747 | 0.571 | 0.200 | 0.296 |
| Leakage Experiment | 0.993 | 1.000 | 0.975 | 0.987 |

The balanced logistic model achieved an F1 score of 0.500 and recall of 0.600. Its higher recall makes it useful for identifying more potential churners. A five-fold cross-validation F1 score of 0.527 ± 0.055 was obtained.

# 4. Fairness check

The fairness report compared Rural and Urban customers. Rural recall was 0.500, while Urban recall was 0.682. This shows a difference in the model's ability to identify churners across the two groups. The difference should be investigated and monitored before using the model for business decisions.

# 5. Limitations and safe use

The model predictions are not guaranteed to be correct. The dataset is limited to 600 customer records, so performance may change on new data. The balanced logistic model produces more false positives than regular logistic regression. A retention call costs ₹50, while losing a customer may cost ₹8,388 per year. The business should consider both costs before choosing a model.

The leakage experiment included final_bill_raised, which is known only after the customer has decided to leave. Its high F1 score of 0.987 is misleading because this information would not be available for a genuine future churn prediction. Therefore, this feature must not be used in the normal prediction model. Human review and fairness monitoring are necessary before taking action based on predictions.