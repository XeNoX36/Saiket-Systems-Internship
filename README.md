# Saiket-Systems-Internship

# Customer Churn Analysis and Prediction

> A machine learning pipeline that predicts which telecom customers are likely to leave, built during my Machine Learning internship at **Saiket Systems**.

![Python](https://img.shields.io/badge/Python-3.x-blue) ![scikit-learn](https://img.shields.io/badge/scikit--learn-pipeline-orange) ![Model](https://img.shields.io/badge/model-Gradient%20Boosting-success) ![ROC--AUC](https://img.shields.io/badge/ROC--AUC-0.84-brightgreen)

## Table of contents
1. [Overview](#overview)
2. [Business problem](#business-problem)
3. [Dataset](#dataset)
4. [Approach](#approach)
5. [Results](#results)
6. [Key insights](#key-insights)
7. [Business recommendations](#business-recommendations)
8. [Limitations and next steps](#limitations-and-next-steps)
9. [Project structure](#project-structure)
10. [How to run](#how-to-run)
11. [Skills demonstrated](#skills-demonstrated)
12. [Acknowledgements](#acknowledgements)

## Overview

Customer churn is one of the costliest problems for subscription businesses, because winning a new customer is usually more expensive than keeping an existing one. This project builds an end-to-end classification pipeline on a telecom dataset to flag customers who are likely to leave, so a retention team can act before they go.

The work follows the six tasks set in the internship brief:

| # | Task | Done in this project |
|---|---|---|
| 1 | Data preparation | Type fixes, missing-value handling, target encoding, reusable preprocessing pipeline |
| 2 | Train/test split | Stratified 80/20 split |
| 3 | Feature selection | Mutual information, top 20 encoded features |
| 4 | Model selection | Logistic Regression, Random Forest and Gradient Boosting compared with 5-fold cross-validation |
| 5 | Model training | Best model fitted on the training set |
| 6 | Model evaluation | Accuracy, precision, recall, F1, ROC-AUC, confusion matrix and ROC curve |

## Business problem

About **1 in 4 customers in this dataset churned** (26.5%). The goal is to identify those customers early. The practical challenge is balance: every missed churner is lost revenue, but every wrongly flagged customer means a retention offer that did not need to be made.

## Dataset

- **Source:** Telco Customer Churn dataset supplied in the internship brief
- **Size:** 7,043 customers, 21 columns
- **Target:** `Churn` (Yes/No), with 5,174 non-churners and 1,869 churners (73.5% / 26.5%)
- **Features:** demographics (gender, senior citizen, partner, dependents), account details (tenure, contract, billing, payment method), services (phone, internet, security, backup, support, streaming) and charges (monthly and total)

Data quality notes:
- `TotalCharges` is stored as text and is converted to numeric. This produces **11 missing values**, which are imputed.
- There are no duplicate rows and no other missing values.

## Approach

### 1. Data preparation
- Converted `TotalCharges` to numeric and encoded `Churn` as 0/1.
- Dropped `customerID`, since it is an identifier, not a predictor.
- Built a `ColumnTransformer` pipeline: numeric features use median imputation and standard scaling, and categorical features use most-frequent imputation and one-hot encoding.

### 2. Stratified 80/20 split
5,634 training and 1,409 test customers. Stratification keeps the churn rate at about 26.5% in both sets, so the test set is representative.

### 3. Feature selection
Features were ranked by **mutual information** with churn, and the top 20 encoded features were kept. Selection runs **inside each model pipeline**, so during cross-validation it is re-fitted on the training fold only. This avoids data leakage.

The strongest signals were:
1. Month-to-month contract
2. Tenure
3. Two-year contract
4. No tech support
5. No online security
6. Fiber optic internet
7. Monthly charges
8. Electronic check payment

### 4. Model selection
Three classifiers were compared with stratified 5-fold cross-validation on the training set, using ROC-AUC as the primary metric.

| Model | Mean CV ROC-AUC | Mean CV F1 | Mean CV Recall |
|---|---|---|---|
| **Gradient Boosting** | **0.846** | 0.586 | 0.527 |
| Logistic Regression (balanced) | 0.842 | 0.622 | 0.798 |
| Random Forest (balanced) | 0.837 | 0.635 | 0.725 |

Gradient Boosting had the best ROC-AUC and was selected. All three models were close, with ROC-AUC within about 0.01. The balanced Logistic Regression catches far more churners (recall 0.80), which matters for the threshold discussion below.

### 5. Training and 6. Evaluation
The selected pipeline (preprocessing, feature selection and Gradient Boosting) was fitted on the training set and scored once on the held-out test set.

## Results

**Test-set performance (1,409 customers):**

| Metric | Score |
|---|---|
| Accuracy | 0.80 |
| Precision (churn) | 0.66 |
| Recall (churn) | 0.53 |
| F1 (churn) | 0.58 |
| ROC-AUC | 0.84 |

![Confusion matrix](images/confusion_matrix.png)

| | Predicted: stays | Predicted: churns |
|---|---|---|
| **Actually stays** | 932 | 103 |
| **Actually churned** | 177 | 197 |

![ROC curve](images/roc_curve.png)

**What this means in practice:**
- Of the 374 customers who actually churned, the model caught **197 (53%)**.
- Of the 300 customers it flagged, **197 (66%)** were genuine churners.
- 80% accuracy looks good, but about 73% of customers do not churn, so accuracy alone flatters the model. Precision, recall and ROC-AUC give the fuller picture.

## Key insights

- **Contract type is the strongest driver.** Month-to-month customers are far more likely to leave than customers on one- or two-year contracts.
- **New customers are the most at risk.** Short tenure is the second strongest signal.
- **Missing support and security services go with higher churn.** Customers without tech support or online security are over-represented among the strongest predictors.
- **Fiber optic customers and electronic-check payers** also stand out as higher-risk segments.

These are statistical associations, not proven causes.

## Business recommendations

1. **Target the highest-risk segments first:** month-to-month customers with short tenure and no support or security add-ons.
2. **Offer contract incentives** (discounts for moving to a 1- or 2-year plan) to month-to-month customers.
3. **Promote tech support and online security** as bundled or trial services, then measure whether churn falls.
4. **Choose the decision threshold with the business.** The default threshold favours precision. If missing a churner costs more than an unnecessary retention offer, lower the threshold to raise recall. The balanced Logistic Regression shows how much recall is available (about 0.80 in cross-validation).
5. **Test before scaling.** Run retention actions as controlled experiments and measure the real effect on churn.

## Limitations and next steps

- Recall for churners is 0.53, so the model still misses nearly half of the customers who leave.
- A single dataset and a single train/test split were used.
- Features show association, not causation.

**Next steps:** tune hyperparameters, tune the probability threshold for recall, handle class imbalance (class weights or resampling), add model explainability (feature importance or SHAP) and save the pipeline for deployment.

## Project structure

```
.
├── Saiket_Customer_Churn_Analysis.ipynb     # full analysis and model
├── Telco_Customer_Churn_Dataset.csv         # dataset
├── images/                                  # figures used in this README
└── README.md
```

## How to run

```bash
git clone <your-repo-url>
cd <your-repo-folder>
pip install pandas numpy matplotlib scikit-learn jupyter
jupyter notebook Saiket_Customer_Churn_Analysis.ipynb
```

In the notebook, set `DATA_PATH` to the location of the CSV file, then run all cells from top to bottom. The random seed is fixed (`RANDOM_STATE = 42`), so results are reproducible.

## Skills demonstrated

Data cleaning · scikit-learn pipelines and `ColumnTransformer` · stratified splitting · mutual-information feature selection · cross-validated model comparison · handling class imbalance · classification metrics (precision, recall, F1, ROC-AUC) · model evaluation and business interpretation.

## Acknowledgements

Completed as part of my Machine Learning internship at **Saiket Systems**.

#saiketsystems #SaiKetProjects

---

**Author:** Samuel Adelaja · Data Analyst / Data Scientist
