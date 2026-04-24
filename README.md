# Credit Card Fraud Detection

A machine learning project to detect fraudulent credit card transactions from a highly imbalanced dataset.

## Problem Statement
Credit card fraud causes billions in losses annually. This model identifies fraudulent transactions in real time while minimising false positives for legitimate users.

## Dataset
Anonymised credit card transaction dataset with 284,807 transactions, of which only 492 (0.17%) are fraudulent — a highly imbalanced classification problem.

## Approach
- Handling class imbalance using SMOTE / undersampling
- Feature scaling and preprocessing
- Logistic Regression / Random Forest / XGBoost
- Evaluation using Precision, Recall, F1-score, ROC-AUC

## Tech Stack
- Python
- Pandas, NumPy
- Scikit-learn
- Imbalanced-learn (SMOTE)
- Matplotlib, Seaborn

## How to Run
```bash
pip install pandas numpy scikit-learn imbalanced-learn matplotlib seaborn jupyter
jupyter notebook credit_card_fraud_detection.ipynb
```

## Key Insight
Accuracy alone is misleading on imbalanced data — this project focuses on Recall and ROC-AUC as primary metrics.

## Author
**Divyansh Nag** | [GitHub](https://github.com/Divyanshnag) | dnag9936@gmail.com
