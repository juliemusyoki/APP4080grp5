# Final Model Comparison

Dataset: DataCo Global supply chain data (~180,000 orders). Features are cleaned in `common.py`
(IDs and personal data removed, text columns encoded, features scaled, 80/20 train/test split with `random_state=42`).
Columns that would give away the answer are removed for each target (for example `Delivery Status` and
`Days for shipping (real)` when predicting late delivery).

**Important differences in how the parts were run**
- Classification (Part A) used a random sample of **5,000 rows**, so each test set has only **1,000 rows**.
- Regression (Part B) used the **full dataset** (about 36,000 test rows), so its results are more reliable than the classification results.

## 1. Classification (Part A)

### Late-delivery prediction (sorted by F1)
| Model | Accuracy | Recall | F1 |
|---|---|---|---|
| Extra Trees | 0.6610 | 0.6584 | 0.6858 |
| Random Forest | 0.6700 | 0.6335 | 0.6833 |
| Logistic Regression | 0.6720 | 0.6192 | 0.6797 |
| XGBoost | 0.6410 | 0.6637 | 0.6751 |
| LDA | 0.6700 | 0.5979 | 0.6707 |
| Decision Tree | 0.6280 | 0.6726 | 0.6702 |
| SVM | 0.6630 | 0.5819 | 0.6599 |
| kNN | 0.5850 | 0.6406 | 0.6344 |
| Gaussian NB | 0.6480 | 0.5374 | 0.6318 |

- **Best F1:** Extra Trees (0.6858). **Highest accuracy:** Logistic Regression (0.672).
- **Weakest:** Gaussian NB (F1 0.6318) and kNN (lowest accuracy, 0.585).
- The top six models are within about 0.02 F1 of each other. With only 1,000 test rows, those differences are small enough that the ranking among them is not reliable.
- Overall scores are modest (about 0.63 to 0.69 F1) because the columns that reveal the answer were removed.

### Fraud detection (sorted by F1)
| Model | Accuracy | Recall | F1 |
|---|---|---|---|
| Gaussian NB | 0.9790 | 1.0000 | 0.6866 |
| Decision Tree | 0.9790 | 0.5652 | 0.5532 |
| LDA | 0.9770 | 0.4348 | 0.4651 |
| XGBoost | 0.9770 | 0.4348 | 0.4651 |
| Extra Trees | 0.9780 | 0.3478 | 0.4211 |
| Random Forest | 0.9790 | 0.2609 | 0.3636 |
| Logistic Regression | 0.9760 | 0.2174 | 0.2941 |
| SVM | 0.9770 | 0.0000 | 0.0000 |
| kNN | 0.9760 | 0.0000 | 0.0000 |

- Fraud is rare: the test set holds only **23 fraud orders out of 1,000**. Every model has accuracy between 0.976 and 0.979, so **accuracy tells us almost nothing here**.
- SVM and kNN never flagged a single fraud case (recall 0, F1 0) yet still scored 97.7% accuracy.
- **Best F1: Gaussian NB (0.6866)** with recall 1.0, meaning it caught all 23 fraud cases, but it also flagged about 21 genuine orders as fraud (implied precision about 0.52). Decision Tree was second (F1 0.5532).
- Because there are only 23 positive cases, one extra fraud case caught changes recall by about 4 percentage points, so these fraud rankings are unstable and should be read with caution.

## 2. Regression (Part B)

### Sales (sorted by MAE)
| Regression Model | MAE | RMSE |
|---|---|---|
| Decision Tree | 2.9635 | 22.2315 |
| Extreme Gradient Boosting | 4.2267 | 19.8534 |
| Light Gradient Boosting | 5.1446 | 17.8006 |
| Random Forest | 5.4144 | 20.0093 |
| Lasso | 45.6917 | 69.1092 |
| Ridge | 45.7174 | 69.0979 |
| Linear Regression | 45.7175 | 69.0978 |

### Order quantity (sorted by MAE)
| Regression Model | MAE | RMSE |
|---|---|---|
| Decision Tree | 0.0679 | 0.4048 |
| Extreme Gradient Boosting | 0.0910 | 0.2794 |
| Light Gradient Boosting | 0.1313 | 0.3192 |
| Random Forest | 0.1673 | 0.4200 |
| Linear Regression | 0.9788 | 1.2295 |
| Ridge | 0.9788 | 1.2295 |
| Lasso | 1.0498 | 1.2713 |

- **Sales:** Decision Tree has the lowest MAE (2.96), but **LightGBM has the lowest RMSE (17.80)**. A lower MAE with a higher RMSE means the Decision Tree is usually very close but occasionally makes larger errors.
- **Quantity:** Decision Tree has the lowest MAE (0.068); **XGBoost has the lowest RMSE (0.279)**.
- Tree-based and boosted models are far better than the linear models (Lasso, Ridge, Linear Regression), whose sales MAE is about 45.7 and quantity MAE about 0.98 or higher.
- **Caution:** errors this small for tree models, next to poor linear models, can be a sign that some remaining columns (for example discount amount and discount rate, or product/category identifiers) still reveal the target. We have not verified this, so the tree results may be too optimistic.

## 3. Neural network / RNN (Part C)

> TO BE COMPLETED by Part C after running `rnn.py`, which saves `rnn_results.csv`. Paste the real numbers below. Do not use estimated or invented values.

| Task | Metric | RNN result | Best classical model (from sections 1 and 2) |
|---|---|---|---|
| Late delivery | F1 | ___ | Extra Trees (0.6858) |
| Fraud detection | F1 | ___ | Gaussian NB (0.6866) |
| Sales | RMSE | ___ | LightGBM (17.8006) |
| Order quantity | RMSE | ___ | XGBoost (0.2794) |

Write two or three sentences stating whether the RNN beat the classical models on each task, using the numbers above.

## 4. Discussion
- **Model families:** for regression, tree-based and boosted models clearly beat linear models. For late-delivery classification, many models performed similarly.
- **Accuracy is misleading on imbalanced data:** the fraud table shows near-identical accuracy for models that catch fraud and models that catch none. Recall and F1 are the meaningful metrics there.
- **Trade-offs:** Gaussian NB found every fraud case but raised many false alarms; Decision Trees are fast and easy to explain but can be unstable; SVM and kNN were the slowest to train.

## 5. Limitations
- Classification used a 5,000-row sample and a single train/test split, so rankings are noisy (especially fraud, with 23 test cases).
- Default hyperparameters were used with little tuning, and no cross-validation.
- Possible leakage in the regression features (see section 2) may make tree-model results look better than they would be in practice.
- Tabular rows are not naturally sequences, so an RNN is not an ideal fit for this data.

## 6. Conclusion
For predicting sales and order quantity, boosted and tree-based models were clearly the strongest. For late delivery, the classifiers were close, with Extra Trees slightly ahead. For fraud, accuracy was meaningless because of class imbalance, and Gaussian NB achieved the best F1 by catching every fraud case at the cost of false alarms. With more time we would use the full dataset for classification, tune hyperparameters, use cross-validation and double-check the regression features for leakage.