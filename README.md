# 📡 Telco Customer Churn Prediction

A complete, beginner-friendly machine learning project that predicts **whether a telecom customer will leave the company (churn)**. It walks through the full pipeline: data cleaning → exploratory analysis → preprocessing → model training → honest model evaluation.

The project follows the concepts of the **Model Evaluation** lecture: bias & variance, overfitting vs. underfitting, classification metrics, and cross-validation.

> 🎯 **Main takeaway:** accuracy alone is misleading on imbalanced data. A model that says *"nobody will churn"* already scores ~73.5%. We therefore judge models by **Precision, Recall and F1**, and compare **train vs. test** scores to detect overfitting.

---

## 📑 Table of Contents

1. [Project Overview](#-project-overview)
2. [Dataset](#-dataset)
3. [Repository Structure](#-repository-structure)
4. [How to Run](#-how-to-run)
5. [Pipeline Step by Step](#-pipeline-step-by-step)
6. [Machine Learning in Detail](#-machine-learning-in-detail)
7. [Final Results](#-final-results)
8. [Key Insights](#-key-insights)
9. [Concepts Used (Theory ↔ Code)](#-concepts-used-theory--code)
10. [Tech Stack](#-tech-stack)
11. [References](#-references)

---

## 🔎 Project Overview

| Item | Description |
|---|---|
| **Problem** | Predict if a customer will leave (`Churn = Yes/No`) |
| **Task type** | Binary classification |
| **Models** | Logistic Regression, Decision Tree, Random Forest, SVM |
| **Metrics** | Accuracy, Precision, Recall, F1, Confusion Matrix |
| **Validation** | Stratified train/test split + 5-fold cross-validation |

---

## 📦 Dataset

- **Name:** Telco Customer Churn (IBM sample dataset, available on Kaggle)
- **File:** `WA_Fn-UseC_-Telco-Customer-Churn.csv`
- **Size:** 7,043 customers × 21 columns
- **Target:** `Churn` (Yes = the customer left, No = the customer stayed)

**Feature groups**

| Group | Columns |
|---|---|
| 👤 Demographics | `gender`, `SeniorCitizen`, `Partner`, `Dependents` |
| 📞 Services | `PhoneService`, `MultipleLines`, `InternetService`, `OnlineSecurity`, `OnlineBackup`, `DeviceProtection`, `TechSupport`, `StreamingTV`, `StreamingMovies` |
| 💳 Account | `tenure`, `Contract`, `PaperlessBilling`, `PaymentMethod`, `MonthlyCharges`, `TotalCharges` |

---

## 🗂️ Repository Structure

```
├── Telco-Customer-Churn.ipynb            # The full notebook (code + notes)
├── WA_Fn-UseC_-Telco-Customer-Churn.csv  # Dataset
└── README.md                             # You are here
```

---

## ▶️ How to Run

```bash
# 1. Clone the repository
git clone <your-repo-url>
cd <your-repo-folder>

# 2. Install the dependencies
pip install pandas numpy seaborn matplotlib scikit-learn jupyter

# 3. Launch the notebook
jupyter notebook Telco-Customer-Churn.ipynb
```

Then choose **Kernel → Restart & Run All**. Random seeds are fixed (`random_state=42`), but small differences in numbers can appear between library versions.

---

## 🧭 Pipeline Step by Step

### 1️⃣ Read & Check the Data
`pd.read_csv`, then `df.info()`, `df.shape`, `df.head()`, `df.sample(5)`.

> ⚠️ `info()` shows `TotalCharges` as `object` even though it contains numbers. This is the first sign of a data problem.

### 2️⃣ Data Cleaning

| Step | What was done | Why |
|---|---|---|
| **Fix `TotalCharges`** | Found **11** blank values (`" "`). All of them belong to customers with `tenure = 0` (brand-new customers who haven't paid yet). Converted the column with `pd.to_numeric(errors='coerce')` and filled the missing values with `0`. | Blank strings are not `NaN`, so `isnull()` doesn't catch them, and they force the column to be text. |
| **Check missing values** | `df.isnull().sum()` | Make sure nothing is left. |
| **Check duplicates** | `df.duplicated().sum()` and `df['customerID'].duplicated().sum()` → **0** | No duplicated customers. |
| **Drop `customerID`** | `df.drop('customerID', axis=1)` | A unique ID carries no predictive information. |
| **Encode the target** | `df['Churn'] = (df['Churn'] == 'Yes').astype(int)` | Models need numbers. `1` = the customer left. |

**Class balance:** `No ≈ 73.5%` vs `Yes ≈ 26.5%` → the data is **imbalanced**. This is the reason we avoid relying on accuracy.

### 3️⃣ Exploratory Data Analysis (Visualization)

| Plot | Seaborn function | What we learned |
|---|---|---|
| Contract types | `countplot` | Distribution of customers across contract types |
| Churn distribution | `countplot` | Confirms the class imbalance |
| Tenure distribution | `histplot` | Many customers are very new, many are long-term |
| Churn rate per contract | `barplot` (mean of 0/1 `Churn`) | Churn is much higher for **month-to-month** contracts |
| Correlation heatmap | `heatmap` | `tenure` and `TotalCharges` are strongly correlated |
| Outliers | `boxplot` + IQR rule | No outliers found in `MonthlyCharges` |

### 4️⃣ Preprocessing

1. **Features / target split:** `X = df.drop('Churn', axis=1)`, `y = df['Churn']`
2. **Encoding:** `pd.get_dummies(X, drop_first=True)` converts text columns to 0/1 columns. `drop_first=True` removes one redundant column per group to avoid multicollinearity.
3. **Train/test split:** 80% / 20% with `stratify=y` so both parts keep the same churn ratio (26.5%).
4. **Scaling:** `StandardScaler` on `tenure`, `MonthlyCharges`, `TotalCharges`.

$$z = \frac{x - \mu}{\sigma}$$

> 🔒 **No data leakage:** the scaler is fitted on the **training set only** (`fit_transform`) and then applied to the test set (`transform`). The test set stays truly unseen.

---

## 🤖 Machine Learning in Detail

### 🔹 Step 1: Logistic Regression (the baseline)

The model computes a linear score and turns it into a probability with the sigmoid function:

$$z = w^\top x + b \qquad \hat{y} = \sigma(z) = \frac{1}{1+e^{-z}} = P(y=1 \mid x)$$

A **threshold** (default `0.5`) converts the probability into a class: `≥ 0.5` → churn.

| Metric | Train | Test |
|---|---|---|
| Accuracy | 0.806 | 0.806 |

Train ≈ Test, so there is **no overfitting**. But 80.6% is only ~7 points above the "always say No" baseline (73.5%), so accuracy hides the real picture.

### 🔹 Step 2: Confusion Matrix & Metrics (computed by hand, then verified)

```
              Predicted
              No    Yes
Actual  No  [ 927   108 ]    TN  FP
        Yes [ 165   209 ]    FN  TP
```

$$\text{Precision}=\frac{TP}{TP+FP}=0.659 \qquad \text{Recall}=\frac{TP}{TP+FN}=0.559 \qquad F_1=\frac{2pr}{p+r}=0.605$$

📌 The model catches only **56%** of customers who actually churn, and misses 165 of 374.

### 🔹 Step 3: Threshold Tuning

Lowering the threshold makes the model say "churn" more easily. The model itself doesn't change, only the decision rule.

| Threshold | Precision | Recall | F1 |
|---|---|---|---|
| 0.5 | 0.659 | 0.559 | 0.605 |
| 0.4 | 0.570 | 0.666 | 0.614 |
| 0.3 | 0.520 | 0.757 | 0.617 |

↔️ This is the **precision–recall trade-off**: Recall goes up, Precision goes down.

### 🔹 Step 4: Cross-Validation (5-Fold)

A single split can be lucky or unlucky. K-fold splits the training data into 5 parts, lets each part act as the test set once, and averages the results:

$$\text{error}=\frac{1}{m}\sum_{j=1}^{m} e_j$$

- Logistic Regression F1 across folds: mean **0.598**, std **0.028**.
- Note: the **test F1 (0.605)** is close to the CV mean, so the test result is not a lucky accident.
- Any difference smaller than the std (~0.03) is **not reliable evidence** that one model is better.

### 🔹 Step 5: `class_weight='balanced'`

This gives more weight to the minority class (churners) in the cost function, so missing a churner becomes more expensive.

| (5-fold CV on train) | Recall | Precision | F1 |
|---|---|---|---|
| Default | 0.548 | 0.658 | 0.598 |
| `balanced` | **0.804** | 0.521 | **0.632** |

On the **test set** (`balanced`):

```
[[747 288]
 [ 81 293]]      Precision 0.504 | Recall 0.783 | F1 0.614
```

- We now catch **293** churners instead of **209**.
- The price: **288** false alarms instead of **108**, and accuracy drops from 0.806 to 0.738.
- ✅ This is a **trade-off**, not a smarter model. Which one is better depends on the business: is losing a customer more costly than offering an unnecessary discount?

### 🔹 Step 6: Decision Tree — Capacity & Overfitting

`max_depth` is the **capacity knob**: a deeper tree can fit more complex patterns.

| `max_depth` | Train Acc | Test Acc |
|---|---|---|
| `None` (unlimited) | 0.998 | 0.725 ❌ overfitting |
| `5` | 0.802 | 0.794 ✅ |

Searching for the best depth with 5-fold CV (accuracy):

| depth | train | cv |
|---|---|---|
| 1 | 0.735 | 0.729 |
| 2 | 0.791 | 0.783 |
| 3 | 0.791 | **0.787** |
| 5 | 0.802 | 0.782 |
| 8 | 0.836 | 0.771 |
| 12 | 0.916 | 0.745 |
| 20 | 0.995 | 0.728 |

This reproduces the **U-shaped curve** from the lecture: training score keeps rising with capacity, while the CV score rises and then falls.
- depth 1 → **underfitting** (high bias)
- depth ≥ 8 → **overfitting** (high variance)

Repeating the search with **F1** and `class_weight='balanced'`:

| depth | F1 (CV) | std |
|---|---|---|
| 2 | 0.577 | 0.014 |
| 3 | 0.577 | 0.014 |
| **4** | **0.618** | 0.018 |
| 5 | 0.602 | 0.012 |
| 6 | 0.610 | 0.011 |
| 8 | 0.610 | 0.012 |

📝 The best depth changed from 3 to 4 when we changed the metric: **the metric you choose changes the decision.** We picked **`max_depth=4`**: it has the highest score and is among the simplest models.

Final tree on train vs. test: F1 = **0.622** vs **0.619** (tiny gap, no overfitting).

### 🔹 Step 7: Random Forest & SVM

- **Random Forest** builds many trees on random samples and takes a vote. Averaging reduces **variance**, but here every tree is unlimited in depth, so it still memorizes the training data.
- **SVM** finds the separating boundary with the largest margin. It uses distances, so it relies on the scaling done earlier.

---

## 🏆 Final Results

Every model is evaluated on the same held-out test set (1,409 customers).

| Model | Train F1 | Test F1 | Test Recall | Test Precision | Gap |
|---|---|---|---|---|---|
| Logistic (default) | 0.600 | 0.605 | 0.559 | 0.659 | -0.005 |
| Logistic (balanced) | 0.634 | 0.614 | 0.783 | 0.504 | 0.020 |
| Decision Tree (depth 4) | 0.622 | 0.619 | 0.783 | 0.511 | 0.003 |
| Random Forest | 0.996 | 0.558 | 0.503 | 0.627 | **0.438** ⚠️ |
| SVM | 0.651 | 0.620 | 0.781 | 0.514 | 0.031 |

*Gap = Train F1 − Test F1. A large gap signals overfitting.*

---

## 💡 Key Insights

1. 📉 **Accuracy lies on imbalanced data.** 80.6% accuracy looked good, but the model missed ~44% of the customers who actually churn.
2. 🧩 **Four models perform about the same** (Test F1 between 0.605 and 0.620). The differences are smaller than the cross-validation std, so no model is clearly the best.
3. ⚖️ **`class_weight='balanced'` changed the result more than the choice of model.** It moves the model along the precision–recall trade-off.
4. 🌲 **The Random Forest overfit** (Train F1 0.996 vs Test F1 0.558) because its trees had no depth limit. Limiting `max_depth` is the fix.
5. 🪶 **Simpler models were enough.** A depth-4 Decision Tree or a Logistic Regression matches the SVM and Random Forest, and is easier to explain.
6. 🔗 `tenure` and `TotalCharges` are strongly correlated, and customers on **short, month-to-month contracts** are the most likely to leave.
7. 🎯 **Which model to choose depends on the goal.** To catch as many churners as possible, pick a `balanced` Logistic Regression or the depth-4 tree. To limit false alarms, the default Logistic Regression has the best Precision.

---

## 📚 Concepts Used (Theory ↔ Code)

| Lecture concept | Where it appears in the code |
|---|---|
| Generalization (train vs. test error) | Train/Test accuracy and F1 comparisons |
| Underfitting vs. overfitting | Decision Tree depth search, Random Forest gap |
| Capacity | `max_depth` |
| Bias–variance trade-off | U-shaped CV curve, Random Forest |
| Regularization | `C` in Logistic Regression / SVM (`C` is the inverse of λ) |
| Confusion matrix | `confusion_matrix` |
| Precision, Recall, F1 | `precision_score`, `recall_score`, `f1_score` |
| Accuracy on rare events | Baseline of 73.5% vs. 80.6% accuracy |
| Precision–recall trade-off | Threshold tuning, `class_weight` |
| Train / validation / test | CV on train for decisions, test used for final reporting |
| k-fold cross-validation | `cross_val_score(cv=5)` |

---

## 🛠️ Tech Stack

![Python](https://img.shields.io/badge/Python-3.x-blue)
![pandas](https://img.shields.io/badge/pandas-data-informational)
![scikit-learn](https://img.shields.io/badge/scikit--learn-ML-orange)
![seaborn](https://img.shields.io/badge/seaborn-plots-teal)

`pandas` · `numpy` · `seaborn` · `matplotlib` · `scikit-learn` · `Jupyter`

---

## 📖 References

- Goodfellow, Bengio & Courville, *Deep Learning*, §5.2–5.4 and §11.1
- scikit-learn User Guide, §3.4 *Metrics and scoring*
- IBM Telco Customer Churn dataset (Kaggle)

---

## 👤 Author

**Ahmed** — built as a hands-on learning project for the Machine Learning *Model Evaluation* lecture.
