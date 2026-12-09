# Hotel Reservation Cancellation Prediction

DATA 3402 - 001

This project compares Logistic Regression, Random Forest, and HistGradientBoosting models to predict hotel reservation cancellations using data from the [Kaggle Reservation Cancellation Competition](https://www.kaggle.com/competitions/playground-series-s3e7/submissions).


---

## Project Overview
In this project, I built a machine learning pipeline to predict hotel reservation cancellations using booking details and guest history from Kaggle Playground Series S3E7. After exploring the data and engineering a few domain features, I tested Logistic Regression, Random Forest, and HistGradientBoosting models. My tuned HistGradientBoosting model came out on top with a **0.89586** validation ROC-AUC (up from the **0.84973** baseline) and earned **0.90508** public and **0.89870** private ROC-AUC scores on Kaggle.

---

![Python](https://img.shields.io/badge/Python-3.10%2B-blue?logo=python&logoColor=white)
![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-1.x-F7931E?logo=scikit-learn&logoColor=white)
![Kaggle](https://img.shields.io/badge/Kaggle-Playground%20S3E7-20BEFF?logo=kaggle&logoColor=white)
![Public ROC-AUC](https://img.shields.io/badge/Public%20ROC--AUC-0.90508-brightgreen)

This project compares Logistic Regression, Random Forest, and HistGradientBoosting models to predict hotel reservation cancellations using data from the [Kaggle Reservation Cancellation Competition](https://www.kaggle.com/competitions/playground-series-s3e7/submissions).

---

## Project Overview
In this project, I built a machine learning pipeline to predict hotel reservation cancellations using booking details and guest history from Kaggle Playground Series S3E7. After exploring the data and engineering a few domain features, I tested Logistic Regression, Random Forest, and HistGradientBoosting models. My tuned HistGradientBoosting model came out on top with a **0.89586** validation ROC-AUC (up from the **0.84973** baseline) and earned **0.90508** public and **0.89870** private ROC-AUC scores on Kaggle.

---

## Phase 1: Data Loading & Dataset Overview
- **Source:** Kaggle Playground Series S3E7 (`train.csv`, `test.csv`, `sample_submission.csv`)
- **Training Set:** `42,100` reservations across `19` columns (`id`, 17 predictive features, `booking_status`)
- **Test Set:** `28,068` reservations across `18` columns
- **Target Variable:** `booking_status` (`0` = Not Canceled `~61%`, `1` = Canceled `~39%`)
- **Data Quality:** `0` missing values across both train and test sets

### Key Predictive Features
| Feature | Type | Description |
| :--- | :--- | :--- |
| `lead_time` | Numerical | Days elapsed between booking date and arrival date |
| `avg_price_per_room` | Numerical | Average daily room rate (EUR) |
| `no_of_special_requests` | Discrete | Number of special requests made by the guest |
| `market_segment_type` | Categorical | Booking channel (Online, Offline, Corporate, Complementary, Aviation) |
| `repeated_guest` | Binary | Whether the guest has stayed at the hotel previously (`0` or `1`) |
| `no_of_previous_cancellations` | Discrete | Count of prior bookings canceled by the guest |

---

## Phase 2: Exploratory Data Analysis (EDA)
To understand which booking attributes drive cancellations, I computed Pearson correlations against `booking_status` across all 17 features:
- **Positive Drivers (Higher Cancellation Risk):** Longer `lead_time` and higher `avg_price_per_room` showed the strongest positive correlation with cancellations.
- **Negative Drivers (Lower Cancellation Risk):** Higher `no_of_special_requests` and being a `repeated_guest` strongly correlated with guests keeping their reservations.

---

## Phase 3: Data Preprocessing & Validation Split
- **Feature & Target Separation:** Dropped `id` and isolated `booking_status` as the binary target (`y`).
- **Stratified Train/Validation Split:** Split the training data 80/20 (`33,680` training rows, `8,420` validation rows) using `stratify=y` and `random_state=42` prior to fitting any transformers to prevent data leakage.
- **Scikit-Learn `ColumnTransformer`:**
  - `StandardScaler()` applied to numerical features.
  - `OneHotEncoder(handle_unknown='ignore')` applied to integer-encoded categorical features (`type_of_meal_plan`, `room_type_reserved`, `market_segment_type`, `arrival_month`).

---

## Phase 4: Baseline & Model Exploration
All models were trained inside a unified `Pipeline` and evaluated on the exact same validation set using **ROC-AUC** (`roc_auc_score` on `predict_proba()[:, 1]`):

| Model | Validation ROC-AUC | Training Time | Notes |
| :--- | :---: | :---: | :--- |
| **HistGradientBoosting** | **`0.89563`** | `0.83s` | Strongest out-of-the-box model |
| Random Forest | `0.88577` | `1.11s` | 200 trees (`max_depth=12`) |
| Logistic Regression (Baseline) | `0.84973` | `1.44s` | Linear baseline with scaled features |

---

## Phase 5: Feature Engineering & Hyperparameter Tuning
To push performance further, I created five domain-specific features and tuned `HistGradientBoostingClassifier` using 5-fold `StratifiedKFold` `RandomizedSearchCV` (`n_iter=15`, `scoring='roc_auc'`):
- **Engineered Features:**
  - `total_nights` = `no_of_week_nights` + `no_of_weekend_nights`
  - `total_guests` = `no_of_adults` + `no_of_children`
  - `total_booking_cost` = `avg_price_per_room` × `total_nights`
  - `lead_time_per_night` = `lead_time` / (`total_nights` + 1)
  - `prev_cancel_ratio` = ratio of past cancellations to total previous bookings
- **Best Hyperparameters:** `learning_rate=0.05`, `max_iter=400`, `max_leaf_nodes=63`, `min_samples_leaf=100`, `l2_regularization=5.0`
- **Tuning Results:** Achieved a **5-fold CV ROC-AUC of `0.89387`** and improved validation ROC-AUC to **`0.89586`**.

---

## Phase 6: Final Evaluation & Kaggle Submission
1. **Validation ROC Curve:** Plotted `RocCurveDisplay` on the held-out validation set to verify probability ranking across all classification thresholds.
2. **Full-Dataset Retraining:** Applied the feature engineering pipeline to 100% of `train.csv` (`42,100` rows) and refit the winning model.
3. **Submission & Leaderboard Scores:** Exported `28,068` test probability predictions to `submission.csv` (mean predicted cancellation probability: `0.3894`) and submitted via the Kaggle API, achieving:
   - **Public Leaderboard ROC-AUC:** **`0.90508`**
   - **Private Leaderboard ROC-AUC:** **`0.89870`**

---

---
