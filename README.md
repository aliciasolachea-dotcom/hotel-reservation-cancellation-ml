# Hotel Reservation Cancellation Prediction

![Python](https://img.shields.io/badge/Python-3.10%2B-blue?logo=python&logoColor=white)
![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-1.x-F7931E?logo=scikit-learn&logoColor=white)
![Kaggle](https://img.shields.io/badge/Kaggle-Playground%20S3E7-20BEFF?logo=kaggle&logoColor=white)
![ROC-AUC](https://img.shields.io/badge/Public%20ROC--AUC-0.90508-brightgreen)

An end-to-end machine learning classification pipeline built to predict whether a hotel reservation will be canceled (`booking_status`), created for the [Kaggle Playground Series — Season 3, Episode 7](https://www.kaggle.com/competitions/playground-series-s3e7) competition.

---

## Table of Contents
- [Project Overview](#project-overview)
- [Dataset Overview](#dataset-overview)
- [Exploratory Data Analysis (EDA)](#exploratory-data-analysis-eda)
- [Preprocessing & Feature Engineering](#preprocessing--feature-engineering)
- [Model Comparison & Results](#model-comparison--results)
- [Repository Structure](#repository-structure)
- [How to Run Locally](#how-to-run-locally)

---

## Project Overview
In this project, I built a machine learning pipeline to predict hotel reservation cancellations using booking details and guest history from Kaggle Playground Series S3E7. After exploring the data and engineering a few domain features, I tested Logistic Regression, Random Forest, and HistGradientBoosting models. My tuned HistGradientBoosting model came out on top with a **0.89586** validation ROC-AUC (up from the **0.84973** baseline) and earned **0.90508** public and **0.89870** private ROC-AUC scores on Kaggle.

---

## Dataset Overview
- **Source:** Kaggle Playground Series S3E7 (`train.csv` & `test.csv`)
- **Training Samples:** `42,100` reservations across `19` columns (`id`, 17 features, `booking_status`)
- **Test Samples:** `28,068` reservations across `18` columns
- **Target Distribution:** `0` = Not Canceled (`~61%`), `1` = Canceled (`~39%`)
- **Missing Values:** `0` null values across both datasets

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

## Exploratory Data Analysis (EDA)
Key behavioral patterns discovered during visual and statistical exploration:
- **Lead Time:** Reservations booked months in advance have a dramatically higher cancellation rate than short-notice bookings.
- **Special Requests:** Guests who submit at least one special request (`no_of_special_requests >= 1`) cancel far less often than guests with zero requests.
- **Repeat Loyalty:** Returning guests (`repeated_guest == 1`) exhibit an almost zero cancellation rate compared to first-time guests.
- **Room Rate & Channel:** Higher `avg_price_per_room` and online travel agency bookings show elevated cancellation risk.

---

## Preprocessing & Feature Engineering
1. **Data Splitting:** Stratified 80/20 train-validation split (`random_state=42`) to preserve target class balance and prevent data leakage.
2. **Scikit-Learn Pipeline:** Built a `ColumnTransformer` combining `StandardScaler` for continuous features and `OneHotEncoder(handle_unknown='ignore')` for nominal categorical codes (`type_of_meal_plan`, `room_type_reserved`, `market_segment_type`, `arrival_month`).
3. **Engineered Domain Features:**
   - `total_nights` = `no_of_week_nights` + `no_of_weekend_nights`
   - `total_guests` = `no_of_adults` + `no_of_children`
   - `total_booking_cost` = `avg_price_per_room` × `total_nights`
   - `lead_time_per_night` = `lead_time` / (`total_nights` + 1)
   - `prev_cancel_ratio` = ratio of past cancellations to total prior bookings
4. **Hyperparameter Optimization:** 5-fold `StratifiedKFold` `RandomizedSearchCV` optimizing `roc_auc` over `learning_rate`, `max_iter`, `max_leaf_nodes`, `min_samples_leaf`, and `l2_regularization`.

---

## Model Comparison & Results
All models were benchmarked on the exact same stratified validation split using **ROC-AUC** (`predict_proba()[:, 1]`):

| Model | Validation ROC-AUC | Kaggle Leaderboard ROC-AUC | Notes |
| :--- | :---: | :---: | :--- |
| Logistic Regression (Baseline) | `0.84973` | — | Linear baseline with scaled features |
| Random Forest | `0.88577` | — | 200 trees (`max_depth=12`) |
| HistGradientBoosting (Default) | `0.89563` | — | Gradient boosting baseline |
| **HistGradientBoosting (Tuned + FE)** | **`0.89586`** | **`0.90508` Public** (`0.89870` Private) | Best model retrained on 100% of training data |

### Key Takeaways
- Switching from a linear model (`0.84973`) to gradient boosted trees (`0.89586`) boosted validation ROC-AUC by **+0.04613**, capturing non-linear relationships across lead time, room pricing, and special requests.
- Retraining the tuned pipeline on the full training set achieved **`0.90508` Public ROC-AUC** (`0.89870` Private ROC-AUC) on Kaggle.

---

## Repository Structure
```text
├── kaggle project alicia solache.ipynb   # Full EDA, preprocessing, modeling, and evaluation notebook
├── submission.csv                        # Final test probability predictions submitted to Kaggle
├── .gitignore                            # Python ignore rules
└── README.md                             # Project documentation and results
