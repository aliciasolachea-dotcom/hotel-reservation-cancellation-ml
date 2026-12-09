# Hotel Reservation Cancellation Prediction

DATA 3402 - 001

This project compares Logistic Regression, Random Forest, and HistGradientBoosting models to predict hotel reservation cancellations using data from the [Kaggle Reservation Cancellation Competition](https://www.kaggle.com/competitions/playground-series-s3e7/submissions).


---

## Project Overview
In this project, I built a machine learning pipeline to predict hotel reservation cancellations using booking details and guest history from Kaggle Playground Series S3E7. After exploring the data and engineering a few domain features, I tested Logistic Regression, Random Forest, and HistGradientBoosting models. My tuned HistGradientBoosting model came out on top with a **0.89586** validation ROC-AUC (up from the **0.84973** baseline) and earned **0.90508** public and **0.89870** private ROC-AUC scores on Kaggle.

---

# Hotel Reservation Cancellation Prediction

DATA 3402 - Python for Data Science II

This project compares Logistic Regression, Random Forest, and HistGradientBoosting models to predict hotel reservation cancellations using data from the [Kaggle Reservation Cancellation Competition](https://www.kaggle.com/competitions/playground-series-s3e7/submissions).

## Overview

Tuned HistGradientBoosting with engineered domain features achieved the best validation ROC-AUC of 0.89586 compared to the Logistic Regression baseline of 0.84973. The goal of this project was to predict hotel reservation cancellations using booking details and customer characteristics. I explored and preprocessed the data before comparing Logistic Regression, Random Forest, and HistGradientBoosting models, followed by feature engineering and hyperparameter tuning. When retrained on the full dataset, the selected model received public and private Kaggle ROC-AUC scores of 0.90508 and 0.89870, respectively.

## Summary of Work Done

### Data

The dataset was obtained from the [Kaggle Reservation Cancellation Competition](https://www.kaggle.com/competitions/playground-series-s3e7/submissions). The data is provided in CSV format.

- Labeled observations: 42,100
- Kaggle test observations: 28,068
- Predictor features: 17
- Numerical features: 13
- Categorical features: 4
- Target variable: `booking_status`

The target has two classes:

| Class | Observations | Percentage |
| :---: | :---: | :---: |
| 0 | 25,596 | 60.80% |
| 1 | 16,504 | 39.20% |

The labeled dataset was divided using stratified sampling with a random seed of 42 to maintain similar class proportions across the training and validation subsets.

| Subset | Observations | Percentage |
| :--- | :---: | :---: |
| Training | 33,680 | 80% |
| Validation | 8,420 | 20% |

The full data exploration and modeling workflow is available in [kaggle project alicia solache.ipynb](kaggle%20project%20alicia%20solache.ipynb).

### Data Cleaning and Preprocessing

No missing values or duplicate IDs were found across the training or test sets. The `id` column was removed from the predictors because it only identifies individual reservations.

To prevent data leakage, all preprocessing steps were fit strictly on the training split inside a Scikit-Learn `ColumnTransformer`:

- Numerical features were standardized using `StandardScaler`.
- Integer-encoded categorical features (`type_of_meal_plan`, `room_type_reserved`, `market_segment_type`, `arrival_month`) were encoded using `OneHotEncoder(handle_unknown='ignore')`.

### Exploratory Data Analysis

Pearson correlation analysis against `booking_status` revealed clear behavioral trends across the booking features:

- Longer `lead_time` and higher `avg_price_per_room` had the strongest positive correlation with cancellations.
- Higher `no_of_special_requests` and `repeated_guest` status strongly correlated with guests keeping their reservations.

![Feature Correlation with Booking Cancellation](feature_correlation.png)

## Problem Formulation

The problem is a binary classification task.

- Input: 17 features describing hotel reservations and customer characteristics.
- Output: The predicted probability of `booking_status = 1`.
- Primary evaluation metric: ROC-AUC, the metric used by the Kaggle competition.

## Models

Logistic Regression was chosen as a linear classification baseline with scaled numerical features and one-hot encoded categorical variables.

Random Forest (200 trees, `max_depth=12`, `random_state=42`) was chosen to capture nonlinear relationships and feature interactions.

HistGradientBoosting was evaluated next because histogram-based gradient boosting handles large tabular datasets efficiently and captures complex nonlinear patterns.

## Feature Engineering and Hyperparameter Tuning

To improve predictive power beyond the raw features, five domain-specific features were engineered:

- `total_nights`: sum of `no_of_week_nights` and `no_of_weekend_nights`
- `total_guests`: sum of `no_of_adults` and `no_of_children`
- `total_booking_cost`: product of `avg_price_per_room` and `total_nights`
- `lead_time_per_night`: ratio of `lead_time` to `total_nights + 1`
- `prev_cancel_ratio`: ratio of `no_of_previous_cancellations` to total prior bookings

`HistGradientBoostingClassifier` was then tuned using 5-fold `StratifiedKFold` `RandomizedSearchCV` (`n_iter=15`, `scoring='roc_auc'`), selecting `learning_rate=0.05`, `max_iter=400`, `max_leaf_nodes=63`, `min_samples_leaf=100`, and `l2_regularization=5.0`.

## Performance Comparison

ROC-AUC was used as the primary evaluation metric because it measures how well the model distinguishes between the two classes across different classification thresholds. A ROC-AUC of 0.5 represents random ranking, while 1.0 represents perfect ranking.

### Validation Results

| Model | Validation ROC-AUC | Training Time (s) |
| :--- | :---: | :---: |
| Logistic Regression (Baseline) | 0.84973 | 1.44 |
| Random Forest | 0.88577 | 1.11 |
| HistGradientBoosting (Default) | 0.89563 | 0.83 |
| **HistGradientBoosting (Tuned + FE)** | **0.89586** | — |

Tuned HistGradientBoosting with domain features was selected because it achieved the highest validation ROC-AUC of 0.89586 and a 5-fold cross-validation ROC-AUC of 0.89387.

![Validation ROC Curve](roc_curve.png)

The ROC curve shows strong separation above the random-guessing diagonal across all classification thresholds.

## Kaggle Submission

After evaluating the selected Tuned HistGradientBoosting model, I retrained it using all 42,100 labeled observations and generated predicted cancellation probabilities for the 28,068 Kaggle test observations (mean predicted probability: 0.3894).

| Kaggle Metric | ROC-AUC |
| :--- | :---: |
| Public Score | 0.90508 |
| Private Score | 0.89870 |

Both scores were consistent with the validation ROC-AUC of 0.89586, indicating that the model generalizes well to unseen data.

[Kaggle Competition Submissions](https://www.kaggle.com/competitions/playground-series-s3e7/submissions)

## Conclusion

Gradient boosted trees outperformed both Logistic Regression and Random Forest in terms of ROC-AUC.

Lead time, average room price, number of special requests, and repeat guest status were the strongest predictors of reservation cancellations.

Engineering domain features around stay length, total booking cost, and prior cancellation ratio combined with 5-fold cross-validated tuning produced the strongest generalization on both validation and Kaggle test sets.

## Repository Overview

- `README.md` : Project overview, methodology, and results.
- `kaggle project alicia solache.ipynb` : Data loading, exploration, preprocessing, model training, tuning, and submission generation.
- `submission.csv` : Final predicted probabilities submitted to Kaggle.
- `feature_correlation.png` : Pearson correlation bar chart of features against `booking_status`.
- `roc_curve.png` : Validation ROC curve for the tuned HistGradientBoosting model.
- `.gitignore` : Files excluded from the GitHub repository.

## Software Setup

The project was developed using Python and Jupyter Notebook.

Required libraries:

- NumPy
- Pandas
- Matplotlib
- Seaborn
- Scikit-learn
- Jupyter Notebook

## References

- [Kaggle Reservation Cancellation Competition](https://www.kaggle.com/competitions/playground-series-s3e7/submissions)
- [Scikit-learn Documentation](https://scikit-learn.org/stable/)
- [Pandas Documentation](https://pandas.pydata.org/docs/)
- [Matplotlib Documentation](https://matplotlib.org/stable/)
