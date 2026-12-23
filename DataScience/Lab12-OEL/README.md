# Lab 12 – Open-Ended Lab
## Bicycle Rental Demand Prediction System

**Air University Islamabad – Aerospace and Aviation Campus Kamra**

| Detail | Information |
|---|---|
| Course | Data Science Lab |
| Course Code | CS-402L |
| Semester | BSCS – VII |
| Lab Instructor | Mustajab Hussain |
| Student | Rameen Roshni |
| Registration ID | 235123 |
| Project | Bicycle Rental Demand Prediction |

---

## 1. Project Overview

This project develops a Streamlit-based prediction website for bicycle rental operators.

The system provides two predictions using the same input:

1. **Rental Estimation:** Estimates the expected number of bicycle rentals using Linear Regression.
2. **Demand Classification:** Determines whether rental demand is likely to reach or exceed the available capacity of 100 bicycles using Logistic Regression or the selected classifier.

The objective is to help operators plan bicycle availability and identify potential capacity shortages.

## 2. User Need and Decision

**Target User:** Bicycle rental operator.

**Decision:** Determine the expected rental demand and whether additional bicycles should be arranged.

**Capacity Threshold:** 100 rentals.

- Below 100: Normal Demand.
- 100 or above: High Demand.

The threshold represents the assumed operational capacity of the rental service.

## 3. Dataset

**Dataset:** Bike Sharing Dataset – Hourly Data (`hour.csv`).

**Source:** [UCI Machine Learning Repository – Bike Sharing Dataset](https://archive.ics.uci.edu/dataset/275/bike+sharing+dataset)

| Property | Value |
|---|---|
| Total observations | 17,379 |
| Original features | 17 |
| Time period | 2011–2012 |
| Regression target | `cnt` |
| Classification threshold | 100 rentals |
| Missing values | 0 |
| Duplicate records | 0 |

## 4. Data Investigation and Cleaning

Pandas was used to inspect the dataset through:

- `df.info()`
- `df.isna().sum()`
- `df.duplicated().sum()`
- `df.describe()`

Domain-based validation was also performed for hours, months, weekdays, seasons, weather conditions, environmental measurements and rental counts.

### Cleaning Summary

| Measurement | Result |
|---|---:|
| Rows before cleaning | 17,379 |
| Rows after cleaning | 17,379 |
| Rows removed | 0 |
| Missing values | 0 |
| Duplicate records | 0 |

No records required removal because the dataset passed the selected validation checks.

The fields `casual` and `registered` were excluded because their sum directly reveals the total rental target `cnt`. Identifier and date fields were also excluded.

## 5. Exploratory Data Analysis

Pandas grouping was used to investigate rental demand by hour, weekday and weather condition.

Important observations:

- Average rentals peak around 5 PM.
- Morning commuting hours also show increased demand.
- Severe weather conditions are associated with lower average rentals.

Generated visualizations are available in the `outputs/` directory.

## 6. Feature Selection

The following 11 features were selected:

`season`, `mnth`, `hr`, `holiday`, `weekday`, `workingday`, `weathersit`, `temp`, `atemp`, `hum`, `windspeed`.

The original dataset's year field was excluded from the user inputs and model features.

### Target Variables

| Task | Target | Definition |
|---|---|---|
| Regression | `cnt` | Total hourly rentals |
| Classification | `high_demand` | 1 if rentals ≥ 100, otherwise 0 |

## 7. Data Splitting

The dataset was divided into three independent partitions.

| Partition | Records | Percentage |
|---|---:|---:|
| Training | 10,427 | 60% |
| Validation | 3,476 | 20% |
| Testing | 3,476 | 20% |
| **Total** | **17,379** | **100%** |

A stratified split was used for classification, with the same partitions used for all models.

Both classes were present in all partitions.

Random seed: **[Enter the random_state used in train_model.py]**

## 8. Regression Model

Linear Regression was trained to estimate the hourly rental quantity.

Its performance was compared against a baseline that always predicts the training-set median.

### Validation Results

| Model | MAE (Rentals) |
|---|---:|
| Median Baseline | 199.60 |
| Linear Regression | 115.01 |

Linear Regression achieved a lower MAE than the baseline.

### Independent Test Result

| Metric | Result |
|---|---:|
| Selected Model | Linear Regression |
| Test MAE | 115.53 rentals |

## 9. Classification Model Comparison

Four classifiers were trained and evaluated using the validation partition.

**Primary selection metric: Recall**

Recall was selected because missing a potential capacity shortage may result in insufficient bicycle availability.

### Validation Comparison

| Classifier | Accuracy | Precision | Recall | F1 Score |
|---|---:|---:|---:|---:|
| Logistic Regression | 0.9079 | 0.9681 | 0.8996 | 0.9326 |
| Decision Tree | 0.9220 | 0.9640 | 0.9244 | 0.9438 |
| Random Forest | 0.9310 | 0.9625 | 0.9390 | 0.9506 |
| SVM | 0.9261 | 0.9867 | 0.9078 | 0.9456 |

**Selected Classifier: Random Forest**

Random Forest achieved the highest validation recall of 0.9390 and was selected to identify potential high-demand periods.

## 10. Final Test Evaluation

Both selected pipelines were evaluated on the reserved test partition.

### Regression

| Metric | Value |
|---|---:|
| Model | Linear Regression |
| Test MAE | 115.53 rentals |

### Classification

| Metric | Value |
|---|---:|
| Model | Random Forest |
| Accuracy | 0.9056 |
| Precision | 0.9687 |
| Recall | 0.8901 |
| F1 Score | 0.9277 |

### Confusion Matrix

| Actual / Predicted | Normal (0) | High (1) |
|---|---:|---:|
| Normal (0) | 1043 | 68 |
| High (1) | 260 | 2105 |

## 11. Streamlit Website

The website accepts rental conditions and generates both predictions from a single input.

**Main functionalities:**

- Date and hour selection.
- Holiday and working-day information.
- Weather and environmental inputs.
- Input validation.
- Rental quantity estimation.
- Separate high-demand classification alert.
- Clear prediction results and model limitations.

Both fitted pipelines are loaded using `st.cache_resource`. The application does not retrain models during prediction.

## 12. Testing and Verification

Three browser checks are required.

| Test | Input | Expected Behaviour |
|---|---|---|
| Low demand | December, 4 AM, low temperature | Normal demand prediction |
| High demand | December, 5 PM, moderate temperature | High demand prediction |
| Invalid input | Month = 15 | Validation error; prediction hidden |

### Direct Python Verification

The following observations were also tested directly against the saved pipelines.

**Low Demand Test**

- Regression estimate: -5.82 rentals.
- Classification: 0 – Normal Demand.

**High Demand Test**

- Regression estimate: 407.96 rentals.
- Classification: 1 – High Demand.

The website outputs should match these direct Python predictions before rounding.

**Invalid input browser result:** [Insert the verified result after testing.]

## 13. Model Limitation

The regression model may generate unrealistic negative estimates because Linear Regression is not constrained to non-negative outputs.

Additionally, the dataset covers 2011–2012. Therefore, predictions for present-day operations should be treated as estimates based on historical patterns, not guaranteed real-time demand.

The classification and regression models optimize different objectives, so their outputs may occasionally disagree.

## 14. Project Structure

```text
Lab12-OEL/
│
├── app.py
├── train_model.py
├── requirements.txt
├── README.md
├── hour.csv
│
├── model/
│   └── models.joblib
│
└── outputs/
    ├── cleaning_summary.png
    ├── data_splitting.png
    ├── feature_preparation.png
    ├── hourly_rental_demand.png
    ├── weekday_rental_demand.png
    ├── weather_rental_demand.png
    ├── classifier_comparison.png
    ├── classifier_selection.png
    ├── confusion_matrix.png
    ├── linear_regression_results.png
    ├── regression_predictions.png
    ├── test_low_demand.png
    ├── test_high_demand.png
    ├── test_invalid_input.png
    ├── verify_predictions.png
    ├── ui_ss1.png
    └── ui_ss2.png
```

*Generated model files are excluded from GitHub and recreated using the training script.*

## 15. Installation and Execution

Install dependencies:

```bash
python -m pip install -r requirements.txt
```

Train the models:

```bash
python train_model.py
```

Launch the website:

```bash
python -m streamlit run app.py
```

Open the local URL displayed in the terminal.

