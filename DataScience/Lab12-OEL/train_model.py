
# ============================================================
# AIR UNIVERSITY - KAMRA CAMPUS
# CS-402L: DATA SCIENCE LAB
# LAB 12: OPEN-ENDED LAB
# BICYCLE RENTAL DEMAND PREDICTION
# ============================================================

# ==================== 1. IMPORT LIBRARIES ====================

import os
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer

from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC

from sklearn.metrics import (
    mean_absolute_error,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    ConfusionMatrixDisplay
)

# ==================== 2. PROJECT SETTINGS ====================

DATA_PATH = "data/hour.csv"
MODEL_DIR = "model"
SCREENSHOT_DIR = "screenshots"

THRESHOLD = 100
RANDOM_STATE = 42

os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(SCREENSHOT_DIR, exist_ok=True)

sns.set_theme(style="whitegrid")

# ==================== 3. LOAD DATASET ====================

print("\n========== DATASET INSPECTION ==========")

df = pd.read_csv(DATA_PATH)

print("\nFirst Five Rows:")
print(df.head())

print("\nDataset Shape:", df.shape)

print("\nDataset Information:")
df.info()

print("\nMissing Values:")
print(df.isna().sum())

print("\nDuplicate Records:")
print(df.duplicated().sum())

print("\nStatistical Summary:")
print(df.describe())

# ==================== 4. DATA CLEANING ====================

print("\n========== DATA CLEANING ==========")

df["dteday"] = pd.to_datetime(df["dteday"])

print("Invalid hours:", (~df["hr"].between(0, 23)).sum())
print("Invalid months:", (~df["mnth"].between(1, 12)).sum())
print("Invalid weekdays:", (~df["weekday"].between(0, 6)).sum())
print("Invalid seasons:", (~df["season"].between(1, 4)).sum())
print("Invalid weather:", (~df["weathersit"].between(1, 4)).sum())
print("Invalid temperature:", (~df["temp"].between(0, 1)).sum())
print("Invalid humidity:", (~df["hum"].between(0, 1)).sum())
print("Invalid windspeed:", (~df["windspeed"].between(0, 1)).sum())
print("Negative rental counts:", (df["cnt"] < 0).sum())

before_cleaning = len(df)

# Retain valid observations and sort chronologically
df = df.sort_values(["dteday", "hr"]).reset_index(drop=True)

after_cleaning = len(df)

print("\nCleaning Summary:")
print("Rows before cleaning:", before_cleaning)
print("Rows after cleaning:", after_cleaning)
print("Rows removed:", before_cleaning - after_cleaning)

print("\nDate Range:")
print(df["dteday"].min(), "to", df["dteday"].max())

# ==================== 5. EXPLORATORY DATA ANALYSIS ====================

print("\n========== EXPLORATORY DATA ANALYSIS ==========")

# Average rentals by hour
hour_summary = df.groupby("hr")["cnt"].mean()

print("\nAverage Rentals by Hour:")
print(hour_summary)

plt.figure(figsize=(10, 5))
sns.lineplot(x=hour_summary.index, y=hour_summary.values, marker="o")
plt.title("Average Bicycle Rentals by Hour")
plt.xlabel("Hour of Day")
plt.ylabel("Average Rentals")
plt.xticks(range(24))
plt.tight_layout()
plt.savefig(f"{SCREENSHOT_DIR}/hourly_rental_demand.png", dpi=300)
plt.close()

# Average rentals by weekday
weekday_summary = df.groupby("weekday")["cnt"].mean()

print("\nAverage Rentals by Weekday:")
print(weekday_summary)

plt.figure(figsize=(8, 5))
sns.barplot(x=weekday_summary.index, y=weekday_summary.values)
plt.title("Average Bicycle Rentals by Weekday")
plt.xlabel("Weekday (0 = Sunday)")
plt.ylabel("Average Rentals")
plt.tight_layout()
plt.savefig(f"{SCREENSHOT_DIR}/weekday_rental_demand.png", dpi=300)
plt.close()

# Average rentals by weather
weather_summary = df.groupby("weathersit")["cnt"].mean()

print("\nAverage Rentals by Weather:")
print(weather_summary)

plt.figure(figsize=(8, 5))
sns.barplot(x=weather_summary.index, y=weather_summary.values)
plt.title("Average Bicycle Rentals by Weather")
plt.xlabel("Weather Situation")
plt.ylabel("Average Rentals")
plt.tight_layout()
plt.savefig(f"{SCREENSHOT_DIR}/weather_rental_demand.png", dpi=300)
plt.close()

# ==================== 6. FEATURE SELECTION ====================

print("\n========== FEATURE SELECTION ==========")

features = [
    "season", "mnth", "hr",
    "holiday", "weekday", "workingday",
    "weathersit", "temp", "atemp",
    "hum", "windspeed"
]

categorical_features = [
    "season", "mnth", "hr",
    "holiday", "weekday", "workingday", "weathersit"
]

numerical_features = [
    "temp", "atemp", "hum", "windspeed"
]

X = df[features]

# Regression target
y_regression = df["cnt"]

# Classification target
df["high_demand"] = (df["cnt"] >= THRESHOLD).astype(int)
y_classification = df["high_demand"]

print("\nSelected Features:")
print(features)

print("\nInput Shape:", X.shape)

print("\nClassification Distribution:")
print(y_classification.value_counts())

print("\nClassification Percentages:")
print(y_classification.value_counts(normalize=True) * 100)

# ==================== 7. CHRONOLOGICAL DATA SPLIT ====================

print("\n========== DATA SPLITTING ==========")

total_rows = len(df)

train_end = int(total_rows * 0.60)
validation_end = int(total_rows * 0.80)

X_train = X.iloc[:train_end]
X_val = X.iloc[train_end:validation_end]
X_test = X.iloc[validation_end:]

y_reg_train = y_regression.iloc[:train_end]
y_reg_val = y_regression.iloc[train_end:validation_end]
y_reg_test = y_regression.iloc[validation_end:]

y_cls_train = y_classification.iloc[:train_end]
y_cls_val = y_classification.iloc[train_end:validation_end]
y_cls_test = y_classification.iloc[validation_end:]

print("Training:", len(X_train))
print("Validation:", len(X_val))
print("Testing:", len(X_test))

for name, target in [
    ("Training", y_cls_train),
    ("Validation", y_cls_val),
    ("Testing", y_cls_test)
]:
    print(f"\n{name} Class Counts:")
    print(target.value_counts())

    assert set(target.unique()) == {0, 1}, (
        f"Both classes must occur in {name} data."
    )

print("\nBoth classes are present in all partitions.")

# ==================== 8. PREPROCESSING PIPELINES ====================

def create_preprocessor(scale_numeric=True):

    categorical_transformer = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore"))
    ])

    numerical_steps = [
        ("imputer", SimpleImputer(strategy="median"))
    ]

    if scale_numeric:
        numerical_steps.append(
            ("scaler", StandardScaler())
        )

    numerical_transformer = Pipeline(steps=numerical_steps)

    return ColumnTransformer(transformers=[
        ("cat", categorical_transformer, categorical_features),
        ("num", numerical_transformer, numerical_features)
    ])

# ==================== 9. LINEAR REGRESSION ====================

print("\n========== LINEAR REGRESSION ==========")

regression_pipeline = Pipeline(steps=[
    ("preprocessor", create_preprocessor(scale_numeric=True)),
    ("model", LinearRegression())
])

# Train using training data
regression_pipeline.fit(X_train, y_reg_train)

# Validation prediction
reg_val_predictions = regression_pipeline.predict(X_val)

# Validation MAE
reg_val_mae = mean_absolute_error(
    y_reg_val, reg_val_predictions
)

# Median baseline
baseline_value = y_reg_train.median()

baseline_predictions = np.full(
    len(y_reg_val), baseline_value
)

baseline_mae = mean_absolute_error(
    y_reg_val, baseline_predictions
)

print("Training Median:", baseline_value)
print("Linear Regression Validation MAE:", round(reg_val_mae, 2))
print("Median Baseline Validation MAE:", round(baseline_mae, 2))

print(
    "Regression Improvement:",
    round(baseline_mae - reg_val_mae, 2),
    "rentals"
)

# ==================== 10. CLASSIFICATION MODELS ====================

print("\n========== CLASSIFIER COMPARISON ==========")

classifiers = {
    "Logistic Regression": LogisticRegression(
        max_iter=2000,
        random_state=RANDOM_STATE
    ),

    "Decision Tree": DecisionTreeClassifier(
        max_depth=12,
        min_samples_leaf=5,
        random_state=RANDOM_STATE
    ),

    "Random Forest": RandomForestClassifier(
        n_estimators=200,
        max_depth=15,
        min_samples_leaf=3,
        random_state=RANDOM_STATE,
        n_jobs=-1
    ),

    "SVM": SVC(
        kernel="rbf",
        C=1.0,
        random_state=RANDOM_STATE
    )
}

results = []
trained_classifiers = {}

for name, classifier in classifiers.items():

    print(f"\nTraining {name}...")

    pipeline = Pipeline(steps=[
        ("preprocessor", create_preprocessor(
            scale_numeric=name in ["Logistic Regression", "SVM"]
        )),
        ("model", classifier)
    ])

    pipeline.fit(X_train, y_cls_train)

    predictions = pipeline.predict(X_val)

    accuracy = accuracy_score(y_cls_val, predictions)
    precision = precision_score(
        y_cls_val, predictions, zero_division=0
    )
    recall = recall_score(
        y_cls_val, predictions, zero_division=0
    )
    f1 = f1_score(
        y_cls_val, predictions, zero_division=0
    )

    results.append({
        "Model": name,
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall,
        "F1 Score": f1
    })

    trained_classifiers[name] = pipeline

    print("Accuracy:", round(accuracy, 4))
    print("Precision:", round(precision, 4))
    print("Recall:", round(recall, 4))
    print("F1 Score:", round(f1, 4))

# Comparison table
results_df = pd.DataFrame(results)

print("\n========== VALIDATION COMPARISON TABLE ==========")
print(results_df.round(4).to_string(index=False))

results_df.to_csv(
    f"{SCREENSHOT_DIR}/classifier_comparison.csv",
    index=False
)

# ==================== 11. SELECT BEST CLASSIFIER ====================

# Primary metric: Recall
# Missing a real high-demand situation is costly.

results_df = results_df.sort_values(
    by=["Recall", "Precision", "F1 Score"],
    ascending=False
).reset_index(drop=True)

best_model_name = results_df.iloc[0]["Model"]

best_classifier = trained_classifiers[best_model_name]

print("\n========== SELECTED CLASSIFIER ==========")
print("Selected Model:", best_model_name)
print("Primary Selection Metric: Recall")
print("Validation Recall:", round(results_df.iloc[0]["Recall"], 4))

# Plot classifier comparison
plot_df = results_df.melt(
    id_vars="Model",
    value_vars=["Accuracy", "Precision", "Recall", "F1 Score"],
    var_name="Metric",
    value_name="Score"
)

plt.figure(figsize=(11, 6))
sns.barplot(data=plot_df, x="Model", y="Score", hue="Metric")
plt.title("Classifier Performance Comparison")
plt.ylim(0, 1)
plt.xticks(rotation=15)
plt.tight_layout()
plt.savefig(
    f"{SCREENSHOT_DIR}/classifier_comparison.png",
    dpi=300
)
plt.close()

# ==================== 12. FINAL TEST EVALUATION ====================

print("\n========== FINAL TEST EVALUATION ==========")

# Regression test evaluation
reg_test_predictions = regression_pipeline.predict(X_test)

test_mae = mean_absolute_error(
    y_reg_test, reg_test_predictions
)

# Selected classifier test evaluation
cls_test_predictions = best_classifier.predict(X_test)

test_accuracy = accuracy_score(
    y_cls_test, cls_test_predictions
)

test_precision = precision_score(
    y_cls_test, cls_test_predictions, zero_division=0
)

test_recall = recall_score(
    y_cls_test, cls_test_predictions, zero_division=0
)

test_f1 = f1_score(
    y_cls_test, cls_test_predictions, zero_division=0
)

print("\nRegression Test MAE:", round(test_mae, 2), "rentals")

print("\nSelected Classifier:", best_model_name)
print("Test Accuracy:", round(test_accuracy, 4))
print("Test Precision:", round(test_precision, 4))
print("Test Recall:", round(test_recall, 4))
print("Test F1 Score:", round(test_f1, 4))

# Confusion matrix
cm = confusion_matrix(
    y_cls_test,
    cls_test_predictions,
    labels=[0, 1]
)

print("\nConfusion Matrix:")
print(cm)

disp = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=["Below Threshold", "High Demand"]
)

disp.plot(cmap="Blues", values_format="d")
plt.title("Confusion Matrix - Selected Classifier")
plt.tight_layout()
plt.savefig(
    f"{SCREENSHOT_DIR}/confusion_matrix.png",
    dpi=300
)
plt.close()

# Regression actual vs predicted plot
plt.figure(figsize=(8, 6))

plt.scatter(
    y_reg_test,
    reg_test_predictions,
    alpha=0.4
)

minimum = min(y_reg_test.min(), reg_test_predictions.min())
maximum = max(y_reg_test.max(), reg_test_predictions.max())

plt.plot(
    [minimum, maximum],
    [minimum, maximum],
    linestyle="--"
)

plt.title("Actual vs Predicted Bicycle Rentals")
plt.xlabel("Actual Rentals")
plt.ylabel("Predicted Rentals")
plt.tight_layout()

plt.savefig(
    f"{SCREENSHOT_DIR}/regression_predictions.png",
    dpi=300
)
plt.close()

# ==================== 13. SAVE FINAL MODELS ====================

print("\n========== SAVING MODELS ==========")

model_package = {
    "regression_model": regression_pipeline,
    "classification_model": best_classifier,

    "regression_model_name": "Linear Regression",
    "classification_model_name": best_model_name,

    "input_features": features,

    "feature_units": {
        "season": "Category (1-4)",
        "yr": "Category (0-1)",
        "mnth": "Month (1-12)",
        "hr": "Hour (0-23)",
        "holiday": "Binary (0-1)",
        "weekday": "Day (0-6)",
        "workingday": "Binary (0-1)",
        "weathersit": "Category (1-4)",
        "temp": "Normalized (0-1)",
        "atemp": "Normalized (0-1)",
        "hum": "Normalized (0-1)",
        "windspeed": "Normalized (0-1)"
    },

    "threshold": THRESHOLD,

    "class_labels": {
        0: "Below Capacity",
        1: "High Demand - Capacity Threshold Reached"
    },

    "validation_regression_mae": float(reg_val_mae),
    "baseline_validation_mae": float(baseline_mae),
    "test_regression_mae": float(test_mae),

    "test_classification_metrics": {
        "accuracy": float(test_accuracy),
        "precision": float(test_precision),
        "recall": float(test_recall),
        "f1_score": float(test_f1)
    },

    "confusion_matrix": cm.tolist()
}

joblib.dump(
    model_package,
    f"{MODEL_DIR}/models.joblib"
)

print("Both pipelines and metadata saved successfully.")
print("Location: model/models.joblib")

# ==================== 14. COMPLETION ====================

print("\n========== PROJECT TRAINING COMPLETED ==========")

print("Dataset rows:", len(df))
print("Selected Regression Model: Linear Regression")
print("Selected Classifier:", best_model_name)
print("Classification Threshold:", THRESHOLD)
print("Regression Test MAE:", round(test_mae, 2))
print("Classification Test Recall:", round(test_recall, 4))

print("\nGenerated files:")
print("- model/models.joblib")
print("- outputs/hourly_rental_demand.png")
print("- outputs/weekday_rental_demand.png")
print("- outputs/weather_rental_demand.png")
print("- outputs/classifier_comparison.png")
print("- outputs/confusion_matrix.png")
print("- outputs/regression_predictions.png")
print("- outputs/classifier_comparison.csv")
