import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import (
    confusion_matrix,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score
)
# 1. Load dataset
df = pd.read_csv("bank.csv", sep=";")
print("Dataset rows:", len(df))
# 2. Select numerical and categorical features
numeric = ["balance", "campaign"]
categorical = ["education", "marital"]
X = df[numeric + categorical]
# Convert target into numerical values
y = df["y"].map({"no": 0, "yes": 1})
# 3. Split data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)
print("Train/test rows:", len(X_train), "/", len(X_test))
# 4. Preprocessing
preprocessing = ColumnTransformer([
    ("numbers", StandardScaler(), numeric),
    ("categories", OneHotEncoder(handle_unknown="ignore"), categorical)
])
# 5. Train and evaluate Decision Trees with two depths
results = []
for depth in [4, 8]:
    # Create Pipeline
    tree = Pipeline([
        ("prepare", preprocessing),
        ("model", DecisionTreeClassifier(
            max_depth=depth,
            random_state=42
        ))
    ])
    # Train model
    tree.fit(X_train, y_train)
    # Make predictions
    predicted = tree.predict(X_test)
    # Get probabilities for class 1 (yes)
    probability = tree.predict_proba(X_test)[:, 1]
    # Calculate evaluation metrics
    cm = confusion_matrix(y_test, predicted)
    precision = precision_score(
        y_test, predicted, zero_division=0
    )
    recall = recall_score(
        y_test, predicted, zero_division=0
    )
    f1 = f1_score(
        y_test, predicted, zero_division=0
    )
    auc = roc_auc_score(y_test, probability)
    # Save results for comparison
    results.append({
        "depth": depth,
        "f1": f1,
        "auc": auc
    })
    # Display results
    print(f"\nDECISION TREE - MAX DEPTH {depth}")
    print("\nConfusion Matrix:")
    print(cm)
    print("Precision:", round(precision, 3))
    print("Recall:", round(recall, 3))
    print("F1-score:", round(f1, 3))
    print("ROC-AUC:", round(auc, 3))
# 6. Compare both models
print("\nCOMPARISON TABLE")
print("Depth\tF1-score\tROC-AUC")
for result in results:
    print(
        f"{result['depth']}\t"
        f"{result['f1']:.3f}\t\t"
        f"{result['auc']:.3f}"
    )
# 7. Compare F1-scores
if results[0]["f1"] > results[1]["f1"]:
    print(f"\nDepth {results[0]['depth']} has the better test F1-score.")
elif results[1]["f1"] > results[0]["f1"]:
    print(f"\nDepth {results[1]['depth']} has the better test F1-score.")
else:
    print(
        f"\nBoth depths have the same test F1-score "
        f"of {results[0]['f1']:.3f}. Neither is better according to F1."
    )
# Compare ROC-AUC as well
if results[0]["auc"] != results[1]["auc"]:
    better_auc = max(results, key=lambda x: x["auc"])
    print(
        f"Depth {better_auc['depth']} has the higher ROC-AUC "
        f"of {better_auc['auc']:.3f}."
    )