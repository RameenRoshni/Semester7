import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.neighbors import KNeighborsClassifier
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
# 2. Select input features
numeric = ["age", "balance", "campaign", "previous"]
categorical = ["job", "education", "housing", "loan"]
X = df[numeric + categorical]
y = df["y"].map({"no": 0, "yes": 1})
# 3. Split into training (60%) and temporary data (40%)
X_train, X_temp, y_train, y_temp = train_test_split(
    X,
    y,
    test_size=0.40,
    random_state=42,
    stratify=y
)
# 4. Split temporary data into validation (20%) and testing (20%)
X_val, X_test, y_val, y_test = train_test_split(
    X_temp,
    y_temp,
    test_size=0.50,
    random_state=42,
    stratify=y_temp
)
print("Training rows:", len(X_train))
print("Validation rows:", len(X_val))
print("Testing rows:", len(X_test))
# 5. Create preprocessing
preprocessing = ColumnTransformer([
    ("numbers", StandardScaler(), numeric),
    ("categories", OneHotEncoder(handle_unknown="ignore"), categorical)
])
# 6. Define six candidate models
candidates = [
    ("KNN", 3, KNeighborsClassifier(n_neighbors=3)),
    ("KNN", 5, KNeighborsClassifier(n_neighbors=5)),
    ("KNN", 9, KNeighborsClassifier(n_neighbors=9)),
    ("Decision Tree", 3, DecisionTreeClassifier(max_depth=3, random_state=42)),
    ("Decision Tree", 5, DecisionTreeClassifier(max_depth=5, random_state=42)),
    ("Decision Tree", 8, DecisionTreeClassifier(max_depth=8, random_state=42))
]
results = []
# 7. Train and evaluate all six models on validation data
print("\nVALIDATION RESULTS")
for name, setting, classifier in candidates:
    model = Pipeline([
        ("prepare", preprocessing),
        ("model", classifier)
    ])
    # Train using training data only
    model.fit(X_train, y_train)
    # Predict validation data
    val_predicted = model.predict(X_val)
    # Calculate validation F1-score
    val_f1 = f1_score(
        y_val,
        val_predicted,
        zero_division=0
    )
    print(f"{name} (setting={setting}): F1-score = {val_f1:.3f}")
    results.append({
        "name": name,
        "setting": setting,
        "model": model,
        "f1": val_f1
    })
# 8. Select model with highest validation F1-score
best = max(results, key=lambda x: x["f1"])
print("\nBEST MODEL SELECTED")
print("Classifier:", best["name"])
print("Selected setting:", best["setting"])
print("Validation F1-score:", round(best["f1"], 3))
# 9. Evaluate only the selected model on test data
best_model = best["model"]
test_predicted = best_model.predict(X_test)
test_probability = best_model.predict_proba(X_test)[:, 1]
cm = confusion_matrix(y_test, test_predicted)
precision = precision_score(
    y_test, test_predicted, zero_division=0
)
recall = recall_score(
    y_test, test_predicted, zero_division=0
)
f1 = f1_score(
    y_test, test_predicted, zero_division=0
)
auc = roc_auc_score(y_test, test_probability)
# 10. Display final test results
print("\nFINAL TEST RESULTS")
print("\nConfusion Matrix:")
print(cm)
print("Precision:", round(precision, 3))
print("Recall:", round(recall, 3))
print("F1-score:", round(f1, 3))
print("ROC-AUC:", round(auc, 3))
# 11. Conclusion about false negatives and recall
tn, fp, fn, tp = cm.ravel()
print("\nCONCLUSION")
print(f"The selected model produced {fn} false negatives.")
if fn > 0:
    print(
        "Some actual subscribers were incorrectly classified as non-subscribers. "
        "This indicates that the model missed some positive cases."
    )
else:
    print(
        "The model did not miss any actual subscribers in the test data."
    )
print(
    f"The recall is {recall:.3f}, meaning the model identified "
    f"{recall * 100:.1f}% of actual subscribers."
)
