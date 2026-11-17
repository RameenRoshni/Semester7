"""
Lab 9 - Task 3: Tune a Concrete Strength Model
Dataset required: concrete_strength.csv (place in the same folder)
"""
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import mean_squared_error, mean_absolute_error
from sklearn.model_selection import train_test_split, KFold, cross_val_score, GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler

# 1. Load the dataset and remove identical duplicate rows.
concrete = pd.read_csv("concrete_strength.csv").drop_duplicates()

# 2. Separate the target column from the eight input features.
target = "Concrete compressive strength"
X = concrete.drop(columns=target)
y = concrete[target]

print("Rows after duplicate removal:", len(concrete))
print("Number of input features:", X.shape[1])

# 3. Keep 20% aside for final testing. Do not use it during tuning.
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42
)
print("Training rows:", len(X_train))
print("Test rows:", len(X_test))

# 4. Use the same five shuffled folds for all cross-validation comparisons.
folds = KFold(n_splits=5, shuffle=True, random_state=42)
scoring = "neg_root_mean_squared_error"

# 5. Evaluate the simple linear baseline on training data only.
baseline = LinearRegression()
baseline_rmse = -cross_val_score(
    baseline, X_train, y_train, cv=folds, scoring=scoring
)
print(f"\nLinear baseline mean CV RMSE: {baseline_rmse.mean():.2f} MPa")

# 6. Build a pipeline: polynomial expansion -> scaling -> Ridge.
# The pipeline ensures transformations are fitted separately inside each CV fold.
ridge_pipeline = Pipeline([
    ("poly", PolynomialFeatures()),
    ("scale", StandardScaler()),
    ("ridge", Ridge())
])

# 7. Try every requested degree and alpha combination.
param_grid = {
    "poly__degree": [1, 2, 3],
    "ridge__alpha": [0.01, 0.1, 1, 10, 100]
}

search = GridSearchCV(
    ridge_pipeline,
    param_grid,
    cv=folds,
    scoring=scoring,
    refit=True,
    return_train_score=False
)
search.fit(X_train, y_train)

# 8. Show the three highest-ranked parameter settings.
results = pd.DataFrame(search.cv_results_)
top_three = results.sort_values("rank_test_score").head(3)

print("\nTop three settings (rank, degree, alpha, mean CV RMSE):")
for _, row in top_three.iterrows():
    print(
        f"Rank {int(row['rank_test_score'])}: "
        f"degree={row['param_poly__degree']}, "
        f"alpha={row['param_ridge__alpha']}, "
        f"mean CV RMSE={-row['mean_test_score']:.2f} MPa"
    )

print("\nBest parameters:", search.best_params_)
print(f"Best mean CV RMSE: {-search.best_score_:.2f} MPa")

# 9. GridSearchCV with refit=True has already refitted the winner
# on all training rows. Now evaluate it once on the untouched test set.
test_predictions = search.predict(X_test)
test_rmse = mean_squared_error(y_test, test_predictions) ** 0.5
test_mae = mean_absolute_error(y_test, test_predictions)

print(f"Test RMSE: {test_rmse:.2f} MPa")
print(f"Test MAE: {test_mae:.2f} MPa")

# 10. Plot actual values against predictions. Perfect predictions lie on y=x.
plt.scatter(y_test, test_predictions, alpha=0.6, label="Test predictions")
lower = min(y_test.min(), test_predictions.min())
upper = max(y_test.max(), test_predictions.max())
plt.plot([lower, upper], [lower, upper], "r--", label="Perfect prediction (y = x)")
plt.xlabel("Actual concrete strength (MPa)")
plt.ylabel("Predicted concrete strength (MPa)")
plt.title("Actual vs Predicted Concrete Strength")
plt.legend()
plt.tight_layout()
plt.savefig("task3_concrete.png", dpi=300)
plt.show()
