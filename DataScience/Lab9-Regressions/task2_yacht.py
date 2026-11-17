"""
Lab 9 - Task 2: Compare Linear and Quadratic Models for Yacht Resistance
Dataset required: yacht_hydrodynamics.data (place in the same folder)
"""
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import KFold, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import PolynomialFeatures

# 1. Load the headerless, whitespace-separated dataset.
yachts = pd.read_csv("yacht_hydrodynamics.data", sep=r"\s+", header=None)

# 2. Column index 5 is the sixth column (Froude number).
# Column index 6 is the seventh column (residuary resistance).
X = yachts[[5]]
y = yachts[6]

# 3. Define the two models.
linear_model = LinearRegression()

quadratic_model = Pipeline([
    ("poly", PolynomialFeatures(degree=2, include_bias=False)),
    ("linear", LinearRegression())
])

# 4. Create exactly the same five shuffled folds for both models.
folds = KFold(n_splits=5, shuffle=True, random_state=42)
scoring = "neg_root_mean_squared_error"

# 5. cross_val_score returns negative RMSE for this scoring name.
# Multiply by -1 to display normal, positive RMSE values.
linear_rmse = -cross_val_score(
    linear_model, X, y, cv=folds, scoring=scoring
)
quadratic_rmse = -cross_val_score(
    quadratic_model, X, y, cv=folds, scoring=scoring
)

print("Number of experiments:", len(yachts))
print("\nLinear model")
print("Five fold RMSEs:", linear_rmse.round(2))
print(f"Mean RMSE: {linear_rmse.mean():.2f}")

print("\nQuadratic model")
print("Five fold RMSEs:", quadratic_rmse.round(2))
print(f"Mean RMSE: {quadratic_rmse.mean():.2f}")

if quadratic_rmse.mean() < linear_rmse.mean():
    print("\nBetter model: Quadratic Polynomial Regression")
else:
    print("\nBetter model: Linear Regression")
