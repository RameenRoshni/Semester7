"""
Lab 9 - Task 1: Estimate Housing Prices Near Transit
Dataset required: real_estate.csv (place in the same folder as this script)
"""
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression

# 1. Load the 414 housing transactions.
homes = pd.read_csv("real_estate.csv")

# 2. Convert distance from metres to units of 100 metres.
# Example: 500 metres becomes 5.
homes["distance_100m"] = homes["X3 distance to the nearest MRT station"] / 100

# 3. X is the input feature; y is the value we want to predict.
X = homes[["distance_100m"]]
y = homes["Y house price of unit area"]

# 4. Train a straight-line regression model on all 414 rows.
model = LinearRegression()
model.fit(X, y)

# 5. Read the slope and intercept of y = b0 + b1*x.
slope = model.coef_[0]
intercept = model.intercept_

# 6. Predict the price at 500 metres (500 / 100 = 5).
prediction = model.predict(pd.DataFrame({"distance_100m": [5]}))[0]

print("Number of transactions:", len(homes))
print(f"Slope: {slope:.4f} price units per 100 m")
print(f"Intercept: {intercept:.4f}")
print(f"Predicted price at 500 m: {prediction:.2f} price units")

# 7. Plot observed transactions and the fitted regression line.
plt.scatter(X["distance_100m"], y, alpha=0.6, label="Observed transactions")
x_line = pd.DataFrame({
    "distance_100m": [
        X["distance_100m"].min(),
        X["distance_100m"].max()
    ]
})
y_line = model.predict(x_line)
plt.plot(x_line["distance_100m"], y_line, color="red", label="Linear regression line")
plt.xlabel("Distance to nearest MRT station (per 100 m)")
plt.ylabel("House price per unit area (10,000 NTD per ping)")
plt.title("Housing Price vs Distance to MRT Station")
plt.legend()
plt.tight_layout()
plt.savefig("task1_housing.png", dpi=300)
plt.show()
