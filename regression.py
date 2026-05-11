# ==========================================
# REGRESSION TASK
# ==========================================

# ---------- IMPORTS ----------
import numpy as np
import pandas as pd
from random import randint

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

import matplotlib.pyplot as plt


# ==========================================
# COMMON FUNCTIONS
# ==========================================

def regression_metrics(y_true, y_pred):
    print("\n----- Regression Metrics -----")
    print("MAE :", mean_absolute_error(y_true, y_pred))
    print("MSE :", mean_squared_error(y_true, y_pred))
    print("RMSE:", np.sqrt(mean_squared_error(y_true, y_pred)))
    print("R2 Score:", r2_score(y_true, y_pred))


def train_regression_model(X, y, model_name="Regression"):
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=0.2,
        random_state=42
    )

    model = LinearRegression()

    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)

    print(f"\n========== {model_name} ==========")

    regression_metrics(y_test, y_pred)

    return y_test, y_pred


# ==========================================
# 1) MANUAL DATASET USING RANDINT
# ==========================================

# Linear Regression Dataset
x1 = []
y1 = []

for i in range(100):
    value = randint(1, 100)
    
    x1.append(value)

    # y = 3x + noise
    y1.append(3 * value + randint(-10, 10))

X_manual_linear = np.array(x1).reshape(-1, 1)
y_manual_linear = np.array(y1)

y_test, y_pred = train_regression_model(
    X_manual_linear,
    y_manual_linear,
    "Manual Linear Regression"
)


# Multiple Linear Regression Dataset
X_multi = []
y_multi = []

for i in range(120):

    f1 = randint(1, 50)
    f2 = randint(1, 50)
    f3 = randint(1, 50)

    target = 5*f1 + 2*f2 - 3*f3 + randint(-20, 20)

    X_multi.append([f1, f2, f3])
    y_multi.append(target)

X_manual_multiple = np.array(X_multi)
y_manual_multiple = np.array(y_multi)

train_regression_model(
    X_manual_multiple,
    y_manual_multiple,
    "Manual Multiple Linear Regression"
)


# ==========================================
# 2) SKLEARN DATASET
# ==========================================

from sklearn.datasets import fetch_california_housing

housing = fetch_california_housing()

X_sklearn = housing.data
y_sklearn = housing.target

train_regression_model(
    X_sklearn,
    y_sklearn,
    "Sklearn Regression Dataset"
)


# ==========================================
# OPTIONAL VISUALIZATION
# ==========================================

plt.scatter(y_test, y_pred)

plt.xlabel("Actual Values")
plt.ylabel("Predicted Values")
plt.title("Actual vs Predicted")

plt.show()