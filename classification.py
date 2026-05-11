# ==========================================
# CLASSIFICATION TASK
# ==========================================

# ---------- IMPORTS ----------
import numpy as np
from random import randint

from sklearn.model_selection import train_test_split

from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB

from sklearn.svm import SVC

from sklearn.ensemble import (
    BaggingClassifier,
    RandomForestClassifier,
    AdaBoostClassifier,
    GradientBoostingClassifier
)

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)

import matplotlib.pyplot as plt


# Optional libraries
# pip install xgboost catboost lightgbm

from xgboost import XGBClassifier
from catboost import CatBoostClassifier
from lightgbm import LGBMClassifier


# ==========================================
# COMMON FUNCTIONS
# ==========================================

def classification_metrics(y_test, y_pred):

    print("Accuracy :", accuracy_score(y_test, y_pred))
    print("Precision:", precision_score(y_test, y_pred))
    print("Recall   :", recall_score(y_test, y_pred))
    print("F1 Score :", f1_score(y_test, y_pred))

    print("\nConfusion Matrix")
    print(confusion_matrix(y_test, y_pred))

    print("\nClassification Report")
    print(classification_report(y_test, y_pred))


def run_classifier(model, X, y, model_name):

    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=0.2,
        random_state=42
    )

    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)

    print(f"\n========== {model_name} ==========")

    classification_metrics(y_test, y_pred)


# ==========================================
# 1) MANUAL DATASET USING RANDINT
# ==========================================

X_manual = []
y_manual = []

for i in range(200):

    age = randint(18, 60)
    salary = randint(20000, 100000)

    X_manual.append([age, salary])

    if salary > 50000:
        y_manual.append(1)
    else:
        y_manual.append(0)

X_manual = np.array(X_manual)
y_manual = np.array(y_manual)


# ==========================================
# ALL CLASSIFICATION ALGORITHMS
# ==========================================

models = {

    "Decision Tree": DecisionTreeClassifier(),

    "KNN": KNeighborsClassifier(n_neighbors=5),

    "Naive Bayes": GaussianNB(),

    "SVM Linear": SVC(kernel='linear'),

    "SVM RBF": SVC(kernel='rbf'),

    "Bagging": BaggingClassifier(),

    "Random Forest": RandomForestClassifier(),

    "AdaBoost": AdaBoostClassifier(),

    "Gradient Boosting": GradientBoostingClassifier(),

    "XGBoost": XGBClassifier(eval_metric='logloss'),

    "CatBoost": CatBoostClassifier(verbose=0),

    "LightGBM": LGBMClassifier()
}


print("\n############ MANUAL DATASET ############")

for name, model in models.items():

    run_classifier(model, X_manual, y_manual, name)


# ==========================================
# 2) SKLEARN DATASET
# ==========================================

from sklearn.datasets import load_breast_cancer

data = load_breast_cancer()

X_sklearn = data.data
y_sklearn = data.target

print("\n############ SKLEARN DATASET ############")

for name, model in models.items():

    run_classifier(model, X_sklearn, y_sklearn, name)


# ==========================================
# OPTIONAL VISUALIZATION
# ==========================================

plt.scatter(
    X_manual[:, 0],
    X_manual[:, 1],
    c=y_manual
)

plt.xlabel("Age")
plt.ylabel("Salary")
plt.title("Classification Dataset")

plt.show()