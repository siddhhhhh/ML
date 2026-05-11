# ==========================================
# CLUSTERING TASK
# ==========================================

# ---------- IMPORTS ----------
import numpy as np
from random import randint

from sklearn.cluster import KMeans
from sklearn.mixture import GaussianMixture

from sklearn.metrics import silhouette_score

import matplotlib.pyplot as plt

# pip install scikit-learn-extra
from sklearn_extra.cluster import KMedoids


# ==========================================
# COMMON FUNCTIONS
# ==========================================

def clustering_metrics(X, labels):

    print("Silhouette Score:",
          silhouette_score(X, labels))


def run_clustering(model, X, name):

    labels = model.fit_predict(X)

    print(f"\n========== {name} ==========")

    clustering_metrics(X, labels)

    return labels


# ==========================================
# 1) MANUAL DATASET USING RANDINT
# ==========================================

X_manual = []

for i in range(100):
    X_manual.append([
        randint(1, 50),
        randint(1, 50)
    ])

for i in range(100):
    X_manual.append([
        randint(60, 100),
        randint(60, 100)
    ])

X_manual = np.array(X_manual)


# ==========================================
# CLUSTERING ALGORITHMS
# ==========================================

kmeans = KMeans(n_clusters=2, random_state=42)

kmedoids = KMedoids(n_clusters=2)

em = GaussianMixture(n_components=2, random_state=42)


labels = run_clustering(kmeans, X_manual, "KMeans")

run_clustering(kmedoids, X_manual, "KMedoids")

run_clustering(em, X_manual, "Expectation Maximization")


# ==========================================
# 2) SKLEARN DATASET
# ==========================================

from sklearn.datasets import make_blobs

X_sklearn, y_sklearn = make_blobs(
    n_samples=300,
    centers=3,
    random_state=42
)

print("\n############ SKLEARN DATASET ############")

run_clustering(
    KMeans(n_clusters=3),
    X_sklearn,
    "KMeans"
)

run_clustering(
    KMedoids(n_clusters=3),
    X_sklearn,
    "KMedoids"
)

run_clustering(
    GaussianMixture(n_components=3),
    X_sklearn,
    "Expectation Maximization"
)


# ==========================================
# OPTIONAL VISUALIZATION
# ==========================================

plt.scatter(
    X_manual[:, 0],
    X_manual[:, 1],
    c=labels
)

plt.title("KMeans Clustering")
plt.show()