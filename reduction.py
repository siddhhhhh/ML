# ==========================================
# DIMENSIONALITY REDUCTION TASK
# ==========================================

# ---------- IMPORTS ----------
import numpy as np
from random import randint

from sklearn.decomposition import PCA, TruncatedSVD
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis

import matplotlib.pyplot as plt


# ==========================================
# COMMON FUNCTION
# ==========================================

def print_shape(before, after, name):

    print(f"\n========== {name} ==========")

    print("Original Shape :", before)
    print("Reduced Shape  :", after)


# ==========================================
# 1) MANUAL DATASET USING RANDINT
# ==========================================

X_manual = []
y_manual = []

for i in range(200):

    f1 = randint(1, 100)
    f2 = randint(1, 100)
    f3 = randint(1, 100)
    f4 = randint(1, 100)
    f5 = randint(1, 100)

    X_manual.append([f1, f2, f3, f4, f5])

    if f1 + f2 > 100:
        y_manual.append(1)
    else:
        y_manual.append(0)

X_manual = np.array(X_manual)
y_manual = np.array(y_manual)


# ==========================================
# PCA
# ==========================================

pca = PCA(n_components=2)

X_pca = pca.fit_transform(X_manual)

print_shape(X_manual.shape, X_pca.shape, "PCA")

print("Explained Variance Ratio:")
print(pca.explained_variance_ratio_)


# ==========================================
# SVD
# ==========================================

svd = TruncatedSVD(n_components=2)

X_svd = svd.fit_transform(X_manual)

print_shape(X_manual.shape, X_svd.shape, "SVD")


# ==========================================
# LDA
# ==========================================

lda = LinearDiscriminantAnalysis(n_components=1)

X_lda = lda.fit_transform(X_manual, y_manual)

print_shape(X_manual.shape, X_lda.shape, "LDA")


# ==========================================
# 2) SKLEARN DATASET
# ==========================================

from sklearn.datasets import load_iris

iris = load_iris()

X_sklearn = iris.data
y_sklearn = iris.target


# PCA
pca2 = PCA(n_components=2)

X_pca2 = pca2.fit_transform(X_sklearn)

print_shape(X_sklearn.shape, X_pca2.shape, "PCA - Sklearn")


# SVD
svd2 = TruncatedSVD(n_components=2)

X_svd2 = svd2.fit_transform(X_sklearn)

print_shape(X_sklearn.shape, X_svd2.shape, "SVD - Sklearn")


# LDA
lda2 = LinearDiscriminantAnalysis(n_components=2)

X_lda2 = lda2.fit_transform(X_sklearn, y_sklearn)

print_shape(X_sklearn.shape, X_lda2.shape, "LDA - Sklearn")


# ==========================================
# OPTIONAL VISUALIZATION
# ==========================================

plt.scatter(
    X_pca2[:, 0],
    X_pca2[:, 1],
    c=y_sklearn
)

plt.title("PCA Visualization")
plt.xlabel("PC1")
plt.ylabel("PC2")

plt.show()