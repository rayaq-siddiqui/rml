#!/usr/bin/env python3
"""Writes rml/classical/testdata/sklearn.json: scikit-learn reference results.

Each entry holds a small dataset and what scikit-learn fits on it, so the C++
tests check rml's classical models against an independent implementation
without needing Python. Run from the repo root:

    python3 tools/make_sklearn_fixtures.py
"""

import json
import pathlib

import numpy as np
import sklearn
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.linear_model import LinearRegression, LogisticRegression, Ridge
from sklearn.naive_bayes import GaussianNB, MultinomialNB
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeRegressor

OUT = pathlib.Path(__file__).resolve().parent.parent / "rml/classical/testdata/sklearn.json"


def f32(a):
    """Rounds through float32 so both sides see the same inputs."""
    return np.asarray(a, dtype=np.float32).astype(np.float64)


def tolist(a):
    return np.asarray(a).tolist()


def main():
    rng = np.random.default_rng(0)
    out = {"sklearn_version": sklearn.__version__}

    x = f32(rng.normal(size=(40, 3)))
    y = f32(x @ [1.5, -2.0, 0.5] + 0.3 + 0.1 * rng.normal(size=40))
    ols = LinearRegression().fit(x, y)
    ridge = Ridge(alpha=1.5).fit(x, y)
    out["linear"] = {
        "x": tolist(x), "y": tolist(y),
        "ols_coef": tolist(ols.coef_), "ols_intercept": float(ols.intercept_),
        "ridge_alpha": 1.5,
        "ridge_coef": tolist(ridge.coef_), "ridge_intercept": float(ridge.intercept_),
    }

    x = f32(rng.normal(size=(60, 2)))
    y = (x[:, 0] - 0.5 * x[:, 1] + 0.7 * rng.normal(size=60) > 0).astype(int)
    binary = LogisticRegression(C=0.5, tol=1e-12, max_iter=10000).fit(x, y)
    out["logistic_binary"] = {
        "x": tolist(x), "y": tolist(y), "c": 0.5,
        "coef": tolist(binary.coef_), "intercept": tolist(binary.intercept_),
        "proba": tolist(binary.predict_proba(x[:5])),
    }

    centers = np.array([[0, 0], [2, 0], [0, 2]])
    y = np.arange(90) % 3
    x = f32(centers[y] + rng.normal(size=(90, 2)))
    multi = LogisticRegression(C=1.0, tol=1e-12, max_iter=10000).fit(x, y)
    out["logistic_multinomial"] = {
        "x": tolist(x), "y": tolist(y), "c": 1.0,
        "coef": tolist(multi.coef_), "intercept": tolist(multi.intercept_),
        "proba": tolist(multi.predict_proba(x[:5])),
    }

    x = f32(rng.normal(size=(50, 4)) @ rng.normal(size=(4, 4)))
    pca = PCA(n_components=3).fit(x)
    out["pca"] = {
        "x": tolist(x), "num_components": 3,
        "components": tolist(pca.components_),
        "explained_variance": tolist(pca.explained_variance_),
        "explained_variance_ratio": tolist(pca.explained_variance_ratio_),
        "singular_values": tolist(pca.singular_values_),
    }

    y = np.arange(45) % 3
    x = f32(centers[y] + rng.normal(scale=[0.5, 1.0], size=(45, 2)))
    gnb = GaussianNB().fit(x, y)
    out["gaussian_nb"] = {
        "x": tolist(x), "y": tolist(y),
        "class_prior": tolist(gnb.class_prior_), "means": tolist(gnb.theta_),
        "variances": tolist(gnb.var_), "proba": tolist(gnb.predict_proba(x[:5])),
    }

    y = np.arange(30) % 3
    rates = np.array([[5, 1, 1, 2], [1, 5, 1, 2], [1, 1, 5, 2]])
    x = f32(rng.poisson(rates[y]))
    mnb = MultinomialNB(alpha=0.5).fit(x, y)
    out["multinomial_nb"] = {
        "x": tolist(x), "y": tolist(y), "alpha": 0.5,
        "class_log_prior": tolist(mnb.class_log_prior_),
        "feature_log_prob": tolist(mnb.feature_log_prob_),
        "proba": tolist(mnb.predict_proba(x[:5])),
    }

    x = f32(rng.normal(size=(40, 2)))
    y = (x[:, 0] * x[:, 1] > 0).astype(int)
    queries = f32(rng.normal(size=(10, 2)))
    targets = f32(np.sin(x[:, 0]) + x[:, 1])
    knn_c = KNeighborsClassifier(n_neighbors=5, weights="distance").fit(x, y)
    knn_r = KNeighborsRegressor(n_neighbors=4).fit(x, targets)
    out["knn"] = {
        "x": tolist(x), "y": tolist(y), "targets": tolist(targets), "queries": tolist(queries),
        "classifier_k": 5, "classifier_proba": tolist(knn_c.predict_proba(queries)),
        "regressor_k": 4, "regressor_predictions": tolist(knn_r.predict(queries)),
    }

    # One feature, so split ties between features cannot differ.
    x = f32(rng.uniform(-3, 3, size=(60, 1)))
    y = f32(np.sin(x[:, 0]) + 0.2 * rng.normal(size=60))
    queries = f32(np.linspace(-3, 3, 13)[:, None])
    tree = DecisionTreeRegressor(max_depth=3, min_samples_leaf=3).fit(x, y)
    out["decision_tree_regressor"] = {
        "x": tolist(x), "y": tolist(y), "queries": tolist(queries),
        "max_depth": 3, "min_samples_leaf": 3,
        "predictions": tolist(tree.predict(queries)),
    }

    # Well separated, so every restart finds the same optimum.
    blobs = np.array([[0, 0], [6, 0], [0, 6], [6, 6]])
    y = np.arange(80) % 4
    x = f32(blobs[y] + 0.5 * rng.normal(size=(80, 2)))
    km = KMeans(n_clusters=4, n_init=10, random_state=0, tol=1e-10).fit(x)
    out["kmeans"] = {
        "x": tolist(x), "k": 4, "inertia": float(km.inertia_),
        "centers": tolist(km.cluster_centers_),
    }

    # Overlapping classes, so many support vectors sit at the bound C.
    x = f32(rng.normal(size=(80, 2)))
    y = (x[:, 0] ** 2 + x[:, 1] ** 2 + 0.5 * rng.normal(size=80) > 1.4).astype(int)
    queries = f32(rng.normal(size=(10, 2)))
    out["svm"] = {"x": tolist(x), "y": tolist(y), "queries": tolist(queries), "fits": []}
    for kernel, params in [("rbf", {"gamma": "scale"}), ("linear", {}),
                           ("poly", {"gamma": 0.5, "degree": 3, "coef0": 1.0})]:
        svc = SVC(kernel=kernel, C=2.0, tol=1e-6, **params).fit(x, y)
        out["svm"]["fits"].append({
            "kernel": kernel, "c": 2.0, "gamma": float(svc._gamma),
            "degree": params.get("degree", 3), "coef0": params.get("coef0", 0.0),
            "support": sorted(tolist(svc.support_)), "intercept": float(svc.intercept_[0]),
            "decision": tolist(svc.decision_function(queries)),
        })

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(out, indent=1) + "\n")
    print(f"wrote {OUT} ({OUT.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
