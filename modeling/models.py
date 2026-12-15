"""Every model definition and tuning setting of the project, in one file.

Read this file first to know which models exist and how they are configured.
The scripts import their configurations from here; no model is defined inside a
script.

Sections
--------
1. INITIAL_MODELS   -> build_models()           used by compare_models.py
2. TUNING_SEARCHES, SVM_GRID                    used by tune_model.py
3. IMPROVEMENT_FAMILIES                         used by improve_model.py
4. SUITE_* (4 API models)                       used by train_model_suite.py
5. EXPORT_BUILDERS                              used by export_model.py
"""

from sklearn.dummy import DummyClassifier
from sklearn.ensemble import (
    ExtraTreesClassifier,
    GradientBoostingClassifier,
    HistGradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC, OneClassSVM
from sklearn.tree import DecisionTreeClassifier

from common import SEED


# --------------------------------------------------------------------------- #
# 1. INITIAL_MODELS: the 8 models compared by compare_models.py
# --------------------------------------------------------------------------- #

def build_models():
    """Return {model name: untrained estimator} in report order."""
    return {
        "Baseline": DummyClassifier(strategy="most_frequent"),

        # class_weight="balanced" gives more weight to the minority class (YES).
        "Logistic Regression": LogisticRegression(
            class_weight="balanced",
            max_iter=1000,
            random_state=SEED,
        ),
        "Decision Tree": DecisionTreeClassifier(
            class_weight="balanced",
            random_state=SEED,
        ),
        "Random Forest": RandomForestClassifier(
            class_weight="balanced",
            n_estimators=100,
            random_state=SEED,
            n_jobs=-1,
        ),
        # Gradient Boosting gets balanced sample weights during training.
        "Gradient Boosting": GradientBoostingClassifier(
            n_estimators=100,
            learning_rate=0.1,
            max_depth=3,
            random_state=SEED,
        ),
        "KNN": KNeighborsClassifier(
            n_neighbors=5,
            weights="distance",
        ),
        "SVM": SVC(
            kernel="rbf",
            C=1.0,
            gamma="scale",
            class_weight="balanced",
            random_state=SEED,
        ),
        # Trained on the NO class only: -1 (anomaly) = YES, +1 (normal) = NO.
        "SVM One-Class": OneClassSVM(
            kernel="rbf",
            nu=0.21,
            gamma="scale",
        ),
    }


# --------------------------------------------------------------------------- #
# 2. TUNING_SEARCHES, SVM_GRID: grid search used by tune_model.py (pass 1)
# --------------------------------------------------------------------------- #

TUNING_SEARCHES = {
    "Logistic Regression": (
        LogisticRegression(max_iter=3000, random_state=SEED),
        {
            "C": [0.1, 1.0, 10.0],
            "class_weight": ["balanced"],
            "solver": ["lbfgs"],
        },
    ),
    "Random Forest": (
        RandomForestClassifier(random_state=SEED, n_jobs=1),
        {
            "n_estimators": [300],
            "max_depth": [None, 24],
            "min_samples_leaf": [1, 3],
            "max_features": ["sqrt", 0.4],
            "class_weight": ["balanced_subsample", "balanced"],
        },
    ),
    "Histogram Gradient Boosting": (
        HistGradientBoostingClassifier(random_state=SEED),
        {
            "learning_rate": [0.05, 0.1],
            "max_iter": [400],
            "max_leaf_nodes": [31, 63],
            "l2_regularization": [0.0, 1.0],
            "class_weight": ["balanced"],
        },
    ),
    "KNN": (
        KNeighborsClassifier(),
        {
            "n_neighbors": [15, 31],
            "weights": ["distance"],
            "p": [2],
        },
    ),
}

SVM_GRID = {
    "C": [1.0, 10.0],
    "gamma": ["scale", 0.05],
    "kernel": ["rbf"],
    "class_weight": ["balanced"],
}


# --------------------------------------------------------------------------- #
# 3. IMPROVEMENT_FAMILIES: second pass used by improve_model.py
#    Each entry is (estimator, grid, extra_param_sets).
# --------------------------------------------------------------------------- #

IMPROVEMENT_FAMILIES = {
    "Random Forest": (
        RandomForestClassifier(random_state=SEED, n_jobs=1, n_estimators=400),
        {
            "min_samples_leaf": [3, 6],
            "max_features": ["sqrt"],
            "class_weight": ["balanced_subsample", None],
        },
        [
            {"min_samples_leaf": 3, "max_features": 0.3, "class_weight": "balanced_subsample"},
            {"min_samples_leaf": 6, "max_features": 0.3, "class_weight": "balanced_subsample"},
        ],
    ),
    "Extra Trees": (
        ExtraTreesClassifier(random_state=SEED, n_jobs=1, n_estimators=400),
        {
            "min_samples_leaf": [1, 4],
            "max_features": ["sqrt"],
            "class_weight": ["balanced_subsample", None],
        },
        [],
    ),
    "Histogram Gradient Boosting": (
        HistGradientBoostingClassifier(random_state=SEED, max_iter=500),
        {
            "learning_rate": [0.05, 0.08],
            "max_leaf_nodes": [31, 63],
            "l2_regularization": [1.0],
            "class_weight": ["balanced"],
        },
        [],
    ),
    "Logistic Regression": (
        LogisticRegression(max_iter=3000, random_state=SEED),
        {"C": [10.0, 100.0], "class_weight": ["balanced"], "solver": ["lbfgs"]},
        [],
    ),
}


# --------------------------------------------------------------------------- #
# 4. SUITE: the 4 models exposed by the API (trained by train_model_suite.py)
#    Random Forest is the tuned artifact; the other 3 are trained here.
# --------------------------------------------------------------------------- #

RF_THRESHOLD = 0.220694          # shipped with models/best_model_metadata.json
LR_THRESHOLD = 0.5               # default cut-off

SUITE_LR_PARAMS = dict(
    C=10.0,
    class_weight="balanced",
    solver="lbfgs",
    max_iter=1000,
    random_state=SEED,
)

SUITE_SVM_PARAMS = dict(
    kernel="rbf",
    C=1.0,
    gamma=0.05,
    class_weight="balanced",
    cache_size=1000,
    random_state=SEED,
)

SUITE_ONECLASS_PARAMS = dict(
    kernel="rbf",
    nu=0.21,
    gamma="scale",
    cache_size=1000,
)


# --------------------------------------------------------------------------- #
# 5. EXPORT_BUILDERS: untuned demo models used by export_model.py
#    Each entry is (display name, builder function).
# --------------------------------------------------------------------------- #

EXPORT_BUILDERS = {
    "logistic_regression": (
        "Logistic Regression",
        lambda: LogisticRegression(class_weight="balanced", max_iter=1000, random_state=SEED),
    ),
    "decision_tree": (
        "Decision Tree",
        lambda: DecisionTreeClassifier(class_weight="balanced", random_state=SEED),
    ),
    "random_forest": (
        "Random Forest",
        lambda: RandomForestClassifier(
            class_weight="balanced", n_estimators=100, random_state=SEED, n_jobs=-1
        ),
    ),
    "gradient_boosting": (
        "Gradient Boosting",
        lambda: GradientBoostingClassifier(
            n_estimators=100, learning_rate=0.1, max_depth=3, random_state=SEED
        ),
    ),
    "knn": (
        "KNN",
        lambda: KNeighborsClassifier(n_neighbors=5, weights="distance"),
    ),
    "svm": (
        "SVM",
        lambda probability: SVC(
            kernel="rbf",
            C=1.0,
            gamma="scale",
            class_weight="balanced",
            probability=probability,
            random_state=SEED,
        ),
    ),
}
