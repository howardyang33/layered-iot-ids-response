from __future__ import annotations

from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression, SGDClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier


def _optional_lightgbm_models(random_state: int) -> dict[str, object]:
    try:
        from lightgbm import LGBMClassifier
    except Exception as exc:
        print(f"LightGBM is not available and will be skipped: {exc}")
        return {}

    return {
        "lightgbm_small": LGBMClassifier(
            n_estimators=50,
            learning_rate=0.05,
            max_depth=6,
            num_leaves=15,
            subsample=0.8,
            colsample_bytree=0.8,
            class_weight="balanced",
            random_state=random_state,
            n_jobs=-1,
            verbosity=-1,
        ),
        "lightgbm_base": LGBMClassifier(
            n_estimators=100,
            learning_rate=0.05,
            max_depth=8,
            num_leaves=31,
            subsample=0.8,
            colsample_bytree=0.8,
            class_weight="balanced",
            random_state=random_state,
            n_jobs=-1,
            verbosity=-1,
        ),
    }


def build_terminal_models(random_state: int) -> dict[str, object]:
    # Terminal-side screening favors lightweight models with low local cost.
    return {
        "logistic_regression": Pipeline(
            [
                ("scaler", StandardScaler()),
                (
                    "model",
                    LogisticRegression(
                        max_iter=1000,
                        class_weight="balanced",
                        random_state=random_state,
                    ),
                ),
            ]
        ),
        "gaussian_naive_bayes": Pipeline(
            [
                ("scaler", StandardScaler()),
                ("model", GaussianNB()),
            ]
        ),
        "sgd_log_loss": Pipeline(
            [
                ("scaler", StandardScaler()),
                (
                    "model",
                    SGDClassifier(
                        loss="log_loss",
                        class_weight="balanced",
                        max_iter=1000,
                        random_state=random_state,
                        tol=1e-3,
                    ),
                ),
            ]
        ),
        "shallow_decision_tree_depth3": DecisionTreeClassifier(
            max_depth=3,
            class_weight="balanced",
            random_state=random_state,
        ),
        "shallow_decision_tree_depth5": DecisionTreeClassifier(
            max_depth=5,
            class_weight="balanced",
            random_state=random_state,
        ),
        "shallow_decision_tree_depth8": DecisionTreeClassifier(
            max_depth=8,
            class_weight="balanced",
            random_state=random_state,
        ),
        "decision_tree": DecisionTreeClassifier(
            class_weight="balanced",
            random_state=random_state,
        ),
        "small_random_forest": RandomForestClassifier(
            n_estimators=20,
            max_depth=10,
            class_weight="balanced",
            random_state=random_state,
            n_jobs=-1,
        ),
    }


def build_gateway_models(random_state: int) -> dict[str, object]:
    # Gateway-side action classification can accept moderately higher complexity
    # than terminal screening, but still avoids heavy deep models.
    models = {
        "logistic_regression": Pipeline(
            [
                ("scaler", StandardScaler()),
                (
                    "model",
                    LogisticRegression(
                        max_iter=1000,
                        class_weight="balanced",
                        random_state=random_state,
                    ),
                ),
            ]
        ),
        "sgd_log_loss": Pipeline(
            [
                ("scaler", StandardScaler()),
                (
                    "model",
                    SGDClassifier(
                        loss="log_loss",
                        class_weight="balanced",
                        max_iter=1000,
                        random_state=random_state,
                        tol=1e-3,
                    ),
                ),
            ]
        ),
        "shallow_decision_tree_depth5": DecisionTreeClassifier(
            max_depth=5,
            class_weight="balanced",
            random_state=random_state,
        ),
        "shallow_decision_tree_depth8": DecisionTreeClassifier(
            max_depth=8,
            class_weight="balanced",
            random_state=random_state,
        ),
        "decision_tree": DecisionTreeClassifier(
            class_weight="balanced",
            random_state=random_state,
        ),
        "small_random_forest": RandomForestClassifier(
            n_estimators=50,
            max_depth=10,
            class_weight="balanced",
            random_state=random_state,
            n_jobs=-1,
        ),
        "random_forest_all_size": RandomForestClassifier(
            n_estimators=100,
            class_weight="balanced",
            random_state=random_state,
            n_jobs=-1,
        ),
    }
    models.update(_optional_lightgbm_models(random_state))
    return models
