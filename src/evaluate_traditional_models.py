from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import f1_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier
from sklearn.model_selection import ParameterGrid

dataset_dir = Path("./data/dataset_splits")
train_df = pd.read_parquet(dataset_dir / "train.parquet")
val_df = pd.read_parquet(dataset_dir / "val.parquet")
test_df = pd.read_parquet(dataset_dir / "test.parquet")

X_train = train_df.drop(columns=["churned"])
y_train = train_df["churned"]

X_val = val_df.drop(columns=["churned"])
y_val = val_df["churned"]

X_test = test_df.drop(columns=["churned"])
y_test = test_df["churned"]


def print_stats(name, y):
    churn_rate = y.mean()
    print(f"{name:<10} | Samples: {len(y):5d} | Churn rate: {churn_rate:.2%}")


print_stats("Train", y_train)
print_stats("Val", y_val)
print_stats("Test", y_test)

# 7 days
feature_ranking = [
    "n_sessions",
    "longest_session_gap_days",
    "max_session_duration_mins",
    "days_since_first_seen",
    "total_active_mins",
    "avg_active_mins",
    "gap_after_last_session_days",
    "rescue_counter",
    "var_session_start_hour",
    "var_active_mins",
    "messages",
    "long_finish",
    "kill_counter",
    "medium_finish",
]

class_imbalance_ratio = (y_train == 0).sum() / (y_train == 1).sum()

model_builders = {
    "Logistic Regression": lambda: Pipeline(
        [("scaler", StandardScaler()), ("clf", LogisticRegression(max_iter=1000))]
    ),
    "Multi-Layer Perceptron": lambda: Pipeline(
        [
            ("scaler", StandardScaler()),
            ("clf", MLPClassifier(random_state=42, early_stopping=True)),
        ]
    ),
    "Gaussian Naive Bayes": lambda: Pipeline(
        [("scaler", StandardScaler()), ("clf", GaussianNB())]
    ),
    "Decision Tree": lambda: Pipeline(
        [("clf", DecisionTreeClassifier(random_state=42, class_weight="balanced"))]
    ),
    "XGBoost": lambda: Pipeline(
        [("clf", XGBClassifier(eval_metric="logloss", random_state=42))]
    ),
}

param_grids = {
    "Logistic Regression": {
        "clf__C": [0.001, 0.1, 1],
        "clf__class_weight": ["balanced", None],
    },
    "Multi-Layer Perceptron": {
        "clf__hidden_layer_sizes": [(128,), (128, 64)],
        "clf__alpha": [1e-4, 1e-3, 1e-2],
    },
    "Gaussian Naive Bayes": {"clf__var_smoothing": [1e-10, 1e-9, 1e-8]},
    "Decision Tree": {
        "clf__max_depth": [None, 5, 10, 20],
        "clf__min_samples_leaf": [1, 5, 10],
        "clf__class_weight": ["balanced", None],
    },
    "XGBoost": {
        "clf__n_estimators": [100, 300],
        "clf__learning_rate": [0.1, 0.01],
        "clf__max_depth": [3, 6],
        "clf__subsample": [0.8, 1.0],
        "clf__scale_pos_weight": [None, class_imbalance_ratio],
    },
}


def compute_f1_scores(y_true, y_pred):
    return {
        "class_0": f1_score(y_true, y_pred, pos_label=0),
        "class_1": f1_score(y_true, y_pred, pos_label=1),
        "weighted": f1_score(y_true, y_pred, average="weighted"),
    }


def fit_and_eval(model, params, features):
    model.set_params(**params)
    model.fit(X_train[features], y_train)
    y_val_pred = model.predict(X_val[features])
    return f1_score(y_val, y_val_pred, average="weighted")


def best_model_for_feature_set(builder, param_grid, features):
    model = builder()
    best_score, best_params = -np.inf, None
    for params in ParameterGrid(param_grid):
        print(f"fitting {params}")
        score = fit_and_eval(model, params, features)
        if score > best_score:
            best_score = score
            best_params = params
    model.set_params(**best_params)
    model.fit(X_train[features], y_train)
    return model, best_params, best_score


best_results, best_params = {}, {}
f1_curve_data = {name: [] for name in model_builders}

for model_name, builder in model_builders.items():
    print(f"\n>>> hyper‑tuning {model_name}")
    best_f1, best_k, best_metrics, best_p = -np.inf, None, None, None
    for k in range(1, len(feature_ranking) + 1, 1):
        top_feats = feature_ranking[:k]
        model, params, val_f1 = best_model_for_feature_set(
            builder, param_grids[model_name], top_feats
        )
        f1_curve_data[model_name].append((k, val_f1))
        if val_f1 > best_f1:
            best_f1, best_k, best_p = val_f1, k, params
            best_metrics = {
                "train": compute_f1_scores(y_train, model.predict(X_train[top_feats])),
                "validation": compute_f1_scores(y_val, model.predict(X_val[top_feats])),
                "test": compute_f1_scores(y_test, model.predict(X_test[top_feats])),
            }
        print(f"k={k}, best f1_w={val_f1}, best params={params}")
    best_results[model_name] = {"feature_count": best_k, "metrics": best_metrics}
    best_params[model_name] = best_p
    print(f"  • best k={best_k}, val‑F1={best_f1:.3f}, params={best_p}")

for model_name, result in best_results.items():
    k = result["feature_count"]
    metrics = result["metrics"]
    print(f"=== {model_name} | top‑{k} features ===")
    for split in ("train", "validation", "test"):
        m = metrics[split]
        print(
            f"  {split:>10}: F1‑0 = {m['class_0']:.3f}, F1‑1 = {m['class_1']:.3f}, F1‑W = {m['weighted']:.3f}"
        )
    print()
