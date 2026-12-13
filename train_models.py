import os
import json
import time
import joblib
import numpy as np
from data import load_csv, FeatureBuilder, stratified_split
from models import LogisticRegression, DecisionTree, RandomForest, GradientBoosting
from metrics import scores

DATA_PATH = "Visadataset.csv"
MODEL_DIR = "saved_models"


def build_models():
    return {
        "Logistic Regression": LogisticRegression(),
        "Decision Tree": DecisionTree(max_leaves=24, max_depth=6, min_leaf=30),
        "Random Forest": RandomForest(n_trees=60, max_features=7, seed=11),
        "Gradient Boosting": GradientBoosting(n_estimators=180, learning_rate=0.05, max_leaves=15, max_depth=6, min_leaf=20, seed=19)
    }


def train_all(data_path=DATA_PATH):
    os.makedirs(MODEL_DIR, exist_ok=True)
    rows, y = load_csv(data_path)
    train_idx, test_idx = stratified_split(y)
    train_rows = [rows[i] for i in train_idx]
    test_rows = [rows[i] for i in test_idx]
    builder = FeatureBuilder()
    x_train = builder.fit_transform(train_rows)
    x_test = builder.transform(test_rows)
    y_train = y[train_idx]
    y_test = y[test_idx]
    results = {}
    models = build_models()
    for name, model in models.items():
        started = time.time()
        if name == "Gradient Boosting":
            rng = np.random.default_rng(81)
            order = rng.permutation(len(y_train))
            n_val = max(1, int(0.1 * len(order)))
            fit_idx = order[n_val:]
            val_idx = order[:n_val]
            model.fit(x_train[fit_idx], y_train[fit_idx], (x_train[val_idx], y_train[val_idx]))
        else:
            model.fit(x_train, y_train)
        probabilities = model.predict_proba(x_test)
        metric = scores(y_test, probabilities, 0.5)
        payload = {
            "model": model,
            "feature_builder": builder,
            "model_name": name,
            "metrics": {k: v for k, v in metric.items() if k != "confusion_matrix"},
            "confusion_matrix": metric["confusion_matrix"].tolist(),
            "threshold": 0.5,
            "test_probabilities": probabilities,
            "test_labels": y_test,
            "test_indices": test_idx,
            "trained_rows": len(train_idx),
            "dataset_rows": len(rows),
            "feature_names": builder.feature_names
        }
        filename = name.lower().replace(" ", "_") + ".joblib"
        joblib.dump(payload, os.path.join(MODEL_DIR, filename), compress=3)
        results[name] = {
            "file": filename,
            "metrics": payload["metrics"],
            "training_seconds": round(time.time() - started, 2)
        }
        print(name, results[name])
    with open(os.path.join(MODEL_DIR, "training_summary.json"), "w", encoding="utf-8") as f:
        json.dump({"dataset_rows": len(rows), "test_rows": len(test_idx), "models": results}, f, indent=2)
    print("All models saved in", MODEL_DIR)
    return results


if __name__ == "__main__":
    train_all()
