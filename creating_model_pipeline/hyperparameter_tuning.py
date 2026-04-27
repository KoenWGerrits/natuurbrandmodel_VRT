import os
import json
import logging
from logging.handlers import RotatingFileHandler

import joblib
import numpy as np
import pandas as pd

from dataclasses import dataclass
from typing import Dict, Any

from sklearn.model_selection import GridSearchCV, train_test_split, StratifiedKFold
from sklearn.preprocessing import StandardScaler

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from lightgbm import LGBMClassifier
from xgboost import XGBClassifier
from catboost import CatBoostClassifier


# -----------------------------------------------------------
# Dataclass for tuning config
# -----------------------------------------------------------
@dataclass
class TuningConfig:
    input_csv: str
    output_dir: str
    log_dir: str
    random_state: int
    test_size: float
    parameter_tuning: bool
    tuning_params: Dict[str, Any]

    @classmethod
    def from_json(cls, path: str) -> "TuningConfig":
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        return cls(**data)


# -----------------------------------------------------------
# Logging
# -----------------------------------------------------------
def setup_logging(log_dir: str):
    os.makedirs(log_dir, exist_ok=True)
    log_file = os.path.join(log_dir, "hyperparameter_tuning.log")

    logger = logging.getLogger()
    logger.setLevel(logging.INFO)

    sh = logging.StreamHandler()
    sh.setFormatter(logging.Formatter("[%(levelname)s] %(message)s"))
    logger.addHandler(sh)

    fh = RotatingFileHandler(log_file, maxBytes=2_000_000, backupCount=3)
    fh.setFormatter(logging.Formatter("%(asctime)s | %(levelname)s | %(message)s"))
    logger.addHandler(fh)


# -----------------------------------------------------------
# JSON conversion helper
# -----------------------------------------------------------
def to_jsonable(obj):
    if isinstance(obj, dict):
        return {k: to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [to_jsonable(v) for v in obj]
    if isinstance(obj, np.generic):
        return obj.item()
    return obj


# -----------------------------------------------------------
# Main tuning function
# -----------------------------------------------------------
def run_tuning(tuning_cfg_path: str, pipeline_cfg_path: str):
    tuning_cfg = TuningConfig.from_json(tuning_cfg_path)

    with open(pipeline_cfg_path, "r", encoding="utf-8") as f:
        pipeline_cfg = json.load(f)

    setup_logging(tuning_cfg.log_dir)

    # Load and prepare data
    df = pd.read_csv(tuning_cfg.input_csv).dropna()
    target = pipeline_cfg["target"]

    df["sample_weight"] = df[target].apply(
        lambda x: pipeline_cfg.get("brand_weight", 2.0) if x == 1 else pipeline_cfg.get("non_brand_weight", 1.0)
    )

    features = pipeline_cfg["features"]
    CAT_FEATURES = ["STN"] if "STN" in df.columns else []

    X = df[features + CAT_FEATURES]
    y = df[target]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=tuning_cfg.test_size,
        random_state=tuning_cfg.random_state,
        stratify=y
    )

    sample_weight = df.loc[X_train.index, "sample_weight"]

    # Scaling
    scaler = StandardScaler()
    scaler.fit(X_train[features])

    X_train_scaled = pd.DataFrame(scaler.transform(X_train[features]), columns=features, index=X_train.index)
    X_test_scaled = pd.DataFrame(scaler.transform(X_test[features]), columns=features, index=X_test.index)

    X_train_cb = pd.concat([X_train_scaled, X_train[CAT_FEATURES]], axis=1)

    # Model mappings
    ESTIMATORS = {
        "logistic_regression": (LogisticRegression, "logreg_params"),
        "random_forest": (RandomForestClassifier, "rf_params"),
        "svm": (SVC, "svm_params"),
        "lightgbm": (LGBMClassifier, "lgbm_params"),
        "xgboost": (XGBClassifier, "xgb_params"),
        "catboost": (CatBoostClassifier, "catboost_params"),
    }

    out_dir = os.path.join(tuning_cfg.output_dir, "hyperparameter_tuning")
    os.makedirs(out_dir, exist_ok=True)

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=tuning_cfg.random_state)

    # Loop over all models
    for model_key, enabled in pipeline_cfg["run_models"].items():
        if model_key == 'lightgbm' or model_key not in ESTIMATORS:
            logging.warning(f"Model '{model_key}' is not recognized. Skipping.")
            continue
        
        if not enabled:
            continue

        if model_key not in tuning_cfg.tuning_params:
            logging.warning(f"No tuning grid found for model '{model_key}'. Skipping.")
            continue

        est_class, param_section = ESTIMATORS[model_key]
        grid_params = tuning_cfg.tuning_params[model_key]["params"]

        logging.info(f"Starting GridSearch for: {model_key}")

        # Build estimator
        if est_class is LogisticRegression:
            estimator = LogisticRegression(solver="liblinear", class_weight="balanced")
        elif est_class is XGBClassifier:
            estimator = XGBClassifier(objective="binary:logistic", eval_metric="logloss")
        elif est_class is CatBoostClassifier:
            estimator = CatBoostClassifier(verbose=0, auto_class_weights="Balanced")
        else:
            estimator = est_class()

        gs = GridSearchCV(
            estimator=estimator,
            param_grid=grid_params,
            scoring="recall",
            cv=cv,
            n_jobs=-1,
            verbose=1,
            return_train_score=True
        )

        # Fit
        if model_key == "catboost":
            gs.fit(X_train_cb, y_train, sample_weight=sample_weight, cat_features=CAT_FEATURES)
        else:
            gs.fit(X_train_scaled, y_train, sample_weight=sample_weight)

        logging.info(f"Best params: {gs.best_params_}")
        logging.info(f"Best recall: {gs.best_score_:.4f}")

        # Save model + cv results
        joblib.dump(gs.best_estimator_, os.path.join(out_dir, f"{model_key}_best_model.pkl"))
        pd.DataFrame(gs.cv_results_).to_csv(os.path.join(out_dir, f"{model_key}_cv_results.csv"), index=False)

        # Update pipeline config
        pipeline_cfg[param_section] = to_jsonable(gs.best_params_)

        with open(pipeline_cfg_path, "w", encoding="utf-8") as f:
            json.dump(to_jsonable(pipeline_cfg), f, indent=2)

        logging.info(f"Updated pipeline config section '{param_section}'.")

    logging.info("ALL MODEL TUNING COMPLETE.")

if __name__ == "__main__":
    TUNING_CONFIG_PATH = "tuning_params.json"
    PIPELINE_CONFIG_PATH = "config_copy.json"

    run_tuning(
        tuning_cfg_path=TUNING_CONFIG_PATH,
        pipeline_cfg_path=PIPELINE_CONFIG_PATH
    )
