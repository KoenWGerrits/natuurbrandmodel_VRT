import os
import re
import json
import joblib
import pandas as pd


class WildfireEnsemblePredictor:
    """
    Loads CatBoost, RandomForest, XGBoost, LogisticRegression models and
    their associated variable subsets based on model version numbers.
    CatBoost models additionally require the STN variable.
    """

    VERSION_PATTERN = re.compile(r"_v_([0-9]+\.[0-9]+)")

    def __init__(self, model_folder: str, config: dict):
        self.model_folder = model_folder
        self.config = config
        self.variable_map = self._build_variable_map()
        self.models = self._load_models()

    # ----------------------------------------------------------
    # Build mapping: version → variables
    # ----------------------------------------------------------
    def _build_variable_map(self):
        variable_map = {}
        for item in self.config["variable_sets"]:
            set_id = str(item["set_id"])
            variable_map[set_id] = item["variables"]
        return variable_map

    # ----------------------------------------------------------
    # Load all models from the folder
    # ----------------------------------------------------------
    def _load_models(self):
        models = {}

        for filename in os.listdir(self.model_folder):
            if not filename.endswith(".joblib"):
                continue

            filepath = os.path.join(self.model_folder, filename)

            match = self.VERSION_PATTERN.search(filename)
            if not match:
                continue

            version = match.group(1)

            if "Scaler" in filename:
                model_key = f"scaler_{version}"
            else:
                model_name = filename.split("_v_")[0]  
                model_key = f"{model_name}_{version}"

            models[model_key] = joblib.load(filepath)

        return models

    # ----------------------------------------------------------
    # Get variables for the given version
    # ----------------------------------------------------------
    def _variables_for_version(self, version: str, model_key: str):
        base_vars = self.variable_map.get(version, [])

        # CatBoost models need STN added
        if model_key.startswith("catboost"):
            return base_vars + ["STN"]

        return base_vars

    # ----------------------------------------------------------
    # Main prediction function
    # ----------------------------------------------------------
    def predict(self, df: pd.DataFrame):
        predictions = pd.DataFrame(index=df.index)

        for model_key, model in self.models.items():

            # Skip scaler: only used inside logistic regression block
            if model_key.startswith("scaler_"):
                continue

            version = model_key.split("_")[-1]

            # Get correct variables (CatBoost gets STN added)
            variables = self._variables_for_version(version, model_key)

            # Extract dataframe slice
            X = df[variables].copy()

            try:
                if model_key.startswith("logistic_regression"):
                    scaler_key = f"scaler_{version}"
                    if scaler_key in self.models:
                        scaler = self.models[scaler_key]
                        X_scaled = scaler.transform(X)
                        X_scaled = pd.DataFrame(X_scaled, columns=X.columns, index=X.index)  # keep names
                        preds = model.predict_proba(X_scaled)[:, 1]
                    else:
                        print(f"WARNING: Missing scaler for logistic_regression v{version}")
                else:
                    preds = model.predict_proba(X)[:, 1]

            except Exception as e:
                print(f"Prediction failed for {model_key}: {e}")
                continue

            predictions[f"{model_key}_pred"] = preds

        return predictions
