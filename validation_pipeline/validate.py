"""
validate.py
Interactieve validatiepipeline: doorloopt variabelensets 3.1 t/m 5.0,
traint modellen, toont grafieken interactief en vraagt per modeltype om goedkeuring.

Goedgekeurde modellen worden opgeslagen in gevalideerde_modellen/
zodat ze direct bruikbaar zijn in model_result_pipeline/.

Uitvoeren vanuit de validation_pipeline/ map:
    cd validation_pipeline
    python validate.py
"""

import os
import sys
import json
import shutil
import joblib
import logging
import pandas as pd

# Importeer vanuit creating_model_pipeline
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "creating_model_pipeline"))

from pipeline import Config, WeatherPipeline, run_step, setup_logging
from trainers import (
    TrainingManager, XGBTrainer, LogRegTrainer,
    RFTrainer, SVMTrainer, LGBMTrainer, CatBoostTrainer
)

# -------------------------------------------------------------------------
# Paden
# -------------------------------------------------------------------------
APPROVED_DIR = "gevalideerde_modellen"
GRAPHS_DIR = "model_performance_graphs"
TEMP_DIR = "temp_validation"
VARIABLE_SETS_PATH = os.path.join("..", "model_result_pipeline", "model_variable_sets.json")
CONFIG_PATH = "config.json"

# Minimale set_id voor windvrije sets
MIN_SET_ID = 3.1


# -------------------------------------------------------------------------
# Feature selectie per modeltype (zelfde logica als evaluators.py)
# -------------------------------------------------------------------------
def get_eval_features(model_name: str, prepared_data: dict):
    numeric = prepared_data["NUMERIC_FEATURES"]
    all_f = prepared_data["ALL_FEATURES"]
    x_test = prepared_data["x_test"]
    x_test_scaled = prepared_data["x_test_scaled"]

    if model_name in ("logistic_regression", "svm"):
        return x_test_scaled[numeric]
    elif model_name == "catboost":
        return x_test[all_f]
    return x_test[numeric]  # xgboost, random_forest, lightgbm


# -------------------------------------------------------------------------
# Gebruikersinvoer: goedkeuring vragen
# -------------------------------------------------------------------------
def ask_approval(model_name: str, set_id: float) -> bool:
    while True:
        try:
            antwoord = input(
                f"\n  Goedkeuren: {model_name} (set {set_id})? [j/n]: "
            ).strip().lower()
        except (EOFError, KeyboardInterrupt):
            print("\nValidatie onderbroken.")
            sys.exit(0)

        if antwoord in ("j", "y", "ja", "yes"):
            return True
        elif antwoord in ("n", "nee", "no"):
            return False
        print("  Voer 'j' of 'n' in.")


# -------------------------------------------------------------------------
# Hoofdfunctie
# -------------------------------------------------------------------------
def main():
    os.makedirs(APPROVED_DIR, exist_ok=True)
    os.makedirs(GRAPHS_DIR, exist_ok=True)
    os.makedirs(TEMP_DIR, exist_ok=True)

    setup_logging("logs/")

    # Laad variabelensets
    with open(VARIABLE_SETS_PATH, encoding="utf-8") as f:
        all_sets = json.load(f)["variable_sets"]

    # Sorteer op set_id en filter windvrije sets
    sets_to_validate = sorted(
        [s for s in all_sets if s["set_id"] >= MIN_SET_ID],
        key=lambda s: s["set_id"]
    )

    n_total = len(sets_to_validate)
    print(f"\n{'='*60}")
    print(f"Validatiepipeline — {n_total} variabelensets (id >= {MIN_SET_ID})")
    print("Goedgekeurde modellen worden opgeslagen in:")
    print(f"  Modellen : {os.path.abspath(APPROVED_DIR)}/")
    print(f"  Grafieken: {os.path.abspath(GRAPHS_DIR)}/")
    print(f"{'='*60}\n")

    goedgekeurd_log = []

    for idx, var_set in enumerate(sets_to_validate, 1):
        set_id = var_set["set_id"]
        features = var_set["variables"]

        print(f"\n{'='*60}")
        print(f"Set {idx}/{n_total}  —  ID: {set_id}")
        print(f"Variabelen: {features}")
        print("="*60)

        # Bouw config voor deze set
        cfg = Config.from_json(CONFIG_PATH)
        cfg.features = features

        pipeline = WeatherPipeline(cfg)

        # Stap 1: Data laden
        success, df = run_step("Load Data", pd.read_csv, cfg.input_csv)
        if not success:
            print(f"[Set {set_id}] Data laden mislukt — overgeslagen.\n")
            continue

        # Stap 2: Data voorbereiden
        success, prepared_data = run_step("Prepare Data", pipeline.prepare_data, df)
        if not success:
            print(f"[Set {set_id}] Datavoorbereiding mislukt — overgeslagen.\n")
            continue

        # Stap 3: Trainers samenstellen
        alle_trainers = [
            XGBTrainer(cfg, pipeline.dm, "xgboost"),
            LogRegTrainer(cfg, pipeline.dm, "logistic_regression"),
            RFTrainer(cfg, pipeline.dm, "random_forest"),
            SVMTrainer(cfg, pipeline.dm, "svm"),
            LGBMTrainer(cfg, pipeline.dm, "lightgbm"),
            CatBoostTrainer(cfg, pipeline.dm, "catboost"),
        ]
        actieve_trainers = [t for t in alle_trainers if cfg.run_models.get(t.model_name, False)]
        train_mgr = TrainingManager(actieve_trainers)

        # Stap 4: Modellen trainen
        success, models = run_step(
            "Train Models",
            train_mgr.train_all,
            x_train_scaled=prepared_data["x_train_scaled"],
            x_train=prepared_data["x_train"],
            y_train=prepared_data["y_train"],
            w_train=prepared_data["w_train"],
            cat_features=prepared_data["CAT_FEATURES"],
            numeric_features=prepared_data["NUMERIC_FEATURES"],
            all_features=prepared_data["ALL_FEATURES"],
            pos_weight=cfg.scale_pos_weight,
        )
        if not success or not models:
            print(f"[Set {set_id}] Training mislukt — overgeslagen.\n")
            continue

        scaler_opgeslagen = False

        # Stap 5: Per modeltype evalueren en goedkeuren
        for model_name, model in models.items():
            print(f"\n--- {model_name} ---")

            x_eval = get_eval_features(model_name, prepared_data)
            temp_model_dir = os.path.join(TEMP_DIR, str(set_id), model_name)
            os.makedirs(temp_model_dir, exist_ok=True)

            # Evalueer: toon 4 grafieken interactief en sla op in temp
            try:
                pipeline.dm.evaluate_model(
                    model,
                    x_eval,
                    prepared_data["x_test"],
                    prepared_data["y_test"],
                    model_name,
                    output_dir=None,
                    saved_name=f"{model_name}_v_{set_id}",
                    show_plots=True,
                    save_dir=temp_model_dir,
                )
            except Exception as e:
                print(f"  Evaluatie mislukt: {e}")
                shutil.rmtree(temp_model_dir, ignore_errors=True)
                continue

            # Goedkeuring vragen
            goedgekeurd = ask_approval(model_name, set_id)

            if goedgekeurd:
                station_nr = cfg.station_nr

                # Sla model op
                model_bestand = f"{model_name}_v_{set_id}_{station_nr}.joblib"
                joblib.dump(model, os.path.join(APPROVED_DIR, model_bestand))
                print(f"  Model opgeslagen: {model_bestand}")

                # Sla scaler op (eenmalig per set)
                if not scaler_opgeslagen and pipeline.scaler is not None:
                    scaler_bestand = f"Scaler_v_{set_id}_{station_nr}.joblib"
                    joblib.dump(pipeline.scaler, os.path.join(APPROVED_DIR, scaler_bestand))
                    scaler_opgeslagen = True
                    print(f"  Scaler opgeslagen: {scaler_bestand}")

                # Verplaats grafieken naar definitieve map
                doel_dir = os.path.join(GRAPHS_DIR, f"{model_name}_v_{set_id}")
                os.makedirs(doel_dir, exist_ok=True)
                for bestand in os.listdir(temp_model_dir):
                    shutil.move(
                        os.path.join(temp_model_dir, bestand),
                        os.path.join(doel_dir, bestand),
                    )
                print(f"  Grafieken opgeslagen: {doel_dir}/")

                goedgekeurd_log.append({
                    "set_id": set_id,
                    "model": model_name,
                    "bestand": model_bestand,
                })
            else:
                print(f"  Afgekeurd: {model_name} voor set {set_id}")

            # Ruim temp-map op
            shutil.rmtree(temp_model_dir, ignore_errors=True)

        # Ruim temp-map voor deze set op
        set_temp_dir = os.path.join(TEMP_DIR, str(set_id))
        shutil.rmtree(set_temp_dir, ignore_errors=True)

    # Eindoverzicht
    shutil.rmtree(TEMP_DIR, ignore_errors=True)

    print(f"\n{'='*60}")
    print("Validatie voltooid.")
    if goedgekeurd_log:
        print(f"\nGoedgekeurde modellen ({len(goedgekeurd_log)}):")
        for entry in goedgekeurd_log:
            print(f"  Set {entry['set_id']} — {entry['model']} -> {entry['bestand']}")
    else:
        print("Geen modellen goedgekeurd.")
    print(f"\nMap met goedgekeurde modellen: {os.path.abspath(APPROVED_DIR)}/")
    print(f"Gebruik deze map als 'model_folder' in model_result_pipeline/.")
    print("="*60)


if __name__ == "__main__":
    main()
