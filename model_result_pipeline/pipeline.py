"""
pipeline.py
Clean pipeline calling WeatherAPI + WildfireEnsemblePredictor
"""

import json
import pandas as pd
from weather_api import WeatherAPI
from ensemble_model import WildfireEnsemblePredictor
import seaborn as sns
import matplotlib.pyplot as plt

# ---------------------------------------------------
# Weather models to loop over with individual forecast days
# ---------------------------------------------------
WEATHER_MODELS = {
    "icon_seamless": 7,
    "knmi_seamless": 3,
    "ecmwf_ifs": 10,
    "dmi_seamless": 7,
    "meteofrance_seamless": 4,
    "ukmo_seamless": 7,
}

# ---------------------------------------------------
# Pipeline
# ---------------------------------------------------
def run_pipeline(lat, lon):

    api = WeatherAPI()

    # Load model variable config
    with open("model_variable_sets.json", "r") as f:
        config = json.load(f)

    predictor = WildfireEnsemblePredictor(
        model_folder="C:\\Users\\gerritsk\\Documents\\CrisisBeheersing\\CB\\Natuurbrandmodel\\validation_pipeline\\gevalideerde_modellen",
        config=config
    )

    output = {}  # store all results
    daily_data = {} # store one example daily data for inspection

    for wm, forecast_days in WEATHER_MODELS.items():
        print(f"\n=== Processing weather model: {wm} with forecast_days={forecast_days} ===")

        # 1. Download raw weather data
        raw = api.get_weather(lat=lat, lon=lon, model_name=wm, forecast_days=forecast_days)

        if raw.empty:
            print(f"No data for {wm}; skipping.")
            continue
        
        # 2. Preprocess → daily df
        daily = api.preprocess(raw)

        # 3. Predict wildfire risk
        results = predictor.predict(daily)

        # 4. Compute ensemble statistics
        results["median"] = results.median(axis=1)
        results["p33"]    = results.quantile(0.33, axis=1)
        results["p66"]    = results.quantile(0.66, axis=1)
        results["p10"]    = results.quantile(0.10, axis=1)
        results["p90"]    = results.quantile(0.90, axis=1)
        results["min"]    = results.min(axis=1)
        results["max"]    = results.max(axis=1)
        results["date"]   = daily["date"].values

        output[wm] = results[["median", "p33", "p66", "p10", "p90", "min", "max", "date"]]  # Store in dictionary

        daily_data[wm] = daily  # Store example daily data for inspection
    return output, daily_data


# ---------------------------------------------------
# Run pipeline example
# ---------------------------------------------------
if __name__ == "__main__":

    weather_df = pd.DataFrame()
    model_df = pd.DataFrame()
    results_dict, test_value_daily = run_pipeline(
        lat=52.06,
        lon=5.88
    )
    
    for model_name, df in test_value_daily.items():
        df["model"] = model_name
        weather_df = pd.concat([weather_df, df], axis=0)
    weather_df.reset_index(drop=True, inplace=True)

    # ---------------------------------------------------
    # Visualize results
    for model_name, df in results_dict.items():
        print(model_name)
        df["model"] = model_name
        model_df = pd.concat([model_df, df], axis=0)

        plt.figure(figsize=(14, 6))
        sns.lineplot(data=df, x="date", y="median", label="Median", color="red")
        sns.lineplot(data=df, x="date", y="p33", label="33rd Percentile", color="lightgrey", dashes=True)
        sns.lineplot(data=df, x="date", y="p66", label="66th Percentile", color="lightgrey", dashes=True)
        plt.title(f"Wildfire Prediction Ensemble Summary {model_name}")
        plt.ylim(0, 1)
        plt.axvline(x=pd.Timestamp.today().normalize(), color='red', linestyle='--')
        plt.xlabel("Date")
        plt.ylabel("Prediction Value")
        plt.legend()
        plt.grid(True)
        plt.tight_layout()
        plt.show()

    model_df.reset_index(drop=True, inplace=True)
    merged_df = weather_df.merge(model_df, on=['date', 'model'], how='inner')

