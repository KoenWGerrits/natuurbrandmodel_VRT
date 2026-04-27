"""
weather_api.py
Handles API calls, weather data transformation, rolling sums, HDWI, and preprocessing
"""

import os
import pandas as pd
import numpy as np
import logging
import openmeteo_requests
import requests_cache
from retry_requests import retry
import knmi
import psycopg2

try:
    from dotenv import load_dotenv
    load_dotenv(os.path.join(os.path.dirname(__file__), ".env"))
except ImportError:
    pass

# -----------------------------
# Weather API Class
# -----------------------------
class WeatherAPI:
    def __init__(self):
        cache_session = requests_cache.CachedSession('.cache', expire_after=3600)
        retry_session = retry(cache_session, retries=5, backoff_factor=0.2)
        self.client = openmeteo_requests.Client(session=retry_session)

        self.URL = "https://api.open-meteo.com/v1/forecast"
        self.COLUMNS = ["relative_humidity_2m", "temperature_2m",
                        "precipitation", "wind_speed_10m", "wind_gusts_10m"]

    # -----------------------------
    # Fetch data
    # -----------------------------
    def retrieve_knmi_data(self, knmi_station, variables, start, end):
            dataframe = knmi.get_day_data_dataframe(
                stations=[knmi_station],
                start=start,
                end=end,
                variables=variables
            )
            dataframe.reset_index(inplace=True)
            return dataframe
    
    def preprocess_history(self, df):
        df.rename(columns={
            'TG': 'temp_gem',
            'TN': 'temp_min',
            'TX': 'temp_max',
            'UG': 'vocht_gem',
            'UN': 'vocht_min',
            'UX': 'vocht_max',
            'FHX': 'wind_max',
            'FG': 'wind_gem',
            'FHN': 'wind_min',
            'RH': 'neerslag_som',
            'YYYYMMDD' : 'date'
        }, inplace=True)

        df['date'] = pd.to_datetime(df['date']).dt.date
            
        variables_to_process = ["temp_gem", "temp_min", "temp_max", "neerslag_som", "wind_max", "wind_gem", "wind_min"]
        for var in variables_to_process:
            df[var] = df[var] / 10.0  # Convert to standard units
        return df

    def retrieve_db_data(self, start, end):
        """
        Haalt ontbrekende weerdata op uit de PostgreSQL-database voor de opgegeven datumrange.
        Aggregeert 10-minuten meetdata naar dagelijkse waarden.

        Parameters:
            start (date): Eerste datum om op te halen (inclusief)
            end (date):   Laatste datum om op te halen (exclusief, dus t/m end-1)

        Returns:
            pd.DataFrame met dagelijkse weerdata in hetzelfde formaat als preprocess_history()
            Lege DataFrame als de verbinding mislukt of er geen data is.
        """
        database_url = os.getenv("DATABASE_URL")
        if not database_url:
            logging.warning("DATABASE_URL niet gevonden in omgevingsvariabelen — DB-fill overgeslagen")
            return pd.DataFrame()

        try:
            conn = psycopg2.connect(database_url)
            cursor = conn.cursor()
            query = """
                SELECT
                    tijd_utc::date AS date,
                    AVG("Temp (°C)")             AS temp_gem,
                    MIN("Temp (°C)")             AS temp_min,
                    MAX("Temp (°C)")             AS temp_max,
                    AVG("RV (%%)")               AS vocht_gem,
                    MIN("RV (%%)")               AS vocht_min,
                    MAX("RV (%%)")               AS vocht_max,
                    AVG("Wind (m/s)")            AS wind_gem,
                    MIN("Wind (m/s)")            AS wind_min,
                    MAX("Windstoot (m/s)")       AS wind_max,
                    MAX("Neerslag (24h mm)")     AS neerslag_som
                FROM weermodellen.weerstations_metingen_10min_view
                WHERE stationnaam = 'Deelen Airport'
                  AND tijd_utc >= %s
                  AND tijd_utc < %s
                GROUP BY tijd_utc::date
                ORDER BY date
            """
            cursor.execute(query, (start, end))
            rows = cursor.fetchall()
            columns = [desc[0] for desc in cursor.description]
            cursor.close()
            conn.close()

            if not rows:
                logging.warning(f"Geen DB-data gevonden voor {start} t/m {end}")
                return pd.DataFrame()

            df = pd.DataFrame(rows, columns=columns)
            df["date"] = pd.to_datetime(df["date"]).dt.date
            numeric_cols = ["temp_gem", "temp_min", "temp_max", "vocht_gem", "vocht_min",
                            "vocht_max", "wind_gem", "wind_min", "wind_max", "neerslag_som"]
            df[numeric_cols] = df[numeric_cols].astype(float)
            logging.info(f"DB-fill: {len(df)} dag(en) opgehaald ({start} t/m {end})")
            return df

        except Exception as e:
            logging.error(f"Fout bij ophalen DB-data: {e}")
            return pd.DataFrame()

    def get_weather(self, lat, lon, model_name, forecast_days):
        params = {
            "latitude": lat,
            "longitude": lon,
            "hourly": ",".join(self.COLUMNS),
            "models": model_name,
            "forecast_days": forecast_days,
            "past_days": 2
        }

        try:
            logging.info(f"Fetching weather from API for model {model_name}")
            responses = self.client.weather_api(self.URL, params=params)
            response = responses[0]
            hourly = response.Hourly()

            if hourly is None:
                return pd.DataFrame()

            # Build dataframe
            data = {
                "date": pd.date_range(
                    start=pd.to_datetime(hourly.Time(), unit="s", utc=True),
                    end=pd.to_datetime(hourly.TimeEnd(), unit="s", utc=True),
                    freq=pd.Timedelta(seconds=hourly.Interval()),
                    inclusive="left"
                )
            }

            for idx, col in enumerate(self.COLUMNS):
                data[col] = hourly.Variables(idx).ValuesAsNumpy()

            df = pd.DataFrame(data)
            return df

        except Exception as e:
            logging.error(f"Error while fetching weather data: {e}")
            return pd.DataFrame()

    # -----------------------------
    # Transform hourly → daily
    # -----------------------------
    def hourly_to_daily(self, df):
        df["date"] = df["date"].dt.date

        daily = df.groupby("date").agg(
            temp_gem=("temperature_2m", "mean"),
            temp_min=("temperature_2m", "min"),
            temp_max=("temperature_2m", "max"),
            vocht_gem=("relative_humidity_2m", "mean"),
            vocht_max=("relative_humidity_2m", "max"),
            vocht_min=("relative_humidity_2m", "min"),
            neerslag_som=("precipitation", "sum"),
            wind_gem=("wind_speed_10m", "mean"),
            wind_max=("wind_gusts_10m", "max"),
            wind_min=("wind_speed_10m", "min")
        ).reset_index()

        return daily

    # -----------------------------
    # Rolling sums
    # -----------------------------
    def calculate_rolling_sums(self, df):
        """
        Creates rolling-sum columns:
          - For vars like 'temp_gem' and 'vocht_gem' -> 'temp_gem_som_3', 'temp_gem_som_7'
          - For 'neerslag_som' (already contains 'som') -> 'neerslag_som_3', 'neerslag_som_7'
        """
        windows = [3, 7]
        variables = ["temp_gem", "vocht_gem", "neerslag_som"]

        for var in variables:
            for w in windows:
                if var.endswith("_som"):
                    # e.g., neerslag_som -> neerslag_som_3
                    col_name = f"{var}_{w}"
                else:
                    # e.g., temp_gem -> temp_gem_som_3
                    col_name = f"{var}_som_{w}"

                df[col_name] = df[var].rolling(w, min_periods=1).sum()

        return df

    # -----------------------------
    # HDWI Calculations
    # -----------------------------
    @staticmethod
    def calculate_Es(T):
        return 6.112 * np.exp((17.62 * T) / (T + 243.12))

    def calculate_hdwi(self, df):
        df["Es"] = df["temp_gem"].apply(self.calculate_Es)
        df["E"] = (df["vocht_gem"] / 100) * df["Es"]
        df["VPD"] = df["Es"] - df["E"]

        df["HDWI"] = df["VPD"] * df["wind_gem"]
        df["HDWI_gust"] = df["VPD"] * df["wind_max"]
        return df

    # -----------------------------
    # Main preprocessing pipeline
    # -----------------------------
    def preprocess(self, df, stn_value=275):
        today = pd.Timestamp.utcnow().date()
        yesterday = today - pd.Timedelta(days=1)

        daily = self.hourly_to_daily(df)

        # Haal KNMI historische data op (eindigt op today-2 vanwege KNMI-vertraging)
        history = self.retrieve_knmi_data(
            knmi_station=stn_value,
            variables=["TG", "TN", "TX", "RH", "UG", "UN", "UX", "FHX", "FG", "FHN"],
            start=(today - pd.Timedelta(days=21)),
            end=(today - pd.Timedelta(days=2)))
        history = self.preprocess_history(history)

        # Vul het gat tussen KNMI-einddatum en gisteren op met DB-data
        if not history.empty:
            knmi_last_date = pd.to_datetime(history["date"]).max().date()
        else:
            knmi_last_date = today - pd.Timedelta(days=3)

        if knmi_last_date < yesterday:
            db_start = knmi_last_date + pd.Timedelta(days=1)
            db_fill = self.retrieve_db_data(start=db_start, end=today)
            if not db_fill.empty:
                history = pd.concat([history, db_fill], ignore_index=True)
                logging.info(f"KNMI-gat opgevuld met DB-data: {db_start} t/m {yesterday}")

        daily = pd.concat([history, daily], ignore_index=True)
        daily.sort_values(by="date", inplace=True)
        daily = self.calculate_rolling_sums(daily)
        daily = self.calculate_hdwi(daily)

        # Verwijder de eerste 7 dagen (opwarmperiode voortschrijdende berekeningen)
        daily = daily.iloc[7:].copy()

        # Voeg stationnummer toe
        daily["STN"] = stn_value

        return daily
