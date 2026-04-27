# Stap 8: Voorspellingen maken

## Doel

In deze stap worden de opgeslagen ML-modellen ingeladen en toegepast op de actuele weerdata om brandkansschattingen te genereren voor de komende dagen. De pipeline combineert meerdere modellen en meerdere weerbronnen tot een ensemble met onzekerheidsmarges.

**Bronbestanden:** `model_result_pipeline/ensemble_model.py`, `model_result_pipeline/pipeline.py`

---

## Samenstelling van het ensemble: 80 modellen

Het ensemble bestaat uit **80 modellen**, opgebouwd via 20 opeenvolgende trainingssessies:

| | XGBoost | Random Forest | Logistic Regression | CatBoost |
|---|---|---|---|---|
| Variabelenset 1.1 | ✓ | ✓ | ✓ | ✓ |
| Variabelenset 1.2 | ✓ | ✓ | ✓ | ✓ |
| ... | | | | |
| Variabelenset 3.0 | ✓ | ✓ | ✓ | ✓ |
| **Totaal** | **20** | **20** | **20** | **20** |

Elke rij staat voor één trainingsrun waarbij de `features`-lijst in `config.json` handmatig was ingesteld op die variabelenset. De 20 variabelensets zijn gedocumenteerd in `model_variable_sets.json` (versies 1.1 t/m 3.0).

**Waarom meerdere variabelensets?** Geen enkele set van 5 variabelen is in alle weersituaties optimaal. Door 20 verschillende combinaties te trainen en hun voorspellingen te combineren, wordt het ensemble robuuster: als één set variabelen slecht presteert bij bepaalde weercondities, compenseren de andere sets dit.

De breedte van de percentielbanden (p10–p90) geeft direct aan hoeveel de 80 modellen het met elkaar oneens zijn over de brandkans op die dag.

---

## Overzicht

```
run_pipeline(lat, lon)
    ↓
Voor elk weermodel (6 modellen):
    ├── Weerdata ophalen (WeatherAPI.get_weather)
    ├── Voorbereiden (WeatherAPI.preprocess)
    └── Voorspellen (WildfireEnsemblePredictor.predict)
            ↓
        Ensemble statistieken berekenen
            (mediaan, p10, p33, p66, p90, min, max)
```

---

## Klasse: `WildfireEnsemblePredictor`

**Doel:** Laadt alle opgeslagen ML-modellen en genereert voor elk model een kansschatting van wildfire per dag.

**Constructor: `__init__(model_folder, config)`**

| Parameter | Type | Beschrijving |
|-----------|------|--------------|
| `model_folder` | str | Pad naar de map met `.joblib`-modelbestanden |
| `config` | dict | Configuratie met `variable_sets` (geladen uit `model_variable_sets.json`) |

**Initialiseert:**
- `self.variable_map` — mapping van versie-ID naar benodigde variabelen
- `self.models` — alle ingeladen modelobjecten

---

### `WildfireEnsemblePredictor._build_variable_map()`

**Doel:** Bouwt een opzoektabel op van modelversie naar variabelenlijst.

**Geeft terug:** `dict` — `{versie_id: [variabele1, variabele2, ...]}`

**Werking:** Itereert door `config["variable_sets"]` en slaat per `set_id` de bijbehorende variabelenlijst op.

---

### `WildfireEnsemblePredictor._load_models()`

**Doel:** Laadt alle `.joblib`-bestanden uit de modellen-map.

**Geeft terug:** `dict` — `{model_sleutel: model_object}`

**Naamconventie voor model-sleutels:**
- Scalers: `scaler_{versie}` (bijv. `scaler_1.0`)
- Overige modellen: `{modelnaam}_{versie}` (bijv. `xgboost_1.0`, `catboost_2.3`)

**Werking:**
- Scant alle bestanden in `model_folder`
- Filtert op `.joblib`-extensie
- Extraheert versienummer via reguliere expressie `_v_([0-9]+\.[0-9]+)`
- Laadt elk bestand met `joblib.load()`

---

### `WildfireEnsemblePredictor._variables_for_version(version, model_key)`

**Doel:** Geeft de correcte invoervariabelen voor een specifiek model en versie.

| Parameter | Type | Beschrijving |
|-----------|------|--------------|
| `version` | str | Versienummer als string (bijv. `"1.0"`) |
| `model_key` | str | Sleutel van het model (bijv. `"catboost_1.0"`) |

**Geeft terug:** `lijst` — variabelenamen die dit model verwacht

**Bijzonderheid voor CatBoost:** Als de modelsleutel begint met `"catboost"`, wordt `"STN"` (stationnummer) automatisch toegevoegd aan de variabelenlijst. CatBoost is het enige model dat deze categorische kolom als invoer vereist.

---

### `WildfireEnsemblePredictor.predict(df)`

**Doel:** Genereert brandkansschattingen voor alle geladen modellen op de invoerdata.

| Parameter | Type | Beschrijving |
|-----------|------|--------------|
| `df` | pd.DataFrame | Voorbereide dagelijkse weerdata (uitvoer van `WeatherAPI.preprocess()`) |

**Geeft terug:** `pd.DataFrame` — één kolom per model met kansschattingen (0.0–1.0)

**Kolomnamen in uitvoer:** `{model_sleutel}_pred` (bijv. `xgboost_1.0_pred`, `catboost_2.1_pred`)

**Werking per model:**
1. Scaler-modellen worden overgeslagen (worden intern gebruikt)
2. Versienummer wordt uit de sleutel geëxtraheerd
3. De juiste invoervariabelen worden geselecteerd via `_variables_for_version()`
4. **Logistieke regressie:** De bijbehorende scaler (`scaler_{versie}`) wordt opgezocht en toegepast voordat `predict_proba()` aangeroepen wordt
5. **Overige modellen (CatBoost, Random Forest):** `predict_proba()` wordt direct aangeroepen
6. De kans op klasse 1 (brand) wordt opgeslagen: `predict_proba()[:, 1]`
7. Bij fouten wordt het model overgeslagen

---

## Functie: `run_pipeline(lat, lon)`

**Doel:** Hoofdfunctie van de voorspellingspijplijn — haalt weerdata op voor alle weermodellen en genereert brandkansschattingen.

| Parameter | Type | Beschrijving |
|-----------|------|--------------|
| `lat` | float | Breedtegraad van de te beoordelen locatie |
| `lon` | float | Lengtegraad van de te beoordelen locatie |

**Geeft terug:** `tuple(dict, dict)`
- Eerste element: `{weermodel_naam: voorspellings_DataFrame}` — ensemble-resultaten per weermodel
- Tweede element: `{weermodel_naam: dagelijkse_weerdata_DataFrame}` — voor inspectie

**Stappen:**

#### 1. Initialisatie
- `WeatherAPI` aanmaken
- `model_variable_sets.json` inladen
- `WildfireEnsemblePredictor` aanmaken (laadt automatisch alle modellen)

#### 2. Voor elk weermodel (6 iteraties)
```
icon_seamless / knmi_seamless / ecmwf_ifs / dmi_seamless / meteofrance_seamless / ukmo_seamless
```

**a. Weerdata ophalen**
```python
raw_df = api.get_weather(lat, lon, model_name, forecast_days)
```

**b. Data voorbereiden**
```python
daily_df = api.preprocess(raw_df)
```

**c. Voorspellingen genereren**
```python
predictions_df = predictor.predict(daily_df)
```

**d. Ensemble statistieken berekenen**

Voor elke dag worden statistieken berekend over alle modelversies:

| Kolom | Beschrijving |
|-------|--------------|
| `median` | Mediaanwaarde (50e percentiel) — meest representatieve schatting |
| `p33` | 33e percentiel — onderkant van het middelste bereik |
| `p66` | 66e percentiel — bovenkant van het middelste bereik |
| `p10` | 10e percentiel — optimistisch scenario |
| `p90` | 90e percentiel — pessimistisch scenario |
| `min` | Laagste voorspelling over alle modellen |
| `max` | Hoogste voorspelling over alle modellen |

De breedte van het interval `p10–p90` geeft de onzekerheid weer: breed = modellen zijn het oneens, smal = hoge betrouwbaarheid.

---

## Uitvoer interpreteren

| Waarde | Interpretatie |
|--------|---------------|
| 0.0–0.2 | Laag brandrisico |
| 0.2–0.4 | Matig brandrisico |
| 0.4–0.6 | Verhoogd brandrisico |
| 0.6–0.8 | Hoog brandrisico |
| 0.8–1.0 | Zeer hoog brandrisico |

De mediaan is de primaire voorspelling. De percentielmarges geven aan hoe zeker de modellen zijn. Bij operationeel gebruik is het raadzaam ook naar p90 te kijken (worst case scenario).

---

## Pipeline uitvoeren

```python
# Voorbeeld: locatie in Nederland
lat, lon = 52.06, 5.88

output, daily_data = run_pipeline(lat, lon)

# Resultaten per weermodel beschikbaar in:
# output["icon_seamless"]  → DataFrame met mediaan, p10, p33, p66, p90, min, max per dag
# output["knmi_seamless"]  → idem
# etc.
```

Het invoerpunt (`if __name__ == "__main__"` in `pipeline.py`) voert de pipeline uit voor een voorbeeldlocatie en genereert per weermodel een visualisatiegrafiek.
