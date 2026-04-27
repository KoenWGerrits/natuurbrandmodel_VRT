# Stap 6: Modellen opslaan

## Doel

Na training worden de getrainde modellen en de bijbehorende scaler opgeslagen als `.joblib`-bestanden. Het systeem gebruikt een automatisch versiebeheersysteem zodat oudere modellen bewaard blijven en nieuwe versies herkenbaar zijn.

**Bronbestand:** `creating_model_pipeline/pipeline.py`, `creating_model_pipeline/develop_model.py`

---

## Versienummering

Modellen worden opgeslagen met een oplopend versienummer in de bestandsnaam, gescheiden door punten:

```
xgboost_v_1.0_stn275.joblib   ← eerste versie
xgboost_v_1.1_stn275.joblib   ← tweede versie
xgboost_v_1.2_stn275.joblib   ← derde versie
```

Bij elke nieuwe training wordt de meest recente versie gezocht, en het versienummer wordt met 0.1 verhoogd.

---

## Functies

---

### `DevelopWeatherModel.find_latest_model(folder_path, model_type)`

**Doel:** Zoekt de meest recente versie van een model in een map op basis van het versienummer in de bestandsnaam.

| Parameter | Type | Beschrijving |
|-----------|------|--------------|
| `folder_path` | str | Pad naar de map met opgeslagen modellen |
| `model_type` | str | Type model waarnaar gezocht wordt (bijv. `"xgboost"`) |

**Geeft terug:** `tuple(str, float)` — `(bestandsnaam, versienummer)` van de nieuwste versie, of `(None, 0)` als er geen model gevonden wordt.

**Gedrag:**
- Scant alle bestanden in `folder_path`
- Filtert op bestandsnamen die beginnen met `model_type`
- Extraheert versienummer via reguliere expressie (`_v_([0-9]+\.[0-9]+)`)
- Geeft het bestand met het hoogste versienummer terug

---

### `DevelopWeatherModel.generate_new_model_name(latest_version, model_type)`

**Doel:** Berekent de bestandsnaam voor de volgende modelversie.

| Parameter | Type | Beschrijving |
|-----------|------|--------------|
| `latest_version` | float | Huidig hoogste versienummer (0 als er geen eerdere versie is) |
| `model_type` | str | Type model (bijv. `"xgboost"`) |

**Geeft terug:** `str` — nieuwe bestandsnaam, bijv. `"xgboost_v_1.1.joblib"`

**Gedrag:** Verhoogt `latest_version` met 0.1. Als er nog geen versie bestaat (versie 0), begint het bij 1.0.

---

### `WeatherPipeline.save_models(models, scaler, output_dir, station_nr)`

**Doel:** Slaat alle getrainde modellen en de scaler op naar schijf met automatische versienummering.

| Parameter | Type | Beschrijving |
|-----------|------|--------------|
| `models` | dict | `{model_name: trained_model}` — uitvoer van `TrainingManager.train_all()` |
| `scaler` | StandardScaler | De getrainde scaler (nodig voor logistieke regressie en SVM bij voorspellingen) |
| `output_dir` | str | Map waar de modellen opgeslagen worden |
| `station_nr` | int of str | Stationnummer, wordt toegevoegd aan de bestandsnaam (bijv. `275`) |

**Geeft terug:** `dict` — `{model_name: opgeslagen_bestandsnaam}`

**Stappen:**
1. Maakt `output_dir` aan als die nog niet bestaat
2. Verwerkt elk model én de scaler:
   - Zoekt de meest recente versie met `find_latest_model()`
   - Genereert nieuwe versienaam met `generate_new_model_name()`
   - Voegt het stationnummer toe als suffix: `{naam}_stn{station_nr}.joblib`
   - Slaat op met `joblib.dump()`
   - Logt de opslaglocatie

---

## Bestandsstructuur van opgeslagen modellen

```
models/
├── xgboost_v_1.0_stn275.joblib
├── random_forest_v_1.0_stn275.joblib
├── logistic_regression_v_1.0_stn275.joblib
├── catboost_v_1.0_stn275.joblib
└── scaler_v_1.0_stn275.joblib
```

De scaler wordt opgeslagen naast de modellen omdat hij bij voorspellingen opnieuw toegepast moet worden op dezelfde features die geschaald werden tijdens training (logistieke regressie en SVM).

---

## Gebruik van opgeslagen modellen

De opgeslagen `.joblib`-bestanden worden ingeladen door `model_result_pipeline/ensemble_model.py` via `joblib.load()`. Het versienummer in de bestandsnaam wordt gebruikt om te bepalen welke variabelenset het model verwacht (zie `model_variable_sets.json` en stap 8).

---

## Belangrijk: scaler koppeling

Bij voorspellingen moet de **exacte scaler** gebruikt worden die hoort bij de bijbehorende modelversie. De scaler wordt herkend aan zijn bestandsnaam (`scaler_v_X.X_stnYYY.joblib`) en het versienummer komt overeen met het model dat ermee getraind is. In `ensemble_model.py` wordt de scaler automatisch gekoppeld aan het bijbehorende logistieke regressiemodel op basis van het gedeelde versienummer.
