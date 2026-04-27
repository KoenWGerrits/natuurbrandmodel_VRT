# Stap 1: Configuratie

## Doel

De configuratiebestanden bepalen alle instellingen voor de pipeline: welke data gebruikt wordt, welke modellen getraind worden, welke hyperparameters gebruikt worden, en waar output opgeslagen wordt. Door alle instellingen in JSON-bestanden te plaatsen, hoeft de broncode niet aangepast te worden bij het wijzigen van instellingen.

---

## Hoe de ensemble gebouwd wordt

Het ensemble in `model_result_pipeline` bestaat uit meerdere modellen per variabelenset × 4 actieve modeltypen (XGBoost, Random Forest, Logistic Regression, CatBoost). Er zijn **40 variabelensets** gedefinieerd (sets 1.1 t/m 5.0), waarvan sets 3.1–5.0 windvrij zijn (geen wind_gem/wind_max/wind_min — deze variabelen scoren laag op Mutual Information).

### Workflow A: handmatig trainen via `creating_model_pipeline/`

1. Stel de `features`-lijst in `config.json` in op één set van 5 variabelen
2. Voer `pipeline.py` uit → traint 4 modellen en slaat ze op als versie X.Y
3. Pas de `features`-lijst aan naar een andere set van 5 variabelen
4. Voer `pipeline.py` opnieuw uit → traint 4 nieuwe modellen als versie X.(Y+1)
5. Herhaal voor alle gewenste variabelensets

### Workflow B: geautomatiseerde validatie via `validation_pipeline/`

De `validation_pipeline/` automatiseert dit proces voor sets 3.1 t/m 5.0:

1. `validate.py` doorloopt alle windvrije sets één voor één
2. Per set worden alle actieve modellen getraind
3. De 4 evaluatiegrafieken worden interactief getoond (matplotlib-vensters)
4. De gebruiker keurt elk modeltype goed of af via een terminal-prompt
5. Goedgekeurde modellen worden opgeslagen in `validation_pipeline/gevalideerde_modellen/`
   - Naamgeving: `{model}_v_{set_id}_{station_nr}.joblib` (bijv. `xgboost_v_3.1_290.joblib`)
   - Scaler: `Scaler_v_{set_id}_{station_nr}.joblib`
6. Grafieken van goedgekeurde modellen worden opgeslagen in `validation_pipeline/model_performance_graphs/`

De `gevalideerde_modellen/` map kan direct gebruikt worden als `model_folder` in `model_result_pipeline/` — het versienummer in de bestandsnaam koppelt automatisch aan `model_variable_sets.json`.

De `features`-sleutel in `config.json` bepaalt dus **één handmatige trainingsrun**. De huidige waarde is de laatste set waarmee handmatig getraind is.

Welke variabelen bij welke modelversie horen, wordt bijgehouden in `model_result_pipeline/model_variable_sets.json`.

---

## `creating_model_pipeline/config.json`

Dit is het hoofdconfiguratiebestand voor de trainings-pipeline. Het wordt ingelezen door `pipeline.py` en `hyperparameter_tuning.py`.

### Sectie: paden

| Sleutel | Type | Beschrijving |
|---------|------|--------------|
| `data_path` | string | Pad naar de invoer-CSV met historische weerdata en brandmeldingen |
| `output_dir` | string | Map waar getrainde modellen (.joblib) worden opgeslagen |
| `log_dir` | string | Map waar logbestanden worden opgeslagen |

### Sectie: doelvariabele en features

| Sleutel | Type | Beschrijving |
|---------|------|--------------|
| `target` | string | Naam van de doelkolom in de data (`"brand"` — 1 = brand, 0 = geen brand) |
| `station_nr` | int | KNMI-stationnummer waarop gefilterd wordt tijdens training (bijv. `275`) — pas dit aan om een model voor een ander station te trainen |
| `features` | lijst van strings | Numerieke invoerkenmerken voor **deze trainingsrun** — handmatig aanpassen per run om een andere variabelenset te trainen |
| `class_weights` | object | Gewichten per klasse om onevenwichtigheid te compenseren (`brand: 2.0`, `no_brand: 1.0`) |

**Gebruikte features:**

| Feature | Beschrijving |
|---------|--------------|
| `temp_gem_som_3` | Voortschrijdend totaal van de gemiddelde temperatuur over 3 dagen |
| `vocht_gem_som_3` | Voortschrijdend totaal van de gemiddelde luchtvochtigheid over 3 dagen |
| `wind_gem` | Gemiddelde windsnelheid |
| `neerslag_som_3` | Voortschrijdend totaal van de neerslag over 3 dagen |
| `HDWI_gust` | Haines Drought-Wind Index op basis van windstoten (droogte-windrisico) |

### Sectie: data-opsplitsing

| Sleutel | Type | Beschrijving |
|---------|------|--------------|
| `test_size` | float | Aandeel van de data dat als testset gebruikt wordt (0.2 = 20%) |
| `random_state` | int | Willekeurige seed voor reproduceerbaarheid (42) |

### Sectie: modellen

| Sleutel | Type | Beschrijving |
|---------|------|--------------|
| `run_models` | object | Welke modellen actief getraind worden (`true`/`false` per model) |

**Beschikbare modellen:**

| Model | Standaard actief |
|-------|-----------------|
| `xgboost` | true |
| `random_forest` | true |
| `svm` | false |
| `lightgbm` | false |
| `logistic_regression` | true |
| `catboost` | true |

### Sectie: hyperparameters per model

Elk model heeft een eigen subsectie met hyperparameters die direct doorgegeven worden aan de scikit-learn / framework API.

**XGBoost:**
- `learning_rate`: Stapgrootte bij gradient boosting (0.05)
- `max_depth`: Maximale diepte van beslisbomen (3)
- `n_estimators`: Aantal boosting-rondes (400)

**Random Forest:**
- `max_depth`: Maximale diepte van bomen (10)
- `n_estimators`: Aantal bomen (300)
- `class_weight`: Gewichtsstrategie (`"balanced"`)

**Logistic Regression:**
- `C`: Regularisatiesterkte (0.1 — sterkere regularisatie)
- `penalty`: Type regularisatie (`"l1"`)
- `solver`: Optimalisatie-algoritme (`"liblinear"`)

**LightGBM:**
- `learning_rate`: Stapgrootte (0.05)
- `n_estimators`: Aantal boosting-rondes (300)
- `num_leaves`: Maximaal aantal bladeren per boom (31)

**CatBoost:**
- `learning_rate`: Stapgrootte (0.05)
- `max_depth`: Maximale diepte (8)
- `iterations`: Aantal boosting-rondes (200)

---

## `model_result_pipeline/model_variable_sets.json`

Dit bestand bepaalt welke weerkenmerken elke modelversie als invoer verwacht. Het wordt ingelezen door `ensemble_model.py`.

### Structuur

Een lijst van objecten, elk met:

| Veld | Type | Beschrijving |
|------|------|--------------|
| `set_id` | float | Versienummer van het model (bijv. `1.1`, `2.0`) |
| `variables` | lijst van strings | Exacte kolomnamen die dit model verwacht als invoer |

### Beschikbare variabelen (afhankelijk per versie)

| Variabele | Beschrijving |
|-----------|--------------|
| `temp_gem` | Dagelijkse gemiddelde temperatuur |
| `temp_min` / `temp_max` | Dagelijkse minimale / maximale temperatuur |
| `temp_gem_som_3` / `_som_7` | Voortschrijdend totaal gemiddelde temperatuur over 3 of 7 dagen |
| `vocht_gem` | Dagelijkse gemiddelde luchtvochtigheid |
| `vocht_min` / `vocht_max` | Dagelijkse minimale / maximale luchtvochtigheid |
| `vocht_gem_som_3` / `_som_7` | Voortschrijdend totaal gemiddelde vochtigheid over 3 of 7 dagen |
| `wind_gem` | Gemiddelde windsnelheid |
| `wind_min` / `wind_max` | Minimale / maximale windsnelheid |
| `neerslag_som` | Dagelijkse neerslag |
| `neerslag_som_3` / `_som_7` | Voortschrijdend totaal neerslag over 3 of 7 dagen |
| `HDWI` | Haines Drought-Wind Index (VPD × windsnelheid) |
| `HDWI_gust` | Haines Drought-Wind Index op basis van windstoten |

Elke set bevat precies **5 variabelen**. Er zijn sets gedefinieerd voor versies 1.1 t/m 5.0 (in totaal 40 sets). Sets 3.1 t/m 5.0 zijn windvrij (20 sets) en worden gevalideerd via `validation_pipeline/validate.py`.

---

## Relatie tussen configuratiebestanden en bronbestanden

| Configuratiebestand | Ingelezen door |
|--------------------|----------------|
| `creating_model_pipeline/config.json` | `pipeline.py`, `hyperparameter_tuning.py` |
| `model_result_pipeline/model_variable_sets.json` | `ensemble_model.py` via `pipeline.py` |
