# Stap 4: Model training

## Doel

In deze stap worden de ML-modellen daadwerkelijk getraind op de voorbereide trainingsdata. Het systeem gebruikt het **Strategy-patroon**: elke modelsoort heeft zijn eigen `Trainer`-klasse met dezelfde interface. Een `TrainingManager` coördineert het trainen van alle actieve modellen.

**Bronbestanden:** `creating_model_pipeline/trainers.py`, `creating_model_pipeline/develop_model.py`

---

## Architectuur

```
TrainingManager
    ├── XGBTrainer          → DevelopWeatherModel.create_xgb_model()
    ├── LogRegTrainer       → DevelopWeatherModel.create_logreg_model()
    ├── RFTrainer           → DevelopWeatherModel.create_random_forest_model()
    ├── SVMTrainer          → DevelopWeatherModel.create_svm_model()
    ├── LGBMTrainer         → DevelopWeatherModel.create_lgbm_model()
    └── CatBoostTrainer     → DevelopWeatherModel.create_catboost_model()
```

---

## Klassen in `trainers.py`

---

### `BaseTrainer` (abstracte basisklasse)

**Doel:** Gedeelde interface voor alle trainers.

**Constructor: `__init__(cfg, dm, model_name)`**

| Parameter | Type | Beschrijving |
|-----------|------|--------------|
| `cfg` | Config | Configuratieobject (geladen uit `config.json`) |
| `dm` | DevelopWeatherModel | Instantie met alle model-aanmaakmethoden |
| `model_name` | str | Identifier van het model (bijv. `"xgboost"`) |

**Abstracte methode: `train(x_train_scaled, x_train, y_train, w_train, cat_features, numeric_features, all_features, pos_weight=None)`**

Elke concrete subklasse implementeert deze methode met modelspecifieke logica.

---

### Concrete trainer-klassen

Elke klasse erft van `BaseTrainer` en implementeert `train()`. Het enige verschil tussen de klassen is welke feature-set en welke methode van `DevelopWeatherModel` ze aanroepen.

| Klasse | Feature-invoer | Schaling vereist | Aanroep |
|--------|---------------|-----------------|---------|
| `XGBTrainer` | `x_train[numeric_features]` | Nee | `dm.create_xgb_model()` |
| `LogRegTrainer` | `x_train_scaled[numeric_features]` | **Ja** | `dm.create_logreg_model()` |
| `RFTrainer` | `x_train[numeric_features]` | Nee | `dm.create_random_forest_model()` |
| `SVMTrainer` | `x_train_scaled[numeric_features]` | **Ja** | `dm.create_svm_model()` |
| `LGBMTrainer` | `x_train[numeric_features]` | Nee | `dm.create_lgbm_model()` |
| `CatBoostTrainer` | `x_train[all_features]` | Nee | `dm.create_catboost_model()` |

**Toelichting schaling:** Logistieke regressie en SVM zijn gevoelig voor de schaal van features (een feature met grote waarden domineert anders de berekening). Beslisboommodellen zijn hier niet gevoelig voor.

**Toelichting CatBoost:** CatBoost krijgt `all_features` inclusief de kolom `STN` (stationnummer). CatBoost kan categorische kenmerken intern verwerken via de `cat_features`-parameter.

---

### `TrainingManager`

**Doel:** Coördineert het trainen van alle actieve modellen.

**Constructor: `__init__(trainers)`**

| Parameter | Type | Beschrijving |
|-----------|------|--------------|
| `trainers` | lijst van BaseTrainer | Alle trainer-instanties die uitgevoerd moeten worden |

**Methode: `train_all(x_train_scaled, x_train, y_train, w_train, cat_features, numeric_features, all_features, pos_weight=None)`**

| Parameter | Type | Beschrijving |
|-----------|------|--------------|
| `x_train_scaled` | DataFrame | Geschaalde trainingsfeatures |
| `x_train` | DataFrame | Ongeschaalde trainingsfeatures |
| `y_train` | Series | Trainingsdoelwaarden |
| `w_train` | Series | Steekproefgewichten |
| `cat_features` | lijst | Categorische feature-kolommen (`["STN"]`) |
| `numeric_features` | lijst | Numerieke feature-kolommen |
| `all_features` | lijst | Alle feature-kolommen (numeriek + categorisch) |
| `pos_weight` | float | Verhouding negatieve/positieve klassen (voor XGBoost) |

**Geeft terug:** `dict` — `{model_name: trained_model_object}`

**Gedrag:** Elk model wordt in een try-except blok getraind zodat een fout bij één model de overige modellen niet stopt.

---

## Functies in `develop_model.py`

---

### `DevelopWeatherModel.create_xgb_model(x_train, y_train, parameters, weights)`

**Doel:** Traint een XGBoost-classifier voor binaire classificatie.

| Parameter | Type | Beschrijving |
|-----------|------|--------------|
| `x_train` | DataFrame | Trainingsfeatures (ongeschaald, numeriek) |
| `y_train` | Series | Doelwaarden (0 of 1) |
| `parameters` | dict | Hyperparameters (learning_rate, max_depth, n_estimators, scale_pos_weight) |
| `weights` | Series | Steekproefgewichten per rij |

**Geeft terug:** Gefit `XGBClassifier`-object

---

### `DevelopWeatherModel.create_logreg_model(x_train, y_train, parameters, weights)`

**Doel:** Traint een logistieke regressie-classifier.

| Parameter | Type | Beschrijving |
|-----------|------|--------------|
| `x_train` | DataFrame | Geschaalde trainingsfeatures |
| `y_train` | Series | Doelwaarden |
| `parameters` | dict | Hyperparameters (C, penalty, solver) |
| `weights` | Series | Steekproefgewichten |

**Geeft terug:** Gefit `LogisticRegression`-object

---

### `DevelopWeatherModel.create_random_forest_model(x_train, y_train, parameters, weights)`

**Doel:** Traint een Random Forest-classifier.

| Parameter | Type | Beschrijving |
|-----------|------|--------------|
| `x_train` | DataFrame | Ongeschaalde trainingsfeatures |
| `y_train` | Series | Doelwaarden |
| `parameters` | dict | Hyperparameters (max_depth, n_estimators, class_weight) |
| `weights` | Series | Steekproefgewichten |

**Geeft terug:** Gefit `RandomForestClassifier`-object

---

### `DevelopWeatherModel.create_svm_model(x_train, y_train, parameters, w_train)`

**Doel:** Traint een Support Vector Machine-classifier.

| Parameter | Type | Beschrijving |
|-----------|------|--------------|
| `x_train` | DataFrame | Geschaalde trainingsfeatures |
| `y_train` | Series | Doelwaarden |
| `parameters` | dict | Hyperparameters voor SVC |
| `w_train` | Series | Steekproefgewichten |

**Geeft terug:** Gefit `SVC`-object met `probability=True` (nodig voor kansschattingen)

---

### `DevelopWeatherModel.create_lgbm_model(x_train, y_train, parameters, w_train)`

**Doel:** Traint een LightGBM-classifier.

| Parameter | Type | Beschrijving |
|-----------|------|--------------|
| `x_train` | DataFrame | Ongeschaalde trainingsfeatures |
| `y_train` | Series | Doelwaarden |
| `parameters` | dict | Hyperparameters (learning_rate, n_estimators, num_leaves) |
| `w_train` | Series | Steekproefgewichten |

**Geeft terug:** Gefit `LGBMClassifier`-object

---

### `DevelopWeatherModel.create_catboost_model(x_train, y_train, parameters, cat_features, w_train)`

**Doel:** Traint een CatBoost-classifier met ondersteuning voor categorische kenmerken.

| Parameter | Type | Beschrijving |
|-----------|------|--------------|
| `x_train` | DataFrame | Alle features inclusief categorische (STN) |
| `y_train` | Series | Doelwaarden |
| `parameters` | dict | Hyperparameters (learning_rate, max_depth, iterations) |
| `cat_features` | lijst | Indices of namen van categorische kolommen |
| `w_train` | Series | Steekproefgewichten |

**Geeft terug:** Gefit `CatBoostClassifier`-object

**Bijzonderheden:**
- Gebruikte verliesfunctie: `Logloss`
- Evaluatiemetric: `F1`
- CatBoost verwerkt categorische features intern zonder one-hot encoding nodig te hebben

---

### `DevelopWeatherModel.hyperparameter_tuning(x_train, y_train, parameters, model_estimator)`

**Doel:** Voert een GridSearchCV-zoektocht uit voor het opgegeven model. (Gebruikt door `hyperparameter_tuning.py`, niet door de standaard trainings-pipeline.)

| Parameter | Type | Beschrijving |
|-----------|------|--------------|
| `x_train` | DataFrame | Trainingsfeatures |
| `y_train` | Series | Doelwaarden |
| `parameters` | dict | Zoekruimte: `{parameternaam: [waarde1, waarde2, ...]}` |
| `model_estimator` | estimator | Het scikit-learn-compatibele model-object |

**Geeft terug:** Het beste getrainde model na kruisvalidatie

**Instellingen:** F1-scoring, 10-voudige kruisvalidatie, 10 parallelle taken

---

## Welk model kiezen?

| Model | Sterk in | Vereist schaling |
|-------|---------|-----------------|
| XGBoost | Tabellaire data, goede standaardprestaties | Nee |
| Random Forest | Robuust, weinig overfitting | Nee |
| Logistic Regression | Interpreteerbaar, snel | Ja |
| SVM | Kleine datasets met duidelijke scheiding | Ja |
| LightGBM | Snelle training, grote datasets | Nee |
| CatBoost | Categorische kenmerken, weinig fine-tuning nodig | Nee |
