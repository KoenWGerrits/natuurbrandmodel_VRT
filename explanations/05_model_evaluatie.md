# Stap 5: Model evaluatie

## Doel

Na het trainen worden de modellen geëvalueerd op de testset. De evaluatie berekent prestatiemetrieken, genereert visualisaties en slaat de resultaten op naar schijf. Net als bij de training gebruikt het systeem het **Strategy-patroon**: elke modelsoort heeft zijn eigen `Evaluator`-klasse.

**Bronbestanden:** `creating_model_pipeline/evaluators.py`, `creating_model_pipeline/develop_model.py`

---

## Architectuur

```
EvaluationManager
    ├── XGBEvaluator        → dm.evaluate_model()
    ├── LogRegEvaluator     → dm.evaluate_model()
    ├── RFEvaluator         → dm.evaluate_model()
    ├── SVMEvaluator        → dm.evaluate_model()
    ├── LGBMEvaluator       → dm.evaluate_model()
    └── CatBoostEvaluator   → dm.evaluate_model()
```

---

## Klassen in `evaluators.py`

---

### `BaseEvaluator` (abstracte basisklasse)

**Constructor: `__init__(cfg, dm, model_name)`**

| Parameter | Type | Beschrijving |
|-----------|------|--------------|
| `cfg` | Config | Configuratieobject |
| `dm` | DevelopWeatherModel | Instantie met evaluatiemethoden |
| `model_name` | str | Identifier van het model (bijv. `"xgboost"`) |

**Abstracte methode: `get_eval_features(x_test_scaled, x_test, all_features, numeric_features, cat_features)`**

Bepaalt welke feature-set doorgegeven wordt aan het model voor evaluatie.

**Methode: `evaluate(model, x_test_scaled, x_test, y_test, station_data, all_features, numeric_features, cat_features, output_dir, saved_name)`**

Roept `get_eval_features()` aan en geeft het resultaat door aan `dm.evaluate_model()`.

---

### Concrete evaluator-klassen

| Klasse | Feature-invoer voor evaluatie |
|--------|-------------------------------|
| `XGBEvaluator` | `x_test[numeric_features]` (ongeschaald) |
| `LogRegEvaluator` | `x_test_scaled[numeric_features]` (geschaald) |
| `RFEvaluator` | `x_test[numeric_features]` (ongeschaald) |
| `SVMEvaluator` | `x_test_scaled[numeric_features]` (geschaald) |
| `LGBMEvaluator` | `x_test[numeric_features]` (ongeschaald) |
| `CatBoostEvaluator` | `x_test[all_features]` (inclusief STN) |

De feature-keuze spiegelt exact de keuze bij training (zie stap 4).

---

### `EvaluationManager`

**Constructor: `__init__(evaluators, saved_names={})`**

| Parameter | Type | Beschrijving |
|-----------|------|--------------|
| `evaluators` | lijst van BaseEvaluator | Alle evaluator-instanties |
| `saved_names` | dict | Mapping van `model_name` naar de opgeslagen bestandsnaam (voor output-naamgeving) |

**Methode: `evaluate_all(models, x_test_scaled, x_test, y_test, station_data, all_features, numeric_features, cat_features, output_dir)`**

| Parameter | Type | Beschrijving |
|-----------|------|--------------|
| `models` | dict | `{model_name: trained_model}` — uitvoer van `TrainingManager.train_all()` |
| `x_test_scaled` | DataFrame | Geschaalde testfeatures |
| `x_test` | DataFrame | Ongeschaalde testfeatures |
| `y_test` | Series | Werkelijke doelwaarden voor de testset |
| `station_data` | DataFrame | Volledige testset inclusief metadata (datum, station) |
| `all_features` | lijst | Alle feature-kolommen |
| `numeric_features` | lijst | Numerieke feature-kolommen |
| `cat_features` | lijst | Categorische feature-kolommen |
| `output_dir` | str | Map voor output-bestanden |

**Gedrag:** Evalueert elk getraind model. Een fout bij één model stopt de evaluatie van de overige niet.

---

## Functies in `develop_model.py`

---

### `DevelopWeatherModel.evaluate_model(model, x_test, station_data, y_test, model_type, output_dir=None, saved_name=None)`

**Doel:** Voert de volledige evaluatie uit voor één model: berekent metrics, genereert grafieken en slaat resultaten op.

| Parameter | Type | Beschrijving |
|-----------|------|--------------|
| `model` | gefit model | Het getrainde ML-model |
| `x_test` | DataFrame | Testfeatures (model-specifieke subset) |
| `station_data` | DataFrame | Volledige testset met alle metadata |
| `y_test` | Series | Werkelijke doelwaarden |
| `model_type` | str | Naam van het model (voor bestandsnamen en titels) |
| `output_dir` | str | Map voor opslaan van resultaten (optioneel) |
| `saved_name` | str | Naam van het opgeslagen modelbestand (voor koppeling in output) |

**Geeft terug:** Niets (neveneffecten: prints, grafieken, opgeslagen CSV)

**Stappen:**

#### 1. Kansschattingen genereren
- Modellen met `predict_proba()`: kans op klasse 1 (brand)
- Modellen zonder `predict_proba()` (bijv. ongeschaalde SVM): harde 0/1-voorspelling

#### 2. Drempelwaarde toepassen
Kansen ≥ 0.5 worden geclassificeerd als brand (1), anders geen brand (0).

#### 3. Prestatiemetrieken berekenen

| Metric | Beschrijving |
|--------|--------------|
| **AUC-ROC** | Oppervlakte onder de ROC-curve — drempelonafhankelijke maat voor scheidbaarheid (0.5 = willekeurig, 1.0 = perfect) |
| **F1-score** | Harmonisch gemiddelde van precisie en recall — hoofdmeting |
| **Precisie** | Van alle gevallen die als brand voorspeld zijn, hoeveel waren correct? |
| **Recall** | Van alle echte brandmeldingen, hoeveel zijn gevonden? |
| **Nauwkeurigheid** | Aandeel correct geclassificeerde gevallen (minder informatief bij onevenwichtige data) |

#### 4. Visualisaties genereren

**Verwarringsmatrix (heatmap)**
- 2×2 matrix van werkelijk vs. voorspeld
- Toont true positives, false positives, true negatives, false negatives

**Kansverdelingshistogram**
- Histogram van de voorspelde kansen
- Rood = gevallen waar brand daadwerkelijk optrad
- Blauw = gevallen zonder brand
- Laat zien hoe goed het model scheidt

**Kalibratiediagram (barplot)**
- X-as: kansbins (bijv. 0.0–0.1, 0.1–0.2, ...)
- Y-as: werkelijk percentage brandmeldingen in die bin
- Een goed gekalibreerd model toont een lineair patroon (30% kans → 30% echte branden)

**ROC-curve** *(opgeslagen als `{model}_roc_curve.png` in `output_dir`)*
- X-as: False Positive Rate (1 − specificiteit)
- Y-as: True Positive Rate (recall)
- De diagonaal stelt een willekeurig model voor; hoe verder de curve naar linksboven, hoe beter
- AUC-waarde staat in de legenda en in `model_performance.csv`
- Drempelonafhankelijk: laat zien hoe het model presteert over álle mogelijke drempelwaarden

#### 5. Prestatiemetrieken opslaan
Resultaten worden weggeschreven naar `output_dir/model_performance.csv`. Kolommen: `model_name`, `params`, `auc_score`, `f1_score`, `precision`, `recall`, `accuracy`.

#### 6. Per-station evaluatie
De evaluatie wordt ook per weerstation herhaald en uitgeprint naar de console. Dit maakt het mogelijk om te beoordelen of het model beter werkt voor bepaalde stations dan andere.

---

### `DevelopWeatherModel.plot_logreg(model, x_train_scaled, columns)`

**Doel:** Visualiseert het effect van elke feature op de modeluitvoer van logistieke regressie (partiële afhankelijkheidsplots).

| Parameter | Type | Beschrijving |
|-----------|------|--------------|
| `model` | LogisticRegression | Gefit logistieke regressie model |
| `x_train_scaled` | DataFrame | Geschaalde trainingsdata |
| `columns` | lijst | Namen van de gebruikte features |

**Geeft terug:** Niets (toont grafieken)

**Gedrag:** Voor elke feature wordt een apart plot gemaakt dat laat zien hoe de modelkans verandert als die feature varieert terwijl de andere features op hun gemiddelde staan.

---

## Interpretatie van de metrics

Bij wildfire-voorspelling is **recall** de belangrijkste metric: het is erger een brand te missen dan een vals alarm te geven. Een hoge recall betekent dat het model weinig echte branden mist, ook al zijn er soms overbodige waarschuwingen.

F1 is de balans tussen precisie en recall en is de primaire scorecriterium bij hyperparameter tuning.
