# Natuurbrandmodel — Veiligheidsregio Twente (VRT)

Machine learning pipeline voor het voorspellen van de kans op een natuurbrand per dag, gebaseerd op weerdata van KNMI-weerstations en weermodellen van OpenMeteo.

Ontwikkeld door Koen Gerrits (k.gerrits@vnog.nl) voor de Veiligheidsregio Twente.

---

## Werking

Het project bestaat uit drie afzonderlijke pipelines, bedoeld voor drie opeenvolgende fasen: analyse, training en voorspelling.

### 1. Analyse (`VRT_analyse/`)

Bevat twee analysescripts die zijn uitgevoerd op de VRT-trainingsdata. De gegenereerde grafieken staan in `VRT_analyse/output/`.

| Script | Doel |
|--------|------|
| `analyse.py` | Exploratieve analyse van brandmeldingen en weerdata (distributie, seizoenspatronen, correlaties) |
| `feature_selectie.py` | Rangschikking van invoervariabelen op voorspellende waarde |

### 2. Modellen trainen (`creating_model_pipeline/`)

Traint ML-modellen op historische dagelijkse weerdata gecombineerd met brandmeldingen. Het ensemble bestaat uit **80 modellen**: 20 variabelensets × 4 modeltypen (XGBoost, Random Forest, Logistic Regression, CatBoost). Elk model wordt individueel getraind per KNMI-weerstation.

Na training worden modellen geëvalueerd en opgeslagen als `.joblib`-bestanden. Gevalideerde modellen worden via de `validation_pipeline/` goedgekeurd en in `model_result_pipeline/gevalideerde modellen/` geplaatst.

### 3. Voorspellingen genereren (`model_result_pipeline/`)

Gebruikt de opgeslagen en gevalideerde VRT-modellen om voor de komende dagen een brandkansschatting te genereren. Haalt actuele weerdata op via de OpenMeteo API (6 weermodellen) en historische data via de KNMI API. Combineert alle modelvoorspellingen tot een ensemble met percentielbanden (p10 / p33 / mediaan / p66 / p90).

---

## Mappenstructuur

```
Natuurbrandmodel_VRT/
│
├── VRT_analyse/                       # Exploratieve analyse op VRT-data
│   ├── analyse.py
│   ├── feature_selectie.py
│   └── output/                        # Gegenereerde grafieken
│
├── creating_model_pipeline/           # Pipeline voor het trainen van modellen
│   ├── pipeline.py                    # Hoofdorchestrator
│   ├── develop_model.py               # Model-aanmaak en evaluatiemethoden
│   ├── trainers.py                    # Trainer-klassen per modeltype
│   ├── evaluators.py                  # Evaluator-klassen per modeltype
│   ├── sampler.py                     # Steekproefgewichten voor klasse-onevenwichtigheid
│   ├── hyperparameter_tuning.py       # Optionele GridSearchCV parameteroptimalisatie
│   ├── config.json                    # Instellingen: paden, features, hyperparameters
│   └── tuning_params.json             # Zoekruimte voor hyperparameter tuning
│
├── validation_pipeline/               # Validatie en beheer van modelversies
│   ├── validate.py                    # Valideert modellen en kopieert goedgekeurde versies
│   ├── config.json                    # Validatie-instellingen (drempelwaarden, paden)
│   ├── gevalideerde_modellen/         # Gevalideerde VRT-modellen (85 .joblib-bestanden)
│   └── model_performance_graphs/      # Evaluatiegrafieken per modelversie
│
├── model_result_pipeline/             # Pipeline voor het genereren van voorspellingen
│   ├── pipeline.py                    # Hoofdorchestrator
│   ├── ensemble_model.py              # Ensemble-voorspellingen
│   ├── weather_api.py                 # Weerdata ophalen en verwerken
│   ├── model_variable_sets.json       # Variabelensets per modelversie
│   └── gevalideerde modellen/         # Hier komen de modellen die actief gebruikt worden
│
├── explanations/                      # Gedetailleerde documentatie per stap
│   ├── 01_configuratie.md
│   ├── 02_data_voorbereiding.md
│   ├── 03_hyperparameter_tuning.md
│   ├── 04_model_training.md
│   ├── 05_model_evaluatie.md
│   ├── 06_model_opslaan.md
│   ├── 07_weer_data_ophalen.md
│   └── 08_voorspellingen_maken.md
│
├── requirements.txt
├── .gitignore
└── README.md
```

---

## Installatie

```bash
python -m venv .venv
.venv\Scripts\activate        # Windows
pip install -r requirements.txt
```

Maak daarnaast een `.env`-bestand aan in `model_result_pipeline/` met de benodigde API-sleutels (zie `explanations/07_weer_data_ophalen.md`).

---

## Gebruik

### Voorspellingen genereren (klaar voor gebruik)

De gevalideerde VRT-modellen staan al in `validation_pipeline/gevalideerde_modellen/`. Om voorspellingen te draaien moeten deze eerst gekopieerd worden naar `model_result_pipeline/gevalideerde modellen/`, waarna de pipeline gestart kan worden:

```bash
cd model_result_pipeline
python pipeline.py
```

### Nieuwe modellen trainen

1. Stel de gewenste invoervariabelen in via de `features`-sleutel in `creating_model_pipeline/config.json`
2. Controleer de paden (`data_path`, `output_dir`, `log_dir`) in `config.json`
3. Voer de pipeline uit:

```bash
cd creating_model_pipeline
python pipeline.py
```

4. Voeg de gebruikte variabelenset toe aan `model_result_pipeline/model_variable_sets.json` met het nieuwe versienummer
5. Herhaal stap 1–4 voor elke gewenste variabelenset

#### Optioneel: hyperparameters optimaliseren (vóór training)
```bash
cd creating_model_pipeline
python hyperparameter_tuning.py
```

### Modellen valideren

Na training worden nieuwe modellen gevalideerd via de validatiepipeline. Goedgekeurde modellen worden automatisch opgeslagen in `validation_pipeline/gevalideerde_modellen/`.

```bash
cd validation_pipeline
python validate.py
```

---

## Modellen

| Modeltype | Schaling vereist | Bijzonderheden |
|-----------|-----------------|----------------|
| XGBoost | Nee | `scale_pos_weight` voor klasse-onevenwichtigheid |
| Random Forest | Nee | Steekproefgewichten (brand = 2.0×) |
| Logistic Regression | Ja (StandardScaler) | Steekproefgewichten |
| CatBoost | Nee | STN als categorische feature |

Modellen worden individueel per KNMI-weerstation getraind. Weerpatronen en brandrisico's zijn sterk locatieafhankelijk — het samenvoegen van stationsdata leidde tot een significante daling in nauwkeurigheid.

---

## Ensemble

De voorspellingspipeline combineert meerdere modelversies (v3.1 t/m v5.0) met meerdere weerbronnen (6 OpenMeteo-weermodellen). Per dag worden de volgende statistieken berekend:

| Statistiek | Betekenis |
|------------|-----------|
| `min` / `max` | Uiterste modelschattingen |
| `p10` / `p90` | Brede onzekerheidsmarge |
| `p33` / `p66` | Smalle onzekerheidsmarge |
| `mediaan` | Centrale schatting |

---

## Databronnen

| Bron | Type | Gebruik |
|------|------|---------|
| Interne CSV | Historische weerdata + brandmeldingen | Training |
| KNMI API (`knmi-py`) | Historische dagelijkse weerdata | Voortschrijdende berekeningen |
| OpenMeteo API | Uurlijkse weervoorspellingen (3–10 dagen vooruit) | Invoer voorspellingspipeline |

---

## Documentatie

Zie de map `explanations/` voor een gedetailleerde uitleg van elke stap, inclusief alle functies met hun invoer en uitvoer.
