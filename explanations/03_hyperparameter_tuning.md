# Stap 3: Hyperparameter tuning

## Doel

Hyperparameter tuning is een optionele stap die uitgevoerd wordt vóór het trainen van de definitieve modellen. Het doel is om automatisch de beste instellingen te vinden voor elk model via een uitputtende zoektocht (GridSearchCV). De gevonden parameters worden teruggezet in `config.json` zodat ze gebruikt worden bij de daadwerkelijke training.

**Bronbestand:** `creating_model_pipeline/hyperparameter_tuning.py`

**Wanneer uitvoeren:** Niet bij elke modeltraining. Voer dit uit wanneer je vermoedt dat de huidige hyperparameters suboptimaal zijn, of wanneer er nieuwe trainingsdata beschikbaar is.

---

## Invoerbestanden

| Bestand | Beschrijving |
|---------|--------------|
| `tuning_params.json` | Zoekruimte per model: welke waarden geprobeerd moeten worden |
| `config.json` (kopie) | Pipelineconfiguratie; wordt bijgewerkt met de gevonden beste parameters |

---

## Functies

---

### `setup_logging(log_dir)`

**Doel:** Maakt de logmap aan en configureert logging naar zowel het scherm als een roterend logbestand.

| Parameter | Type | Beschrijving |
|-----------|------|--------------|
| `log_dir` | str | Pad naar de map waar het logbestand opgeslagen wordt |

**Geeft terug:** Niets

**Gedrag:**
- Maakt `log_dir` aan als die nog niet bestaat
- Schrijft logs naar `hyperparameter_tuning.log` met een maximale grootte van 2 MB (5 back-ups)
- Schrijft gelijktijdig naar de console (stdout)

---

### `to_jsonable(obj)`

**Doel:** Converteert numpy-datatypes naar standaard Python-types zodat de resultaten als JSON opgeslagen kunnen worden.

| Parameter | Type | Beschrijving |
|-----------|------|--------------|
| `obj` | any | Willekeurig object dat mogelijk numpy-types bevat |

**Geeft terug:** Hetzelfde object maar met numpy-types omgezet naar Python-types (int, float, list, dict)

**Gedrag:** Werkt recursief voor dicts en lijsten.

---

### `run_tuning(tuning_cfg_path, pipeline_cfg_path)`

**Doel:** Hoofdfunctie die de volledige hyperparameter-zoektocht uitvoert voor alle actieve modellen.

| Parameter | Type | Beschrijving |
|-----------|------|--------------|
| `tuning_cfg_path` | str | Pad naar `tuning_params.json` |
| `pipeline_cfg_path` | str | Pad naar de config-kopie die bijgewerkt wordt met de gevonden parameters |

**Geeft terug:** Niets (slaat resultaten op naar schijf en updatet de config)

**Stappen in detail:**

#### 1. Configuraties inladen
Beide JSON-bestanden worden ingeladen. De tuning-config bevat per model een `param_grid` met te testen waarden.

#### 2. Logging instellen

#### 3. Data inladen en opschonen
- CSV inladen via het pad uit de pipeline-config
- NaN-waarden verwijderen

#### 4. Steekproefgewichten en features
- Steekproefgewichten berekenen (brand=2.0, geen brand=1.0)
- `STN` toegevoegd als categorisch kenmerk
- Numerieke features gescheiden van categorische

#### 5. Train/test-splitsing
- Stratificeerde splitsing (80/20) op de doelkolom

#### 6. Schaling
- `StandardScaler` gefit op de trainingsset
- Voor CatBoost: geschaalde numerieke features samengevoegd met de STN-kolom

#### 7. GridSearchCV per model
Voor elk model dat actief is (`run_models[model] == true`):

- **Overgeslagen:** LightGBM en onbekende modelnamen
- **Scoringsfunctie:** Recall (het is belangrijker om een brand niet te missen dan een vals alarm te vermijden)
- **Kruisvalidatie:** 5-voudig gestratificeerde k-fold (`StratifiedKFold`)
- **Parallellisatie:** Alle beschikbare CPU-cores (`n_jobs=-1`)

Speciale gevallen:
- `LogisticRegression`: gebruikt altijd geschaalde features
- `XGBoost`: `scale_pos_weight` wordt berekend en meegegeven
- `CatBoost`: `cat_features` parameter wordt doorgegeven voor de STN-kolom

#### 8. Resultaten opslaan
Per model worden opgeslagen:
- Beste parameters als JSON
- Volledige CV-resultaten als CSV

#### 9. Pipeline-config bijwerken
De beste gevonden parameters worden teruggeschreven naar `pipeline_cfg_path` zodat `pipeline.py` ze direct kan gebruiken.

---

## Uitvoer

| Bestand | Beschrijving |
|---------|--------------|
| `{output_dir}/{model}_best_params.json` | Beste hyperparameters voor dit model |
| `{output_dir}/{model}_cv_results.csv` | Volledige GridSearch-resultaten (alle combinaties en scores) |
| `{pipeline_cfg_path}` (bijgewerkt) | Config met de beste parameters ingevuld |

---

## Verschil met de trainings-pipeline

| Aspect | Tuning (`hyperparameter_tuning.py`) | Training (`pipeline.py`) |
|--------|-------------------------------------|--------------------------|
| Doel | Beste parameters vinden | Model trainen met bekende parameters |
| Scoringsfunctie | Recall | F1 (via `DevelopWeatherModel.hyperparameter_tuning`) |
| CV-vouwen | 5 | 10 |
| Uitvoer | Bijgewerkte config + CSV | Opgeslagen modellen + evaluatiegrafieken |
| Wanneer | Incidenteel | Bij elke nieuwe modelversie |
