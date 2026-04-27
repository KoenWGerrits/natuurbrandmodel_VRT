# Stap 2: Data voorbereiding

## Doel

Voordat modellen getraind kunnen worden, moet de ruwe data opgeschoond, gesplitst en geschaald worden. Deze stap transformeert de invoer-CSV naar train- en testsets die door de modellen gebruikt kunnen worden.

**Bronbestanden:** `creating_model_pipeline/develop_model.py`, `creating_model_pipeline/pipeline.py`

---

## Datadictionary: `data/weather_df.csv`

De trainingsdata is al volledig feature-engineered — rolling sums, HDWI en lag-features zijn al aanwezig in de CSV en hoeven niet opnieuw berekend te worden tijdens training.

| Kolom | Type | Beschrijving |
|-------|------|--------------|
| *(index)* | int | Naamloze rij-index |
| `date` | datetime (tz-aware) | Datum van de meting (`2024-08-23 00:00:00+02:00`) |
| `STN` | int | KNMI-stationnummer (bijv. 275) |
| `temp_gem` | float | Dagelijkse gemiddelde temperatuur (°C) |
| `temp_max` | float | Dagelijkse maximale temperatuur (°C) |
| `temp_min` | float | Dagelijkse minimale temperatuur (°C) |
| `vocht_gem` | float | Dagelijkse gemiddelde luchtvochtigheid (%) |
| `vocht_max` | float | Dagelijkse maximale luchtvochtigheid (%) |
| `vocht_min` | float | Dagelijkse minimale luchtvochtigheid (%) |
| `neerslag_som` | float | Dagelijkse neerslag (mm) |
| `neerslag_max` | float | Maximale neerslag per uur op die dag (mm) |
| `wind_gem` | float | Dagelijkse gemiddelde windsnelheid |
| `wind_max` | float | Dagelijkse maximale windstoot |
| `wind_min` | float | Dagelijkse minimale windsnelheid |
| `brand` | int (0/1) | **Doelvariabele:** was er een brand op die dag nabij dit station? |
| `sum_brand` | int | Totaal aantal branden op die dag (niet binair — meerdere branden per dag mogelijk) |
| `Saturated Vapor Pressure (Es)` | float | Verzadigingsdampdruk (Magnus-formule) |
| `Vapor Pressure (E)` | float | Werkelijke dampdruk |
| `VPD` | float | Dampdrukdeficit (`Es - E`) |
| `HDWI` | float | Hot-dry-Windy Index (`VPD × wind_gem`) |
| `HDWI_gust` | float | Hot-dry-Windy Index op basis van windstoten (`VPD × wind_max`) |
| `temp_gem_som_3` | float | Voortschrijdend totaal gemiddelde temperatuur (3 dagen) |
| `temp_gem_som_7` | float | Voortschrijdend totaal gemiddelde temperatuur (7 dagen) |
| `vocht_gem_som_3` | float | Voortschrijdend totaal gemiddelde luchtvochtigheid (3 dagen) |
| `vocht_gem_som_7` | float | Voortschrijdend totaal gemiddelde luchtvochtigheid (7 dagen) |
| `neerslag_som_3` | float | Voortschrijdend totaal neerslag (3 dagen) |
| `neerslag_som_7` | float | Voortschrijdend totaal neerslag (7 dagen) |
| `brand_lag_1` | int (0/1) | Was er een brand 1 dag eerder? |
| `brand_lag_2` | int (0/1) | Was er een brand 2 dagen eerder? |
| `brand_lag_3` | int (0/1) | Was er een brand 3 dagen eerder? |
| `sum_brand_7` | int | Totaal aantal branden in de afgelopen 7 dagen |
| `strat_key` | str | Stratificatiesleutel: `"{STN}_{brand}"` (bijv. `"275_0"`, `"275_1"`) |

### Toelichting op sleutelkolommen

**`brand` vs `sum_brand`:** `brand` is binair (was er een brand, ja/nee). `sum_brand` telt het werkelijke aantal branden op die dag — meerdere branden per dag zijn mogelijk. De pipeline gebruikt `sum_brand` als basis voor steekproefgewichten, zodat dagen met meer branden zwaarder wegen.

**`strat_key`:** Combineert het stationnummer en de brandklasse. Dit maakt correcte gestratificeerde splitsing mogelijk als de data meerdere stations bevat — anders zou een zeldzame klasse bij één station volledig in de train- of testset kunnen eindigen.

**Lag-features:** Geven de modellen temporele context. Branden hebben een verhoogde kans op herhaling (droogte duurt voort). Let op: bij het gebruik van de pipeline voor voorspellingen zijn deze lag-features **niet beschikbaar** — ze worden alleen gebruikt tijdens training.

---

## Volgorde van bewerkingen

```
CSV inladen
    ↓
NaN-waarden verwijderen
    ↓
Filteren op weerstation
    ↓
Feature-sets definiëren
    ↓
Train/test-splitsing (80/20, gestratificeerd op y)
    ↓
Steekproefgewichten berekenen (sum_brand × brand_weight factor)
    ↓
scale_pos_weight berekenen
    ↓
Numerieke features standaardiseren (StandardScaler)
```

---

## Functies

---

### `DevelopWeatherModel.load_data(data_path)`

**Bestand:** `develop_model.py`

**Doel:** Laadt de invoer-CSV als een pandas DataFrame.

| Parameter | Type | Beschrijving |
|-----------|------|--------------|
| `data_path` | str | Volledig pad naar het CSV-bestand met weerdata en brandmeldingen |

**Geeft terug:** `pd.DataFrame` — de volledige dataset

**Gedrag:** Gebruikt `pd.read_csv()` zonder extra opties. De CSV wordt verwacht als dagelijkse rijen met weerkenmerken en een `brand`-kolom (0 of 1).

---

### `WeatherPipeline.prepare_data(df)`

**Bestand:** `pipeline.py`

**Doel:** Voert de volledige data-voorbereidingspijplijn uit: opschonen, splitsen, wegen en schalen.

| Parameter | Type | Beschrijving |
|-----------|------|--------------|
| `df` | pd.DataFrame | Ruwe dataset zoals ingeladen door `load_data()` |

**Geeft terug:** `dict` met de volgende sleutels:

| Sleutel | Type | Beschrijving |
|---------|------|--------------|
| `x_train` | DataFrame | Trainingsfeatures (ongeschaald) |
| `x_test` | DataFrame | Testfeatures (ongeschaald) |
| `y_train` | Series | Trainingsdoelwaarden (0 of 1) |
| `y_test` | Series | Testdoelwaarden (0 of 1) |
| `w_train` | Series | Steekproefgewichten voor de trainingsrijen |
| `x_train_scaled` | DataFrame | Trainingsfeatures na StandardScaler |
| `x_test_scaled` | DataFrame | Testfeatures na dezelfde StandardScaler |
| `all_features` | lijst | Alle feature-kolommen inclusief `STN` |
| `numeric_features` | lijst | Alleen numerieke feature-kolommen (zonder `STN`) |
| `cat_features` | lijst | Alleen categorische feature-kolommen (`["STN"]`) |
| `pos_weight` | float | Verhouding negatieve/positieve klassen voor XGBoost |
| `station_data` | DataFrame | Volledige testset inclusief metadata (voor per-station evaluatie) |

**Stappen in detail:**

#### 1. NaN-waarden verwijderen
```python
df = df.dropna()
```
Rijen met ontbrekende waarden worden volledig verwijderd.

#### 2. Filteren op weerstation
Alleen rijen met `STN == station_nr` worden meegenomen, waarbij `station_nr` uit `config.json` komt (standaard `275`). **Modellen worden individueel per weerstation getraind.** Het combineren van data van meerdere stations bleek de modelnauwkeurigheid significant te verlagen, omdat weerpatronen en brandrisico's sterk locatieafhankelijk zijn. Voor elk nieuw station hoeft alleen `station_nr` in `config.json` aangepast te worden.

#### 3. Feature-sets definiëren
- `ALL_FEATURES` = de features uit `config.json` + `["STN"]`
- `NUMERIC_FEATURES` = alleen de features uit `config.json`
- `CAT_FEATURES` = `["STN"]`

#### 4. Train/test-splitsing
Met `train_test_split()` van scikit-learn:
- 80% training, 20% test (`test_size = 0.2`)
- Gestratificeerd op `y` (de binaire `brand`-kolom) — garandeert dat de verhouding brand/geen-brand gelijk blijft in train- én testset
- Vaste seed (`random_state = 42`) voor reproduceerbaarheid
- `x_test` en `y_test` behouden dezelfde originele index zodat indexgebaseerde operaties tijdens evaluatie correct werken

#### 5. Steekproefgewichten berekenen
Na de splitsing worden de gewichten berekend op basis van de trainingsrijen:

```python
sum_brand = df.loc[x_train.index, "sum_brand"].replace(0, 1)
brand_flag = df.loc[x_train.index, "brand"]
w_train = sum_brand * brand_flag.apply(
    lambda x: brand_weight if x == 1 else non_brand_weight
)
```

Dit levert:
- Dag zonder brand (`sum_brand=0`): `1 × non_brand_weight` (standaard 1.0)
- Dag met 1 brand (`sum_brand=1`): `1 × brand_weight` (standaard 2.0)
- Dag met 2 branden (`sum_brand=2`): `2 × brand_weight` = 4.0

Hierdoor wegen branddagen zwaarder dan niet-branddagen, en dagen met meer branden zwaarder dan dagen met slechts één brand.

#### 6. `scale_pos_weight` berekenen
```python
pos_weight = count(brand==0) / count(brand==1)
```
Dit wordt door XGBoost gebruikt om klasse-onevenwichtigheid intern te corrigeren.

#### 7. Schalen met StandardScaler
Alleen numerieke features worden geschaald:
- `StandardScaler` wordt gefit op de trainingsset
- Dezelfde scaler wordt toegepast op de testset (geen data-lekkage)
- De scaler wordt ook opgeslagen als model-artifact (voor gebruik bij voorspellingen)

**Opmerking:** Modellen op basis van beslisbomen (XGBoost, Random Forest, LightGBM, CatBoost) gebruiken de ongeschaalde data. Modellen die gevoelig zijn voor schaal (Logistic Regression, SVM) gebruiken de geschaalde versie.

---

## Waarom steekproefgewichten?

Brandmeldingen zijn zeldzame gebeurtenissen. Zonder correctie leren modellen voornamelijk "geen brand" te voorspellen, wat een hoge nauwkeurigheid geeft maar nutteloos is. Door brandmeldingen zwaarder te wegen (factor 2), worden de modellen gedwongen hier meer aandacht aan te besteden.
