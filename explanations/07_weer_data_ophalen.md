# Stap 7: Weerdata ophalen en voorbereiden

## Doel

Voordat voorspellingen gemaakt kunnen worden, moeten actuele weergegevens opgehaald worden. De pipeline combineert drie databronnen:
1. **Historische data** van KNMI (afgelopen ~21 dagen) voor het berekenen van voortschrijdende gemiddelden
2. **DB-fill** vanuit PostgreSQL (Deelen Airport, 10-minuten metingen) voor de 1-2 dagen die KNMI nog niet heeft
3. **Voorspellingsdata** van OpenMeteo (komende 3–10 dagen, afhankelijk van het weermodel)

De ruwe uurlijkse data wordt omgezet naar dagelijkse aggregaten en uitgebreid met afgeleide kenmerken.

**Bronbestand:** `model_result_pipeline/weather_api.py`

---

## Beschikbare weermodellen

| Model | Voorspellingsperiode |
|-------|---------------------|
| `icon_seamless` | 7 dagen |
| `knmi_seamless` | 3 dagen |
| `ecmwf_ifs` | 10 dagen |
| `dmi_seamless` | 7 dagen |
| `meteofrance_seamless` | 4 dagen |
| `ukmo_seamless` | 7 dagen |

Voor elk model wordt een aparte reeks voorspellingen gemaakt.

---

## Klasse: `WeatherAPI`

**Constructor: `__init__()`**

Initialiseert de API-client met:
- **Caching:** Verzoeken worden 1 uur gecached om herhaalde API-aanroepen te voorkomen
- **Retry-mechanisme:** 5 pogingen bij mislukte verzoeken, met exponentiële wachttijd (factor 0.2)
- **Endpoint:** `https://api.open-meteo.com/v1/forecast`

---

## Functies

---

### `WeatherAPI.retrieve_db_data(start, end)`

**Doel:** Haalt ontbrekende weerdata op uit de PostgreSQL-database voor de dagen die KNMI nog niet heeft (typisch 1-2 dagen vertraging). Aggregeert 10-minuten meetdata naar dagelijkse waarden.

| Parameter | Type | Beschrijving |
|-----------|------|--------------|
| `start` | date | Eerste datum om op te halen (inclusief) |
| `end` | date | Einddatum (exclusief — t/m `end - 1 dag`) |

**Geeft terug:** `pd.DataFrame` met dagelijkse weerdata in hetzelfde formaat als `preprocess_history()`, of een leeg DataFrame als de verbinding mislukt.

**Verbinding:** Leest `DATABASE_URL` uit de omgevingsvariabele (of `.env`-bestand via `python-dotenv`).

**Databron:** Schema `weermodellen`, view `weerstations_metingen_10min_view`, gefilterd op `stationnaam = 'Deelen Airport'`.

**Aggregatie van 10-min naar dagelijks:**

| DB-kolom | Aggregatie | Pipeline-kolom |
|----------|-----------|----------------|
| `Temp (°C)` | gemiddelde | `temp_gem` |
| `Temp (°C)` | minimum | `temp_min` |
| `Temp (°C)` | maximum | `temp_max` |
| `RV (%)` | gemiddelde | `vocht_gem` |
| `RV (%)` | minimum | `vocht_min` |
| `RV (%)` | maximum | `vocht_max` |
| `Wind (m/s)` | gemiddelde | `wind_gem` |
| `Wind (m/s)` | minimum | `wind_min` |
| `Windstoot (m/s)` | maximum | `wind_max` |
| `Neerslag (24h mm)` | maximum | `neerslag_som` |

> `Neerslag (24h mm)` is een lopend 24-uurs totaal. De maximumwaarde van de dag geeft het dagtotaal.

**Gedrag bij fouten:** Logt een waarschuwing en geeft een leeg DataFrame terug, zodat de pipeline kan doorgaan zonder DB-data.

---

### `WeatherAPI.get_weather(lat, lon, model_name, forecast_days)`

**Doel:** Haalt uurlijkse voorspellingsdata op bij OpenMeteo voor een opgegeven locatie en weermodel.

| Parameter | Type | Beschrijving |
|-----------|------|--------------|
| `lat` | float | Breedtegraad van de locatie |
| `lon` | float | Lengtegraad van de locatie |
| `model_name` | str | Naam van het weermodel (zie tabel hierboven) |
| `forecast_days` | int | Aantal voorspellingsdagen |

**Geeft terug:** `pd.DataFrame` met uurlijkse weerdata, of een leeg DataFrame bij een fout

**Opgehaalde uurvariabelen:**
- `relative_humidity_2m` — Relatieve luchtvochtigheid op 2m hoogte (%)
- `temperature_2m` — Temperatuur op 2m hoogte (°C)
- `precipitation` — Neerslag (mm/uur)
- `wind_speed_10m` — Windsnelheid op 10m hoogte (km/h)
- `wind_gusts_10m` — Windstoten op 10m hoogte (km/h)

**Gedrag:** Bij een API-fout wordt een leeg DataFrame teruggegeven zodat de overige modellen doorlopen.

---

### `WeatherAPI.retrieve_knmi_data(knmi_station, variables, start, end)`

**Doel:** Haalt historische dagelijkse weerdata op bij het KNMI voor een specifiek weerstation.

| Parameter | Type | Beschrijving |
|-----------|------|--------------|
| `knmi_station` | int | KNMI-stationnummer (standaard 275 — De Bilt) |
| `variables` | lijst van str | KNMI-variabelecodes (bijv. `["TG", "UG", "FG", "RH", "FHX"]`) |
| `start` | date | Startdatum |
| `end` | date | Einddatum |

**Geeft terug:** `pd.DataFrame` met dagelijkse historische weerdata

---

### `WeatherAPI.preprocess_history(df)`

**Doel:** Hernoemt KNMI-kolomnamen naar de gestandaardiseerde namen die door het model gebruikt worden, en converteert eenheden.

| Parameter | Type | Beschrijving |
|-----------|------|--------------|
| `df` | pd.DataFrame | Ruwe KNMI-data |

**Geeft terug:** `pd.DataFrame` met gestandaardiseerde kolomnamen

**Kolomkoppeling:**

| KNMI-code | Nieuwe naam | Beschrijving |
|-----------|-------------|--------------|
| `TG` | `temp_gem` | Gemiddelde temperatuur |
| `TN` | `temp_min` | Minimale temperatuur |
| `TX` | `temp_max` | Maximale temperatuur |
| `UG` | `vocht_gem` | Gemiddelde luchtvochtigheid |
| `UN` | `vocht_min` | Minimale luchtvochtigheid |
| `UX` | `vocht_max` | Maximale luchtvochtigheid |
| `FHX` | `wind_max` | Maximale windstoot |
| `FG` | `wind_gem` | Gemiddelde windsnelheid |
| `FHN` | `wind_min` | Minimale windsnelheid |
| `RH` | `neerslag_som` | Dagelijkse neerslag |
| `YYYYMMDD` | `date` | Datum |

**Eenheidsconversie:** KNMI slaat waarden op in tienden (0.1°C, 0.1 mm, etc.). Alle numerieke kolommen worden gedeeld door 10.

---

### `WeatherAPI.hourly_to_daily(df)`

**Doel:** Aggregeert uurlijkse weerdata naar dagelijkse samenvattingen.

| Parameter | Type | Beschrijving |
|-----------|------|--------------|
| `df` | pd.DataFrame | Uurlijkse weerdata van OpenMeteo |

**Geeft terug:** `pd.DataFrame` met dagelijkse aggregaten

**Aggregatiemethoden:**

| Variabele | Methode |
|-----------|---------|
| Temperatuur | gemiddelde, minimum, maximum |
| Luchtvochtigheid | gemiddelde, maximum, minimum |
| Neerslag | som |
| Windsnelheid | gemiddelde, minimum |
| Windstoten | maximum |

---

### `WeatherAPI.calculate_rolling_sums(df)`

**Doel:** Berekent voortschrijdende totalen over 3 en 7 dagen voor geselecteerde variabelen.

| Parameter | Type | Beschrijving |
|-----------|------|--------------|
| `df` | pd.DataFrame | Dagelijkse weerdata |

**Geeft terug:** `pd.DataFrame` met extra kolommen voor voortschrijdende totalen

**Verwerkte variabelen:** `temp_gem`, `vocht_gem`, `neerslag_som`

**Naamconventie:**
- `temp_gem` → `temp_gem_som_3` en `temp_gem_som_7`
- `vocht_gem` → `vocht_gem_som_3` en `vocht_gem_som_7`
- `neerslag_som` → `neerslag_som_3` en `neerslag_som_7`

---

### `WeatherAPI.calculate_Es(T)` *(statische methode)*

**Doel:** Berekent de verzadigingsdampdruk op basis van de Magnus-formule.

| Parameter | Type | Beschrijving |
|-----------|------|--------------|
| `T` | float | Temperatuur in °C |

**Geeft terug:** `float` — verzadigingsdampdruk in hPa

**Formule:**
```
Es = 6.112 × exp((17.62 × T) / (T + 243.12))
```

---

### `WeatherAPI.calculate_hdwi(df)`

**Doel:** Berekent de Haines Drought-Wind Index (HDWI) — een maat voor het brandrisico op basis van droogte en wind.

| Parameter | Type | Beschrijving |
|-----------|------|--------------|
| `df` | pd.DataFrame | Dagelijkse weerdata met temperatuur, luchtvochtigheid en windkolommen |

**Geeft terug:** `pd.DataFrame` met extra HDWI-kolommen

**Berekende kolommen:**

| Kolom | Formule | Beschrijving |
|-------|---------|--------------|
| `Es` | Magnus-formule | Verzadigingsdampdruk |
| `E` | `(vocht_gem / 100) × Es` | Werkelijke dampdruk |
| `VPD` | `Es - E` | Dampdrukdeficit (maat voor droogte) |
| `HDWI` | `VPD × wind_gem` | Brandrisico-index (droogte × gemiddelde wind) |
| `HDWI_gust` | `VPD × wind_max` | Brandrisico-index op basis van windstoten |

Een hoog VPD betekent droge lucht; gecombineerd met sterke wind geeft dit een hoge HDWI — verhoogd brandrisico.

---

### `WeatherAPI.preprocess(df, stn_value=275)`

**Doel:** Volledige voorbereidingspijplijn — het hoofdingangspunt dat alle stappen samenvoegt.

| Parameter | Type | Beschrijving |
|-----------|------|--------------|
| `df` | pd.DataFrame | Ruwe uurlijkse OpenMeteo-data |
| `stn_value` | int | KNMI-stationnummer voor de historische data (standaard 275) |

**Geeft terug:** `pd.DataFrame` — dagelijkse data klaar voor ML-voorspellingen

**Volgorde van bewerkingen:**
1. Uurlijkse OpenMeteo-data aggregeren naar dagelijks via `hourly_to_daily()`
2. Historische KNMI-data ophalen (21 dagen terug t/m 2 dagen geleden) via `retrieve_knmi_data()`
3. KNMI-data hernoemen en eenheden corrigeren via `preprocess_history()`
4. **Gat detecteren:** als de laatste KNMI-datum vóór gisteren ligt, is er een gat van 1-2 dagen
5. **DB-fill (indien gat):** ontbrekende dagen ophalen via `retrieve_db_data()` en samenvoegen met KNMI-data
6. KNMI + DB-fill + OpenMeteo-forecast samenvoegen via `pd.concat()`
7. Sorteren op datum
8. Voortschrijdende totalen berekenen via `calculate_rolling_sums()`
9. HDWI herberekenen via `calculate_hdwi()` (ook over de DB-fill dagen)
10. Eerste 7 dagen verwijderen (opwarmperiode voor de voortschrijdende berekeningen)
11. Stationnummer toevoegen als kolom `STN`

**Databronnen per periode:**

| Periode | Databron |
|---------|---------|
| 21 dagen geleden t/m 2 dagen geleden | KNMI API |
| Gisteren en/of eergisteren (indien KNMI vertraagd) | PostgreSQL (Deelen Airport) |
| Vandaag t/m X dagen vooruit | OpenMeteo weermodel |

**Waarom 7 dagen verwijderen?** De voortschrijdende totalen over 7 dagen zijn pas geldig vanaf dag 8. De eerste 7 rijen bevatten onvolledige totalen en worden daarom verwijderd.
