# Carolina Crash Atlas

**A decade of fatal crashes in North Carolina (NHTSA FARS, 2015–2024): data pipeline, exploratory analysis, association rules, predictive models and a hotspot dashboard.**

Every fatal motor-vehicle crash in North Carolina over ten years, **14,061 crashes, 15,192 deaths**, cleaned into three linkable tables and then asked two practical transportation-safety questions: *when and under what conditions* do the deadliest behaviours (drinking, speeding, pedestrian deaths) show up, and *where* do fatal crashes cluster?

![Fatal crashes by hour and weekday](charts/02_heatmap_hour_weekday.png)

**Live hotspot map: https://dhamodara-pecchetti.github.io/carolina-crash-atlas/** (static snapshot of the dashboard; the full interactive Dash app runs locally, see below).

## What is in here

| Stage | Where | What it does |
|---|---|---|
| 1. Data pipeline | `src/build_clean_data.py` | Turns ten yearly NHTSA downloads into three clean NC tables (crashes, vehicles, people) with harmonized codes, unknown values blanked, and a data dictionary |
| 2. Exploratory analysis | `notebooks/01_eda_time_road_driver.ipynb`, `02_cleaning_and_eda.ipynb` | When, where and who: time-of-day clock, hour x weekday heatmap, rural vs urban, vehicle and driver profiles, restraint use. Charts are in `charts/` |
| 3. Predictive models | `notebooks/03_drinking_speeding_models.ipynb`, `05_end_to_end_walkthrough.ipynb` | Logistic regression, tree ensembles, SVM, KNN, naive Bayes and a neural net; time-based train/test split; results in `outputs/` |
| 4. Association rules | `notebooks/04_association_rules.ipynb` | Apriori written out by hand on 23-item "crash baskets", pruned by lift, checked for stability across 2015–19 and 2020–24 |
| 5. Hotspot dashboard | `dashboard/hotspot_dashboard.py` | Plotly Dash app (needs a Python server, so GitHub shows a static snapshot from `dashboard/export_static.py` in `docs/`): DBSCAN / HDBSCAN clusters on a map, filters by crash type and years, hotspot table with drinking and speeding share vs the statewide rate |

## Headline findings

- Deaths rose from 1,379 (2015) to a peak of **1,693 in 2021**, and 1,619 in 2024: **17% above 2015**.
- **25%** of fatal crashes involve a drinking driver, **32%** speeding, **18%** a pedestrian or cyclist death.
- **Drinking is a time pattern**: 43% of fatal crashes between 9 PM and 3 AM involve a drinking driver (19% at other hours; 58% at 2 AM).
- Top association rules, among fatal crashes: night + weekend + curve → drinking driver (**64%, lift 2.5**); curve + single vehicle + driver under 25 → speeding (**69%, lift 2.2**); urban + dark, unlit → pedestrian or cyclist death (**40%, lift 2.2**). Stable across both halves of the decade.
- **408 DBSCAN hotspots** (1 mile, min 5) hold 48% of located crashes; the largest runs 25.7 miles along I-85 in Mecklenburg County. 72 hotspots carry drinking at 1.5x the statewide share and 55 carry speeding.
- Classifiers separate fatal crashes involving a drinking driver at ROC AUC about 0.77 using only time, place and road features, so patterns are more useful than prediction here.

## Important limit

FARS only contains crashes in which someone died. Every comparison is *fatal crash vs fatal crash*, so results show what is over-represented among deadly crashes, not what causes a crash or makes it deadly. Hotspots partly reflect traffic volume. Adding non-fatal crash data and traffic counts (AADT) is the obvious next step.

## Run it

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
jupyter lab notebooks/            # notebooks read data/clean/
python dashboard/hotspot_dashboard.py   # http://127.0.0.1:8050
```

The cleaned CSVs are included in `data/clean/` (see `data/clean/README.md` for every cleaning step, joins and caveats). To rebuild them from scratch, download the raw FARS files as described in `data/raw/README.txt` and run `python src/build_clean_data.py` (about 25 seconds). Load the CSVs with `keep_default_na=False, na_values=[""]` so FARS's label "None" is not read as missing.

## Data source

NHTSA, Fatality Analysis Reporting System (FARS), 2015–2024: https://www.nhtsa.gov/research-data/fatality-analysis-reporting-system-fars
