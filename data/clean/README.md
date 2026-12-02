# Clean NC FARS data, 2015–2024

All fatal motor-vehicle crashes in North Carolina from NHTSA's FARS, ten years stacked into three tables.

| File | One row per | Rows | Columns | Key |
|---|---|---|---|---|
| `nc_crashes_2015_2024.csv` | crash | 14,061 | 93 | `CRASH_ID` (e.g. `2024-370001`) |
| `nc_people_2015_2024.csv` | person (driver, passenger, pedestrian, cyclist) | 33,539 | 155 | `PERSON_ID`; links by `CRASH_ID`, `VEHICLE_ID` |
| `nc_vehicles_2015_2024.csv` | vehicle | 21,551 | 212 | `VEHICLE_ID` (e.g. `2024-370001-1`); links by `CRASH_ID` |
| `data_dictionary.csv` | column | 460 | – | kind, years present, % missing, most common values |

**Joining:** people → crashes and vehicles → crashes on `CRASH_ID`; people → vehicles on `VEHICLE_ID` (blank for pedestrians and cyclists).

## What was cleaned
1. **Source:** `FARS<year>NationalCSV.zip` for 2015–2024 from NHTSA (static.nhtsa.gov/nhtsa/downloads/FARS/), tables `accident`, `person`, `vehicle`.
2. **Headers:** hidden byte-order mark removed (2021–22) and names upper-cased.
3. **North Carolina only** (`STATE = 37`), ten years stacked, `YEAR` added.
4. **Keys** `CRASH_ID`, `VEHICLE_ID`, `PERSON_ID` added.
5. **Text labels:** each code column is followed by its label column (`LGT_COND` → `LGT_CONDNAME`). FARS gives labels only from 2020 and reworded some of them since (e.g. "Principal Arterial - Other" → "Other Principal Arterial"), so every code gets **one** label for all ten years, taken from the most recent year the code appears. Fields that exist only before 2020, or codes retired before 2020, keep a blank label.
6. **Unknown codes → blank** in true numeric fields: `AGE` 998/999, `MOD_YEAR` 9998/9999, `TRAV_SP` 997–999, `VSPD_LIM` 98/99, `HOUR`/`MINUTE` 99, `LATITUDE`/`LONGITUD` 77.7777/88.8888/99.9999 (and 777…/888…/999…), driver height/weight, occupants, prior-record counts, `LAG_HRS`/`LAG_MINS`, `MILEPT`. Their redundant label columns were dropped.
7. **Added columns** (at the end of each file):
   - crashes: `AREA` (rural/urban/unknown), `SPEEDING_INVOLVED`, `DRINKING_DRIVER_INVOLVED`, `LARGE_TRUCK_INVOLVED`, `MOTORCYCLE_INVOLVED`, `PED_CYCLIST_INVOLVED` (0/1)
   - people: `DIED` (0/1), and harmonized groups `SEX_G`, `REST_G`, `AIRBAG_G`, `EJECT_G`, `ROLL_G`, `BODY_G`
   - vehicles: `SPEED_G`, `BODY_G`, `ROLL_G`

   The `_G` groups exist because FARS changed these codes during 2015–2024 (e.g. "no restraint" was 7 until 2016 and 20 from 2017; pickups 30/31 became 34; rollover was re-coded in 2022). Use the `_G` columns when comparing years.

Nothing else was removed or changed: all original FARS columns are kept.

## Reading tip
FARS uses the label text `None` (e.g. "no work zone"). pandas reads that as missing by default, so load with:

```python
pd.read_csv("nc_crashes_2015_2024.csv", low_memory=False, keep_default_na=False, na_values=[""])
```

## Rebuilding
`python3 build_clean_data.py` from `src/` recreates everything from the raw downloads in `data/raw/` (about 25 seconds).

## Caveats
- FARS contains only crashes in which someone died within 30 days.
- `RUR_URB` shows far fewer rural crashes in 2018 and 2021 than in other years; likely a boundary or coding update.
- `DRUNK_DR` (crash table) ends in 2020; use `DR_DRINK` (vehicles) or `DRINKING_DRIVER_INVOLVED` for all ten years. Helmet use (`HELM_USE`) starts in 2019.
