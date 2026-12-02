"""
Build the clean North Carolina FARS dataset, 2015-2024, as three CSV files
(crashes, people, vehicles) plus a data dictionary.

Run:  python3 build_clean_data.py
Reads: ./FAR Datasets/FARS<year>NationalCSV/...   Writes: ./Clean Data/

Cleaning steps
 1. Read accident, person and vehicle for every year; clean header names
    (2021-22 files carry a hidden byte-order mark) and upper-case them.
 2. Keep North Carolina (STATE == 37); stack the ten years; add YEAR.
 3. Add readable join keys: CRASH_ID, VEHICLE_ID, PERSON_ID.
 4. Give every code one text label (<FIELD>NAME) for all ten years: FARS provides
    labels only from 2020 and reworded some of them since, so each code takes the label
    from the most recent year it appears in; codes retired before 2020 keep a blank label.
 5. Turn "unknown / not reported" codes in true numeric fields into blanks
    (e.g. AGE 998/999, speed limit 98/99, latitude 99.9999).
 6. Add harmonized groups (*_G) for fields whose codes changed over the years,
    and a few handy flags (DIED, AREA, SPEEDING_INVOLVED ...).
 7. Write the CSVs and a data dictionary describing every column.

Known gaps: a few fields exist only before 2020 (e.g. CF1-CF3, DR_SF1-4, VEH_SC1-2;
they moved to separate FARS tables) and have no text label.
"""
import re
from pathlib import Path

import warnings
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore", category=pd.errors.PerformanceWarning)
HERE = Path(__file__).resolve().parent
DATA = HERE.parent / "data" / "raw"
OUT = HERE.parent / "data" / "clean"
NC = 37
TABLES = {"accident": "nc_crashes_2015_2024.csv", "person": "nc_people_2015_2024.csv", "vehicle": "nc_vehicles_2015_2024.csv"}

# "unknown / not reported / not applicable" codes in true numeric fields -> blank
UNKNOWN = {
    "AGE": [998, 999], "MOD_YEAR": [9998, 9999], "TRAV_SP": [997, 998, 999], "VSPD_LIM": [98, 99],
    "HOUR": [99], "MINUTE": [99], "DAY": [99], "LATITUDE": [77.7777, 88.8888, 99.9999],
    "LONGITUD": [777.7777, 888.8888, 999.9999], "DR_HGT": [998, 999], "DR_WGT": [997, 998, 999],
    "NUMOCCS": [97, 98, 99], "PREV_ACC": [98, 99, 998], "PREV_SPD": [98, 99, 998], "PREV_DWI": [98, 99, 998],
    "PREV_OTH": [98, 99, 998], "PREV_SUS1": [98, 99, 998], "PREV_SUS2": [98, 99, 998], "PREV_SUS3": [98, 99, 998],
    "LAG_HRS": [999], "LAG_MINS": [99], "MILEPT": [99998, 99999],
}
# numeric fields whose NAME twin only repeats the number as text ("21 Years") -> drop the twin
DROP_NAME_TWIN = ["AGE", "MOD_YEAR", "TRAV_SP", "VSPD_LIM", "DAY", "MINUTE", "LATITUDE", "LONGITUD",
                  "DR_HGT", "DR_WGT", "NUMOCCS", "LAG_HRS", "LAG_MINS", "MILEPT",
                  "PREV_ACC", "PREV_SUS1", "PREV_SUS2", "PREV_SUS3", "PREV_DWI", "PREV_SPD", "PREV_OTH"]

BODY_GROUPS = {"car": list(range(1, 14)) + [17], "suv": [14, 15, 16, 19], "van": list(range(20, 30)),
               "pickup": list(range(30, 40)), "bus": list(range(50, 60)), "large_truck": list(range(60, 80)),
               "motorcycle": list(range(80, 90)), "unknown": [0, 98, 99]}


def clean_cols(df):
    df.columns = [re.sub(r"^[^A-Za-z0-9_]+", "", str(c)).strip().upper() for c in df.columns]
    return df


def grp(s, groups, default="other"):
    s = pd.to_numeric(s, errors="coerce")
    out = pd.Series(default, index=s.index, dtype=object)
    for name, codes in groups.items():
        out[s.isin(codes)] = name
    out[s.isna()] = np.nan
    return out


def load():
    years = {}
    for d in sorted(DATA.glob("FARS*NationalCSV")):
        m = re.search(r"FARS(\d{4})National", d.name)
        if d.is_dir() and m:
            years[int(m.group(1))] = {t: next(p for p in d.rglob("*") if p.is_file() and p.name.lower() == f"{t}.csv")
                                      for t in TABLES}
    frames, present = {}, {t: {} for t in TABLES}
    for t in TABLES:
        parts = []
        for y, files in sorted(years.items()):
            # keep_default_na=False: FARS uses the label "None" (e.g. no work zone), which pandas would read as blank
            df = clean_cols(pd.read_csv(files[t], encoding="latin-1", low_memory=False, keep_default_na=False, na_values=[""]))
            df = df[pd.to_numeric(df["STATE"], errors="coerce") == NC].copy()
            df["YEAR"] = y
            for c in df.columns:
                present[t].setdefault(c, []).append(y)
            parts.append(df)
        frames[t] = pd.concat(parts, ignore_index=True, sort=False)
        print(f"{t}: {len(frames[t]):,} NC rows, {frames[t].shape[1]} columns, years {min(years)}-{max(years)}")
    return frames, present


def code_key(v):
    try:
        f = float(v)
        return str(int(f)) if f.is_integer() else str(f)
    except (TypeError, ValueError):
        return str(v)


def fill_labels(df):
    """One label per code across all ten years.
    FARS gives labels only from 2020 and reworded some between 2020 and 2024
    (e.g. "Principal Arterial - Other" became "Other Principal Arterial").
    Every row gets the label from the most recent year in which its code appears;
    codes that never appear from 2020 on keep a blank label."""
    for c in [c for c in df.columns if c + "NAME" in df.columns]:
        nm = c + "NAME"
        src = df[df[nm].notna() & df[c].notna()].sort_values("YEAR")
        book = dict(zip(src[c].map(code_key), src[nm]))  # later years overwrite earlier ones
        has = df[c].notna()
        df.loc[has, nm] = df.loc[has, c].map(code_key).map(book)
    return df


def tidy_numbers(df):
    for c, codes in UNKNOWN.items():
        if c in df.columns:
            s = pd.to_numeric(df[c], errors="coerce")
            df[c] = s.where(~s.isin(codes))
    df = df.drop(columns=[c + "NAME" for c in DROP_NAME_TWIN if c + "NAME" in df.columns])
    for c in df.columns:  # whole-number floats (from blanks) -> integers, so CSV shows 55 not 55.0
        if df[c].dtype.kind == "f":
            s = df[c].dropna()
            if len(s) and (s == s.round()).all() and s.abs().max() < 2**53:
                df[c] = df[c].astype("Int64")
    return df


def order(df, keys, derived):
    base = [c for c in df.columns if c not in keys + derived and not (c.endswith("NAME") and c[:-4] in df.columns)]
    cols = list(keys)
    for c in base:
        cols.append(c)
        if c + "NAME" in df.columns:
            cols.append(c + "NAME")
    return df[cols + derived]


def main():
    OUT.mkdir(exist_ok=True)
    f, present = load()
    acc, per, veh = f["accident"], f["person"], f["vehicle"]

    for df in (acc, per, veh):
        df["CRASH_ID"] = df["YEAR"].astype(str) + "-" + df["ST_CASE"].astype(str)
    veh["VEHICLE_ID"] = veh["CRASH_ID"] + "-" + veh["VEH_NO"].astype(str)
    per["VEHICLE_ID"] = np.where(per["VEH_NO"] > 0, per["CRASH_ID"] + "-" + per["VEH_NO"].astype(str), "")
    per["PERSON_ID"] = per["CRASH_ID"] + "-" + per["VEH_NO"].astype(str) + "-" + per["PER_NO"].astype(str)

    acc, per, veh = (fill_labels(df) for df in (acc, per, veh))

    # harmonized groups and flags (computed on raw codes, before numeric tidy-up)
    per["BODY_G"] = grp(per["BODY_TYP"], BODY_GROUPS)
    rest = grp(per["REST_USE"], {"none": [7, 20], "belt_or_child_seat": [1, 2, 3, 4, 8, 10, 11, 12],
                                 "unknown_or_na": [0, 96, 97, 98, 99], "helmet_code": [5, 16, 17, 19, 29]})
    rest[per["BODY_G"] == "motorcycle"] = "motorcyclist"
    per["REST_G"] = rest
    per["AIRBAG_G"] = grp(per["AIR_BAG"], {"deployed": [1, 2, 3, 7, 8, 9], "not_deployed": [20], "unknown_or_na": [0, 97, 98, 99]})
    per["ROLL_G"] = grp(per["ROLLOVER"], {"no": [0], "yes": [1, 2, 3], "unknown_or_na": [8, 9]})
    per["EJECT_G"] = grp(per["EJECTION"], {"not_ejected": [0], "ejected": [1, 2, 3], "unknown_or_na": [7, 8, 9]})
    per["SEX_G"] = grp(per["SEX"], {"male": [1], "female": [2], "unknown": [8, 9]})
    per["DIED"] = (per["INJ_SEV"] == 4).astype(int)

    veh["BODY_G"] = grp(veh["BODY_TYP"], BODY_GROUPS)
    veh["ROLL_G"] = grp(veh["ROLLOVER"], {"no": [0], "yes": [1, 2, 3], "unknown_or_na": [8, 9]})
    veh["SPEED_G"] = grp(veh["SPEEDREL"], {"no": [0], "yes": [2, 3, 4, 5], "unknown": [8, 9]})

    acc["AREA"] = grp(acc["RUR_URB"], {"rural": [1], "urban": [2], "unknown": [6, 8, 9]})
    flags = veh.groupby("CRASH_ID").agg(SPEEDING_INVOLVED=("SPEED_G", lambda s: int((s == "yes").any())),
                                        DRINKING_DRIVER_INVOLVED=("DR_DRINK", lambda s: int((s == 1).any())),
                                        LARGE_TRUCK_INVOLVED=("BODY_G", lambda s: int((s == "large_truck").any())),
                                        MOTORCYCLE_INVOLVED=("BODY_G", lambda s: int((s == "motorcycle").any())))
    acc = acc.merge(flags, left_on="CRASH_ID", right_index=True, how="left")
    for c in flags.columns:
        acc[c] = acc[c].fillna(0).astype(int)
    acc["PED_CYCLIST_INVOLVED"] = (acc["PEDS"] > 0).astype(int)

    acc, per, veh = (tidy_numbers(df) for df in (acc, per, veh))

    derived = {
        "accident": ["AREA", "SPEEDING_INVOLVED", "DRINKING_DRIVER_INVOLVED", "LARGE_TRUCK_INVOLVED", "MOTORCYCLE_INVOLVED", "PED_CYCLIST_INVOLVED"],
        "person": ["DIED", "SEX_G", "REST_G", "AIRBAG_G", "EJECT_G", "ROLL_G", "BODY_G"],
        "vehicle": ["SPEED_G", "BODY_G", "ROLL_G"],
    }
    keys = {"accident": ["CRASH_ID", "YEAR"], "person": ["PERSON_ID", "CRASH_ID", "VEHICLE_ID", "YEAR"],
            "vehicle": ["VEHICLE_ID", "CRASH_ID", "YEAR"]}
    clean = {}
    for t, df in {"accident": acc, "person": per, "vehicle": veh}.items():
        df = order(df, keys[t], derived[t])
        df.to_csv(OUT / TABLES[t], index=False)
        clean[t] = df
        print(f"wrote {TABLES[t]}: {len(df):,} rows x {df.shape[1]} columns")

    # data dictionary
    rows = []
    nyears = acc["YEAR"].nunique()
    for t, df in clean.items():
        for c in df.columns:
            if c in keys[t]:
                kind = "key"
            elif c in derived[t]:
                kind = "derived (added in cleaning)"
            elif c.endswith("NAME") and c[:-4] in df.columns:
                kind = "label (text for the code to its left)"
            elif c + "NAME" in df.columns:
                kind = "code (categorical)"
            elif c in UNKNOWN or df[c].dtype.kind in "iuf" or str(df[c].dtype) == "Int64":
                kind = "number"
            else:
                kind = "text"
            yrs = present[t].get(c[:-4] if kind.startswith("label") else c, [])
            if not yrs:
                yrs_txt = "2015-2024"
            else:
                yrs_txt = f"{min(yrs)}-{max(yrs)}" + ("" if len(yrs) == nyears else f" ({len(yrs)} of {nyears} years)")
                if kind.startswith("label") and min(yrs) < 2020:
                    yrs_txt += "; one label per code, from the most recent year it appears"
            lab = c + "NAME" if c + "NAME" in df.columns else c
            ex = df[lab].dropna().astype(str).value_counts().head(3).index.tolist()
            rows.append({"table": TABLES[t], "column": c, "kind": kind, "years": yrs_txt,
                         "pct_missing": round(df[c].isna().mean() * 100, 1), "distinct_values": df[c].nunique(),
                         "most_common": " | ".join(e[:40] for e in ex),
                         "unknown_codes_blanked": ", ".join(str(x) for x in UNKNOWN[c]) if c in UNKNOWN else ""})
    pd.DataFrame(rows).to_csv(OUT / "data_dictionary.csv", index=False)
    print(f"wrote data_dictionary.csv: {len(rows)} columns described")


if __name__ == "__main__":
    main()
