"""
North Carolina fatal crashes (FARS 2015-2024)

What it does
  1. Combine: finds every FARS<year>NationalCSV folder (unzips any zip that has
     no folder yet), reads accident, person and vehicle, keeps North Carolina
     (STATE == 37) and stacks the years. Header names are cleaned (some years
     carry a hidden byte-order mark) and upper-cased.
  2. Report: rows per year, columns that come and go between years, and code
     values that appear only in some years for every model feature.
  3. Trends: yearly counts and shares (crashes, deaths, rural, dark, pedestrian,
     alcohol, speeding, unrestrained deaths) as a CSV and charts.
  4. Models
     A. Person level: did this person die? (INJ_SEV == 4 vs 0-3)
        LR, decision tree, random forest, gradient boosting, KNN, naive Bayes,
        SVM, neural network (MLP). 5-fold CV on the training years, small grid
        search for the tree ensembles, test on the last two years.
     B. Crash level: was a pedestrian or cyclist involved? (PEDS > 0)
        Imbalanced; compares no balancing, class weights and random oversampling.
     C. Clustering: k-means on crash conditions, k chosen by silhouette;
        cluster profiles and how cluster shares change by year.

Run
  python3 nc_fars_pipeline.py                 # everything
  python3 nc_fars_pipeline.py --skip-models   # combine, report, trends only
Outputs go to ../outputs.

Note: FARS holds only crashes in which someone died, so the models describe
who dies and what kind of crash it is *within fatal crashes*; they cannot
predict whether a crash becomes fatal.
"""

import argparse
import re
import time
import warnings
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.model_selection import StratifiedKFold, cross_validate, GridSearchCV, train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.svm import SVC
from sklearn.neural_network import MLPClassifier
from sklearn.cluster import KMeans
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, precision_score, recall_score,
                             f1_score, roc_auc_score, average_precision_score, roc_curve,
                             confusion_matrix, ConfusionMatrixDisplay, silhouette_score)
from sklearn.inspection import permutation_importance

warnings.filterwarnings("ignore")
SEED = 42
NC = 37
HERE = Path(__file__).resolve().parent
TABLES = ["accident", "person", "vehicle"]

# ---------------------------------------------------------------- features
# *_G columns are harmonized groups (codes changed between 2015 and 2024; see harmonize())
PERSON_CAT = ["SEX_G", "PER_TYP", "SEAT_POS", "REST_G", "AIRBAG_G", "EJECT_G",
              "BODY_G", "ROLL_G", "IMPACT1", "FIRE_EXP"]
PERSON_NUM = ["AGE", "VEH_AGE"]
CRASH_CAT = ["HOUR", "DAY_WEEK", "MONTH", "RUR_URB", "FUNC_SYS", "LGT_COND", "WEATHER",
             "MAN_COLL", "TYP_INT", "REL_ROAD", "WRK_ZONE"]
CRASH_NUM = ["VE_TOTAL"]
VEH_CAT = ["V_SPEED_G", "V_DR_DRINK"]
VEH_NUM = ["V_VSPD_LIM", "V_TRAV_SP"]
# pedestrian model: when and where only (collision type / vehicle count would give the answer away)
PED_CAT = ["HOUR", "DAY_WEEK", "MONTH", "RUR_URB", "FUNC_SYS", "LGT_COND", "WEATHER",
           "TYP_INT", "REL_ROAD", "WRK_ZONE", "COUNTY"]

MISSING_CODES = {"AGE": [998, 999], "MOD_YEAR": [9998, 9999], "VSPD_LIM": [98, 99],
                 "TRAV_SP": [997, 998, 999], "VE_TOTAL": []}


def _grp(s, groups, default="other"):
    s = pd.to_numeric(s, errors="coerce")
    out = pd.Series(default, index=s.index, dtype=object)
    for name, codes in groups.items():
        out[s.isin(codes)] = name
    out[s.isna()] = np.nan
    return out


def harmonize_person(p):
    """Map fields whose codes changed between 2015 and 2024 onto stable groups.
    - REST_USE: 'none used' was 7 in 2015-16 and 20 from 2017; helmet codes
      (5, 16, 17, 19, 29) left REST_USE in 2019 (helmets moved to HELM_USE).
    - AIR_BAG: 0 used in 2015-16 only; 9 'unknown location' from 2017.
    - ROLLOVER: 1/2 tripped/untripped until 2021, a single 3 'rollover' from 2022.
    - BODY_TYP: pickups 30/31 until 2016, 34 from 2017.
    """
    body = _grp(p["BODY_TYP"], {"car": list(range(1, 14)) + [17], "suv": [14, 15, 16, 19],
                                "van": list(range(20, 30)), "pickup": list(range(30, 40)),
                                "bus": list(range(50, 60)), "large_truck": list(range(60, 80)),
                                "motorcycle": list(range(80, 90)), "unknown": [98, 99, 0]})
    p["BODY_G"] = body
    rest = _grp(p["REST_USE"], {"none": [7, 20], "belt_or_child_seat": [1, 2, 3, 4, 8, 10, 11, 12],
                                "unknown_or_na": [0, 96, 97, 98, 99], "helmet_code": [5, 16, 17, 19, 29]})
    rest[body == "motorcycle"] = "motorcyclist"  # restraint is not comparable for motorcycles across years
    p["REST_G"] = rest
    p["AIRBAG_G"] = _grp(p["AIR_BAG"], {"deployed": [1, 2, 3, 7, 8, 9], "not_deployed": [20],
                                        "unknown_or_na": [0, 97, 98, 99]})
    p["ROLL_G"] = _grp(p["ROLLOVER"], {"no": [0], "yes": [1, 2, 3], "unknown_or_na": [8, 9]})
    p["EJECT_G"] = _grp(p["EJECTION"], {"not_ejected": [0], "ejected": [1, 2, 3], "unknown_or_na": [7, 8, 9]})
    p["SEX_G"] = _grp(p["SEX"], {"male": [1], "female": [2], "unknown": [8, 9]})
    return p


def clean_cols(df):
    df.columns = [re.sub(r"^[^A-Za-z0-9_]+", "", str(c)).strip().upper() for c in df.columns]
    return df


# ---------------------------------------------------------------- 1. combine
def find_years(data_dir: Path):
    for z in sorted(data_dir.glob("FARS*NationalCSV.zip")):
        target = data_dir / z.stem
        if not target.exists():
            print(f"unzipping {z.name}")
            with zipfile.ZipFile(z) as zf:
                zf.extractall(target)
    years = {}
    for d in sorted(data_dir.glob("FARS*NationalCSV")):
        if not d.is_dir():
            continue
        m = re.search(r"FARS(\d{4})National", d.name)
        if not m:
            continue
        files = {}
        for t in TABLES:
            hits = [p for p in d.rglob("*") if p.is_file() and p.name.lower() == f"{t}.csv"]
            if hits:
                files[t] = hits[0]
        years[int(m.group(1))] = files
    return years


def combine(years, out: Path):
    combined, cols_by_year = {}, {t: {} for t in TABLES}
    for t in TABLES:
        parts = []
        for y, files in sorted(years.items()):
            if t not in files:
                print(f"  {y}: no {t}.csv")
                continue
            df = clean_cols(pd.read_csv(files[t], encoding="latin-1", low_memory=False))
            cols_by_year[t][y] = set(df.columns)
            df = df[pd.to_numeric(df["STATE"], errors="coerce") == NC].copy()
            df["YEAR"] = y
            parts.append(df)
        combined[t] = pd.concat(parts, ignore_index=True, sort=False)
        combined[t].to_csv(out / f"nc_{t}_{min(years)}_{max(years)}.csv", index=False)
        print(f"  {t}: {len(combined[t]):,} NC rows")
    return combined, cols_by_year


# ---------------------------------------------------------------- labels
def label_lookup(frames):
    """code -> name from the *NAME columns (present from 2020 on), newest year wins."""
    lk = {}
    for df in frames:
        for c in df.columns:
            if c.endswith("NAME") and c[:-4] in df.columns:
                base = c[:-4]
                sub = df[[base, c, "YEAR"]].dropna().sort_values("YEAR")
                d = lk.setdefault(base, {})
                for code, name in zip(sub[base], sub[c]):
                    d[str(code)] = str(name)
    return lk


def nice(feature_value, lk):
    """'LGT_COND=2' -> 'LGT_COND: Dark - Not Lighted'"""
    if "=" not in feature_value:
        return feature_value
    f, v = feature_value.split("=", 1)
    key = f[2:] if f.startswith("V_") else f
    try:
        v_norm = str(int(float(v)))
    except ValueError:
        v_norm = v
    return f"{f}: {lk.get(key, {}).get(v_norm, v)}"


# ---------------------------------------------------------------- 2. report
def report(combined, cols_by_year, out: Path):
    lines = ["# NC FARS feasibility report", ""]
    acc, per, veh = combined["accident"], combined["person"], combined["vehicle"]
    counts = pd.DataFrame({
        "crashes": acc.groupby("YEAR").size(),
        "deaths": acc.groupby("YEAR")["FATALS"].sum(),
        "people": per.groupby("YEAR").size(),
        "vehicles": veh.groupby("YEAR").size(),
    })
    try:
        table = counts.to_markdown()
    except ImportError:  # tabulate not installed
        table = "```\n" + counts.to_string() + "\n```"
    lines += ["## Rows per year (North Carolina)", "", table, ""]
    lines += ["## Columns that change between years", ""]
    for t, by in cols_by_year.items():
        allc = set().union(*by.values())
        varying = sorted(c for c in allc if not all(c in s for s in by.values()))
        lines.append(f"### {t} ({len(allc)} columns in total, {len(varying)} not in every year)")
        for c in varying:
            if c.endswith("NAME"):
                continue
            have = [y for y, s in sorted(by.items()) if c in s]
            lines.append(f"- {c}: {have[0]}-{have[-1]} ({len(have)} of {len(by)} years)")
        lines.append("")
    lines += ["## Known coding changes handled in the script", "",
              "- REST_USE: 'none used' 7 (2015-16) became 20 (2017+); helmet codes left REST_USE in 2019. Grouped as REST_G; motorcyclists kept apart.",
              "- AIR_BAG, ROLLOVER, BODY_TYP (pickups 30/31 became 34 in 2017), EJECTION, SEX, SPEEDREL: grouped as *_G.",
              "- DRUNK_DR dropped from accident.csv in 2021: alcohol uses DR_DRINK from vehicle.csv.",
              "- HELM_USE only from 2019: not used.",
              "- RUR_URB: 2018 and 2021 show far fewer rural crashes than other years (likely boundary/coding updates); read the rural trend with care.",
              ""]
    lines += ["## Code values present only in some years (model features)", "",
              "A code that appears or disappears may mean the coding manual changed; check before reading trends.", ""]
    feat_src = [(acc, CRASH_CAT + ["COUNTY"]), (per, ["SEX", "PER_TYP", "SEAT_POS", "REST_USE", "AIR_BAG", "EJECTION", "BODY_TYP", "ROLLOVER", "IMPACT1", "FIRE_EXP", "INJ_SEV"]),
                (veh, ["SPEEDREL", "DR_DRINK"])]
    nyears = acc["YEAR"].nunique()
    for df, feats in feat_src:
        for f in feats:
            if f not in df.columns:
                lines.append(f"- {f}: missing")
                continue
            yrs_per_code = df.groupby(f)["YEAR"].nunique()
            partial = yrs_per_code[yrs_per_code < nyears]
            if len(partial):
                desc = ", ".join(f"{int(k) if isinstance(k, float) else k}({v}y, n={int((df[f]==k).sum())})" for k, v in partial.items())
                lines.append(f"- {f}: {desc}")
    (out / "feasibility_report.md").write_text("\n".join(lines))
    print("  wrote feasibility_report.md")
    return counts


# ---------------------------------------------------------------- 3. trends
def trends(combined, out: Path):
    acc, per, veh = combined["accident"], combined["person"], combined["vehicle"]
    g = acc.groupby("YEAR")
    alcohol_cases = veh[veh["DR_DRINK"] == 1][["YEAR", "ST_CASE"]].drop_duplicates()
    speed_cases = veh[veh["SPEEDREL"].isin([2, 3, 4, 5])][["YEAR", "ST_CASE"]].drop_duplicates()
    killed_occ = harmonize_person(per[(per["INJ_SEV"] == 4) & (per["PER_TYP"].isin([1, 2]))].copy())
    killed_occ = killed_occ[killed_occ["REST_G"].isin(["none", "belt_or_child_seat", "unknown_or_na"])]  # not motorcycles
    t = pd.DataFrame({
        "fatal_crashes": g.size(),
        "deaths": g["FATALS"].sum(),
        "pct_rural": g["RUR_URB"].apply(lambda s: (s == 1).mean() * 100),
        "pct_dark": g["LGT_COND"].apply(lambda s: s.isin([2, 3, 6]).mean() * 100),
        "pct_ped_cyclist": g["PEDS"].apply(lambda s: (s > 0).mean() * 100),
        "pct_alcohol_driver": alcohol_cases.groupby("YEAR").size() / g.size() * 100,
        "pct_speeding": speed_cases.groupby("YEAR").size() / g.size() * 100,
        "pct_killed_occupants_unrestrained": killed_occ.groupby("YEAR")["REST_G"].apply(lambda s: (s == "none").mean() * 100),
    }).round(1)
    t.to_csv(out / "trends_by_year.csv")

    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    t[["fatal_crashes", "deaths"]].plot(ax=axes[0, 0], marker="o", title="NC fatal crashes and deaths")
    t[["pct_rural", "pct_dark"]].plot(ax=axes[0, 1], marker="o", title="Share of fatal crashes (%)")
    t[["pct_ped_cyclist", "pct_alcohol_driver", "pct_speeding"]].plot(ax=axes[1, 0], marker="o", title="Share of fatal crashes (%)")
    t[["pct_killed_occupants_unrestrained"]].plot(ax=axes[1, 1], marker="o", title="Killed occupants not restrained, excl. motorcycles (%)")
    for ax in axes.flat:
        ax.set_xticks(t.index)
        ax.tick_params(axis="x", rotation=45)
        ax.grid(alpha=.3)
    fig.tight_layout()
    fig.savefig(out / "trends.png", dpi=150)
    plt.close(fig)
    print("  wrote trends_by_year.csv, trends.png")
    return t


# ---------------------------------------------------------------- helpers
def to_nan(s, codes):
    s = pd.to_numeric(s, errors="coerce")
    return s.where(~s.isin(codes))


def preprocess(cat, num, scale=True):
    num_pipe = [("imp", SimpleImputer(strategy="median", add_indicator=True))]
    if scale:
        num_pipe.append(("sc", StandardScaler()))
    return ColumnTransformer([
        ("num", Pipeline(num_pipe), num),
        ("cat", Pipeline([("imp", SimpleImputer(strategy="most_frequent")),
                          ("oh", OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=20, sparse_output=False))]), cat),
    ])


def split_by_year(df, y):
    years = sorted(df["YEAR"].unique())
    if len(years) >= 3:
        test_years = years[-2:]
        tr, te = ~df["YEAR"].isin(test_years), df["YEAR"].isin(test_years)
        return df[tr], df[te], y[tr], y[te], f"train {years[0]}-{years[-3]}, test {test_years[0]}-{test_years[-1]}"
    Xtr, Xte, ytr, yte = train_test_split(df, y, test_size=.2, stratify=y, random_state=SEED)
    return Xtr, Xte, ytr, yte, f"one year only: random 80/20 split of {years}"


def scores(y, pred, prob):
    return {"accuracy": accuracy_score(y, pred), "balanced_acc": balanced_accuracy_score(y, pred),
            "precision": precision_score(y, pred, zero_division=0), "recall": recall_score(y, pred),
            "f1": f1_score(y, pred), "roc_auc": roc_auc_score(y, prob), "pr_auc": average_precision_score(y, prob)}


def prob_of(model, X):
    if hasattr(model, "predict_proba"):
        return model.predict_proba(X)[:, 1]
    return model.decision_function(X)


# ---------------------------------------------------------------- 4A. who dies
def person_table(combined):
    acc, per, veh = combined["accident"], combined["person"], combined["vehicle"]
    p = harmonize_person(per[per["INJ_SEV"].isin([0, 1, 2, 3, 4])].copy())
    p["DIED"] = (p["INJ_SEV"] == 4).astype(int)
    p["AGE"] = to_nan(p["AGE"], MISSING_CODES["AGE"])
    p["VEH_AGE"] = (p["YEAR"] - to_nan(p["MOD_YEAR"], MISSING_CODES["MOD_YEAR"])).clip(lower=-1, upper=60)
    v = veh[["YEAR", "ST_CASE", "VEH_NO", "SPEEDREL", "DR_DRINK", "VSPD_LIM", "TRAV_SP"]].copy()
    v["VSPD_LIM"] = to_nan(v["VSPD_LIM"], MISSING_CODES["VSPD_LIM"])
    v["TRAV_SP"] = to_nan(v["TRAV_SP"], MISSING_CODES["TRAV_SP"])
    v["SPEED_G"] = _grp(v["SPEEDREL"], {"no": [0], "yes": [2, 3, 4, 5], "unknown": [8, 9]})
    v = v.drop(columns="SPEEDREL").rename(columns={c: f"V_{c}" for c in ["SPEED_G", "DR_DRINK", "VSPD_LIM", "TRAV_SP"]})
    a = acc[["YEAR", "ST_CASE"] + CRASH_CAT + CRASH_NUM]
    p = p.drop(columns=[c for c in CRASH_CAT + CRASH_NUM if c in p.columns])
    p = p.merge(a, on=["YEAR", "ST_CASE"], how="left").merge(v, on=["YEAR", "ST_CASE", "VEH_NO"], how="left")
    cat, num = PERSON_CAT + CRASH_CAT + VEH_CAT, PERSON_NUM + CRASH_NUM + VEH_NUM
    for c in cat:
        if not c.endswith("_G"):
            p[c] = pd.to_numeric(p[c], errors="coerce").astype("Int64").astype(str).replace({"<NA>": np.nan})
        p[c] = p[c].astype(object)
    return p, cat, num


def model_died(combined, out: Path, lk):
    print("\n[A] Did this person die?")
    p, cat, num = person_table(combined)
    y = p["DIED"]
    Xtr, Xte, ytr, yte, how = split_by_year(p[cat + num + ["YEAR"]], y)
    print(f"  {len(p):,} people, {y.mean():.1%} died; {how}")
    models = {
        "Logistic regression": LogisticRegression(max_iter=2000, C=1.0),
        "Decision tree": DecisionTreeClassifier(max_depth=8, min_samples_leaf=20, random_state=SEED),
        "Random forest": GridSearchCV(RandomForestClassifier(n_estimators=300, random_state=SEED, n_jobs=-1),
                                      {"max_depth": [10, 20, None], "min_samples_leaf": [1, 5]}, cv=3, scoring="roc_auc", n_jobs=-1),
        "Gradient boosting": GridSearchCV(HistGradientBoostingClassifier(random_state=SEED),
                                          {"learning_rate": [.05, .1], "max_depth": [3, 6, None]}, cv=3, scoring="roc_auc", n_jobs=-1),
        "KNN": KNeighborsClassifier(n_neighbors=25),
        "Naive Bayes": GaussianNB(),
        "SVM (RBF)": SVC(C=1.0, gamma="scale", random_state=SEED),
        "Neural network (MLP)": MLPClassifier(hidden_layer_sizes=(64, 32), early_stopping=True, max_iter=300, random_state=SEED),
    }
    Xtr_, Xte_ = Xtr.drop(columns="YEAR"), Xte.drop(columns="YEAR")
    cv = StratifiedKFold(5, shuffle=True, random_state=SEED)
    rows, fitted = [], {}
    fig, ax = plt.subplots(figsize=(7, 6))
    for name, m in models.items():
        t0 = time.time()
        pipe = Pipeline([("prep", preprocess(cat, num)), ("model", m)])
        if not isinstance(m, (GridSearchCV, SVC)):
            cvs = cross_validate(pipe, Xtr_, ytr, cv=cv, scoring=["roc_auc", "f1"], n_jobs=-1)
            cv_auc, cv_f1 = cvs["test_roc_auc"].mean(), cvs["test_f1"].mean()
        else:
            cv_auc = cv_f1 = np.nan
        Xfit, yfit = Xtr_, ytr
        if isinstance(m, SVC) and len(Xtr_) > 12000:  # RBF SVM is slow on big data: fit on a stratified sample
            Xfit, _, yfit, _ = train_test_split(Xtr_, ytr, train_size=12000, stratify=ytr, random_state=SEED)
        pipe.fit(Xfit, yfit)
        if isinstance(m, GridSearchCV):
            cv_auc = m.best_score_
            name_out = f"{name} {m.best_params_}"
        else:
            name_out = name
        pred, prob = pipe.predict(Xte_), prob_of(pipe, Xte_)
        r = {"model": name_out, "cv_roc_auc": cv_auc, "cv_f1": cv_f1, **scores(yte, pred, prob), "seconds": round(time.time() - t0, 1)}
        rows.append(r)
        fitted[name] = pipe
        fpr, tpr, _ = roc_curve(yte, prob)
        ax.plot(fpr, tpr, label=f"{name} (AUC {r['roc_auc']:.3f})")
        print(f"  {name:22s} test AUC {r['roc_auc']:.3f}  F1 {r['f1']:.3f}  ({r['seconds']}s)")
    ax.plot([0, 1], [0, 1], "k--", lw=.8)
    ax.set(xlabel="False positive rate", ylabel="True positive rate", title=f"Did this person die? ROC on test ({how})")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "A_died_roc.png", dpi=150)
    plt.close(fig)
    res = pd.DataFrame(rows).round(3).sort_values("roc_auc", ascending=False)
    res.to_csv(out / "A_died_model_results.csv", index=False)

    best_key = next(k for k in fitted if res.iloc[0]["model"].startswith(k))
    best = fitted[best_key]
    ConfusionMatrixDisplay(confusion_matrix(yte, best.predict(Xte_)), display_labels=["survived", "died"]).plot(cmap="Blues")
    plt.title(f"{best_key}: confusion matrix (test)")
    plt.tight_layout()
    plt.savefig(out / "A_died_confusion_best.png", dpi=150)
    plt.close()

    Xs, _, ys, _ = train_test_split(Xte_, yte, train_size=min(4000, len(Xte_) - 2), stratify=yte, random_state=SEED)
    pi = permutation_importance(best, Xs, ys, scoring="roc_auc", n_repeats=5, random_state=SEED, n_jobs=-1)
    imp = pd.DataFrame({"feature": Xs.columns, "auc_drop": pi.importances_mean, "sd": pi.importances_std}).sort_values("auc_drop", ascending=False)
    imp.round(4).to_csv(out / "A_died_feature_importance.csv", index=False)
    top = imp.head(15)[::-1]
    plt.figure(figsize=(7, 6))
    plt.barh(top["feature"], top["auc_drop"], xerr=top["sd"])
    plt.xlabel("Drop in ROC AUC when shuffled")
    plt.title(f"What matters most ({best_key})")
    plt.tight_layout()
    plt.savefig(out / "A_died_feature_importance.png", dpi=150)
    plt.close()

    # death rate by the top categorical features, with readable labels
    lines = []
    for f in [c for c in imp["feature"] if c in cat][:6]:
        key = f[2:] if f.startswith("V_") else f
        rate = p.groupby(f)["DIED"].agg(["mean", "size"]).query("size >= 30").sort_values("mean", ascending=False)
        rate.index = [lk.get(key, {}).get(str(k), k) for k in rate.index]
        rate.columns = ["death_rate", "people"]
        lines.append(f"## {f}\n{rate.round(3).to_string()}\n")
    (out / "A_died_rates_by_feature.txt").write_text("\n".join(lines))
    print(f"  best: {best_key}; wrote A_died_* files")
    return res


# ---------------------------------------------------------------- 4B. pedestrian / cyclist crash
def model_ped(combined, out: Path):
    print("\n[B] Was a pedestrian or cyclist involved?")
    a = combined["accident"].copy()
    y = (a["PEDS"] > 0).astype(int)
    for c in PED_CAT:
        a[c] = a[c].astype("Int64").astype(str).replace({"<NA>": np.nan})
    Xtr, Xte, ytr, yte, how = split_by_year(a[PED_CAT + ["YEAR"]], y)
    Xtr, Xte = Xtr.drop(columns="YEAR"), Xte.drop(columns="YEAR")
    print(f"  {len(a):,} crashes, {y.mean():.1%} involve a pedestrian or cyclist; {how}")

    # random oversampling of the minority class (SMOTE needs imbalanced-learn, not installed)
    rng = np.random.default_rng(SEED)
    pos = np.where(ytr.values == 1)[0]
    neg = np.where(ytr.values == 0)[0]
    extra = rng.choice(pos, len(neg) - len(pos), replace=True)
    idx = np.concatenate([neg, pos, extra])
    Xov, yov = Xtr.iloc[idx], ytr.iloc[idx]

    rows = []
    for name, base, weighted in [
        ("Logistic regression", lambda w: LogisticRegression(max_iter=2000, class_weight=w), True),
        ("Random forest", lambda w: RandomForestClassifier(n_estimators=300, min_samples_leaf=5, class_weight=w, random_state=SEED, n_jobs=-1), True),
        ("Gradient boosting", lambda w: HistGradientBoostingClassifier(class_weight=w, random_state=SEED), True),
    ]:
        for strategy, w, Xf, yf in [("none", None, Xtr, ytr), ("class weights", "balanced", Xtr, ytr), ("random oversampling", None, Xov, yov)]:
            pipe = Pipeline([("prep", preprocess(PED_CAT, [], scale=False)), ("model", base(w))])
            pipe.fit(Xf, yf)
            pred, prob = pipe.predict(Xte), prob_of(pipe, Xte)
            rows.append({"model": name, "balancing": strategy, **scores(yte, pred, prob)})
    res = pd.DataFrame(rows).round(3)
    res.to_csv(out / "B_ped_model_results.csv", index=False)
    print(res[["model", "balancing", "balanced_acc", "recall", "f1", "roc_auc", "pr_auc"]].to_string(index=False))
    return res


# ---------------------------------------------------------------- 4C. clustering
def clusters(combined, out: Path, lk):
    print("\n[C] k-means clusters of crash conditions")
    a = combined["accident"].copy()
    f = pd.DataFrame(index=a.index)
    f["rural"] = (a["RUR_URB"] == 1).astype(int)
    f["dark"] = a["LGT_COND"].isin([2, 3, 6]).astype(int)
    f["dark_unlit"] = (a["LGT_COND"] == 2).astype(int)
    f["weekend"] = a["DAY_WEEK"].isin([1, 7]).astype(int)
    f["night_9pm_3am"] = a["HOUR"].isin([21, 22, 23, 0, 1, 2]).astype(int)
    f["interstate_or_freeway"] = a["FUNC_SYS"].isin([1, 2]).astype(int)
    f["local_road"] = a["FUNC_SYS"].isin([6, 7]).astype(int)
    f["bad_weather"] = a["WEATHER"].isin([2, 3, 4, 5, 11, 12]).astype(int)
    f["single_vehicle"] = (a["VE_TOTAL"] == 1).astype(int)
    f["ped_cyclist"] = (a["PEDS"] > 0).astype(int)
    f["intersection"] = a["TYP_INT"].isin([2, 3, 4, 5, 6, 7, 10]).astype(int)
    f["head_on_or_angle"] = a["MAN_COLL"].isin([2, 6]).astype(int)
    alc = combined["vehicle"].query("DR_DRINK == 1")[["YEAR", "ST_CASE"]].drop_duplicates().assign(alc=1)
    f["alcohol_driver"] = a[["YEAR", "ST_CASE"]].merge(alc, how="left", on=["YEAR", "ST_CASE"])["alc"].fillna(0).astype(int).values
    X = StandardScaler().fit_transform(f)
    sil = {}
    sample = np.random.default_rng(SEED).choice(len(X), min(5000, len(X)), replace=False)
    for k in range(3, 9):
        lab = KMeans(k, n_init=10, random_state=SEED).fit_predict(X)
        sil[k] = silhouette_score(X[sample], lab[sample])
    k = max(sil, key=sil.get)
    km = KMeans(k, n_init=20, random_state=SEED).fit(X)
    a["cluster"] = km.labels_
    prof = f.groupby(a["cluster"]).mean().mul(100).round(1)
    prof.insert(0, "crashes", a["cluster"].value_counts().sort_index())
    prof.to_csv(out / "C_cluster_profiles.csv")
    share = pd.crosstab(a["YEAR"], a["cluster"], normalize="index").mul(100).round(1)
    share.to_csv(out / "C_cluster_share_by_year.csv")
    pd.Series(sil).round(3).rename("silhouette").to_csv(out / "C_silhouette_by_k.csv")

    fig, ax = plt.subplots(figsize=(10, 4 + .4 * k))
    im = ax.imshow(prof.drop(columns="crashes").values, cmap="Blues", aspect="auto", vmin=0, vmax=100)
    ax.set_xticks(range(prof.shape[1] - 1), prof.columns[1:], rotation=45, ha="right")
    ax.set_yticks(range(k), [f"cluster {i} (n={n})" for i, n in prof["crashes"].items()])
    for i in range(k):
        for j in range(prof.shape[1] - 1):
            ax.text(j, i, f"{prof.iloc[i, j + 1]:.0f}", ha="center", va="center", fontsize=8)
    ax.set_title(f"Crash profiles (k-means, k={k}, % of crashes in each cluster)")
    fig.colorbar(im, ax=ax, fraction=.02)
    fig.tight_layout()
    fig.savefig(out / "C_cluster_profiles.png", dpi=150)
    plt.close(fig)
    print(f"  silhouette by k: {', '.join(f'{kk}:{v:.3f}' for kk, v in sil.items())} -> k={k}")
    print(prof.to_string())
    return prof


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(HERE.parent / "data" / "raw"))
    ap.add_argument("--out", default=str(HERE.parent / "outputs"))
    ap.add_argument("--skip-models", action="store_true")
    args = ap.parse_args()
    data, out = Path(args.data), Path(args.out)
    out.mkdir(exist_ok=True)

    years = find_years(data)
    print(f"years found: {sorted(years)}")
    print("[1] combining")
    combined, cols_by_year = combine(years, out)
    lk = label_lookup(combined.values())
    print("[2] report")
    counts = report(combined, cols_by_year, out)
    print(counts.to_string())
    print("[3] trends")
    print(trends(combined, out).to_string())
    if not args.skip_models:
        model_died(combined, out, lk)
        model_ped(combined, out)
        clusters(combined, out, lk)
    print(f"\nall outputs in {out}")


if __name__ == "__main__":
    main()
