"""
data_prep.py - load each raw CSV and turn it into a clean, all-numeric table.

Every clean table has the same shape:
  * one column per feature listed in config.DISEASES[disease]["features"]
  * a final column called the disease's target, with 1 = disease, 0 = no disease
  * missing values are left as NaN; they are filled later inside the model
    pipeline (SimpleImputer) so that the filling is learned from training data only.

Run on its own to write the clean files and print a short summary:
    python -m src.data_prep
"""
import numpy as np
import pandas as pd

from src.config import CLEAN_DIR, DISEASES, RAW_DIR, feature_names


def _strip_text(df):
    """Remove stray spaces / tab characters inside text cells (the CKD file has 'ckd\\t')."""
    for col in df.columns:
        if df[col].dtype == object or str(df[col].dtype).startswith("str"):
            df[col] = df[col].astype("string").str.strip()
    return df


def clean_diabetes(raw):
    df = raw.drop(columns=["ID"], errors="ignore").copy()
    # All columns are already numeric survey codes. Nothing is missing.
    df["Diabetes_binary"] = df["Diabetes_binary"].astype(int)
    return df


def clean_heart(raw):
    df = raw.copy()
    # 'num' is 0 (no disease) to 4 (severe). Most studies treat any value > 0 as disease.
    df["target"] = (df["num"] > 0).astype(int)
    df = df.drop(columns=["num"])
    # 'ca' and 'thal' have a few missing values (6 rows in total); keep them as NaN.
    return df


def clean_kidney(raw):
    df = _strip_text(raw.copy())
    maps = {
        "rbc": {"normal": 0, "abnormal": 1},
        "pc": {"normal": 0, "abnormal": 1},
        "pcc": {"notpresent": 0, "present": 1},
        "ba": {"notpresent": 0, "present": 1},
        "htn": {"no": 0, "yes": 1},
        "dm": {"no": 0, "yes": 1},
        "cad": {"no": 0, "yes": 1},
        "appet": {"good": 0, "poor": 1},
        "pe": {"no": 0, "yes": 1},
        "ane": {"no": 0, "yes": 1},
    }
    for col, mapping in maps.items():
        df[col] = df[col].map(mapping).astype(float)
    df["target"] = df["class"].map({"ckd": 1, "notckd": 0}).astype(int)
    df = df.drop(columns=["class"])
    # Every other column is numeric already; force it in case of stray text.
    for col in df.columns:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    return df


def clean_liver(raw):
    df = _strip_text(raw.copy())
    df = df.rename(columns={"A/G Ratio": "AG_Ratio"})
    df["Gender"] = df["Gender"].map({"Female": 0, "Male": 1}).astype(float)
    # 'Selector' is 1 = liver patient, 2 = not a liver patient.
    df["target"] = (df["Selector"] == 1).astype(int)
    # 4 rows are missing the A/G ratio; kept as NaN for the imputer.
    return df.drop(columns=["Selector"])


def clean_maternal(raw):
    df = _strip_text(raw.copy())
    # More than half the rows are exact copies of another row. Keeping them would
    # let the same patient appear in both train and test, so remove them.
    df = df.drop_duplicates().copy()
    df.loc[df["HeartRate"] < 40, "HeartRate"] = np.nan  # e.g. 7 bpm is a typo
    # RiskLevel: low / mid / high. Target = high risk (1) vs low or mid (0).
    df["target"] = (df["RiskLevel"] == "high risk").astype(int)
    return df.drop(columns=["RiskLevel"])


THYROID_COLUMNS = [
    "age", "sex", "on_thyroxine", "query_on_thyroxine", "on_antithyroid", "sick", "pregnant",
    "thyroid_surgery", "I131", "query_hypothyroid", "query_hyperthyroid", "lithium", "goitre",
    "tumor", "hypopituitary", "psych", "TSH_measured", "TSH", "T3_measured", "T3",
    "TT4_measured", "TT4", "T4U_measured", "T4U", "FTI_measured", "FTI", "TBG_measured", "TBG",
    "referral_source", "diagnosis"]


def clean_thyroid(raw):
    # The .data file has no header and uses "?" for missing; load_clean re-reads it.
    df = raw.copy()
    # diagnosis looks like "-[840801013]" or "G|K[...]". "X|Y" means "more likely Y",
    # so keep the last part. Letters A-D = hyperthyroid, E-H = hypothyroid,
    # "-" = no thyroid condition. Rows with only other comments (binding protein,
    # other illness, treatment notes) are not clearly either, so they are dropped.
    dx = df["diagnosis"].str.extract(r"^([^\[]*)\[", expand=False).str.split("|").str[-1]
    dysfunction = dx.str.contains("[A-H]", regex=True)
    healthy = dx == "-"
    df = df[dysfunction | healthy].copy()
    df["target"] = dysfunction[dysfunction | healthy].astype(int)
    df["sex"] = df["sex"].map({"F": 0, "M": 1}).astype(float)
    for col in THYROID_FEATURE_FLAGS:
        df[col] = df[col].map({"f": 0, "t": 1}).astype(float)
    df.loc[df["age"] > 100, "age"] = np.nan  # a few impossible ages such as 455
    return df


THYROID_FEATURE_FLAGS = ["on_thyroxine", "on_antithyroid", "sick", "pregnant", "thyroid_surgery",
                         "I131", "lithium", "goitre", "tumor", "hypopituitary", "psych"]


CLEANERS = {"diabetes": clean_diabetes, "heart": clean_heart, "kidney": clean_kidney,
            "liver": clean_liver, "maternal": clean_maternal, "thyroid": clean_thyroid}


def load_clean(disease, with_groups=False):
    """Return (X, y) for a disease, cleaned and in the column order from config.

    with_groups=True also returns a person id for each row, for datasets where one
    person has several rows (none of the current six; returns None).
    """
    cfg = DISEASES[disease]
    if disease == "thyroid":  # raw text file without a header row
        raw = pd.read_csv(RAW_DIR / cfg["raw_file"], header=None,
                          names=THYROID_COLUMNS, na_values="?")
    else:
        raw = pd.read_csv(RAW_DIR / cfg["raw_file"])
    df = CLEANERS[disease](raw)
    X = df[feature_names(disease)].astype(float)
    y = df[cfg["target"]].astype(int)
    if with_groups:
        groups = df[cfg["group"]] if cfg.get("group") else None
        return X, y, groups
    return X, y


def summary(disease, X, y):
    return {
        "disease": disease,
        "rows": len(X),
        "features": X.shape[1],
        "positive_rate": round(float(y.mean()), 3),
        "missing_cells": int(X.isna().sum().sum()),
        "missing_pct": round(float(X.isna().mean().mean() * 100), 1),
    }


if __name__ == "__main__":
    CLEAN_DIR.mkdir(parents=True, exist_ok=True)
    rows = []
    for d in DISEASES:
        X, y = load_clean(d)
        out = X.copy()
        out[DISEASES[d]["target"]] = y
        out.to_csv(CLEAN_DIR / f"{d}_clean.csv", index=False)
        rows.append(summary(d, X, y))
    print(pd.DataFrame(rows).to_string(index=False))
