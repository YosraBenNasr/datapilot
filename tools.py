"""Outils (tools) que l'agent DataPilot peut appeler."""
import json
import time

import numpy as np
import pandas as pd
from langchain_core.tools import tool
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.metrics import (accuracy_score, f1_score, mean_absolute_error,
                             r2_score, roc_auc_score)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OrdinalEncoder

# Etat partagé (le dataset chargé par l'utilisateur)
STATE = {"df": None}


def set_dataframe(df: pd.DataFrame):
    STATE["df"] = df


def _df() -> pd.DataFrame:
    if STATE["df"] is None:
        raise ValueError("Aucun dataset chargé.")
    return STATE["df"]


@tool
def describe_data() -> str:
    """Décrit le dataset : taille, colonnes, types, valeurs manquantes."""
    df = _df()
    info = {
        "lignes": len(df),
        "colonnes": {c: str(t) for c, t in df.dtypes.items()},
        "valeurs_manquantes": df.isna().sum()[df.isna().sum() > 0].to_dict(),
        "apercu": df.head(3).to_dict(orient="records"),
    }
    return json.dumps(info, default=str, ensure_ascii=False)


@tool
def run_eda() -> str:
    """Analyse exploratoire : statistiques numériques et cardinalité des catégories."""
    df = _df()
    num = df.describe().round(3).to_dict()
    cat = {c: int(df[c].nunique()) for c in df.select_dtypes(exclude="number")}
    corr = df.select_dtypes("number").corr().round(2).to_dict()
    return json.dumps({"stats": num, "cardinalite_cat": cat, "correlations": corr},
                      default=str, ensure_ascii=False)


def _prepare(target: str):
    df = _df().dropna(subset=[target]).copy()
    y = df.pop(target)
    cat_cols = df.select_dtypes(exclude="number").columns
    if len(cat_cols):
        df[cat_cols] = OrdinalEncoder(
            handle_unknown="use_encoded_value", unknown_value=-1
        ).fit_transform(df[cat_cols].astype(str))
    df = df.fillna(df.median(numeric_only=True))
    return df, y


@tool
def train_and_compare(target: str, task: str) -> str:
    """Entraîne TabPFN et les baselines (RandomForest, XGBoost) puis compare.

    Args:
        target: nom de la colonne à prédire.
        task: 'classification' ou 'regression'.
    """
    from tabpfn import TabPFNClassifier, TabPFNRegressor  # import tardif

    X, y = _prepare(target)
    clf = task == "classification"
    if clf:
        y = pd.factorize(y)[0]
    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y if clf else None)
    if len(X_tr) > 10000:  # limite pratique de TabPFN
        X_tr, y_tr = X_tr.iloc[:10000], y_tr[:10000]

    models = {
        "TabPFN": TabPFNClassifier() if clf else TabPFNRegressor(),
        "RandomForest": RandomForestClassifier(200, random_state=42) if clf
        else RandomForestRegressor(200, random_state=42),
    }
    try:
        import xgboost as xgb
        models["XGBoost"] = xgb.XGBClassifier() if clf else xgb.XGBRegressor()
    except ImportError:
        pass

    results = {}
    for name, m in models.items():
        t0 = time.time()
        m.fit(X_tr, y_tr)
        pred = m.predict(X_te)
        if clf:
            r = {"accuracy": accuracy_score(y_te, pred),
                 "f1_macro": f1_score(y_te, pred, average="macro")}
            try:
                proba = m.predict_proba(X_te)
                r["auc"] = (roc_auc_score(y_te, proba[:, 1]) if proba.shape[1] == 2
                            else roc_auc_score(y_te, proba, multi_class="ovr"))
            except Exception:
                pass
        else:
            r = {"r2": r2_score(y_te, pred), "mae": mean_absolute_error(y_te, pred)}
        r["temps_s"] = time.time() - t0
        results[name] = {k: round(float(v), 4) for k, v in r.items()}
    return json.dumps(results, ensure_ascii=False)


@tool
def feature_importance(target: str, task: str) -> str:
    """Donne les 8 variables les plus importantes (RandomForest) pour expliquer la cible."""
    X, y = _prepare(target)
    clf = task == "classification"
    m = (RandomForestClassifier(200, random_state=42) if clf
         else RandomForestRegressor(200, random_state=42))
    m.fit(X, pd.factorize(y)[0] if clf else y)
    imp = pd.Series(m.feature_importances_, X.columns).nlargest(8).round(4)
    return json.dumps(imp.to_dict(), ensure_ascii=False)


@tool
def plot_target(target: str) -> str:
    """Sauvegarde un graphique de la distribution de la cible dans plot.png."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    s = _df()[target]
    plt.figure(figsize=(6, 4))
    (s.value_counts().plot.bar() if s.nunique() < 15 else s.plot.hist(bins=30))
    plt.title(f"Distribution de {target}")
    plt.tight_layout()
    plt.savefig("plot.png")
    plt.close()
    return "Graphique sauvegardé dans plot.png"


ALL_TOOLS = [describe_data, run_eda, plot_target, train_and_compare, feature_importance]
