"""Data mining: classification, clustering and forecasting."""
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import (accuracy_score, confusion_matrix, davies_bouldin_score, f1_score,
                             precision_score, recall_score, roc_auc_score, roc_curve,
                             silhouette_score)
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

SEED = 42
MATERIAL_MAP = {"Concrete": 0, "Semi-concrete": 1, "Light materials": 2}
FEATURES = ["hh_size", "children", "seniors", "pwd", "pregnant_lactating",
            "house_material_score", "dist_to_river_m", "elevation_m"]
FEATURE_LABELS = {"hh_size": "Household size", "children": "Number of children",
                  "seniors": "Has senior citizen", "pwd": "Has person with disability",
                  "pregnant_lactating": "Has pregnant/lactating member",
                  "house_material_score": "House weakness (0=concrete, 2=light)",
                  "dist_to_river_m": "Distance to river (m)", "elevation_m": "Elevation (m)"}
HIGH, MEDIUM = 0.60, 0.30   # probability cut-offs for risk levels


def build_features(households: pd.DataFrame) -> pd.DataFrame:
    X = households.copy()
    X["house_material_score"] = X["house_material"].map(MATERIAL_MAP)
    X = X[["household_id"] + FEATURES].set_index("household_id")
    for c in FEATURES:                       # simple, documented imputation
        X[c] = X[c].fillna(X[c].median())
    return X


def build_target(households: pd.DataFrame, records: pd.DataFrame) -> pd.Series:
    """1 if the household required assistance in at least one past evacuation."""
    ever = records.groupby("household_id")["required_assistance"].max()
    return households.set_index("household_id").index.to_series().map(ever).fillna(0).astype(int)


def risk_level(p: float) -> str:
    return "High" if p >= HIGH else "Medium" if p >= MEDIUM else "Low"


def run_classification(X: pd.DataFrame, y: pd.Series) -> dict:
    if y.nunique() < 2 or y.value_counts().min() < 3:
        return {"error": "Not enough households in each class to train a classifier."}
    folds = int(min(5, y.value_counts().min()))
    cv = StratifiedKFold(n_splits=folds, shuffle=True, random_state=SEED)
    models = {
        "Random Forest": RandomForestClassifier(n_estimators=300, min_samples_leaf=3,
                                                class_weight="balanced", random_state=SEED),
        "Logistic Regression": make_pipeline(StandardScaler(), LogisticRegression(
            max_iter=1000, class_weight="balanced")),
    }
    out = {"folds": folds, "n": len(y), "positives": int(y.sum()), "models": {}}
    for name, m in models.items():
        proba = cross_val_predict(m, X, y, cv=cv, method="predict_proba")[:, 1]
        pred = (proba >= 0.5).astype(int)
        fpr, tpr, _ = roc_curve(y, proba)
        m.fit(X, y)
        if name == "Random Forest":
            imp = pd.Series(m.feature_importances_, index=X.columns)
        else:
            imp = pd.Series(np.abs(m[-1].coef_[0]), index=X.columns)
            imp = imp / imp.sum()
        out["models"][name] = dict(
            proba=pd.Series(proba, index=X.index),
            metrics=dict(Accuracy=accuracy_score(y, pred), Precision=precision_score(y, pred, zero_division=0),
                         Recall=recall_score(y, pred), F1=f1_score(y, pred), ROC_AUC=roc_auc_score(y, proba)),
            confusion=confusion_matrix(y, pred), roc=(fpr, tpr),
            importance=imp.sort_values(ascending=False))
    return out


def run_clustering(X: pd.DataFrame, k: int) -> dict:
    Z = StandardScaler().fit_transform(X)
    sweep = []
    for kk in range(2, 9):
        lab = KMeans(n_clusters=kk, n_init=10, random_state=SEED).fit_predict(Z)
        sweep.append(dict(k=kk, silhouette=silhouette_score(Z, lab), davies_bouldin=davies_bouldin_score(Z, lab)))
    sweep = pd.DataFrame(sweep)
    best_k = int(sweep.loc[sweep.silhouette.idxmax(), "k"])
    km = KMeans(n_clusters=k, n_init=10, random_state=SEED).fit(Z)
    # order clusters by a simple vulnerability index so labels are meaningful and stable
    zdf = pd.DataFrame(Z, columns=X.columns, index=X.index)
    vindex = (zdf.seniors + zdf.pwd + zdf.pregnant_lactating + zdf.children + zdf.house_material_score
              - zdf.dist_to_river_m - zdf.elevation_m)
    order = vindex.groupby(km.labels_).mean().sort_values(ascending=False).index.tolist()
    names = {c: f"C{i + 1}" + (" (highest vulnerability)" if i == 0 else " (lowest vulnerability)" if i == k - 1 else "")
             for i, c in enumerate(order)}
    labels = pd.Series(km.labels_, index=X.index).map(names)
    pcs = PCA(n_components=2, random_state=SEED).fit_transform(Z)
    return dict(labels=labels, sweep=sweep, best_k=best_k, k=k,
                silhouette=float(sweep.set_index("k").loc[k, "silhouette"]) if k >= 2 else np.nan,
                davies_bouldin=float(sweep.set_index("k").loc[k, "davies_bouldin"]),
                pca=pd.DataFrame(pcs, columns=["PC1", "PC2"], index=X.index).assign(cluster=labels))


def describe_clusters(X: pd.DataFrame, labels: pd.Series) -> list[str]:
    """Plain-language description of what makes each cluster different from the barangay average."""
    overall, text = X.mean(), []
    for c in sorted(labels.unique()):
        m = X[labels == c].mean()
        diff = ((m - overall) / (X.std().replace(0, 1))).sort_values(key=abs, ascending=False).head(3)
        bits = [f"{'higher' if v > 0 else 'lower'} {FEATURE_LABELS[f].lower()}" for f, v in diff.items()]
        text.append(f"{c}: {(labels == c).sum()} households; compared with the barangay average they have "
                    + ", ".join(bits) + ".")
    return text


def run_forecast(events: pd.DataFrame, records: pd.DataFrame, horizon: int = 1) -> dict:
    tot = records.groupby("event_id")["evacuees"].sum()
    ev = events.set_index("event_id").join(tot.rename("evacuees")).fillna({"evacuees": 0}).sort_values("event_date")
    s = ev["evacuees"].astype(float).values
    res = {"history": ev.reset_index(), "method": None, "forecast": None, "lower": None, "upper": None}
    if len(s) < 5:
        res["note"] = "Fewer than 5 events: forecasting skipped; only descriptive trends are shown."
        return res
    try:
        from statsmodels.tsa.holtwinters import ExponentialSmoothing
        fit = ExponentialSmoothing(s, trend="add", damped_trend=True, initialization_method="estimated").fit()
        fc = fit.forecast(horizon)
        sd = np.std(s - fit.fittedvalues, ddof=1)
        res["method"] = "Holt exponential smoothing (damped trend)"
    except Exception:
        t = np.arange(len(s)).reshape(-1, 1)
        lr = LinearRegression().fit(t, s)
        fc = lr.predict(np.arange(len(s), len(s) + horizon).reshape(-1, 1))
        sd = np.std(s - lr.predict(t), ddof=2)
        res["method"] = "Linear trend (fallback)"
    res.update(forecast=np.clip(fc, 0, None), lower=np.clip(fc - 1.96 * sd, 0, None), upper=fc + 1.96 * sd)
    res["note"] = ("Interval is approximate (±1.96 × residual standard deviation). With few events, treat the "
                   "forecast as indicative only.")
    return res


def rainfall_model(events: pd.DataFrame, records: pd.DataFrame):
    """Simple scenario estimator: evacuees per event as a function of rainfall."""
    tot = records.groupby("event_id")["evacuees"].sum()
    ev = events.set_index("event_id").join(tot.rename("evacuees")).fillna({"evacuees": 0})
    if len(ev) < 5 or ev.rainfall_mm.nunique() < 3:
        return None
    lr = LinearRegression().fit(ev[["rainfall_mm"]], ev["evacuees"])
    return dict(model=lr, r2=lr.score(ev[["rainfall_mm"]], ev["evacuees"]), n=len(ev))
