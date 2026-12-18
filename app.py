"""Evacuation Management and Evacuee Monitoring System with a data mining decision support dashboard.
Barangay Buenasuerte, San Francisco, Agusan del Sur  |  run with:  streamlit run app.py
"""
from datetime import datetime

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from core import data as D
from core import decision as DS
from core import mining as M
from core import reports as R
from core.auth import PERMISSIONS

st.set_page_config(page_title="Evacuation DSS - Brgy. Buenasuerte", page_icon="🏘️", layout="wide")
TITLE = "Evacuation Management and Evacuee Monitoring System"
SUBTITLE = "Barangay Buenasuerte, San Francisco, Agusan del Sur"
VULN = {"Children (under 18)": "children", "Senior citizens": "seniors",
        "Persons with disability": "pwd", "Pregnant/lactating": "pregnant_lactating"}
RISK_COLORS = {"High": "#d73027", "Medium": "#fdae61", "Low": "#4575b4"}


# No login: everyone who opens the app gets full access (administrator role).
user = {"username": "guest", "role": "admin"}
perms = PERMISSIONS[user["role"]]
meta = D.load_meta()


# ----------------------------------------------------------------------- cached analysis
@st.cache_data(show_spinner="Loading data...")
def get_data(version):
    return D.load_all()


@st.cache_data(show_spinner="Training models...")
def get_models(version, k):
    d = D.load_all()
    X = M.build_features(d["households"])
    y = M.build_target(d["households"], d["records"])
    clf = M.run_classification(X, y)
    clu = M.run_clustering(X, k) if len(X) > 10 else None
    return X, y, clf, clu


@st.cache_data(show_spinner=False)
def get_forecast(version):
    d = D.load_all()
    return M.run_forecast(d["events"], d["records"]), M.rainfall_model(d["events"], d["records"])


ver = D.data_version()
d = get_data(ver)
H, C, E, REC, REL = d["households"], d["centers"], d["events"], d["records"], d["relief"]

# ------------------------------------------------------------------------------ sidebar
with st.sidebar:
    st.header("🏘️ Buenasuerte DSS")
    st.divider()
    with st.expander("⚙️ Model settings", expanded=False):
        model_name = st.selectbox("Risk model used for risk levels", ["Random Forest", "Logistic Regression"])
        k_default = 4
        k = st.slider("Number of household clusters (k)", 2, 8, k_default)
        st.caption(f"Risk level: High ≥ {M.HIGH:.0%}, Medium ≥ {M.MEDIUM:.0%} predicted probability.")
    st.subheader("Filters")
    ev_sel = st.multiselect("Event", E.event_name.tolist(), default=E.event_name.tolist())
    dmin, dmax = E.event_date.min().date(), E.event_date.max().date()
    dr = st.date_input("Date range", (dmin, dmax), min_value=dmin, max_value=dmax)
    purok_sel = st.multiselect("Purok", sorted(H.purok.unique()), default=sorted(H.purok.unique()))
    center_sel = st.multiselect("Evacuation center", C.center_name.tolist(), default=C.center_name.tolist())
    vuln_sel = st.multiselect("Vulnerability group", list(VULN), help="Empty = all households")
    risk_sel = st.multiselect("Risk level", ["High", "Medium", "Low"], default=["High", "Medium", "Low"])
    if meta.get("synthetic"):
        st.warning("Demo mode: data in /data is SYNTHETIC.")

# ------------------------------------------------------------------------------- models
X, y, clf, clu = get_models(ver, k)
hh = H.copy().set_index("household_id")
if "error" in clf:
    hh["risk_probability"] = np.nan
    hh["risk_level"] = "Unknown"
else:
    hh["risk_probability"] = clf["models"][model_name]["proba"].reindex(hh.index)
    hh["risk_level"] = hh.risk_probability.map(M.risk_level)
hh["cluster"] = clu["labels"].reindex(hh.index) if clu else "n/a"
hh = hh.reset_index()
forecast, rain_model = get_forecast(ver)

# ------------------------------------------------------------------------------ filtering
dr = dr if isinstance(dr, tuple) and len(dr) == 2 else (dmin, dmax)
hf = hh[hh.purok.isin(purok_sel) & hh.risk_level.isin(risk_sel + ["Unknown"])]
if vuln_sel:
    mask = np.zeros(len(hf), dtype=bool)
    for v in vuln_sel:
        mask |= (hf[VULN[v]] > 0).values
    hf = hf[mask]
ef = E[E.event_name.isin(ev_sel) & E.event_date.between(pd.Timestamp(dr[0]), pd.Timestamp(dr[1]))]
cid_sel = C[C.center_name.isin(center_sel)].center_id
rf = REC[REC.event_id.isin(ef.event_id) & REC.center_id.isin(cid_sel) & REC.household_id.isin(hf.household_id)]
filters_text = (f"events={len(ef)}/{len(E)}, dates {dr[0]} to {dr[1]}, puroks={len(purok_sel)}/{H.purok.nunique()}, "
                f"centers={len(center_sel)}/{len(C)}, vulnerability={', '.join(vuln_sel) or 'all'}, "
                f"risk={', '.join(risk_sel)}")

st.title(TITLE)
st.caption(SUBTITLE)
if meta.get("synthetic"):
    st.warning("This app is running on a SYNTHETIC demo dataset. Charts and model results below are for "
               "demonstration only and are not findings about real residents.")
if hf.empty:
    st.error("No households match the current filters. Adjust the sidebar filters.")
    st.stop()

tab_names = ["1 Data Exploration", "2 Data Mining Analysis", "3 Interactive Visualization",
             "4 Interpretation & Insights", "5 Decision Support", "6 Reporting", "7 Operations"]
tabs = st.tabs(tab_names)

# ======================================================================= 1 DATA EXPLORATION
with tabs[0]:
    c = st.columns(5)
    c[0].metric("Households", f"{len(hf):,}")
    c[1].metric("Residents", f"{int(hf.hh_size.sum()):,}")
    c[2].metric("Events (filtered)", len(ef))
    c[3].metric("Evacuation records", f"{len(rf):,}")
    c[4].metric("Total evacuees (all records)", f"{int(rf.evacuees.sum()):,}")
    st.subheader("Summary statistics (households)")
    st.dataframe(hf[["hh_size", "children", "seniors", "pwd", "pregnant_lactating",
                     "dist_to_river_m", "elevation_m"]].describe().T.round(2))
    a, b = st.columns(2)
    with a:
        by_p = hf.groupby("purok").agg(households=("household_id", "count"), residents=("hh_size", "sum")).reset_index()
        st.plotly_chart(px.bar(by_p, x="purok", y="households", text="households", title="Households per purok"))
        st.plotly_chart(px.histogram(hf, x="dist_to_river_m", nbins=25, title="Distribution: distance to river (m)"))
    with b:
        vc = pd.DataFrame({"group": list(VULN), "households": [int((hf[v] > 0).sum()) for v in VULN.values()]})
        st.plotly_chart(px.bar(vc, x="group", y="households", text="households",
                               title="Households with vulnerable members"))
        st.plotly_chart(px.histogram(hf, x="house_material", color="house_material", title="House construction material"))
    st.subheader("Trend over events")
    tr = rf.groupby("event_id").agg(evacuees=("evacuees", "sum"), households=("household_id", "nunique")).reset_index()
    tr = ef.merge(tr, on="event_id", how="left").fillna({"evacuees": 0, "households": 0}).sort_values("event_date")
    fig = go.Figure()
    fig.add_bar(x=tr.event_date, y=tr.evacuees, name="Evacuees")
    fig.add_scatter(x=tr.event_date, y=tr.rainfall_mm, name="Rainfall (mm)", yaxis="y2", mode="lines+markers")
    fig.update_layout(title="Evacuees per event and rainfall", yaxis2=dict(overlaying="y", side="right", title="mm"),
                      yaxis_title="Evacuees")
    st.plotly_chart(fig)
    st.subheader("Missing-value report")
    miss = []
    for name, df in {"households": H, "evacuation_centers": C, "events": E,
                     "evacuation_records": REC.drop(columns=["checkout"]), "relief_distribution": REL}.items():
        for col, n in df.isna().sum().items():
            if n:
                miss.append(dict(dataset=name, column=col, missing=int(n), percent=round(100 * n / len(df), 1)))
    open_rec = int(REC.checkout.isna().sum())
    if miss:
        st.dataframe(pd.DataFrame(miss))
        st.caption("Missing numeric values are replaced by the median before modeling.")
    else:
        st.success("No missing values in the main datasets.")
    st.caption(f"Evacuation records without check-out (still inside a center): {open_rec}. "
               "They are excluded from length-of-stay calculations.")

# ==================================================================== 2 DATA MINING ANALYSIS
with tabs[1]:
    st.subheader("Classification: household evacuation-assistance priority")
    st.caption("Target = household required assistance in at least one past evacuation. "
               "Input features exclude evacuation history to avoid label leakage. Metrics use stratified "
               "cross-validation (each household is scored by a model that never saw it).")
    if "error" in clf:
        st.error(clf["error"])
    else:
        st.caption(f"{clf['n']} households, {clf['positives']} positives, {clf['folds']}-fold cross-validation. "
                   f"Models: Random Forest and Logistic Regression (class-balanced).")
        mt = pd.DataFrame({n: v["metrics"] for n, v in clf["models"].items()}).T.round(3)
        st.dataframe(mt)
        sel = st.radio("Show details for", list(clf["models"]), horizontal=True,
                       index=list(clf["models"]).index(model_name))
        a, b, c3 = st.columns(3)
        cm = clf["models"][sel]["confusion"]
        with a:
            f = px.imshow(cm, text_auto=True, x=["Pred: no", "Pred: yes"], y=["Actual: no", "Actual: yes"],
                          color_continuous_scale="Blues", title="Confusion matrix")
            st.plotly_chart(f)
        with b:
            f = go.Figure()
            for n, v in clf["models"].items():
                f.add_scatter(x=v["roc"][0], y=v["roc"][1], mode="lines",
                              name=f"{n} (AUC {v['metrics']['ROC_AUC']:.2f})")
            f.add_scatter(x=[0, 1], y=[0, 1], mode="lines", line=dict(dash="dash", color="grey"), name="Chance")
            f.update_layout(title="ROC curve", xaxis_title="False positive rate", yaxis_title="True positive rate")
            st.plotly_chart(f)
        with c3:
            imp = clf["models"][sel]["importance"].rename(index=M.FEATURE_LABELS).reset_index()
            imp.columns = ["feature", "importance"]
            st.plotly_chart(px.bar(imp.sort_values("importance"), x="importance", y="feature", orientation="h",
                                   title="Feature importance" + (" (|coefficient|, normalized)" if sel.startswith("Log") else "")))
    st.divider()
    st.subheader("Clustering: household vulnerability profiles (K-means)")
    if clu:
        m1, m2, m3 = st.columns(3)
        m1.metric("Selected k", clu["k"])
        m2.metric("Silhouette score", f"{clu['silhouette']:.3f}", help="Higher is better (max 1)")
        m3.metric("Davies-Bouldin index", f"{clu['davies_bouldin']:.3f}", help="Lower is better")
        st.caption(f"Best k by silhouette in the 2-8 range: {clu['best_k']}.")
        a, b = st.columns(2)
        with a:
            sw = clu["sweep"]
            f = go.Figure()
            f.add_scatter(x=sw.k, y=sw.silhouette, mode="lines+markers", name="Silhouette")
            f.add_scatter(x=sw.k, y=sw.davies_bouldin, mode="lines+markers", name="Davies-Bouldin", yaxis="y2")
            f.update_layout(title="Choosing k", xaxis_title="k", yaxis_title="Silhouette",
                            yaxis2=dict(overlaying="y", side="right", title="Davies-Bouldin"))
            st.plotly_chart(f)
        with b:
            st.plotly_chart(px.scatter(clu["pca"].sort_values("cluster"), x="PC1", y="PC2", color="cluster",
                                       title="Clusters (PCA projection)"))
    st.divider()
    st.subheader("Forecast: evacuees per event")
    hist = forecast["history"]
    if forecast["forecast"] is None:
        st.info(forecast["note"])
    else:
        f = go.Figure()
        f.add_scatter(x=hist.event_date, y=hist.evacuees, mode="lines+markers", name="Observed")
        nxt = hist.event_date.max() + pd.Timedelta(days=180)
        f.add_scatter(x=[nxt], y=forecast["forecast"], mode="markers", name="Forecast (next event)",
                      marker=dict(size=12, symbol="diamond", color="#d73027"),
                      error_y=dict(type="data", symmetric=False,
                                   array=forecast["upper"] - forecast["forecast"],
                                   arrayminus=forecast["forecast"] - forecast["lower"]))
        f.update_layout(title="Evacuees per event with next-event forecast (plotted ~6 months ahead for display)",
                        yaxis_title="Evacuees")
        st.plotly_chart(f)
        st.caption(f"Method: {forecast['method']}. {forecast['note']}")

# ============================================================== 3 INTERACTIVE VISUALIZATION
with tabs[2]:
    st.subheader("Map of households and evacuation centers")
    color_by = st.radio("Color households by", ["risk_level", "cluster", "purok"], horizontal=True,
                        format_func=lambda s: {"risk_level": "Risk level", "cluster": "Cluster", "purok": "Purok"}[s])
    mp = hf[["household_id", "purok", "hh_size", "risk_level", "cluster", "lat", "lon"]].copy()
    mp["kind"] = "Household"
    mp["size"] = 5
    mp["label"] = mp[color_by].astype(str)
    cm_ = C[C.center_id.isin(cid_sel)].copy()
    cm_["household_id"] = cm_.center_name
    cm_["purok"], cm_["hh_size"] = cm_.purok, cm_.capacity
    cm_["risk_level"] = cm_["cluster"] = "-"
    cm_["kind"], cm_["size"], cm_["label"] = "Evacuation center", 14, "Evacuation center"
    allp = pd.concat([mp, cm_[mp.columns]], ignore_index=True)
    cmap = dict(RISK_COLORS) if color_by == "risk_level" else {}
    cmap["Evacuation center"] = "#000000"
    new_api = hasattr(px, "scatter_map")          # plotly >= 5.24
    mapfn = px.scatter_map if new_api else px.scatter_mapbox
    kw = dict(lat="lat", lon="lon", color="label", size="size", size_max=14, zoom=14, height=520,
              hover_name="household_id", hover_data={"purok": True, "hh_size": True, "risk_level": True,
                                                     "cluster": True, "size": False, "label": False,
                                                     "lat": False, "lon": False},
              color_discrete_map=cmap)
    fig = mapfn(allp, **kw)
    if new_api:
        fig.update_layout(map_style="open-street-map")
    else:
        fig.update_layout(mapbox_style="open-street-map")
    fig.update_layout(margin=dict(l=0, r=0, t=0, b=0), legend_title="")
    st.plotly_chart(fig)
    st.caption("Coordinates in the demo dataset are approximate/synthetic. Use surveyed or GPS-verified points for real data.")
    a, b = st.columns(2)
    with a:
        pr = hf.groupby(["purok", "risk_level"]).size().reset_index(name="households")
        st.plotly_chart(px.bar(pr, x="purok", y="households", color="risk_level", color_discrete_map=RISK_COLORS,
                               title="Risk level by purok"))
    with b:
        ev2 = rf.groupby("event_id").evacuees.sum().reset_index().merge(ef, on="event_id").sort_values("event_date")
        st.plotly_chart(px.scatter(ev2, x="rainfall_mm", y="evacuees", size="evacuees", color="hazard_type",
                                   hover_name="event_name", title="Evacuees vs rainfall by event"))
    cc = rf.merge(C[["center_id", "center_name"]], on="center_id").groupby(["event_id", "center_name"]).evacuees.sum().reset_index()
    cc = cc.merge(ef[["event_id", "event_date"]], on="event_id").sort_values("event_date")
    st.plotly_chart(px.line(cc, x="event_date", y="evacuees", color="center_name", markers=True,
                            title="Comparison of evacuees per center across events"))
    st.subheader("Drill-down: barangay → purok → household group → households")
    dp = st.selectbox("Purok", ["(all puroks)"] + sorted(hf.purok.unique()))
    sub = hf if dp == "(all puroks)" else hf[hf.purok == dp]
    cl = sub.groupby(["cluster", "risk_level"]).size().reset_index(name="households")
    st.plotly_chart(px.bar(cl, x="cluster", y="households", color="risk_level", color_discrete_map=RISK_COLORS,
                           title=f"Household groups in {dp}"))
    dg = st.selectbox("Household group (cluster)", ["(all groups)"] + sorted(sub.cluster.astype(str).unique()))
    sub2 = sub if dg == "(all groups)" else sub[sub.cluster == dg]
    st.dataframe(sub2[["household_id", "purok", "hh_size", "children", "seniors", "pwd", "pregnant_lactating",
                       "house_material", "dist_to_river_m", "risk_probability", "risk_level", "cluster"]]
                 .sort_values("risk_probability", ascending=False).round(2))

# ============================================================ 4 INTERPRETATION AND INSIGHTS
with tabs[3]:
    st.subheader("What the data mining results say")
    st.caption("Plain-language explanations generated from the current data and filters. "
               "Associations are statistical patterns, not proof of cause.")
    if "error" not in clf:
        imp = clf["models"]["Random Forest"]["importance"].head(3)
        names = ", ".join(M.FEATURE_LABELS[i].lower() for i in imp.index)
        st.markdown(f"**Factors most associated with needing assistance (Random Forest):** {names}. "
                    f"Together they account for {imp.sum():.0%} of the model's total feature importance.")
        lvl = hf.risk_level.value_counts()
        st.markdown(f"**Risk distribution (filtered households):** "
                    + ", ".join(f"{lvl.get(l, 0)} {l.lower()}" for l in ["High", "Medium", "Low"]) + ".")
        best = max(clf["models"].items(), key=lambda kv: kv[1]["metrics"]["F1"])
        st.markdown(f"**Model quality:** {best[0]} had the best F1 ({best[1]['metrics']['F1']:.2f}) and recall "
                    f"({best[1]['metrics']['Recall']:.2f}). Recall matters most here: it is the share of households "
                    "that really needed help and were flagged by the model.")
    if clu:
        st.markdown("**Household clusters:**")
        for line in M.describe_clusters(X, clu["labels"]):
            st.markdown(f"- {line}")
        st.markdown(f"Cluster quality: silhouette {clu['silhouette']:.2f} (values near 0 mean clusters overlap; "
                    "treat the groups as rough profiles, not strict categories).")
    pp = DS.purok_priority(hf)
    st.markdown(f"**Purok pattern:** {pp.iloc[0].purok} has the highest priority score "
                f"({pp.iloc[0].high_risk} high-risk of {pp.iloc[0].households} households).")
    if forecast["forecast"] is not None:
        st.markdown(f"**Trend:** the forecast for the next comparable event is about "
                    f"{float(forecast['forecast'][0]):,.0f} evacuees (approx. {float(forecast['lower'][0]):,.0f}-"
                    f"{float(forecast['upper'][0]):,.0f}).")
    st.subheader("Data quality notes")
    notes = [f"{len(H)} households, {len(REC)} evacuation records across {len(E)} events.",
             "Small numbers of events limit forecasting reliability.",
             "The target label depends on how consistently past assistance was recorded."]
    if meta.get("synthetic"):
        notes.insert(0, "SYNTHETIC demo data: results do not describe real households.")
    for n in notes:
        st.markdown(f"- {n}")

# ================================================================== 5 DECISION SUPPORT
cl_load = DS.center_load(C, rf if len(rf) else REC)
total_cap = int(C.capacity.sum())
ppri = DS.purok_priority(hf)
recs = DS.recommendations(hf, ppri, cl_load, forecast, total_cap)
with tabs[4]:
    st.subheader("Purok priority for early warning and assistance")
    st.dataframe(ppri)
    st.plotly_chart(px.bar(ppri, x="purok", y="priority_score", color="high_risk", text="priority_rank",
                           title="Priority score by purok (label = rank)"))
    st.subheader("Priority households")
    n_top = st.slider("Show top N households", 10, 100, 25, step=5)
    pri = hf.sort_values("risk_probability", ascending=False).head(n_top)
    st.dataframe(pri[["household_id", "purok", "hh_size", "children", "seniors", "pwd", "pregnant_lactating",
                      "house_material", "dist_to_river_m", "risk_probability", "risk_level", "cluster"]].round(2))
    st.subheader("Evacuation center load vs capacity")
    cl2 = cl_load.copy()
    f = go.Figure()
    f.add_bar(x=cl2.center_name, y=cl2.capacity, name="Capacity")
    f.add_bar(x=cl2.center_name, y=cl2.peak_evacuees, name="Peak evacuees (historical)")
    f.update_layout(barmode="group", yaxis_title="Persons")
    st.plotly_chart(f)
    st.dataframe(cl2[["center_name", "capacity", "avg_evacuees", "peak_evacuees", "peak_utilization_%", "status",
                      "condition"]])
    if rain_model:
        st.markdown("**Scenario estimator** (simple regression of evacuees on rainfall)")
        rain = st.slider("Expected rainfall (mm)", 20, 500, 150, step=10)
        est = float(rain_model["model"].predict(pd.DataFrame({"rainfall_mm": [rain]}))[0])
        st.metric("Estimated evacuees", f"{max(est, 0):,.0f}", delta=f"capacity {total_cap:,}", delta_color="off")
        st.caption(f"Based on {rain_model['n']} events (R² = {rain_model['r2']:.2f}). Indicative only; "
                   "extrapolating beyond observed rainfall is unreliable.")
    st.subheader("Suggested center assignment for high-risk households")
    assign = DS.assign_centers(hf[hf.risk_level == "High"], C)
    if assign.empty:
        st.info("No high-risk households in the current selection.")
    else:
        st.caption("Greedy rule: highest risk first, nearest center with remaining capacity.")
        st.dataframe(assign)
        st.bar_chart(assign.groupby("center_name", dropna=False).members.sum())
    st.subheader("Recommended actions")
    for r in recs:
        st.markdown(f"- {r}")

# ======================================================================== 6 REPORTING
with tabs[5]:
    st.subheader("Downloadable reports")
    st.caption(f"Filters applied: {filters_text}")
    kpis = [f"Households in selection: {len(hf)} ({int(hf.hh_size.sum())} residents)",
            f"High-risk households: {int((hf.risk_level == 'High').sum())}",
            f"Events in selection: {len(ef)}; evacuation records: {len(rf)}",
            f"Total center capacity: {total_cap}"]
    if "error" not in clf:
        mm = clf["models"][model_name]["metrics"]
        kpis.append(f"Risk model: {model_name} (CV recall {mm['Recall']:.2f}, F1 {mm['F1']:.2f}, AUC {mm['ROC_AUC']:.2f})")
    for kp in kpis:
        st.markdown(f"- {kp}")
    sheets = {"Priority households": hf.sort_values("risk_probability", ascending=False).drop(columns=["lat", "lon"]).round(3),
              "Purok priority": ppri, "Center load": cl_load.drop(columns=["lat", "lon"]),
              "Center assignment": assign if not assign.empty else pd.DataFrame({"note": ["none"]}),
              "Recommendations": pd.DataFrame({"recommendation": recs})}
    if "error" not in clf:
        sheets["Model metrics"] = pd.DataFrame({n: v["metrics"] for n, v in clf["models"].items()}).T.round(3).reset_index(names="model")
    a, b = st.columns(2)
    stamp = datetime.now().strftime("%Y%m%d_%H%M")
    a.download_button("⬇️ Excel report", R.build_excel(sheets), f"evacuation_dss_report_{stamp}.xlsx",
                      "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")
    b.download_button("⬇️ PDF summary", R.build_pdf(f"{TITLE} - {SUBTITLE}", filters_text, kpis, recs, ppri,
                                                   bool(meta.get("synthetic"))),
                      f"evacuation_dss_summary_{stamp}.pdf", "application/pdf")
    st.markdown("**Audience:** BDRRMC, Barangay Council and MDRRMO of San Francisco.")

# ===================================================================== 7 OPERATIONS
with tabs[6]:
    st.subheader("Evacuation operations")
    ops = [("occupancy", "Live occupancy"), ("checkin", "Check-in"), ("checkout", "Check-out"),
           ("relief", "Relief distribution"), ("register", "Register household"), ("event", "New event")]
    allowed = [(k_, n_) for k_, n_ in ops if k_ in perms]
    sub = st.tabs([n_ for _, n_ in allowed])
    keys = [k_ for k_, _ in allowed]

    def refresh(msg):
        st.cache_data.clear()
        st.session_state["flash"] = msg
        st.rerun()

    if "flash" in st.session_state:
        st.success(st.session_state.pop("flash"))

    ev_all = E.sort_values("event_date", ascending=False)
    ev_label = dict(zip(ev_all.event_id, ev_all.event_name))
    hid_list = H.household_id.tolist()

    with sub[keys.index("occupancy")]:
        opn = REC[REC.checkout.isna()]
        occ = opn.groupby("center_id").evacuees.sum()
        sp = opn.merge(H, on="household_id").groupby("center_id").agg(
            households=("household_id", "nunique"), seniors=("seniors", "sum"), pwd=("pwd", "sum"),
            pregnant=("pregnant_lactating", "sum"), children=("children", "sum"))
        if opn.empty:
            st.info("No one is currently checked in. Use Check-in when evacuees arrive.")
        for r in C.itertuples():
            n = int(occ.get(r.center_id, 0))
            st.markdown(f"**{r.center_name}** - {n} / {r.capacity} persons")
            st.progress(min(n / r.capacity, 1.0))
            if r.center_id in sp.index:
                s = sp.loc[r.center_id]
                st.caption(f"{int(s.households)} households | special needs: {int(s.seniors)} with seniors, "
                           f"{int(s.pwd)} with PWD, {int(s.pregnant)} pregnant/lactating, {int(s.children)} children")
        st.metric("Total currently sheltered", int(occ.sum()))

    if "checkin" in keys:
        with sub[keys.index("checkin")]:
            with st.form("checkin_form", clear_on_submit=True):
                ev_id = st.selectbox("Event", ev_all.event_id, format_func=ev_label.get)
                hid = st.selectbox("Household", hid_list, help="Type to search by household ID")
                hrow = H[H.household_id == hid].iloc[0]
                cid = st.selectbox("Evacuation center", C.center_id,
                                   format_func=lambda x: C.set_index("center_id").center_name[x])
                nev = st.number_input("Number of evacuees", 1, 30, int(hrow.hh_size))
                need = st.checkbox("Requires special assistance")
                st.caption(f"{hrow.purok} | seniors: {hrow.seniors}, PWD: {hrow.pwd}, pregnant/lactating: {hrow.pregnant_lactating}")
                if st.form_submit_button("Check in"):
                    dup = REC[(REC.event_id == ev_id) & (REC.household_id == hid) & REC.checkout.isna()]
                    if len(dup):
                        st.error("This household is already checked in for this event.")
                    else:
                        D.check_in(ev_id, hid, cid, nev, need)
                        refresh(f"{hid} checked in.")

    if "checkout" in keys:
        with sub[keys.index("checkout")]:
            opn = REC[REC.checkout.isna()].merge(C[["center_id", "center_name"]], on="center_id")
            if opn.empty:
                st.info("Nobody to check out.")
            else:
                opn["label"] = opn.record_id + " | " + opn.household_id + " | " + opn.center_name + " | " + opn.evacuees.astype(str) + " persons"
                chosen = st.multiselect("Select records to check out", opn.record_id,
                                        format_func=dict(zip(opn.record_id, opn.label)).get)
                if st.button("Check out selected") and chosen:
                    refresh(f"{D.check_out(chosen)} record(s) checked out.")

    if "relief" in keys:
        with sub[keys.index("relief")]:
            with st.form("relief_form", clear_on_submit=True):
                ev_id = st.selectbox("Event", ev_all.event_id, format_func=ev_label.get, key="rel_ev")
                hid = st.selectbox("Household", hid_list, key="rel_hh")
                item = st.selectbox("Item", ["Food pack", "Water (liters)", "Hygiene kit", "Blanket/mat", "Medicine", "Other"])
                qty = st.number_input("Quantity", 1, 500, 1)
                if st.form_submit_button("Log distribution"):
                    D.add_relief(ev_id, hid, item, qty)
                    refresh("Relief distribution logged.")
            st.markdown("**Recent distributions**")
            st.dataframe(REL.sort_values("date", ascending=False).head(20))

    if "register" in keys:
        with sub[keys.index("register")]:
            with st.form("reg_form", clear_on_submit=True):
                c1, c2 = st.columns(2)
                purok = c1.selectbox("Purok", sorted(H.purok.unique()))
                size = c2.number_input("Household size", 1, 20, 4)
                kids = c1.number_input("Children (under 18)", 0, 15, 0)
                sen = c2.checkbox("Has senior citizen")
                pw = c1.checkbox("Has person with disability")
                pg = c2.checkbox("Has pregnant/lactating member")
                mat = c1.selectbox("House material", list(M.MATERIAL_MAP))
                liv = c2.selectbox("Livelihood", ["Farming", "Fishing", "Small business", "Labor/Employed", "None/Dependent"])
                dist = c1.number_input("Distance to river (m)", 0, 5000, 300)
                elev = c2.number_input("Elevation (m)", 0.0, 500.0, 15.0)
                lat = c1.number_input("Latitude", value=float(H.lat.mean()), format="%.6f")
                lon = c2.number_input("Longitude", value=float(H.lon.mean()), format="%.6f")
                if st.form_submit_button("Register household"):
                    new = D.add_household(purok=purok, hh_size=size, children=kids, seniors=int(sen), pwd=int(pw),
                                          pregnant_lactating=int(pg), house_material=mat, dist_to_river_m=dist,
                                          elevation_m=elev, livelihood=liv, lat=lat, lon=lon)
                    refresh(f"Household {new} registered.")

    if "event" in keys:
        with sub[keys.index("event")]:
            with st.form("event_form", clear_on_submit=True):
                nm = st.text_input("Event name", placeholder="e.g. Flood (Jan 2027)")
                hz = st.selectbox("Hazard type", ["Heavy rain", "Flood", "Typhoon/Flood", "Landslide", "Other"])
                dt = st.date_input("Event date", datetime.now().date())
                rn = st.number_input("Rainfall (mm)", 0.0, 1000.0, 0.0)
                if st.form_submit_button("Create event") and nm.strip():
                    D.add_event(nm.strip(), hz, dt, rn)
                    refresh("Event created.")
    st.caption("Note: on Streamlit Community Cloud the file system is temporary, so records entered there are lost "
               "on restart. Use a database (PostgreSQL) or a local/barangay server for permanent storage.")
