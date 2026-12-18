"""Decision support: priorities, center load, center assignment and recommended actions."""
import numpy as np
import pandas as pd


def haversine(lat1, lon1, lat2, lon2):
    r = 6371.0
    p1, p2 = np.radians(lat1), np.radians(lat2)
    a = np.sin((p2 - p1) / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(np.radians(lon2 - lon1) / 2) ** 2
    return 2 * r * np.arcsin(np.sqrt(a))


def purok_priority(hh: pd.DataFrame) -> pd.DataFrame:
    g = hh.groupby("purok")
    out = pd.DataFrame({
        "households": g.size(),
        "high_risk": g.apply(lambda d: (d.risk_level == "High").sum(), include_groups=False),
        "avg_risk_probability": g.risk_probability.mean().round(2),
        "seniors": g.seniors.sum(), "pwd": g.pwd.sum(), "pregnant_lactating": g.pregnant_lactating.sum(),
        "avg_distance_to_river_m": g.dist_to_river_m.mean().round(0),
    })
    out["high_risk_share_%"] = (100 * out.high_risk / out.households).round(1)
    out["priority_score"] = (out["avg_risk_probability"] * 60 + out["high_risk_share_%"] * 0.4).round(1)
    out = out.sort_values("priority_score", ascending=False)
    out.insert(0, "priority_rank", range(1, len(out) + 1))
    return out.reset_index()


def center_load(centers: pd.DataFrame, records: pd.DataFrame) -> pd.DataFrame:
    per_ev = records.groupby(["center_id", "event_id"])["evacuees"].sum().reset_index()
    peak = per_ev.groupby("center_id")["evacuees"].max().rename("peak_evacuees")
    avg = per_ev.groupby("center_id")["evacuees"].mean().round(0).rename("avg_evacuees")
    out = centers.set_index("center_id").join(peak).join(avg).fillna({"peak_evacuees": 0, "avg_evacuees": 0})
    out["peak_utilization_%"] = (100 * out.peak_evacuees / out.capacity).round(0)
    out["status"] = np.where(out["peak_utilization_%"] > 100, "Over capacity",
                             np.where(out["peak_utilization_%"] >= 80, "Near capacity", "Within capacity"))
    return out.reset_index()


def assign_centers(hh_high: pd.DataFrame, centers: pd.DataFrame) -> pd.DataFrame:
    """Greedy assignment: highest risk first, nearest center that still has room."""
    remaining = centers.set_index("center_id").capacity.astype(float).to_dict()
    rows = []
    for h in hh_high.sort_values("risk_probability", ascending=False).itertuples():
        d = haversine(h.lat, h.lon, centers.lat.values, centers.lon.values)
        choice, dist = None, None
        for idx in np.argsort(d):
            cid = centers.center_id.iloc[idx]
            if remaining[cid] >= h.hh_size:
                choice, dist = cid, d[idx]
                break
        if choice:
            remaining[choice] -= h.hh_size
        rows.append(dict(household_id=h.household_id, purok=h.purok, members=h.hh_size,
                         risk_probability=round(h.risk_probability, 2),
                         suggested_center=choice or "No space left",
                         distance_km=round(dist, 2) if dist is not None else None))
    out = pd.DataFrame(rows)
    return out.merge(centers[["center_id", "center_name"]], how="left",
                     left_on="suggested_center", right_on="center_id").drop(columns="center_id")


def recommendations(hh, ppri, cload, forecast, total_capacity) -> list[str]:
    recs = []
    if len(ppri):
        top = ppri.head(2)
        recs.append("Prioritize early warning and pre-emptive evacuation in "
                    + " and ".join(top.purok) + ", which have the highest priority scores "
                    "(combining average predicted risk and share of high-risk households).")
    high = hh[hh.risk_level == "High"]
    if len(high):
        recs.append(f"{len(high)} households are classed as high risk "
                    f"({int(high.hh_size.sum())} residents). Assign BDRRMC volunteers to check on them first "
                    f"and use the suggested center assignments in this tab.")
        s, p, w = int(high.seniors.sum()), int(high.pwd.sum()), int(high.pregnant_lactating.sum())
        if s + p + w:
            recs.append(f"Among high-risk households: {s} with seniors, {p} with persons with disability, "
                        f"{w} with pregnant/lactating members. Coordinate with BHWs and the Municipal Health Office "
                        "for medicines, assistive support and a health room at the receiving center.")
    over = cload[cload.status == "Over capacity"]
    if len(over):
        recs.append("Historical peaks exceeded capacity at: " + ", ".join(over.center_name)
                    + ". Identify an additional or alternate center and spread evacuees earlier.")
    weak = cload[(cload.condition == "Needs repair") | (cload.has_water == 0) | (cload.has_toilet == 0)]
    if len(weak):
        recs.append("Include facility repairs or upgrades (water, toilets, structure) for "
                    + ", ".join(weak.center_name) + " in the barangay preparedness plan and budget.")
    if forecast and forecast.get("forecast") is not None:
        f = float(forecast["forecast"][0])
        msg = (f"The time-series forecast suggests roughly {f:,.0f} evacuees in the next comparable event "
               f"(approx. range {float(forecast['lower'][0]):,.0f}-{float(forecast['upper'][0]):,.0f}) against a total "
               f"center capacity of {total_capacity:,}.")
        if float(forecast["upper"][0]) > total_capacity:
            msg += " The upper estimate exceeds capacity, so pre-position supplies and plan overflow space."
        recs.append(msg)
    recs.append("These recommendations are generated from model outputs and are decision aids only; "
                "the BDRRMC should confirm them with local knowledge before acting.")
    return recs
