"""Generate a SYNTHETIC demo dataset for the Barangay Buenasuerte evacuation DSS.

All records are randomly generated for demonstration only. They are NOT real
residents, events or findings. Replace the CSV files in /data with real
(anonymized) barangay records before using the system for actual decisions.
"""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

rng = np.random.default_rng(2026)
DATA = Path(__file__).resolve().parent.parent / "data"
DATA.mkdir(exist_ok=True)


def sigmoid(x):
    return 1 / (1 + np.exp(-x))


# ---------------------------------------------------------------- households
N = 320
puroks = [f"Purok {i}" for i in range(1, 8)]
purok_river_mean = {"Purok 1": 90, "Purok 2": 160, "Purok 3": 260, "Purok 4": 380,
                    "Purok 5": 520, "Purok 6": 700, "Purok 7": 900}
purok_center = {p: (8.5000 + 0.0025 * (i // 3), 125.9680 + 0.0030 * (i % 3))
                for i, p in enumerate(puroks)}
rows = []
for i in range(N):
    p = rng.choice(puroks, p=[.17, .16, .16, .15, .14, .12, .10])
    dist = max(20, rng.normal(purok_river_mean[p], 70))
    elev = max(2, 40 - dist / 25 + rng.normal(0, 3))
    hh = int(np.clip(rng.poisson(3.2) + 1, 1, 10))
    children = int(min(hh - 1, rng.binomial(max(hh - 1, 0), .35))) if hh > 1 else 0
    seniors = int(rng.random() < .22)
    pwd = int(rng.random() < .09)
    preg = int(rng.random() < .10)
    mat_p = [.45, .35, .20] if dist > 300 else [.15, .35, .50]
    mat = rng.choice(["Concrete", "Semi-concrete", "Light materials"], p=mat_p)
    liv = rng.choice(["Farming", "Fishing", "Small business", "Labor/Employed", "None/Dependent"],
                     p=[.35, .12, .15, .28, .10])
    lat0, lon0 = purok_center[p]
    rows.append(dict(household_id=f"HH-{i+1:04d}", purok=p, hh_size=hh, children=children,
                     seniors=seniors, pwd=pwd, pregnant_lactating=preg, house_material=mat,
                     dist_to_river_m=round(dist), elevation_m=round(elev, 1), livelihood=liv,
                     lat=round(lat0 + rng.normal(0, .0009), 6), lon=round(lon0 + rng.normal(0, .0009), 6)))
hh = pd.DataFrame(rows)
# a few realistic gaps so the missing-value report has something to show
hh.loc[rng.choice(N, 6, replace=False), "livelihood"] = np.nan
hh.loc[rng.choice(N, 4, replace=False), "elevation_m"] = np.nan
hh.to_csv(DATA / "households.csv", index=False)

# ------------------------------------------------------------------- centers
centers = pd.DataFrame([
    ["EC-01", "Buenasuerte Elementary School", 250, "Purok 4", 8.5030, 125.9710, 1, 1, 1, 1, "Good"],
    ["EC-02", "Barangay Covered Court", 150, "Purok 3", 8.5005, 125.9700, 1, 1, 0, 0, "Fair"],
    ["EC-03", "Day Care Center", 60, "Purok 6", 8.5055, 125.9680, 1, 0, 0, 0, "Fair"],
    ["EC-04", "Multi-Purpose Hall", 120, "Purok 5", 8.5040, 125.9740, 1, 1, 1, 0, "Needs repair"],
], columns=["center_id", "center_name", "capacity", "purok", "lat", "lon", "has_water",
            "has_toilet", "has_power", "has_health_room", "condition"])
centers.to_csv(DATA / "evacuation_centers.csv", index=False)

# -------------------------------------------------------------------- events
n_ev = 12
dates = pd.to_datetime(sorted(rng.choice(pd.date_range("2019-01-15", "2025-12-15"), n_ev, replace=False)))
rain = np.round(rng.gamma(3.0, 45, n_ev) + 40)
hazards = np.where(rain > 190, "Typhoon/Flood", np.where(rain > 120, "Flood", "Heavy rain"))
events = pd.DataFrame(dict(event_id=[f"EV-{i+1:02d}" for i in range(n_ev)],
                           event_name=[f"{h} ({d:%b %Y})" for h, d in zip(hazards, dates)],
                           hazard_type=hazards, event_date=dates.strftime("%Y-%m-%d"),
                           rainfall_mm=rain))
events.to_csv(DATA / "events.csv", index=False)

# -------------------------------------------------------- household risk model
mat_w = hh.house_material.map({"Concrete": 0, "Semi-concrete": .5, "Light materials": 1.0})
risk = (-2.0 + 1.1 * hh.seniors + 0.9 * hh.pwd + 0.8 * hh.pregnant_lactating
        + 0.35 * (hh.children >= 2) + 1.2 * mat_w
        + 1.5 * (hh.dist_to_river_m < 150) + 0.7 * ((hh.dist_to_river_m >= 150) & (hh.dist_to_river_m < 300))
        + rng.normal(0, .5, N))

recs, rid = [], 1
sev_all = (rain - rain.min()) / (rain.max() - rain.min())
for e, d, sev in zip(events.event_id, dates, sev_all):
    p_ev = sigmoid(risk + 2.2 * sev - 0.6)
    for j, h in hh.iterrows():
        if rng.random() < p_ev[j]:
            dists = np.hypot(centers.lat - h.lat, centers.lon - h.lon) + rng.normal(0, .0007, len(centers))
            c = centers.center_id.iloc[int(np.argmin(dists))]
            cin = d + pd.Timedelta(hours=int(rng.integers(5, 20)))
            cout = cin + pd.Timedelta(hours=int(rng.integers(20, 96)))
            req = int(rng.random() < sigmoid(risk[j] - 2.0))
            recs.append(dict(record_id=f"ER-{rid:05d}", event_id=e, household_id=h.household_id,
                             center_id=c, evacuees=int(max(1, h.hh_size - rng.integers(0, 2))),
                             checkin=cin.strftime("%Y-%m-%d %H:%M"), checkout=cout.strftime("%Y-%m-%d %H:%M"),
                             required_assistance=req))
            rid += 1
pd.DataFrame(recs).to_csv(DATA / "evacuation_records.csv", index=False)

# ------------------------------------------------------------------- relief
rel, k = [], 1
evd = events.set_index("event_id").event_date.to_dict()
for r in pd.DataFrame(recs).itertuples():
    if rng.random() < .8:
        for item, q in [("Food pack", 1), ("Water (liters)", int(rng.integers(6, 16)))]:
            rel.append(dict(relief_id=f"RL-{k:05d}", event_id=r.event_id, household_id=r.household_id,
                            item=item, quantity=q, date=evd[r.event_id]))
            k += 1
pd.DataFrame(rel).to_csv(DATA / "relief_distribution.csv", index=False)

# -------------------------------------------------------------------- users
def mk(user, pw, role):
    salt = hashlib.sha256(user.encode()).hexdigest()[:16]
    return dict(username=user, salt=salt, password_hash=hashlib.sha256((salt + pw).encode()).hexdigest(), role=role)

pd.DataFrame([mk("admin", "admin123", "admin"), mk("bdrrmc", "staff123", "staff"),
              mk("center", "center123", "center_manager"), mk("viewer", "viewer123", "viewer")]
             ).to_csv(DATA / "users.csv", index=False)

(DATA / "meta.json").write_text(json.dumps({
    "synthetic": True,
    "barangay": "Buenasuerte, San Francisco, Agusan del Sur",
    "note": "Randomly generated demo data. Set synthetic to false after loading real, anonymized records."}, indent=2))
print("done:", len(hh), "households,", len(recs), "evacuation records,", len(rel), "relief rows")
