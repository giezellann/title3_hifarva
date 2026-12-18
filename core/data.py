"""Loading and saving of the CSV datasets (all data lives in /data)."""
import json
from datetime import datetime
from pathlib import Path

import pandas as pd

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
FILES = {
    "households": "households.csv",
    "centers": "evacuation_centers.csv",
    "events": "events.csv",
    "records": "evacuation_records.csv",
    "relief": "relief_distribution.csv",
}
HOUSEHOLD_COLS = ["household_id", "purok", "hh_size", "children", "seniors", "pwd",
                  "pregnant_lactating", "house_material", "dist_to_river_m", "elevation_m",
                  "livelihood", "lat", "lon"]


def data_version() -> tuple:
    """Changes whenever a CSV changes, so cached analyses refresh automatically."""
    return tuple((DATA_DIR / f).stat().st_mtime_ns for f in FILES.values())


def load_meta() -> dict:
    p = DATA_DIR / "meta.json"
    return json.loads(p.read_text()) if p.exists() else {"synthetic": False}


def load_all() -> dict:
    d = {k: pd.read_csv(DATA_DIR / f) for k, f in FILES.items()}
    d["events"]["event_date"] = pd.to_datetime(d["events"]["event_date"])
    d["records"]["checkin"] = pd.to_datetime(d["records"]["checkin"], errors="coerce")
    d["records"]["checkout"] = pd.to_datetime(d["records"]["checkout"], errors="coerce")
    d["relief"]["date"] = pd.to_datetime(d["relief"]["date"], errors="coerce")
    return d


def _append(key: str, row: dict) -> None:
    path = DATA_DIR / FILES[key]
    df = pd.read_csv(path)
    df = pd.concat([df, pd.DataFrame([row])], ignore_index=True)
    df.to_csv(path, index=False)


def _next_id(key: str, col: str, prefix: str, width: int) -> str:
    df = pd.read_csv(DATA_DIR / FILES[key])
    nums = pd.to_numeric(df[col].astype(str).str.extract(r"(\d+)$")[0], errors="coerce")
    return f"{prefix}-{int(nums.max() if len(nums) and nums.notna().any() else 0) + 1:0{width}d}"


def add_household(**kw) -> str:
    hid = _next_id("households", "household_id", "HH", 4)
    row = {c: kw.get(c) for c in HOUSEHOLD_COLS}
    row["household_id"] = hid
    _append("households", row)
    return hid


def add_event(name, hazard, date, rainfall) -> str:
    eid = _next_id("events", "event_id", "EV", 2)
    _append("events", dict(event_id=eid, event_name=name, hazard_type=hazard,
                           event_date=pd.Timestamp(date).strftime("%Y-%m-%d"), rainfall_mm=rainfall))
    return eid


def check_in(event_id, household_id, center_id, evacuees, required_assistance) -> str:
    rid = _next_id("records", "record_id", "ER", 5)
    _append("records", dict(record_id=rid, event_id=event_id, household_id=household_id,
                            center_id=center_id, evacuees=int(evacuees),
                            checkin=datetime.now().strftime("%Y-%m-%d %H:%M"), checkout=None,
                            required_assistance=int(required_assistance)))
    return rid


def check_out(record_ids) -> int:
    path = DATA_DIR / FILES["records"]
    df = pd.read_csv(path)
    mask = df.record_id.isin(record_ids) & df.checkout.isna()
    df.loc[mask, "checkout"] = datetime.now().strftime("%Y-%m-%d %H:%M")
    df.to_csv(path, index=False)
    return int(mask.sum())


def add_relief(event_id, household_id, item, quantity) -> str:
    rid = _next_id("relief", "relief_id", "RL", 5)
    _append("relief", dict(relief_id=rid, event_id=event_id, household_id=household_id, item=item,
                           quantity=int(quantity), date=datetime.now().strftime("%Y-%m-%d")))
    return rid
