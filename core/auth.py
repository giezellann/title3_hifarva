"""Simple role-based login using salted SHA-256 hashes stored in data/users.csv."""
import hashlib

import pandas as pd

from .data import DATA_DIR

# What each role may do inside the Operations tab.
PERMISSIONS = {
    "admin": {"occupancy", "checkin", "checkout", "relief", "register", "event"},
    "staff": {"occupancy", "checkin", "checkout", "relief", "register", "event"},
    "center_manager": {"occupancy", "checkin", "checkout", "relief"},
    "viewer": {"occupancy"},
}
ROLE_LABELS = {"admin": "Administrator", "staff": "BDRRMC staff",
               "center_manager": "Evacuation center manager", "viewer": "Viewer"}


def authenticate(username: str, password: str):
    users = pd.read_csv(DATA_DIR / "users.csv", dtype=str)
    row = users[users.username == username.strip()]
    if row.empty:
        return None
    r = row.iloc[0]
    if hashlib.sha256((r.salt + password).encode()).hexdigest() == r.password_hash:
        return {"username": r.username, "role": r.role}
    return None
