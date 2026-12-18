# Evacuation Management and Evacuee Monitoring System with Decision Support Dashboard
Barangay Buenasuerte, San Francisco, Agusan del Sur - Capstone Project 1 prototype (Streamlit)

The app loads its data from the CSV files in `data/`, so nothing has to be uploaded. It implements the
dashboard in Section 7 of the proposal: a sidebar with filters, six analysis tabs and an Operations tab.

## Run it
```bash
python -m venv .venv
.venv\Scripts\activate          # Windows   (macOS/Linux: source .venv/bin/activate)
pip install -r requirements.txt
streamlit run app.py
```
Open http://localhost:8501. There is no login: the app opens straight to the dashboard with full access.

## IMPORTANT: the included data is SYNTHETIC
`data/` contains randomly generated demo records (320 households, 12 events, 4 centers). They exist only so the
dashboard works out of the box. Model results on them mean nothing about real residents. Do not present them as findings.

To use real data: replace the CSVs with anonymized barangay records (same column names), then set
`"synthetic": false` in `data/meta.json` to remove the demo warnings.

## Files
- `app.py` - dashboard and operations module (tabs 1-7)
- `core/mining.py` - Random Forest, Logistic Regression, K-means, Holt forecast, rainfall scenario model
- `core/decision.py` - purok priority, center load, center assignment, recommended actions
- `core/reports.py` - Excel and PDF reports
- `core/data.py` - CSV read/write; `core/auth.py` - optional role permissions (login is disabled)
- `data/*.csv` - households, evacuation_centers, events, evacuation_records, relief_distribution, users
- `scripts/generate_sample_data.py` - regenerates the synthetic data

## Data columns (what real data must contain)
- households.csv: household_id, purok, hh_size, children, seniors, pwd, pregnant_lactating (0/1 flags for the last three),
  house_material (Concrete / Semi-concrete / Light materials), dist_to_river_m, elevation_m, livelihood, lat, lon
- evacuation_centers.csv: center_id, center_name, capacity, purok, lat, lon, has_water, has_toilet, has_power, has_health_room, condition
- events.csv: event_id, event_name, hazard_type, event_date, rainfall_mm
- evacuation_records.csv: record_id, event_id, household_id, center_id, evacuees, checkin, checkout, required_assistance (0/1)
- relief_distribution.csv: relief_id, event_id, household_id, item, quantity, date

Keep personal identifiers (names, contact numbers) out of these files, in line with the Data Privacy Act of 2012.

## Method notes
- Classification target: household required assistance in at least one past evacuation. Features exclude evacuation
  history to avoid leakage. Risk probabilities come from cross-validation, so each household is scored by a model that did not train on it.
- Clustering: K-means on standardized household features; clusters are ordered by a simple vulnerability index.
- Forecast: Holt damped-trend smoothing on evacuees per event (needs at least 5 events).
- Recommendations are rule-based outputs from the models; they support, not replace, BDRRMC judgment.

## Deployment notes
- Streamlit Community Cloud: push this folder to GitHub, then deploy `app.py`. Its disk is temporary, so records entered
  in the Operations tab will be lost when the app restarts. For permanent storage use PostgreSQL (replace the functions in `core/data.py`)
  or run the app on a local/barangay computer.
- The CSV storage is single-user friendly; simultaneous edits by many users need a real database.
