# Air Quality Analysis — India (2015–2020)

A Streamlit web app + Jupyter notebook that loads ALL available air quality CSV files,
merges them, trains ML models, and predicts AQI.

---

## Folder Structure

```
air_quality_project/
├── app.py                ← Streamlit app (Home + Predict pages)
├── Air_Quality.ipynb     ← Full analysis notebook
├── requirements.txt
├── README.md
│
│── city_day.csv          ← INCLUDED (daily city-level data)
├── station_day.csv       ← INCLUDED (daily station-level data)
├── stations.csv          ← INCLUDED (station metadata)
│
├── city_hour.csv         ← OPTIONAL — download from Kaggle
└── station_hour.csv      ← OPTIONAL — download from Kaggle
```

**Download optional files from:**
https://www.kaggle.com/datasets/rohanrao/air-quality-data-in-india

---

## How All Files Are Used

| File | Role |
|------|------|
| `city_day.csv` | Daily AQI per city — loaded directly |
| `station_day.csv` | Daily AQI per station — merged with stations.csv to get City name |
| `stations.csv` | Maps StationId → City, State |
| `city_hour.csv` | Hourly city data — added if present (same columns as city_day) |
| `station_hour.csv` | Hourly station data — merged with stations.csv then added |

All sources are stacked → cleaned → outliers removed → one model trained on everything.

---

## How to Run

```bash
# 1. Install requirements
pip install -r requirements.txt

# 2. Run the app
streamlit run app.py
```

Open http://localhost:8501 in your browser.

---

## Pages

### Home
- Files loaded / missing status
- Dataset stats (rows, cities, features, best R2)
- How all files are merged (explained)
- AQI category table
- All 12 pollutants explained
- City distribution, AQI distribution, source breakdown charts
- Model comparison (R2, RMSE, MAE)
- Correlation heatmap
- Feature importance
- Actual vs Predicted scatter

### Predict AQI
- Select city (dropdown)
- Enter 12 pollutant values (pre-filled with city medians from all data)
- Instant prediction with color-coded result
- Input vs city median comparison table
- Visual AQI gauge bar

---

## Bug Fixed in Code

Original: `mean_squared_error(..., squared=False)` — removed in sklearn 1.4+
Fixed to: `np.sqrt(mean_squared_error(...))` — works in all versions
