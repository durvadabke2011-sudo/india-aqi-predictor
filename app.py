import streamlit as st
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
import os

from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler

# ── Page config ────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Air Quality India",
    page_icon="🌿",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ── File paths ─────────────────────────────────────────────────────────────────
BASE_DIR         = os.path.dirname(os.path.abspath(__file__))
CITY_DAY_PATH    = os.path.join(BASE_DIR, "city_day.csv")
STATION_DAY_PATH = os.path.join(BASE_DIR, "station_day.csv")
STATIONS_PATH    = os.path.join(BASE_DIR, "stations.csv")
# Optional hourly files (if user downloads from Kaggle)
CITY_HOUR_PATH    = os.path.join(BASE_DIR, "city_hour.csv")
STATION_HOUR_PATH = os.path.join(BASE_DIR, "station_hour.csv")

POLLUTANT_COLS = ['PM2.5','PM10','NO','NO2','NOx','NH3','CO','SO2','O3','Benzene','Toluene','Xylene']
TARGET         = 'AQI'

# ── Load & merge all available CSVs ───────────────────────────────────────────
@st.cache_resource
def load_and_train():

    frames   = []
    loaded   = []
    missing  = []

    # 1. city_day.csv
    if os.path.exists(CITY_DAY_PATH):
        cd = pd.read_csv(CITY_DAY_PATH)
        cd['Source'] = 'city_day'
        frames.append(cd[['City','Date'] + POLLUTANT_COLS + ['AQI','AQI_Bucket','Source']])
        loaded.append('city_day.csv')
    else:
        missing.append('city_day.csv')

    # 2. station_day.csv + stations.csv (merge to get City)
    if os.path.exists(STATION_DAY_PATH) and os.path.exists(STATIONS_PATH):
        sd  = pd.read_csv(STATION_DAY_PATH)
        st_ = pd.read_csv(STATIONS_PATH)
        sd  = sd.merge(st_[['StationId','City','State']], on='StationId', how='left')
        sd['Source'] = 'station_day'
        cols_present = ['City','Date'] + [c for c in POLLUTANT_COLS if c in sd.columns] + ['AQI','Source']
        if 'AQI_Bucket' in sd.columns:
            cols_present.append('AQI_Bucket')
        frames.append(sd[cols_present])
        loaded.append('station_day.csv + stations.csv')
    else:
        if not os.path.exists(STATION_DAY_PATH): missing.append('station_day.csv')
        if not os.path.exists(STATIONS_PATH):    missing.append('stations.csv')

    # 3. city_hour.csv (optional)
    if os.path.exists(CITY_HOUR_PATH):
        ch = pd.read_csv(CITY_HOUR_PATH)
        ch['Source'] = 'city_hour'
        cols = ['City','Date'] + [c for c in POLLUTANT_COLS if c in ch.columns] + ['AQI','Source']
        if 'AQI_Bucket' in ch.columns: cols.append('AQI_Bucket')
        frames.append(ch[cols])
        loaded.append('city_hour.csv')
    else:
        missing.append('city_hour.csv (optional — download from Kaggle)')

    # 4. station_hour.csv (optional)
    if os.path.exists(STATION_HOUR_PATH) and os.path.exists(STATIONS_PATH):
        sh  = pd.read_csv(STATION_HOUR_PATH)
        st_ = pd.read_csv(STATIONS_PATH)
        sh  = sh.merge(st_[['StationId','City','State']], on='StationId', how='left')
        sh['Source'] = 'station_hour'
        cols = ['City','Date'] + [c for c in POLLUTANT_COLS if c in sh.columns] + ['AQI','Source']
        if 'AQI_Bucket' in sh.columns: cols.append('AQI_Bucket')
        frames.append(sh[cols])
        loaded.append('station_hour.csv')
    else:
        missing.append('station_hour.csv (optional — download from Kaggle)')

    if not frames:
        return None

    # ── Combine all sources ────────────────────────────────────────────────────
    df = pd.concat(frames, ignore_index=True)

    # ── Cleaning ───────────────────────────────────────────────────────────────
    # standardise column names to lowercase
    df.columns = df.columns.str.strip().str.lower().str.replace(" ", "_")
    target_lc = 'aqi'

    if 'city' in df.columns:
        df['city'] = df['city'].str.strip().str.title()
    if 'date' in df.columns:
        df['date'] = pd.to_datetime(df['date'], errors='coerce')

    # fill missing numerics with median, categoricals with mode
    num_cols = df.select_dtypes(include=['float64','int64']).columns
    cat_cols = df.select_dtypes(include=['object']).columns
    for col in num_cols:
        df[col] = df[col].fillna(df[col].median())
    for col in cat_cols:
        if df[col].mode().empty: continue
        df[col] = df[col].fillna(df[col].mode()[0])

    # remove duplicates
    before_dup = len(df)
    df = df.drop_duplicates()

    # outlier removal (IQR) on numeric columns
    num_cols = df.select_dtypes(include=['float64','int64']).columns
    for col in num_cols:
        Q1, Q3 = df[col].quantile(0.25), df[col].quantile(0.75)
        IQR    = Q3 - Q1
        df     = df[(df[col] >= Q1 - 1.5*IQR) & (df[col] <= Q3 + 1.5*IQR)]

    # drop rows where target is still missing
    df = df.dropna(subset=[target_lc])

    cities = sorted(df['city'].dropna().unique().tolist())

    # ── Feature engineering ────────────────────────────────────────────────────
    drop_cols = [c for c in ['date','aqi_bucket','source','state'] if c in df.columns]
    X = df.drop(columns=[target_lc] + drop_cols)
    y = df[target_lc].reset_index(drop=True)

    X = pd.get_dummies(X, drop_first=True).astype(int)
    feature_cols = X.columns.tolist()

    scaler   = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    X        = pd.DataFrame(X_scaled, columns=feature_cols)
    X        = X.reset_index(drop=True)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    # ── Train models ───────────────────────────────────────────────────────────
    lr = LinearRegression()
    dt = DecisionTreeRegressor(random_state=42)
    rf = RandomForestRegressor(random_state=42)
    lr.fit(X_train, y_train)
    dt.fit(X_train, y_train)
    rf.fit(X_train, y_train)

    y_pred_lr = lr.predict(X_test)
    y_pred_dt = dt.predict(X_test)
    y_pred_rf = rf.predict(X_test)

    results_df = pd.DataFrame({
        "Model":    ["Linear Regression","Decision Tree","Random Forest"],
        "R2 Score": [round(r2_score(y_test, p), 4) for p in [y_pred_lr, y_pred_dt, y_pred_rf]],
        "RMSE":     [round(np.sqrt(mean_squared_error(y_test, p)), 4) for p in [y_pred_lr, y_pred_dt, y_pred_rf]],
        "MAE":      [round(mean_absolute_error(y_test, p), 4)  for p in [y_pred_lr, y_pred_dt, y_pred_rf]],
    })

    corr_matrix = df.corr(numeric_only=True)

    fi = pd.DataFrame({"Feature": feature_cols,
                       "Importance": rf.feature_importances_})
    fi = fi.sort_values("Importance", ascending=False).reset_index(drop=True)

    return {
        "df":           df,
        "X":            X,
        "y":            y,
        "y_test":       y_test,
        "y_pred_rf":    y_pred_rf,
        "rf":           rf,
        "scaler":       scaler,
        "feature_cols": feature_cols,
        "cities":       cities,
        "results_df":   results_df,
        "corr_matrix":  corr_matrix,
        "fi":           fi,
        "loaded":       loaded,
        "missing":      missing,
        "before_dup":   before_dup,
        "final_rows":   len(df),
    }

# ── AQI bucket ─────────────────────────────────────────────────────────────────
def aqi_bucket(aqi):
    if   aqi <= 50:  return "Good",         "🟢", "#2e7d32"
    elif aqi <= 100: return "Satisfactory", "🟡", "#f9a825"
    elif aqi <= 200: return "Moderate",     "🟠", "#ef6c00"
    elif aqi <= 300: return "Poor",         "🔴", "#c62828"
    elif aqi <= 400: return "Very Poor",    "🟣", "#6a1b9a"
    else:            return "Severe",       "⚫", "#212121"

AQI_ADVICE = {
    "Good":         "Air quality is satisfactory. Enjoy outdoor activities.",
    "Satisfactory": "Air quality is acceptable. Sensitive individuals may notice minor effects.",
    "Moderate":     "People with lung or heart disease may experience breathing discomfort.",
    "Poor":         "Breathing discomfort to most people on prolonged exposure. Limit outdoor time.",
    "Very Poor":    "Respiratory illness likely on prolonged outdoor exposure. Avoid going outside.",
    "Severe":       "Health impact even on light physical activity. Stay indoors and wear a mask.",
}

# ── Sidebar ─────────────────────────────────────────────────────────────────────
st.sidebar.title("🌿 Air Quality India")
st.sidebar.markdown("---")
page = st.sidebar.radio(
    "Navigate",
    ["🏠 Home", "🔮 Predict AQI"],
    label_visibility="collapsed"
)
st.sidebar.markdown("---")
st.sidebar.caption(
    "**Dataset:** Air Quality Data in India\n\n"
    "**Source:** Kaggle — rohanrao\n\n"
    "**Period:** 2015 – 2020\n\n"
    "**Files used:** city_day.csv, station_day.csv, stations.csv\n\n"
    "**Optional:** city_hour.csv, station_hour.csv"
)

# ── Load data ───────────────────────────────────────────────────────────────────
with st.spinner("Loading datasets and training models..."):
    data = load_and_train()

if data is None:
    st.error(
        "**No CSV files found.**\n\n"
        f"Please place your CSV files in:\n\n`{BASE_DIR}`\n\n"
        "Required: `city_day.csv`, `station_day.csv`, `stations.csv`\n\n"
        "Optional: `city_hour.csv`, `station_hour.csv`"
    )
    st.stop()

# ══════════════════════════════════════════════════════════════════════════════
#  HOME PAGE
# ══════════════════════════════════════════════════════════════════════════════
if page == "🏠 Home":

    st.title("🌿 Air Quality Analysis — India (2015–2020)")
    st.markdown(
        "This app loads and merges **all available air quality CSV files**, cleans the data, "
        "trains three machine learning models, and lets you predict the **Air Quality Index (AQI)** "
        "from pollutant readings."
    )

    # ── Files loaded banner ────────────────────────────────────────────────────
    st.markdown("#### 📂 Data Sources Loaded")
    col_a, col_b = st.columns(2)
    with col_a:
        for f in data["loaded"]:
            st.success(f"✅ {f}")
    with col_b:
        for f in data["missing"]:
            st.warning(f"⚠️ Missing: {f}")

    st.markdown("---")

    # ── Key metrics ────────────────────────────────────────────────────────────
    df = data["df"]
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("📄 Total Records (after cleaning)", f"{data['final_rows']:,}")
    c2.metric("🏙️ Cities Covered",                 len(data["cities"]))
    c3.metric("📊 Features for ML",                len(data["feature_cols"]))
    c4.metric("🎯 Best Model R²",                  data["results_df"]["R2 Score"].max())

    st.markdown("---")

    # ── How data is merged ─────────────────────────────────────────────────────
    st.subheader("🔗 How All Files Are Combined")
    st.markdown("""
| File | Role | How it's used |
|------|------|--------------|
| `city_day.csv` | Daily city-level AQI readings | Loaded directly — main training data |
| `station_day.csv` | Daily station-level readings | Merged with `stations.csv` to get City name, then combined |
| `stations.csv` | Station metadata | Provides City & State for each StationId |
| `city_hour.csv` *(optional)* | Hourly city-level readings | Added if present — same columns as city_day |
| `station_hour.csv` *(optional)* | Hourly station-level readings | Merged with stations.csv then added |

All sources are stacked into one combined DataFrame → cleaned → outliers removed → model trained.
""")

    st.markdown("---")

    # ── What is AQI ────────────────────────────────────────────────────────────
    st.subheader("📖 What is AQI?")
    st.markdown(
        "The **Air Quality Index (AQI)** is a number used by government agencies to communicate "
        "how polluted the air is. The higher the AQI, the greater the health concern."
    )
    aqi_table = pd.DataFrame({
        "Range":    ["0–50","51–100","101–200","201–300","301–400","401+"],
        "Category": ["Good","Satisfactory","Moderate","Poor","Very Poor","Severe"],
        "Health Impact": [
            "Minimal impact",
            "Minor breathing discomfort to sensitive people",
            "Breathing discomfort to people with lung/heart disease",
            "Breathing discomfort to most people on prolonged exposure",
            "Respiratory illness on prolonged exposure",
            "Health impact even on light physical activity"
        ]
    })
    st.table(aqi_table)

    st.markdown("---")

    # ── Pollutants ─────────────────────────────────────────────────────────────
    st.subheader("🧪 Pollutants in the Dataset")
    c1, c2 = st.columns(2)
    with c1:
        st.markdown("""
| Pollutant | Full Name | Main Source |
|-----------|-----------|-------------|
| **PM2.5** | Fine Particulate Matter | Vehicle exhaust, burning |
| **PM10**  | Coarse Particulate Matter | Dust, construction |
| **NO**    | Nitric Oxide | Vehicle engines |
| **NO2**   | Nitrogen Dioxide | Combustion |
| **NOx**   | Nitrogen Oxides | NO + NO2 combined |
| **NH3**   | Ammonia | Agriculture, fertilizers |
""")
    with c2:
        st.markdown("""
| Pollutant | Full Name | Main Source |
|-----------|-----------|-------------|
| **CO**      | Carbon Monoxide | Incomplete combustion |
| **SO2**     | Sulphur Dioxide | Industry, power plants |
| **O3**      | Ozone | Sunlight + vehicle exhaust |
| **Benzene** | Benzene | Petrol, cigarette smoke |
| **Toluene** | Toluene | Paints, adhesives |
| **Xylene**  | Xylene | Paints, solvents |
""")

    st.markdown("---")

    # ── Data overview charts ────────────────────────────────────────────────────
    st.subheader("📊 Data Overview")

    tab1, tab2, tab3 = st.tabs(["City Distribution", "AQI Distribution", "Source Breakdown"])

    with tab1:
        city_counts = df['city'].value_counts()
        fig, ax = plt.subplots(figsize=(12, 4))
        ax.bar(city_counts.index, city_counts.values, color='steelblue')
        ax.set_xticklabels(city_counts.index, rotation=90, fontsize=8)
        ax.set_title("Records per City (all sources combined)")
        ax.set_ylabel("Count")
        plt.tight_layout()
        st.pyplot(fig)
        plt.close()

    with tab2:
        fig, ax = plt.subplots(figsize=(9, 4))
        ax.hist(df['aqi'].dropna(), bins=50, color='#ef6c00', edgecolor='white')
        ax.set_title("AQI Distribution")
        ax.set_xlabel("AQI")
        ax.set_ylabel("Frequency")
        plt.tight_layout()
        st.pyplot(fig)
        plt.close()

    with tab3:
        if 'source' in df.columns:
            src_counts = df['source'].value_counts()
            fig, ax = plt.subplots(figsize=(6, 4))
            ax.pie(src_counts.values, labels=src_counts.index, autopct='%1.1f%%',
                   colors=['#1565c0','#43a047','#ef6c00','#6a1b9a'])
            ax.set_title("Records by Source File")
            plt.tight_layout()
            st.pyplot(fig)
            plt.close()
        else:
            st.info("Source column not available.")

    st.markdown("---")

    # ── Model results ──────────────────────────────────────────────────────────
    st.subheader("🤖 Model Performance")
    st.markdown("Trained on **80%** of combined data, tested on **20%**. Random Forest performs best.")

    st.dataframe(data["results_df"].set_index("Model"), use_container_width=True)

    fig, ax = plt.subplots(figsize=(9, 4))
    data["results_df"].set_index("Model").plot(
        kind='bar', ax=ax, color=['#43a047','#ef6c00','#1565c0']
    )
    ax.set_title("Model Comparison — R2, RMSE, MAE")
    ax.set_ylabel("Score")
    plt.xticks(rotation=0)
    plt.tight_layout()
    st.pyplot(fig)
    plt.close()

    st.markdown("---")

    # ── Correlation heatmap ────────────────────────────────────────────────────
    st.subheader("🔥 Correlation Heatmap")
    st.markdown("How strongly each pollutant is related to AQI and to each other.")
    fig2, ax2 = plt.subplots(figsize=(12, 7))
    sns.heatmap(data["corr_matrix"], annot=True, cmap='coolwarm', fmt=".2f", ax=ax2)
    ax2.set_title("Correlation Heatmap (all combined data)")
    plt.tight_layout()
    st.pyplot(fig2)
    plt.close()

    st.markdown("---")

    # ── Feature importance ─────────────────────────────────────────────────────
    st.subheader("⭐ Top Features Affecting AQI")
    fi = data["fi"].head(12)
    fig3, ax3 = plt.subplots(figsize=(9, 5))
    ax3.barh(fi["Feature"], fi["Importance"], color='#1565c0')
    ax3.invert_yaxis()
    ax3.set_title("Top Feature Importances (Random Forest)")
    ax3.set_xlabel("Importance Score")
    plt.tight_layout()
    st.pyplot(fig3)
    plt.close()

    st.markdown("---")

    # ── Actual vs Predicted ────────────────────────────────────────────────────
    st.subheader("🎯 Actual vs Predicted AQI (Random Forest — test set)")
    y_t = data["y_test"]
    y_p = data["y_pred_rf"]
    fig4, ax4 = plt.subplots(figsize=(7, 5))
    ax4.scatter(y_t, y_p, alpha=0.25, color='steelblue', s=15)
    ax4.plot([y_t.min(), y_t.max()], [y_t.min(), y_t.max()], 'r--', lw=2)
    ax4.set_title("Actual vs Predicted AQI")
    ax4.set_xlabel("Actual AQI")
    ax4.set_ylabel("Predicted AQI")
    plt.tight_layout()
    st.pyplot(fig4)
    plt.close()

    st.markdown("---")
    st.markdown("👈 **Go to Predict AQI** in the sidebar to make your own prediction.")


# ══════════════════════════════════════════════════════════════════════════════
#  PREDICT PAGE
# ══════════════════════════════════════════════════════════════════════════════
elif page == "🔮 Predict AQI":

    st.title("🔮 Predict AQI")
    st.markdown(
        "Select a city and enter pollutant readings. "
        "The **Random Forest** model (trained on all combined data) predicts the AQI instantly."
    )
    st.markdown("---")

    cities       = data["cities"]
    feature_cols = data["feature_cols"]
    scaler       = data["scaler"]
    rf           = data["rf"]
    df           = data["df"]

    with st.form("predict_form"):
        st.subheader("📍 Select City")
        city = st.selectbox("City", cities)

        st.subheader("🧪 Enter Pollutant Values (µg/m³ unless noted)")
        st.caption("Fields are pre-filled with the median values for the selected city from the training data.")

        city_df = df[df['city'] == city]
        def med(col):
            c = col.lower()
            return float(round(city_df[c].median(), 2)) if c in city_df.columns and not city_df[c].isna().all() else 0.0

        c1, c2, c3 = st.columns(3)
        with c1:
            pm25    = st.number_input("PM2.5",   min_value=0.0, value=med('pm2.5'),   step=0.1)
            pm10    = st.number_input("PM10",    min_value=0.0, value=med('pm10'),    step=0.1)
            no      = st.number_input("NO",      min_value=0.0, value=med('no'),      step=0.1)
            no2     = st.number_input("NO2",     min_value=0.0, value=med('no2'),     step=0.1)
        with c2:
            nox     = st.number_input("NOx",     min_value=0.0, value=med('nox'),     step=0.1)
            nh3     = st.number_input("NH3",     min_value=0.0, value=med('nh3'),     step=0.1)
            co      = st.number_input("CO (mg/m³)", min_value=0.0, value=med('co'),   step=0.01)
            so2     = st.number_input("SO2",     min_value=0.0, value=med('so2'),     step=0.1)
        with c3:
            o3      = st.number_input("O3",      min_value=0.0, value=med('o3'),      step=0.1)
            benzene = st.number_input("Benzene", min_value=0.0, value=med('benzene'), step=0.01)
            toluene = st.number_input("Toluene", min_value=0.0, value=med('toluene'), step=0.01)
            xylene  = st.number_input("Xylene",  min_value=0.0, value=med('xylene'),  step=0.01)

        submitted = st.form_submit_button("🔮 Predict AQI", use_container_width=True)

    if submitted:
        # build input row
        row = {col: 0 for col in feature_cols}
        inputs = {
            'pm2.5': pm25, 'pm10': pm10, 'no': no, 'no2': no2,
            'nox': nox,   'nh3': nh3,   'co': co,  'so2': so2,
            'o3': o3,     'benzene': benzene, 'toluene': toluene, 'xylene': xylene
        }
        for k, v in inputs.items():
            if k in row: row[k] = v

        city_col = f"city_{city}"
        if city_col in row:
            row[city_col] = 1

        X_input        = pd.DataFrame([row])[feature_cols]
        X_input_scaled = pd.DataFrame(scaler.transform(X_input), columns=feature_cols)
        predicted_aqi  = rf.predict(X_input_scaled)[0]

        label, icon, color = aqi_bucket(predicted_aqi)

        st.markdown("---")
        st.subheader("📊 Prediction Result")

        r1, r2, r3 = st.columns(3)
        r1.metric("🏙️ City",          city)
        r2.metric("💨 Predicted AQI", f"{predicted_aqi:.1f}")
        r3.metric("📋 Category",      f"{icon} {label}")

        st.markdown(
            f"""
            <div style="background:{color}22;border-left:6px solid {color};
                        padding:16px 20px;border-radius:8px;margin-top:12px;">
              <h3 style="color:{color};margin:0;">{icon} AQI {predicted_aqi:.1f} — {label}</h3>
              <p style="margin:6px 0 0 0;font-size:15px;">{AQI_ADVICE[label]}</p>
            </div>
            """,
            unsafe_allow_html=True
        )

        st.markdown("---")

        # input summary table
        st.subheader("📋 Input Summary")
        summary = pd.DataFrame({
            "Pollutant": ["PM2.5","PM10","NO","NO2","NOx","NH3","CO","SO2","O3","Benzene","Toluene","Xylene"],
            "Value You Entered": [pm25,pm10,no,no2,nox,nh3,co,so2,o3,benzene,toluene,xylene],
            "City Median":       [med(p) for p in ["pm2.5","pm10","no","no2","nox","nh3","co","so2","o3","benzene","toluene","xylene"]],
            "Unit": ["µg/m³","µg/m³","µg/m³","µg/m³","µg/m³","µg/m³","mg/m³","µg/m³","µg/m³","µg/m³","µg/m³","µg/m³"]
        })
        st.dataframe(summary.set_index("Pollutant"), use_container_width=True)

        # AQI gauge
        st.subheader("📈 AQI Scale")
        fig, ax = plt.subplots(figsize=(10, 1.6))
        segs = [(50,"#2e7d32"),(100,"#f9a825"),(200,"#ef6c00"),
                (300,"#c62828"),(400,"#6a1b9a"),(500,"#212121")]
        prev = 0
        for end, clr in segs:
            ax.barh(0, end-prev, left=prev, color=clr, height=0.5)
            prev = end
        ax.axvline(min(predicted_aqi, 500), color='white', lw=3, ls='--')
        ax.set_xlim(0, 500)
        ax.set_yticks([])
        labels_pos = [(25,"Good"),(75,"Satisfactory"),(150,"Moderate"),
                      (250,"Poor"),(350,"Very Poor"),(450,"Severe")]
        for val, lbl in labels_pos:
            ax.text(val, -0.45, lbl, ha='center', va='top', fontsize=7,
                    color='white', fontweight='bold')
        ax.set_title(f"Your AQI: {predicted_aqi:.1f}  |  {icon} {label}", fontsize=11)
        ax.axis('off')
        plt.tight_layout()
        st.pyplot(fig)
        plt.close()

        st.markdown("---")
        st.info("💡 City medians are computed from all available data sources combined.")
