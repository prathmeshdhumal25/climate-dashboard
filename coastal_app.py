import datetime
import inspect
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import requests
import streamlit as st
import streamlit.components.v1 as components
from sklearn.ensemble import (
    ExtraTreesRegressor,
    HistGradientBoostingRegressor,
    RandomForestRegressor,
)
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.multioutput import MultiOutputRegressor

try:
    from xgboost import XGBRegressor
    HAS_XGB = True
except ImportError:
    HAS_XGB = False


# ==============================================================================
# PAGE CONFIG & STYLES
# ==============================================================================
st.set_page_config(
    page_title="CoastalPulse AI | India Coastal Climate, AQI & ML Forecaster",
    page_icon="🌊",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    .hero-box {
        background: linear-gradient(135deg, #06182d 0%, #0b486b 55%, #127681 100%);
        padding: 1.4rem 1.8rem;
        border-radius: 14px;
        color: #ffffff;
        margin-bottom: 1rem;
        box-shadow: 0 6px 18px rgba(0, 0, 0, 0.2);
    }
    .hero-box h1 { color: #ffffff !important; margin: 0; font-size: 1.8rem; }
    .hero-box p { color: #d8f3ff; margin: 0.35rem 0 0 0; font-size: 0.95rem; }
    .pill {
        display: inline-block;
        padding: 0.2rem 0.7rem;
        border-radius: 999px;
        font-size: 0.78rem;
        font-weight: 600;
        background: rgba(255, 255, 255, 0.16);
        color: #e6f9ff;
        margin-bottom: 0.4rem;
    }
    .card-crit {
        background: rgba(239, 68, 68, 0.15);
        border-left: 5px solid #ef4444;
        padding: 0.8rem 1rem;
        border-radius: 8px;
        margin-bottom: 0.55rem;
    }
    .card-warn {
        background: rgba(245, 158, 11, 0.15);
        border-left: 5px solid #f59e0b;
        padding: 0.8rem 1rem;
        border-radius: 8px;
        margin-bottom: 0.55rem;
    }
    .card-safe {
        background: rgba(34, 197, 94, 0.15);
        border-left: 5px solid #22c55e;
        padding: 0.8rem 1rem;
        border-radius: 8px;
        margin-bottom: 0.55rem;
    }
    @keyframes pulseAlert {
        0% { box-shadow: 0 0 0 0 rgba(239, 68, 68, 0.55); }
        70% { box-shadow: 0 0 0 10px rgba(239, 68, 68, 0); }
        100% { box-shadow: 0 0 0 0 rgba(239, 68, 68, 0); }
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# ==============================================================================
# VERSION-SAFE UI RENDER HELPERS
# ==============================================================================
def show_chart(fig, key=None):
    kwargs = {"key": key} if key is not None else {}
    try:
        return st.plotly_chart(fig, width="stretch", **kwargs)
    except TypeError:
        return st.plotly_chart(fig, use_container_width=True, **kwargs)


def show_clickable_map(fig, key="india_coastal_map"):
    extra = {"key": key}
    if "on_select" in inspect.signature(st.plotly_chart).parameters:
        extra["on_select"] = "rerun"
        extra["selection_mode"] = "points"
    try:
        return st.plotly_chart(fig, width="stretch", **extra)
    except TypeError:
        return st.plotly_chart(fig, use_container_width=True, **extra)


def show_table(df):
    try:
        st.dataframe(df, width="stretch", hide_index=True)
    except TypeError:
        st.dataframe(df, use_container_width=True, hide_index=True)


def get_clicked_city(map_state, valid_cities):
    if not map_state:
        return None
    sel = map_state.get("selection", {}) if isinstance(map_state, dict) else getattr(map_state, "selection", {})
    pts = sel.get("points", []) if isinstance(sel, dict) else getattr(sel, "points", [])
    if not pts:
        return None
    pt = pts[0]
    cd = pt.get("customdata")
    if isinstance(cd, (list, tuple)) and cd and cd[0] in valid_cities:
        return cd[0]
    ht = pt.get("hovertext")
    return ht if ht in valid_cities else None


# ==============================================================================
# INDIAN COASTAL STATIONS & TARGET DEFINITIONS
# ==============================================================================
STATIONS = [
    {"City": "Dwarka", "State": "Gujarat", "Coast": "West Coast", "lat": 22.24, "lon": 68.85, "base_sst": 26.8},
    {"City": "Surat", "State": "Gujarat", "Coast": "West Coast", "lat": 21.08, "lon": 72.60, "base_sst": 27.4},
    {"City": "Mumbai", "State": "Maharashtra", "Coast": "West Coast", "lat": 18.95, "lon": 72.65, "base_sst": 27.8},
    {"City": "Alibaug", "State": "Maharashtra", "Coast": "West Coast", "lat": 18.62, "lon": 72.72, "base_sst": 27.9},
    {"City": "Ratnagiri", "State": "Maharashtra", "Coast": "West Coast", "lat": 16.95, "lon": 73.10, "base_sst": 28.0},
    {"City": "Goa (Panaji)", "State": "Goa", "Coast": "West Coast", "lat": 15.45, "lon": 73.60, "base_sst": 28.2},
    {"City": "Mangalore", "State": "Karnataka", "Coast": "West Coast", "lat": 12.88, "lon": 74.65, "base_sst": 28.4},
    {"City": "Kochi", "State": "Kerala", "Coast": "West Coast", "lat": 9.93, "lon": 76.05, "base_sst": 28.5},
    {"City": "Kavaratti (Lakshadweep)", "State": "Lakshadweep", "Coast": "Islands", "lat": 10.57, "lon": 72.64, "base_sst": 28.7},
    {"City": "Kanyakumari", "State": "Tamil Nadu", "Coast": "South Tip", "lat": 8.05, "lon": 77.55, "base_sst": 28.3},
    {"City": "Chennai", "State": "Tamil Nadu", "Coast": "East Coast", "lat": 13.08, "lon": 80.45, "base_sst": 28.3},
    {"City": "Puducherry", "State": "Puducherry", "Coast": "East Coast", "lat": 11.92, "lon": 79.95, "base_sst": 28.4},
    {"City": "Visakhapatnam", "State": "Andhra Pradesh", "Coast": "East Coast", "lat": 17.65, "lon": 83.45, "base_sst": 28.0},
    {"City": "Puri", "State": "Odisha", "Coast": "East Coast", "lat": 19.75, "lon": 85.95, "base_sst": 27.6},
    {"City": "Port Blair (Andaman)", "State": "Andaman & Nicobar", "Coast": "Islands", "lat": 11.62, "lon": 92.90, "base_sst": 28.8},
]
CITY_NAMES = [s["City"] for s in STATIONS]

TARGETS = [
    "sea_surface_temperature",
    "wave_height",
    "ocean_current_velocity",
    "temperature_2m",
    "relative_humidity_2m",
    "wind_speed_10m",
    "surface_pressure",
]
DEFAULTS = {
    "sea_surface_temperature": 28.5,
    "wave_height": 1.1,
    "ocean_current_velocity": 0.25,
    "temperature_2m": 29.5,
    "relative_humidity_2m": 75.0,
    "wind_speed_10m": 14.0,
    "surface_pressure": 1011.0,
}
LABELS = {
    "sea_surface_temperature": "Sea Surface Temp (°C)",
    "wave_height": "Wave Height (m)",
    "ocean_current_velocity": "Ocean Current (m/s)",
    "temperature_2m": "Air Temperature (°C)",
    "relative_humidity_2m": "Relative Humidity (%)",
    "wind_speed_10m": "Wind Speed (km/h)",
    "surface_pressure": "Surface Pressure (hPa)",
}
LAGS = [1, 2, 3, 6, 12, 24]


# ==============================================================================
# SESSION STATE & MAP-CLICK SYNC
# ==============================================================================
st.session_state.setdefault("city_selector", "Mumbai")
st.session_state.setdefault("last_map_city", None)
st.session_state.setdefault("ui_alert_log", [])
st.session_state.setdefault("enable_beep", True)

clicked = get_clicked_city(st.session_state.get("india_coastal_map"), CITY_NAMES)
if clicked and clicked != st.session_state["last_map_city"]:
    st.session_state["last_map_city"] = clicked
    st.session_state["city_selector"] = clicked


# ==============================================================================
# ON-SCREEN HAZARD ALERT ENGINE (NO EXTERNAL SERVICES)
# ==============================================================================
def check_hazards(row: dict, limits: dict) -> list[dict]:
    alerts = []
    aqi = float(row.get("US AQI", 50))
    pm25 = float(row.get("PM2.5 (µg/m³)", 15))
    sst = float(row.get("SST (°C)", 28.0))
    anom = float(row.get("SST Anomaly (°C)", 0.0))
    air = float(row.get("Air Temp (°C)", 29.0))
    wave = float(row.get("Wave Height (m)", 1.0))
    wind = float(row.get("Wind (km/h)", 12.0))
    uv = float(row.get("UV Index", 4.0))

    if aqi >= max(200, limits["aqi"] + 50):
        alerts.append({
            "severity": "CRITICAL",
            "category": "Hazardous Air Quality",
            "value": f"US AQI {aqi:.0f} | PM2.5: {pm25:.1f} µg/m³",
            "advice": "Stay at home, keep windows closed, avoid outdoor activity, and wear an N95 mask if stepping outside.",
        })
    elif aqi >= limits["aqi"]:
        alerts.append({
            "severity": "WARNING",
            "category": "Poor Air Quality",
            "value": f"US AQI {aqi:.0f} | PM2.5: {pm25:.1f} µg/m³",
            "advice": "Limit outdoor exercise. Children, elderly, and asthma patients should stay indoors and be safe.",
        })

    if sst >= limits["sst"] or anom >= 1.5:
        alerts.append({
            "severity": "CRITICAL" if sst >= limits["sst"] + 1.0 else "WARNING",
            "category": "Marine Heatwave & Coral Stress",
            "value": f"SST {sst:.2f} °C ({anom:+.2f} °C anomaly)",
            "advice": "Abnormal ocean warming detected. Monitor coastal reefs and issue marine heatwave advisory.",
        })

    if wave >= limits["wave"]:
        alerts.append({
            "severity": "CRITICAL" if wave >= limits["wave"] + 0.8 else "WARNING",
            "category": "Rough Sea & High Swell",
            "value": f"Wave Height {wave:.2f} m",
            "advice": "Hazardous surf and strong rip currents. Halt small fishing boats, ferry rides, and beach swimming.",
        })

    if wind >= limits["wind"]:
        alerts.append({
            "severity": "CRITICAL" if wind >= limits["wind"] + 15 else "WARNING",
            "category": "High Coastal Winds",
            "value": f"Wind Speed {wind:.1f} km/h",
            "advice": "Strong gusts near the coastline. Stay indoors, secure outdoor items, and avoid open beaches.",
        })

    if air >= limits["air_temp"]:
        alerts.append({
            "severity": "WARNING",
            "category": "Extreme Coastal Heat",
            "value": f"Air Temp {air:.1f} °C",
            "advice": "High heat stress. Drink plenty of water and stay indoors between 12 PM and 4 PM.",
        })

    if uv >= 8.0:
        alerts.append({
            "severity": "WARNING",
            "category": "Very High UV Index",
            "value": f"UV Index {uv:.1f}",
            "advice": "Use SPF 50+ sunscreen, sunglasses, and protective clothing when outdoors.",
        })
    return alerts


def play_warning_chime():
    components.html(
        """
        <script>
        try {
            const ctx = new (window.AudioContext || window.webkitAudioContext)();
            [880, 660].forEach((freq, idx) => {
                const osc = ctx.createOscillator();
                const gain = ctx.createGain();
                osc.type = "sine";
                osc.frequency.value = freq;
                gain.gain.setValueAtTime(0.14, ctx.currentTime + idx * 0.22);
                gain.gain.exponentialRampToValueAtTime(0.001, ctx.currentTime + idx * 0.22 + 0.18);
                osc.connect(gain);
                gain.connect(ctx.destination);
                osc.start(ctx.currentTime + idx * 0.22);
                osc.stop(ctx.currentTime + idx * 0.22 + 0.18);
            });
        } catch (e) {}
        </script>
        """,
        height=0,
        width=0,
    )


def render_top_banner(city: str, alerts: list[dict]):
    if not alerts:
        return
    is_crit = any(a["severity"] == "CRITICAL" for a in alerts)
    border_c = "#ef4444" if is_crit else "#f59e0b"
    bg_c = "rgba(239, 68, 68, 0.18)" if is_crit else "rgba(245, 158, 11, 0.18)"
    title = f"🚨 CRITICAL SAFETY ALERT — {city.upper()}" if is_crit else f"⚠️ COASTAL WEATHER & AQI WARNING — {city.upper()}"
    items = "".join(f"<li style='margin:4px 0;'><b>{a['category']} ({a['value']}):</b> {a['advice']}</li>" for a in alerts)
    anim = "pulseAlert 2s infinite" if is_crit else "none"
    st.markdown(
        f"""
        <div style="background:{bg_c}; border:2px solid {border_c}; border-left:8px solid {border_c};
                    border-radius:10px; padding:0.95rem 1.2rem; margin-bottom:1rem; animation:{anim};">
            <div style="font-size:1.08rem; font-weight:700; margin-bottom:0.35rem;">{title}</div>
            <ul style="margin:0; padding-left:1.2rem;">{items}</ul>
        </div>
        """,
        unsafe_allow_html=True,
    )


def open_alert_modal(city: str, alerts: list[dict]):
    if not alerts or not hasattr(st, "dialog"):
        return
    sig = f"{city}|" + "|".join(f"{a['category']}:{a['severity']}:{a['value']}" for a in alerts)
    if st.session_state.get("acked_alert_sig") == sig:
        return

    @st.dialog(f"🚨 Safety Alert — {city}")
    def _modal():
        for a in alerts:
            msg = f"**{a['category']} ({a['value']})**\n\n{a['advice']}"
            st.error(msg) if a["severity"] == "CRITICAL" else st.warning(msg)
        if st.button("I Understand — Dismiss Alert", type="primary"):
            st.session_state["acked_alert_sig"] = sig
            st.rerun()

    _modal()


# ==============================================================================
# LIVE API & HISTORICAL DATA FETCHERS (WITH SAFE FALLBACK)
# ==============================================================================
@st.cache_data(ttl=1200)
def fetch_all_stations(stations: list) -> tuple[pd.DataFrame, bool]:
    lats = ",".join(str(s["lat"]) for s in stations)
    lons = ",".join(str(s["lon"]) for s in stations)
    urls = {
        "w": f"https://api.open-meteo.com/v1/forecast?latitude={lats}&longitude={lons}&current=temperature_2m,relative_humidity_2m,wind_speed_10m,surface_pressure&timezone=auto",
        "m": f"https://marine-api.open-meteo.com/v1/marine?latitude={lats}&longitude={lons}&current=sea_surface_temperature,wave_height,ocean_current_velocity&cell_selection=sea&timezone=auto",
        "a": f"https://air-quality-api.open-meteo.com/v1/air-quality?latitude={lats}&longitude={lons}&current=us_aqi,pm2_5,pm10,uv_index&timezone=auto",
    }
    try:
        res = {k: requests.get(u, timeout=15).json() for k, u in urls.items()}
        lists = {k: (v if isinstance(v, list) else [v]) for k, v in res.items()}
        rows = []
        for i, s in enumerate(stations):
            wc = lists["w"][i].get("current", {}) if i < len(lists["w"]) else {}
            mc = lists["m"][i].get("current", {}) if i < len(lists["m"]) else {}
            ac = lists["a"][i].get("current", {}) if i < len(lists["a"]) else {}
            sst = float(mc["sea_surface_temperature"]) if mc.get("sea_surface_temperature") is not None else s["base_sst"]
            air = float(wc["temperature_2m"]) if wc.get("temperature_2m") is not None else round(sst + 1.1, 1)
            rows.append({
                "City": s["City"],
                "State": s["State"],
                "Coast": s["Coast"],
                "lat": s["lat"],
                "lon": s["lon"],
                "Air Temp (°C)": round(air, 1),
                "SST (°C)": round(sst, 2),
                "SST Anomaly (°C)": round(sst - s["base_sst"], 2),
                "US AQI": round(float(ac["us_aqi"]) if ac.get("us_aqi") is not None else 65.0, 0),
                "PM2.5 (µg/m³)": round(float(ac["pm2_5"]) if ac.get("pm2_5") is not None else 18.0, 1),
                "PM10 (µg/m³)": round(float(ac["pm10"]) if ac.get("pm10") is not None else 35.0, 1),
                "UV Index": round(float(ac["uv_index"]) if ac.get("uv_index") is not None else 4.0, 1),
                "Wave Height (m)": round(float(mc["wave_height"]) if mc.get("wave_height") is not None else 1.0, 2),
                "Ocean Current (m/s)": round(float(mc["ocean_current_velocity"]) if mc.get("ocean_current_velocity") is not None else 0.25, 2),
                "Humidity (%)": round(float(wc["relative_humidity_2m"]) if wc.get("relative_humidity_2m") is not None else 75.0, 0),
                "Wind (km/h)": round(float(wc["wind_speed_10m"]) if wc.get("wind_speed_10m") is not None else 13.0, 1),
                "Pressure (hPa)": round(float(wc["surface_pressure"]) if wc.get("surface_pressure") is not None else 1011.0, 1),
            })
        return pd.DataFrame(rows), True
    except Exception:
        rng = np.random.default_rng(11)
        rows = []
        for s in stations:
            sst = round(s["base_sst"] + float(rng.uniform(-0.4, 1.4)), 2)
            rows.append({
                "City": s["City"], "State": s["State"], "Coast": s["Coast"], "lat": s["lat"], "lon": s["lon"],
                "Air Temp (°C)": round(sst + float(rng.uniform(0.5, 3.8)), 1),
                "SST (°C)": sst, "SST Anomaly (°C)": round(sst - s["base_sst"], 2),
                "US AQI": round(float(rng.uniform(45, 165)), 0),
                "PM2.5 (µg/m³)": round(float(rng.uniform(12, 80)), 1),
                "PM10 (µg/m³)": round(float(rng.uniform(25, 130)), 1),
                "UV Index": round(float(rng.uniform(2, 9)), 1),
                "Wave Height (m)": round(float(rng.uniform(0.6, 2.3)), 2),
                "Ocean Current (m/s)": round(float(rng.uniform(0.15, 0.60)), 2),
                "Humidity (%)": round(float(rng.uniform(62, 88)), 0),
                "Wind (km/h)": round(float(rng.uniform(8, 34)), 1),
                "Pressure (hPa)": round(float(rng.uniform(1006, 1015)), 1),
            })
        return pd.DataFrame(rows), False


def fallback_history(hours: int = 1440) -> pd.DataFrame:
    rng = np.random.default_rng(42)
    t = np.arange(hours)
    return pd.DataFrame({
        "time": pd.date_range(end=pd.Timestamp.now().floor("h"), periods=hours, freq="h"),
        "sea_surface_temperature": 28.4 + 0.55 * np.sin(2 * np.pi * t / 24) + 0.3 * np.sin(2 * np.pi * t / 168) + rng.normal(0, 0.04, hours),
        "wave_height": np.clip(1.25 + 0.35 * np.sin(2 * np.pi * t / 12.4) + rng.normal(0, 0.04, hours), 0.2, 5.0),
        "ocean_current_velocity": np.clip(0.32 + 0.14 * np.cos(2 * np.pi * t / 12.4) + rng.normal(0, 0.015, hours), 0.05, 2.0),
        "temperature_2m": 29.2 + 3.2 * np.sin(2 * np.pi * (t - 8) / 24) + rng.normal(0, 0.25, hours),
        "relative_humidity_2m": np.clip(74.0 - 9.0 * np.sin(2 * np.pi * (t - 8) / 24) + rng.normal(0, 1.2, hours), 35, 98),
        "wind_speed_10m": np.clip(14.5 + 4.5 * np.sin(2 * np.pi * t / 24) + rng.normal(0, 0.7, hours), 2, 45),
        "surface_pressure": 1011.0 + 2.2 * np.sin(2 * np.pi * t / 48) + 0.9 * np.sin(2 * np.pi * t / 12) + rng.normal(0, 0.15, hours),
    })


@st.cache_data(ttl=1800)
def fetch_station_history(lat: float, lon: float, past_days: int = 60) -> pd.DataFrame:
    w_url = f"https://api.open-meteo.com/v1/forecast?latitude={lat}&longitude={lon}&hourly=temperature_2m,relative_humidity_2m,wind_speed_10m,surface_pressure&past_days={past_days}&forecast_days=1&timezone=auto"
    m_url = f"https://marine-api.open-meteo.com/v1/marine?latitude={lat}&longitude={lon}&hourly=sea_surface_temperature,wave_height,ocean_current_velocity&past_days={past_days}&forecast_days=1&cell_selection=sea&timezone=auto"
    try:
        w, m = requests.get(w_url, timeout=15).json(), requests.get(m_url, timeout=15).json()
        if "hourly" not in w or "hourly" not in m:
            return fallback_history()
        df = pd.merge(pd.DataFrame(w["hourly"]), pd.DataFrame(m["hourly"]), on="time", how="inner")
        df["time"] = pd.to_datetime(df["time"])
        df = df.sort_values("time").reset_index(drop=True)
        for col in TARGETS:
            df[col] = pd.to_numeric(df[col], errors="coerce").interpolate("linear").ffill().bfill()
            if df[col].isna().all():
                df[col] = DEFAULTS[col]
        return df
    except Exception:
        return fallback_history()


# ==============================================================================
# CLASSICAL ML SUITE (BAGGING + BOOSTING + HYBRID BLEND — ZERO DEEP LEARNING)
# ==============================================================================
class HybridEnsemble:
    def __init__(self, boost_mdl, bag_mdl, w_boost: float = 0.55):
        self.boost_mdl, self.bag_mdl, self.w_boost = boost_mdl, bag_mdl, w_boost

    def predict(self, X):
        return self.w_boost * self.boost_mdl.predict(X) + (1.0 - self.w_boost) * self.bag_mdl.predict(X)


def make_features(df: pd.DataFrame):
    feat = pd.DataFrame(index=df.index)
    hr, doy = df["time"].dt.hour, df["time"].dt.dayofyear
    feat["hour_sin"], feat["hour_cos"] = np.sin(2 * np.pi * hr / 24.0), np.cos(2 * np.pi * hr / 24.0)
    feat["doy_sin"], feat["doy_cos"] = np.sin(2 * np.pi * doy / 365.25), np.cos(2 * np.pi * doy / 365.25)

    for col in TARGETS:
        s = df[col]
        for lag in LAGS:
            feat[f"{col}_lag_{lag}"] = s.shift(lag)
        feat[f"{col}_diff_1"] = s.shift(1) - s.shift(2)
        feat[f"{col}_roll3"] = s.shift(1).rolling(3).mean()

    full = pd.concat([feat, df[["time"] + TARGETS]], axis=1).dropna().reset_index(drop=True)
    fcols = list(feat.columns)
    return full[fcols], full[TARGETS], full["time"], fcols


def score_predictions(y_true: pd.DataFrame, y_pred: np.ndarray) -> pd.DataFrame:
    return pd.DataFrame([
        {
            "Component": LABELS[col],
            "MAE": round(float(mean_absolute_error(y_true[col], y_pred[:, i])), 4),
            "RMSE": round(float(np.sqrt(mean_squared_error(y_true[col], y_pred[:, i]))), 4),
            "R² Score": round(float(r2_score(y_true[col], y_pred[:, i])), 4),
        }
        for i, col in enumerate(TARGETS)
    ])


@st.cache_resource
def train_ensembles(city: str, df: pd.DataFrame):
    X, y, times, fcols = make_features(df)
    cut = int(len(X) * 0.80)
    X_tr, X_te, y_tr, y_te = X.iloc[:cut], X.iloc[cut:], y.iloc[:cut], y.iloc[cut:]
    t_te = times.iloc[cut:].reset_index(drop=True)

    models = {}
    if HAS_XGB:
        models["XGBoost (Boosting)"] = MultiOutputRegressor(
            XGBRegressor(n_estimators=160, max_depth=5, learning_rate=0.05, subsample=0.85, colsample_bytree=0.85, reg_lambda=1.5, random_state=42, n_jobs=-1)
        ).fit(X_tr, y_tr)

    models["HistGradientBoosting (Boosting)"] = MultiOutputRegressor(
        HistGradientBoostingRegressor(max_iter=150, max_depth=6, learning_rate=0.06, l2_regularization=1.0, random_state=42)
    ).fit(X_tr, y_tr)

    models["Extra Trees (Bagging)"] = ExtraTreesRegressor(
        n_estimators=120, max_depth=16, min_samples_leaf=2, random_state=42, n_jobs=-1
    ).fit(X_tr, y_tr)

    models["Random Forest (Bagging)"] = RandomForestRegressor(
        n_estimators=100, max_depth=14, min_samples_leaf=2, random_state=42, n_jobs=-1
    ).fit(X_tr, y_tr)

    top_boost = models["XGBoost (Boosting)"] if HAS_XGB else models["HistGradientBoosting (Boosting)"]
    models["Hybrid Ensemble (Bagging + Boosting)"] = HybridEnsemble(top_boost, models["Extra Trees (Bagging)"], 0.55)

    tables, preds_map, summary = {}, {}, []
    for name, mdl in models.items():
        preds = mdl.predict(X_te)
        preds_map[name] = preds
        tbl = score_predictions(y_te, preds)
        tables[name] = tbl
        sst_row = tbl[tbl["Component"] == LABELS["sea_surface_temperature"]].iloc[0]
        fam = "Hybrid" if "Hybrid" in name else ("Boosting" if "Boosting" in name else "Bagging")
        summary.append({
            "ML Model": name, "Family": fam,
            "Avg R² Score": round(float(tbl["R² Score"].mean()), 4),
            "SST R² Score": float(sst_row["R² Score"]),
            "SST MAE (°C)": float(sst_row["MAE"]),
            "SST RMSE (°C)": float(sst_row["RMSE"]),
        })

    summary_df = pd.DataFrame(summary).sort_values("Avg R² Score", ascending=False).reset_index(drop=True)
    raw_imp = models["XGBoost (Boosting)"].estimators_[0].feature_importances_ if HAS_XGB else models["Extra Trees (Bagging)"].feature_importances_
    s_imp = pd.Series(raw_imp, index=fcols)
    grp_imp = {LABELS[c]: float(s_imp[[k for k in fcols if k.startswith(c)]].sum()) for c in TARGETS}
    grp_imp["Diurnal & Seasonal Cycles"] = float(s_imp[["hour_sin", "hour_cos", "doy_sin", "doy_cos"]].sum())
    imp_df = pd.DataFrame(list(grp_imp.items()), columns=["Feature Group", "Importance"]).sort_values("Importance")

    return {
        "models": models, "fcols": fcols, "summary": summary_df, "tables": tables,
        "y_te": y_te.reset_index(drop=True), "t_te": t_te, "preds": preds_map, "imp": imp_df,
    }


def forecast_steps(df: pd.DataFrame, model, fcols: list, hours: int) -> pd.DataFrame:
    buf = df[TARGETS].tail(max(LAGS) + 3).copy().reset_index(drop=True)
    cur_t = df["time"].iloc[-1]
    out = []
    for _ in range(hours):
        nxt = cur_t + pd.Timedelta(hours=1)
        row = {
            "hour_sin": np.sin(2 * np.pi * nxt.hour / 24.0),
            "hour_cos": np.cos(2 * np.pi * nxt.hour / 24.0),
            "doy_sin": np.sin(2 * np.pi * nxt.dayofyear / 365.25),
            "doy_cos": np.cos(2 * np.pi * nxt.dayofyear / 365.25),
        }
        for col in TARGETS:
            for lag in LAGS:
                row[f"{col}_lag_{lag}"] = float(buf[col].iloc[-lag])
            row[f"{col}_diff_1"] = float(buf[col].iloc[-1] - buf[col].iloc[-2])
            row[f"{col}_roll3"] = float(buf[col].iloc[-3:].mean())

        pred = dict(zip(TARGETS, model.predict(pd.DataFrame([row])[fcols])[0]))
        pred["relative_humidity_2m"] = float(np.clip(pred["relative_humidity_2m"], 0, 100))
        pred["wave_height"] = float(max(0.0, pred["wave_height"]))
        pred["wind_speed_10m"] = float(max(0.0, pred["wind_speed_10m"]))
        pred["ocean_current_velocity"] = float(max(0.0, pred["ocean_current_velocity"]))

        buf = pd.concat([buf, pd.DataFrame([pred])], ignore_index=True)
        out.append({"time": nxt, **pred})
        cur_t = nxt
    return pd.DataFrame(out)


def build_report_html(row: dict, alerts: list[dict], summary_df: pd.DataFrame, metrics_df: pd.DataFrame) -> str:
    al_html = "".join(f"<li><b>[{a['severity']}] {a['category']}</b> ({a['value']}): {a['advice']}</li>" for a in alerts) or "<li><b>[SAFE]</b> All monitored parameters are within safe limits.</li>"
    return f"""
    <html><head><meta charset='utf-8'><title>CoastalPulse Report - {row['City']}</title>
    <style>body{{font-family:Segoe UI,Arial,sans-serif;max-width:900px;margin:24px auto;color:#1e293b;}}
    h1,h2{{color:#0b486b;}} table{{border-collapse:collapse;width:100%;margin:12px 0;}}
    th,td{{border:1px solid #cbd5e1;padding:8px;text-align:left;}} th{{background:#f1f5f9;}}</style></head><body>
    <h1>🌊 CoastalPulse AI — Climate, Ocean, AQI & ML Report</h1>
    <p><b>Station:</b> {row['City']}, {row['State']} ({row['Coast']}) | <b>Generated:</b> {datetime.datetime.now():%Y-%m-%d %H:%M}</p>
    <h2>1. Live Coastal Telemetry</h2>
    <table><tr><th>Air Temp</th><th>SST</th><th>US AQI</th><th>PM2.5</th><th>Wave</th><th>Wind</th><th>Humidity</th><th>Pressure</th></tr>
    <tr><td>{row['Air Temp (°C)']} °C</td><td>{row['SST (°C)']} °C</td><td>{row['US AQI']:.0f}</td><td>{row['PM2.5 (µg/m³)']} µg/m³</td>
    <td>{row['Wave Height (m)']} m</td><td>{row['Wind (km/h)']} km/h</td><td>{row['Humidity (%)']:.0f}%</td><td>{row['Pressure (hPa)']} hPa</td></tr></table>
    <h2>2. Active Safety Alerts</h2><ul>{al_html}</ul>
    <h2>3. Ensemble ML Benchmark (Bagging vs. Boosting)</h2>{summary_df.to_html(index=False)}
    <h2>4. Per-Component Forecast Metrics</h2>{metrics_df.to_html(index=False)}</body></html>
    """


# ==============================================================================
# SIDEBAR CONTROLS
# ==============================================================================
with st.sidebar:
    st.markdown("### 🧭 Station & Forecast Settings")
    selected_city = st.selectbox("Active Coastal City (or click India Map)", CITY_NAMES, key="city_selector")
    horizon = st.slider("ML Forecast Horizon (Hours)", 12, 72, 48, 6)

    st.divider()
    st.markdown("### 🚨 On-Screen Alert Thresholds")
    limits = {
        "aqi": st.slider("US AQI Alert Limit", 50, 250, 120, 10),
        "sst": st.slider("Marine Heatwave SST Limit (°C)", 27.5, 32.0, 29.8, 0.2),
        "wave": st.slider("Rough Sea Wave Limit (m)", 1.0, 4.0, 2.0, 0.2),
        "wind": st.slider("High Wind Limit (km/h)", 15, 65, 32, 2),
        "air_temp": st.slider("Heatwave Air Temp Limit (°C)", 30, 45, 36, 1),
    }

    st.divider()
    demo_spike = st.toggle("🧪 Viva Demo: Simulate High AQI & Storm Spike", value=False)
    if st.button("🔄 Refresh Live Open-Meteo Feeds"):
        st.cache_data.clear()
        st.rerun()


# ==============================================================================
# LOAD LIVE DATA & FIRE ON-SCREEN ALERTS
# ==============================================================================
live_df, is_live = fetch_all_stations(STATIONS)

if demo_spike:
    m = live_df["City"] == selected_city
    live_df.loc[m, ["US AQI", "PM2.5 (µg/m³)", "Wave Height (m)", "Wind (km/h)"]] = [235.0, 162.4, 2.95, 44.0]
    live_df.loc[m, "SST (°C)"] = round(float(live_df.loc[m, "SST (°C)"].iloc[0]) + 1.8, 2)
    live_df.loc[m, "SST Anomaly (°C)"] = round(float(live_df.loc[m, "SST Anomaly (°C)"].iloc[0]) + 1.8, 2)

alerts_by_city, statuses, counts = {}, [], []
for _, r in live_df.iterrows():
    al = check_hazards(r.to_dict(), limits)
    alerts_by_city[r["City"]] = al
    counts.append(len(al))
    statuses.append("🔴 Critical Alert" if any(a["severity"] == "CRITICAL" for a in al) else ("🟠 Warning" if al else "🟢 Safe"))

live_df["Alert Status"] = statuses
live_df["Active Alerts"] = counts

station_meta = next(s for s in STATIONS if s["City"] == selected_city)
city_row = live_df[live_df["City"] == selected_city].iloc[0].to_dict()
city_alerts = alerts_by_city[selected_city]

# Log & fire UI-native alerts (Toast + Chime + Popup Modal + Top Banner)
if city_alerts:
    now_t = datetime.datetime.now().strftime("%H:%M:%S")
    seen = {e["_k"] for e in st.session_state["ui_alert_log"]}
    for a in city_alerts:
        ek = f"{selected_city}|{a['category']}|{a['value']}"
        if ek not in seen:
            st.session_state["ui_alert_log"].insert(0, {
                "_k": ek, "Time": now_t, "City": selected_city, "Severity": a["severity"],
                "Hazard": a["category"], "Reading": a["value"], "Safety Action": a["advice"],
            })
    for a in city_alerts[:2]:
        st.toast(f"{a['category']} in {selected_city}: {a['advice']}", icon="🚨" if a["severity"] == "CRITICAL" else "⚠️")
    if any(a["severity"] == "CRITICAL" for a in city_alerts) and st.session_state["enable_beep"]:
        play_warning_chime()
    open_alert_modal(selected_city, city_alerts)

render_top_banner(selected_city, city_alerts)


# ==============================================================================
# HERO BANNER & TOP METRICS
# ==============================================================================
badge = "LIVE WEATHER + MARINE + AQI FEEDS" if is_live else "OFFLINE SIMULATION FALLBACK"
st.markdown(
    f"""
    <div class="hero-box">
        <div class="pill">● {badge} · {len(STATIONS)} INDIAN COASTAL STATIONS · CLICK MAP TO INSPECT</div>
        <h1>🌊 CoastalPulse AI — India Coastal Monitor, Safety Alerts & ML Forecaster</h1>
        <p>Click any coastal city on the map to fetch live ocean, weather, and air quality telemetry, trigger on-screen citizen safety alerts, and run Bagging & Boosting ML forecasts.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

k1, k2, k3, k4, k5 = st.columns(5)
with k1:
    with st.container(border=True):
        st.metric("Active City", selected_city, city_row["State"])
with k2:
    with st.container(border=True):
        st.metric("Sea Surface Temp", f"{city_row['SST (°C)']:.2f} °C", f"{city_row['SST Anomaly (°C)']:+.2f} °C vs base")
with k3:
    with st.container(border=True):
        st.metric("Air Temperature", f"{city_row['Air Temp (°C)']:.1f} °C", f"Humidity {city_row['Humidity (%)']:.0f}%")
with k4:
    with st.container(border=True):
        st.metric("Current US AQI", f"{city_row['US AQI']:.0f}", f"PM2.5: {city_row['PM2.5 (µg/m³)']} µg/m³", delta_color="inverse")
with k5:
    with st.container(border=True):
        st.metric("Cities Under Alert", f"{int((live_df['Active Alerts'] > 0).sum())} / {len(live_df)}", "Across India Coast", delta_color="inverse")


# ==============================================================================
# 4-TAB INTERFACE
# ==============================================================================
tab_map, tab_alerts, tab_ml, tab_bench = st.tabs([
    "🗺️ Interactive India Map",
    "🚨 On-Screen Alert Center",
    "📈 ML Forecast (Bagging & Boosting)",
    "🧠 Benchmarks (MAE / RMSE / R²) & Reports",
])

# --- TAB 1: CLICKABLE INDIA MAP ---
with tab_map:
    left, right = st.columns([1.45, 1])
    with left:
        st.subheader("Click Any Coastal City on the Map to Fetch Live Parameters")
        color_by = st.radio("Color Markers By:", ["Alert Status", "SST (°C)", "US AQI", "Air Temp (°C)"], horizontal=True)
        mdf = live_df.copy()
        mdf["Size"] = np.where(mdf["City"] == selected_city, 22, 13)

        mkw = dict(
            lat="lat", lon="lon", size="Size", size_max=22, hover_name="City", custom_data=["City"],
            hover_data={"State": True, "Air Temp (°C)": True, "SST (°C)": True, "US AQI": True, "Wave Height (m)": True, "Wind (km/h)": True, "Alert Status": True, "lat": False, "lon": False, "Size": False},
            zoom=4.0, center={"lat": 15.2, "lon": 80.2}, height=490,
        )
        if color_by == "Alert Status":
            mkw["color"] = "Alert Status"
            mkw["color_discrete_map"] = {"🟢 Safe": "#22c55e", "🟠 Warning": "#f59e0b", "🔴 Critical Alert": "#ef4444"}
        else:
            mkw["color"], mkw["color_continuous_scale"] = color_by, "Turbo"

        fig_map = px.scatter_map(mdf, map_style="open-street-map", **mkw) if hasattr(px, "scatter_map") else px.scatter_mapbox(mdf, mapbox_style="open-street-map", **mkw)
        fig_map.update_layout(margin={"r": 0, "t": 0, "l": 0, "b": 0}, clickmode="event+select")
        show_clickable_map(fig_map, key="india_coastal_map")
        st.caption("Click any dot on the map to immediately switch the active coastal station and update all telemetry, alerts, and ML forecasts.")

    with right:
        st.subheader(f"📍 Live Telemetry — {selected_city}")
        st.caption(f"{city_row['State']} · {city_row['Coast']} · ({city_row['lat']}°N, {city_row['lon']}°E)")
        if city_alerts:
            for a in city_alerts:
                cls = "card-crit" if a["severity"] == "CRITICAL" else "card-warn"
                st.markdown(f"<div class='{cls}'><b>{a['severity']} — {a['category']}</b> ({a['value']})<br/>{a['advice']}</div>", unsafe_allow_html=True)
        else:
            st.markdown(f"<div class='card-safe'><b>🟢 ALL CLEAR — {selected_city}</b><br/>Air quality, sea temperature, waves, and winds are within safe thresholds.</div>", unsafe_allow_html=True)

        c_a, c_b = st.columns(2)
        with c_a:
            with st.container(border=True):
                st.metric("Sea Surface Temp", f"{city_row['SST (°C)']:.2f} °C")
                st.metric("Wave Height", f"{city_row['Wave Height (m)']:.2f} m")
                st.metric("Ocean Current", f"{city_row['Ocean Current (m/s)']:.2f} m/s")
                st.metric("Pressure", f"{city_row['Pressure (hPa)']:.1f} hPa")
        with c_b:
            with st.container(border=True):
                st.metric("Air Temperature", f"{city_row['Air Temp (°C)']:.1f} °C")
                st.metric("Wind Speed", f"{city_row['Wind (km/h)']:.1f} km/h")
                st.metric("US AQI / PM10", f"{city_row['US AQI']:.0f} / {city_row['PM10 (µg/m³)']} µg/m³")
                st.metric("UV Index", f"{city_row['UV Index']:.1f}")

    st.divider()
    st.subheader("🇮🇳 Current Temperatures, Ocean Parameters & AQI Across All Indian Coastal Cities")
    show_table(live_df.drop(columns=["lat", "lon"]))


# --- TAB 2: ON-SCREEN ALERT CENTER ---
with tab_alerts:
    st.subheader("🚨 Live Nationwide Coastal Hazard & Air Quality Advisories")
    all_rows = [
        {"City": c, "Severity": a["severity"], "Hazard": a["category"], "Measured": a["value"], "Safety Advisory": a["advice"]}
        for c, alist in alerts_by_city.items() for a in alist
    ]
    if all_rows:
        st.error(f"⚠️ {len(all_rows)} active safety alert(s) detected across India's coastline.")
        show_table(pd.DataFrame(all_rows))
    else:
        st.success("✅ All 15 monitored coastal cities are currently within safe environmental limits.")

    st.divider()
    ac1, ac2 = st.columns([1.15, 1])
    with ac1:
        st.markdown(f"**📢 Active Citizen Advisory — {selected_city}**")
        if city_alerts:
            for a in city_alerts:
                cls = "card-crit" if a["severity"] == "CRITICAL" else "card-warn"
                st.markdown(f"<div class='{cls}'><b>[{a['severity']}] {a['category']}</b> ({a['value']})<br/>{a['advice']}</div>", unsafe_allow_html=True)
        else:
            st.markdown(f"<div class='card-safe'><b>🟢 SAFE STATUS — {selected_city}</b><br/>US AQI ({city_row['US AQI']:.0f}), SST ({city_row['SST (°C)']:.2f} °C), and sea conditions are normal.</div>", unsafe_allow_html=True)

    with ac2:
        st.markdown("**🔔 In-App Alert Controls**")
        st.toggle("Enable Critical Alert Chime (Browser Audio)", key="enable_beep")
        b1, b2 = st.columns(2)
        with b1:
            if st.button("🔔 Re-Open Popup Alert"):
                st.session_state["acked_alert_sig"] = None
                st.rerun()
        with b2:
            if st.button("🧹 Clear Alert Log"):
                st.session_state["ui_alert_log"] = []
                st.rerun()

        st.markdown("**📜 Session Alert Log (Triggered On-Screen)**")
        if st.session_state["ui_alert_log"]:
            show_table(pd.DataFrame(st.session_state["ui_alert_log"]).drop(columns=["_k"]))
        else:
            st.info("No alerts logged yet. Turn on 'Viva Demo' in the sidebar to test the live popup, banner, and sound chime.")


# --- TRAIN CLASSICAL ML SUITE FOR SELECTED CITY ---
with st.spinner(f"Loading 60-day history & training Bagging + Boosting ML models for {selected_city}..."):
    hist_df = fetch_station_history(station_meta["lat"], station_meta["lon"], past_days=60)
    suite = train_ensembles(selected_city, hist_df)


# --- TAB 3: ML MULTI-VARIABLE FORECASTER ---
with tab_ml:
    st.subheader(f"📈 {horizon}-Hour Multi-Variable ML Forecast — {selected_city}")
    c_mod, c_var = st.columns([1.2, 2])
    with c_mod:
        chosen_model = st.selectbox("Select Ensemble ML Model (No Deep Learning)", list(suite["models"].keys()), index=len(suite["models"]) - 1)
    with c_var:
        plot_vars = st.multiselect("Components to Plot", TARGETS, default=["sea_surface_temperature", "temperature_2m", "wave_height", "wind_speed_10m"], format_func=lambda x: LABELS[x])

    fc_df = forecast_steps(hist_df, suite["models"][chosen_model], suite["fcols"], horizon)

    f1, f2, f3, f4 = st.columns(4)
    with f1:
        with st.container(border=True):
            st.metric("Forecast Mean SST", f"{fc_df['sea_surface_temperature'].mean():.2f} °C", f"Peak {fc_df['sea_surface_temperature'].max():.2f} °C")
    with f2:
        with st.container(border=True):
            st.metric("Forecast Mean Air Temp", f"{fc_df['temperature_2m'].mean():.1f} °C", f"Peak {fc_df['temperature_2m'].max():.1f} °C")
    with f3:
        with st.container(border=True):
            st.metric("Peak Forecast Wave", f"{fc_df['wave_height'].max():.2f} m", f"Avg {fc_df['wave_height'].mean():.2f} m")
    with f4:
        with st.container(border=True):
            st.metric("Max Forecast Wind", f"{fc_df['wind_speed_10m'].max():.1f} km/h", f"Min Press {fc_df['surface_pressure'].min():.1f} hPa")

    pred_hazards = check_hazards({
        "US AQI": city_row["US AQI"], "PM2.5 (µg/m³)": city_row["PM2.5 (µg/m³)"], "UV Index": city_row["UV Index"],
        "SST (°C)": float(fc_df["sea_surface_temperature"].max()),
        "SST Anomaly (°C)": float(fc_df["sea_surface_temperature"].max() - station_meta["base_sst"]),
        "Air Temp (°C)": float(fc_df["temperature_2m"].max()),
        "Wave Height (m)": float(fc_df["wave_height"].max()),
        "Wind (km/h)": float(fc_df["wind_speed_10m"].max()),
    }, limits)
    if pred_hazards:
        st.warning(f"🔮 **Predictive Early Warning ({horizon}h Ahead):** {len(pred_hazards)} potential threshold breach(es) forecasted for {selected_city}.")

    p48 = hist_df.tail(48).assign(Series="Observed (Past 48h)")
    fcp = fc_df.assign(Series=f"ML Forecast ({chosen_model})")
    comb = pd.concat([p48, fcp], ignore_index=True)

    for i in range(0, len(plot_vars), 2):
        cols = st.columns(2)
        for j, v in enumerate(plot_vars[i : i + 2]):
            with cols[j]:
                fig = px.line(comb, x="time", y=v, color="Series", title=LABELS[v], color_discrete_map={"Observed (Past 48h)": "#0284c7", f"ML Forecast ({chosen_model})": "#f97316"})
                fig.update_layout(height=300, margin={"r": 10, "t": 38, "l": 10, "b": 10}, xaxis_title="", yaxis_title=LABELS[v], legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1))
                show_chart(fig)


# --- TAB 4: BENCHMARKS, VALIDATION CURVES & REPORT EXPORTS ---
with tab_bench:
    st.subheader(f"🧠 Bagging vs. Boosting Benchmarks — {selected_city} (Chronological 80/20 Split)")
    show_table(suite["summary"])

    st.divider()
    b1, b2 = st.columns([1.15, 1])
    with b1:
        st.markdown(f"**Per-Component Accuracy — {chosen_model}**")
        sel_tbl = suite["tables"][chosen_model]
        show_table(sel_tbl)
    with b2:
        st.markdown("**Explainable ML: Feature Group Importance for SST**")
        fig_imp = px.bar(suite["imp"], x="Importance", y="Feature Group", orientation="h", text_auto=".1%", color="Importance", color_continuous_scale="Tealgrn", height=320)
        fig_imp.update_layout(margin={"r": 10, "t": 10, "l": 10, "b": 10}, showlegend=False)
        show_chart(fig_imp)

    st.divider()
    v1, v2 = st.columns([1.25, 1])
    with v1:
        st.markdown("**Actual vs. Predicted Fit (Held-Out Test Set)**")
        v_var = st.selectbox("Inspect Test-Set Fit For:", TARGETS, index=0, format_func=lambda x: LABELS[x])
        v_idx = TARGETS.index(v_var)
        fig_val = go.Figure()
        fig_val.add_trace(go.Scatter(x=suite["t_te"], y=suite["y_te"][v_var], mode="lines", name="Actual", line=dict(color="#38bdf8", width=2)))
        fig_val.add_trace(go.Scatter(x=suite["t_te"], y=suite["preds"][chosen_model][:, v_idx], mode="lines", name="Predicted", line=dict(color="#fb923c", dash="dot", width=2)))
        fig_val.update_layout(height=330, margin={"r": 10, "t": 18, "l": 10, "b": 10}, yaxis_title=LABELS[v_var])
        show_chart(fig_val)

    with v2:
        st.markdown("**Ocean-Atmosphere Correlation Matrix**")
        fig_corr = px.imshow(hist_df[TARGETS].rename(columns=LABELS).corr(), text_auto=".2f", color_continuous_scale="RdBu_r", zmin=-1, zmax=1, height=370)
        fig_corr.update_layout(margin={"r": 10, "t": 18, "l": 10, "b": 10})
        show_chart(fig_corr)

    st.divider()
    st.subheader("⬇️ Export Reports & Datasets")
    html_rep = build_report_html(city_row, city_alerts, suite["summary"], sel_tbl)
    e1, e2, e3 = st.columns(3)
    with e1:
        st.download_button("📄 Printable Risk & ML Report (HTML -> PDF)", html_rep.encode("utf-8"), f"coastalpulse_{selected_city.lower().replace(' ', '_')}.html", "text/html")
    with e2:
        st.download_button("📊 All-India Live Telemetry (CSV)", live_df.to_csv(index=False).encode("utf-8"), "india_coastal_telemetry.csv", "text/csv")
    with e3:
        st.download_button(f"📈 {selected_city} {horizon}h Forecast (CSV)", fc_df.to_csv(index=False).encode("utf-8"), f"{selected_city.lower().replace(' ', '_')}_forecast.csv", "text/csv")