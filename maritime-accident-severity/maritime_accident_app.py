"""
Maritime Accident Severity Predictor
=====================================
Streamlit app using a pre-trained sklearn Pipeline (best_model.pkl).

Run with:
    streamlit run maritime_accident_app.py

Requirements:
    pip install streamlit folium streamlit-folium joblib numpy pandas
    pip install lightgbm xgboost scikit-learn
"""

import math
import warnings
from datetime import datetime

import joblib
import numpy as np
import pandas as pd
import streamlit as st

warnings.filterwarnings("ignore")

# ──────────────────────────────────────────────────────────────────────────────
# Page config
# ──────────────────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Maritime Accident Predictor",
    page_icon="🚢",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ──────────────────────────────────────────────────────────────────────────────
# Custom CSS
# ──────────────────────────────────────────────────────────────────────────────
st.markdown(
    """
    <style>
    .main { background-color: #0a1628; color: #e8f4f8; }
    .stApp { background: linear-gradient(135deg, #0a1628 0%, #0d2137 50%, #0a1e35 100%); }

    section[data-testid="stSidebar"] {
        background: linear-gradient(180deg, #0d2137 0%, #0a1628 100%);
        border-right: 1px solid #1e3a5f;
    }
    section[data-testid="stSidebar"] * { color: #c8dff0 !important; }

    .severity-card {
        border-radius: 16px;
        padding: 24px;
        text-align: center;
        margin: 12px 0;
        box-shadow: 0 8px 32px rgba(0,0,0,0.4);
    }
    .severity-0  { background: linear-gradient(135deg,#1a4731,#2d7a52); border:2px solid #3dba7d; }
    .severity-1  { background: linear-gradient(135deg,#4a3800,#7a6000); border:2px solid #f0b800; }
    .severity-2  { background: linear-gradient(135deg,#4a2000,#7a3800); border:2px solid #f06800; }
    .severity-3  { background: linear-gradient(135deg,#4a0000,#7a1010); border:2px solid #e02020; }

    .prob-bar-container { margin: 6px 0; }
    .prob-label { font-size:0.85rem; color:#a0c4dc; margin-bottom:3px; }
    .prob-bar-bg { background:#1e3a5f; border-radius:8px; height:20px; overflow:hidden; }
    .prob-bar-fill { height:100%; border-radius:8px; transition:width 0.6s ease; display:flex; align-items:center; padding-left:8px; font-size:0.75rem; color:#fff; font-weight:600; }

    .metric-box {
        background: rgba(13,33,55,0.8);
        border: 1px solid #1e3a5f;
        border-radius: 12px;
        padding: 16px;
        text-align: center;
    }
    .metric-box h4 { color: #5ba8d4; font-size:0.8rem; text-transform:uppercase; letter-spacing:1px; margin:0 0 8px 0; }
    .metric-box p  { color: #e8f4f8; font-size:1.4rem; font-weight:700; margin:0; }

    .section-header {
        background: linear-gradient(90deg,#1e3a5f,transparent);
        border-left: 4px solid #2d7fc1;
        padding: 10px 16px;
        border-radius: 0 8px 8px 0;
        margin: 20px 0 14px 0;
        color: #a8d4f0;
        font-size: 1rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 1px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# ──────────────────────────────────────────────────────────────────────────────
# Load model (cached)
# ──────────────────────────────────────────────────────────────────────────────
@st.cache_resource
def load_model():
    return joblib.load("best_model.pkl")


try:
    model = load_model()
    model_ok = True
except Exception as e:
    model_ok = False
    model_err = str(e)

# ──────────────────────────────────────────────────────────────────────────────
# Helper constants & functions
# ──────────────────────────────────────────────────────────────────────────────
CLASS_NAMES   = ["Marine Incident", "Less Serious", "Serious", "Very Serious"]
CLASS_COLORS  = ["#3dba7d", "#f0b800", "#f06800", "#e02020"]
CLASS_ICONS   = ["🟢", "🟡", "🟠", "🔴"]
CLASS_EMOJIS  = ["⚓", "⚠️", "🔥", "💀"]


def beaufort_to_ms(beaufort: int) -> float:
    """Approximate Beaufort scale → m/s (mid-range)."""
    table = [0.3, 1.5, 3.3, 5.5, 8.0, 10.8, 13.9, 17.2, 20.7, 24.5, 28.5, 32.6, 36.9]
    return table[min(beaufort, 12)]


def wind_speed_cat(ws: float) -> str:
    if ws < 3:   return "Calm"
    if ws < 8:   return "Light"
    if ws < 14:  return "Moderate"
    if ws < 21:  return "Fresh"
    if ws < 28:  return "Strong"
    return "Storm"


def swh_cat(swh: float) -> str:
    if swh < 0.5: return "Calm"
    if swh < 1.5: return "Slight"
    if swh < 2.5: return "Moderate"
    if swh < 4.0: return "Rough"
    return "Very Rough"


def msl_cat(msl_hpa: float) -> str:
    if msl_hpa < 990:  return "Very Low"
    if msl_hpa < 1005: return "Low"
    if msl_hpa < 1020: return "Normal"
    return "High"


def cloudcover_cat(cc: float) -> str:
    if cc < 25:  return "Clear"
    if cc < 50:  return "Partly Cloudy"
    if cc < 75:  return "Mostly Cloudy"
    return "Overcast"


def wind_gusts_cat(wg: float) -> str:
    return wind_speed_cat(wg)


def mwd_cat(mwd: float) -> str:
    dirs = ["N","NE","E","SE","S","SW","W","NW"]
    return dirs[int((mwd + 22.5) / 45) % 8]


def mwp_cat(mwp: float) -> str:
    if mwp < 6:  return "Short"
    if mwp < 10: return "Moderate"
    if mwp < 14: return "Long"
    return "Very Long"


def lat_bin(lat: float) -> int:
    return int(lat // 5) * 5


def lon_bin(lon: float) -> int:
    return int(lon // 5) * 5


def region_code(lat: float, lon: float) -> int:
    """Simple region encoding: 5°×5° grid cell index."""
    return (lat_bin(lat) + 90) // 5 * 72 + (lon_bin(lon) + 180) // 5


def cyclical(val, period):
    rad = 2 * math.pi * val / period
    return math.sin(rad), math.cos(rad)


def build_feature_row(
    lat: float, lon: float,
    sea_area: str, place_on_board: str,
    ship_operation: str, ship_routeing: str,
    voyage_segment: str, ship_craft_type: str,
    ship_type_group: str, day_night: str,
    occ_year: int, occ_month: int, occ_day: int, occ_hour: int,
    temperature: float,
    wind_speed: float, wind_gusts: float,
    cloudcover: float, mwd: float, mwp: float,
    swh: float, msl_hpa: float,
) -> pd.DataFrame:
    """Assemble one prediction row matching the training schema exactly."""

    msl_pa = msl_hpa * 100          # Pa

    # Derived category columns
    ws_cat  = wind_speed_cat(wind_speed)
    swh_c   = swh_cat(swh)
    msl_c   = msl_cat(msl_hpa)
    cc_cat  = cloudcover_cat(cloudcover)
    wg_cat  = wind_gusts_cat(wind_gusts)
    mwd_c   = mwd_cat(mwd)
    mwp_c   = mwp_cat(mwp)
    sst_cat = ws_cat                # proxy (same scale)

    # Encode categories as integers (ordinal proxy; model handles via OrdinalEncoder)
    voyage_seg_code = {
        "Port": 0, "Coastal": 1, "Offshore": 2,
        "Ocean": 3, "Inland Waterway": 4,
    }.get(voyage_segment, 0)

    routing_code_val = {
        "No routeing": 0, "Traffic Separation Scheme": 1,
        "Deep Water Route": 2, "Recommended Track": 3,
        "Precautionary Area": 4,
    }.get(ship_routeing, 0)

    cat_map = {"Calm":0,"Light":1,"Moderate":2,"Fresh":3,"Strong":4,"Storm":5,
               "N":0,"NE":1,"E":2,"SE":3,"S":4,"SW":5,"W":6,"NW":7,
               "Short":0,"Long":1,"Very Long":2,
               "Clear":0,"Partly Cloudy":1,"Mostly Cloudy":2,"Overcast":3,
               "Slight":1,"Rough":4,"Very Rough":5,
               "Very Low":0,"Low":1,"Normal":2,"High":3}

    # Cyclical encodings
    h_sin,  h_cos  = cyclical(occ_hour,  24)
    m_sin,  m_cos  = cyclical(occ_month, 12)
    w_sin,  w_cos  = cyclical(occ_day,   7)     # week-of-week proxy
    d_sin,  d_cos  = cyclical(occ_day,   31)

    row = {
        # ── Numerical ──────────────────────────────────────
        "latitude_decimal":   lat,
        "longitude_decimal":  lon,
        "temperature":        temperature,
        "wind_speed_10m":     wind_speed,
        "wind_gusts_10m":     wind_gusts,
        "cloudcover":         cloudcover,
        "mwd":                mwd,
        "mwp":                mwp,
        "swh":                swh,
        "msl":                msl_pa,
        "msl_hpa":            msl_hpa,
        "region_code":        region_code(lat, lon),
        "occ_week_sin":       w_sin,
        "occ_week_cos":       w_cos,
        "occ_day_sin":        d_sin,
        # ── Categorical ────────────────────────────────────
        "sea_area_of_occurrence": sea_area,
        "place_on_board":         place_on_board,
        "ship_operation":         ship_operation,
        "ship_routeing":          ship_routeing,
        "voyage_segment":         voyage_segment,
        "ship_craft_type":        ship_craft_type,
        "ship_type_group":        ship_type_group,
        "day_night":              day_night,
        "occ_year":               occ_year,
        "wind_speed_cat":         ws_cat,
        "sst_cat":                sst_cat,
        "msl_hpa":                msl_hpa,      # duplicate intentional
        "msl_cat":                msl_c,
        "cloudcover_cat":         cc_cat,
        "swh_cat":                swh_c,
        "wind_gusts_cat":         wg_cat,
        "mwd_cat":                mwd_c,
        "mwp_cat":                mwp_c,
        "voyage_segment_code":    voyage_seg_code,
        "routing_code":           routing_code_val,
        "lat_bin":                lat_bin(lat),
        "lon_bin":                lon_bin(lon),
        "wind_speed_cat_code":    cat_map.get(ws_cat, 0),
        "sst_cat_code":           cat_map.get(sst_cat, 0),
        "msl_cat_code":           cat_map.get(msl_c, 0),
        "cloudcover_cat_code":    cat_map.get(cc_cat, 0),
        "swh_cat_code":           cat_map.get(swh_c, 0),
        "wind_gusts_cat_code":    cat_map.get(wg_cat, 0),
        "mwd_cat_code":           cat_map.get(mwd_c, 0),
        "mwp_cat_code":           cat_map.get(mwp_c, 0),
        "occ_hour_sin":           h_sin,
        "occ_hour_cos":           h_cos,
        "occ_month_sin":          m_sin,
        "occ_month_cos":          m_cos,
        "occ_day_cos":            d_cos,
    }
    return pd.DataFrame([row])


# ──────────────────────────────────────────────────────────────────────────────
# Sidebar — Input Parameters
# ──────────────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 🚢 Maritime Predictor")
    st.markdown("---")

    # ── Location ──
    st.markdown('<div class="section-header">📍 Location</div>', unsafe_allow_html=True)
    lat = st.number_input("Latitude",  min_value=-90.0, max_value=90.0,  value=48.5, step=0.1, format="%.2f")
    lon = st.number_input("Longitude", min_value=-180.0, max_value=180.0, value=2.3, step=0.1, format="%.2f")

    sea_area = st.selectbox("Sea Area", [
        "North Atlantic", "South Atlantic", "North Pacific", "South Pacific",
        "Indian Ocean", "Mediterranean Sea", "Baltic Sea", "North Sea",
        "English Channel", "Caribbean Sea", "Red Sea", "Arabian Sea",
        "Bay of Bengal", "South China Sea", "Other",
    ])

    # ── Vessel ──
    st.markdown('<div class="section-header">⚓ Vessel</div>', unsafe_allow_html=True)
    ship_type_group = st.selectbox("Ship Type", [
        "Cargo", "Tanker", "Passenger", "Fishing", "Container",
        "Bulk Carrier", "General Cargo", "Ro-Ro", "Tug", "Other",
    ])
    ship_craft_type = st.selectbox("Craft Type", [
        "Motor Vessel", "Sailing Vessel", "Tug", "Barge", "Ferry",
        "Cruise Ship", "Naval Vessel", "Other",
    ])
    place_on_board = st.selectbox("Place on Board (incident location)", [
        "Deck", "Engine Room", "Bridge", "Cargo Hold", "Galley",
        "Accommodation", "Hull", "Other",
    ])

    # ── Voyage ──
    st.markdown('<div class="section-header">🗺️ Voyage</div>', unsafe_allow_html=True)
    voyage_segment = st.selectbox("Voyage Segment", [
        "Coastal", "Ocean", "Port", "Offshore", "Inland Waterway",
    ])
    ship_operation = st.selectbox("Ship Operation", [
        "Underway", "At anchor", "Moored", "Manoeuvring", "Loading/Discharging",
        "Fishing", "Towing/Pushing", "Drifting", "Other",
    ])
    ship_routeing = st.selectbox("Ship Routeing", [
        "No routeing", "Traffic Separation Scheme", "Deep Water Route",
        "Recommended Track", "Precautionary Area",
    ])

    # ── Date / Time ──
    st.markdown('<div class="section-header">🕐 Date & Time</div>', unsafe_allow_html=True)
    occ_date = st.date_input("Date of Occurrence", value=datetime.now().date())
    occ_hour = st.slider("Hour of Occurrence", 0, 23, 12)
    day_night = "Day" if 6 <= occ_hour <= 18 else "Night"
    st.info(f"Period: **{day_night}**")

    # ── Environmental ──
    st.markdown('<div class="section-header">🌊 Environmental Conditions</div>', unsafe_allow_html=True)
    beaufort = st.slider("Wind Force (Beaufort)", 0, 12, 4,
                          help="0 = Calm, 6 = Strong breeze, 12 = Hurricane")
    wind_speed  = beaufort_to_ms(beaufort)
    wind_gusts  = wind_speed * 1.4
    st.caption(f"Wind speed: **{wind_speed:.1f} m/s**  |  Gusts: **{wind_gusts:.1f} m/s**")

    swh          = st.slider("Significant Wave Height (m)", 0.0, 15.0, 1.5, 0.1)
    mwp_val      = st.slider("Mean Wave Period (s)", 2.0, 25.0, 8.0, 0.5)
    mwd_val      = st.slider("Mean Wave Direction (°)", 0, 359, 180, 5)
    temperature  = st.slider("Air Temperature (°C)", -20.0, 45.0, 15.0, 0.5)
    cloudcover   = st.slider("Cloud Cover (%)", 0, 100, 50)
    msl_hpa_val  = st.slider("Mean Sea Level Pressure (hPa)", 960, 1040, 1013)

    predict_btn = st.button("🔍 Predict Severity", use_container_width=True, type="primary")

# ──────────────────────────────────────────────────────────────────────────────
# Main Panel
# ──────────────────────────────────────────────────────────────────────────────
st.markdown(
    """
    <h1 style='text-align:center; color:#5ba8d4; font-size:2.4rem; margin-bottom:0;'>
        🚢 Maritime Accident Severity Predictor
    </h1>
    <p style='text-align:center; color:#6a9ab8; font-size:1rem; margin-top:4px;'>
        AI-powered risk assessment based on environmental & vessel context
    </p>
    <hr style='border:1px solid #1e3a5f; margin:20px 0;'>
    """,
    unsafe_allow_html=True,
)

if not model_ok:
    st.error(f"⚠️ Could not load model: {model_err}")
    st.stop()

col_map, col_result = st.columns([1.3, 1], gap="large")

# ── Map ──
with col_map:
    st.markdown('<div class="section-header">🗺️ Incident Location</div>', unsafe_allow_html=True)

    try:
        import folium
        from streamlit_folium import st_folium

        m = folium.Map(
            location=[lat, lon],
            zoom_start=5,
            tiles="CartoDB dark_matter",
        )
        folium.Marker(
            [lat, lon],
            popup=f"<b>Incident Location</b><br>Lat: {lat:.2f}, Lon: {lon:.2f}<br>Sea area: {sea_area}",
            tooltip="📍 Click for details",
            icon=folium.Icon(color="red", icon="ship", prefix="fa"),
        ).add_to(m)

        # Sea state circle — radius proportional to SWH
        folium.Circle(
            location=[lat, lon],
            radius=swh * 50_000,
            color="#2d7fc1",
            fill=True,
            fill_color="#1a4a7a",
            fill_opacity=0.25,
            tooltip=f"Wave height zone: {swh:.1f} m SWH",
        ).add_to(m)

        st_folium(m, width="100%", height=420, returned_objects=[])

    except ImportError:
        # Fallback static map via OpenStreetMap iframe
        st.markdown(
            f"""
            <iframe
              width="100%" height="420"
              src="https://www.openstreetmap.org/export/embed.html?bbox={lon-5},{lat-5},{lon+5},{lat+5}&layer=mapnik&marker={lat},{lon}"
              style="border:1px solid #1e3a5f; border-radius:12px;">
            </iframe>
            <p style='color:#5ba8d4; font-size:0.8rem; text-align:center;'>
              📍 {lat:.2f}°, {lon:.2f}° — {sea_area}
            </p>
            """,
            unsafe_allow_html=True,
        )

    # Environmental summary cards
    st.markdown('<div class="section-header">🌊 Conditions Summary</div>', unsafe_allow_html=True)
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.markdown(f"""<div class="metric-box"><h4>Wind</h4><p>Bf {beaufort}<br><span style='font-size:0.9rem;color:#a0c4dc;'>{wind_speed_cat(wind_speed)}</span></p></div>""", unsafe_allow_html=True)
    with c2:
        st.markdown(f"""<div class="metric-box"><h4>Waves</h4><p>{swh:.1f} m<br><span style='font-size:0.9rem;color:#a0c4dc;'>{swh_cat(swh)}</span></p></div>""", unsafe_allow_html=True)
    with c3:
        st.markdown(f"""<div class="metric-box"><h4>Pressure</h4><p>{msl_hpa_val} hPa<br><span style='font-size:0.9rem;color:#a0c4dc;'>{msl_cat(msl_hpa_val)}</span></p></div>""", unsafe_allow_html=True)
    with c4:
        st.markdown(f"""<div class="metric-box"><h4>Cloud</h4><p>{cloudcover}%<br><span style='font-size:0.9rem;color:#a0c4dc;'>{cloudcover_cat(cloudcover)}</span></p></div>""", unsafe_allow_html=True)

# ── Results Panel ──
with col_result:
    st.markdown('<div class="section-header">🔮 Prediction</div>', unsafe_allow_html=True)

    if predict_btn:
        with st.spinner("Running model…"):
            try:
                df_input = build_feature_row(
                    lat=lat, lon=lon,
                    sea_area=sea_area,
                    place_on_board=place_on_board,
                    ship_operation=ship_operation,
                    ship_routeing=ship_routeing,
                    voyage_segment=voyage_segment,
                    ship_craft_type=ship_craft_type,
                    ship_type_group=ship_type_group,
                    day_night=day_night,
                    occ_year=occ_date.year,
                    occ_month=occ_date.month,
                    occ_day=occ_date.day,
                    occ_hour=occ_hour,
                    temperature=temperature,
                    wind_speed=wind_speed,
                    wind_gusts=wind_gusts,
                    cloudcover=cloudcover,
                    mwd=mwd_val,
                    mwp=mwp_val,
                    swh=swh,
                    msl_hpa=msl_hpa_val,
                )

                pred_class = int(model.predict(df_input)[0])
                proba       = model.predict_proba(df_input)[0]

                # Main severity card
                st.markdown(
                    f"""
                    <div class="severity-card severity-{pred_class}">
                        <div style='font-size:3.5rem;'>{CLASS_EMOJIS[pred_class]}</div>
                        <div style='font-size:1.8rem; font-weight:800; color:#fff; margin:8px 0;'>
                            {CLASS_NAMES[pred_class]}
                        </div>
                        <div style='font-size:0.95rem; color:#cce4f0;'>
                            Predicted Severity Class {pred_class} of 3
                        </div>
                        <div style='font-size:2rem; font-weight:700; color:#fff; margin-top:10px;'>
                            {proba[pred_class]*100:.1f}% confidence
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

                # Probability bars
                st.markdown("#### Class Probabilities")
                bar_colors = ["#3dba7d", "#f0b800", "#f06800", "#e02020"]
                for i, (cname, p, color) in enumerate(zip(CLASS_NAMES, proba, bar_colors)):
                    pct = p * 100
                    fill_w = max(int(pct), 4)
                    st.markdown(
                        f"""
                        <div class="prob-bar-container">
                          <div class="prob-label">{CLASS_ICONS[i]} {cname}</div>
                          <div class="prob-bar-bg">
                            <div class="prob-bar-fill" style="width:{fill_w}%;background:{color};">
                              {pct:.1f}%
                            </div>
                          </div>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )

                # Risk factors summary
                st.markdown("#### ⚠️ Key Risk Factors")
                risks = []
                if beaufort >= 8:         risks.append(f"🌬️ High wind force (Bf {beaufort})")
                if swh >= 4:              risks.append(f"🌊 Very rough seas ({swh:.1f} m SWH)")
                if msl_hpa_val < 990:     risks.append(f"🌀 Very low pressure ({msl_hpa_val} hPa)")
                if day_night == "Night":  risks.append("🌙 Night-time operation")
                if ship_operation in ("Manoeuvring","Towing/Pushing"): risks.append(f"⚙️ Complex operation: {ship_operation}")
                if not risks:             risks.append("✅ No extreme risk factors detected")
                for r in risks:
                    st.markdown(f"- {r}")

            except Exception as e:
                st.error(f"Prediction error: {e}")
                st.exception(e)

    else:
        st.markdown(
            """
            <div style='text-align:center; padding:60px 20px; color:#4a7a9b;'>
                <div style='font-size:4rem;'>🔍</div>
                <p style='margin-top:16px; font-size:1rem;'>
                    Set your parameters in the sidebar<br>and click <b>Predict Severity</b>
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )

# ──────────────────────────────────────────────────────────────────────────────
# Bottom — Input summary table
# ──────────────────────────────────────────────────────────────────────────────
with st.expander("📋 Input Parameter Summary", expanded=False):
    summary = {
        "Location": f"({lat:.2f}°, {lon:.2f}°) — {sea_area}",
        "Ship Type / Craft": f"{ship_type_group} / {ship_craft_type}",
        "Voyage": f"{voyage_segment} | {ship_operation} | {ship_routeing}",
        "Incident Place": place_on_board,
        "Date / Hour": f"{occ_date}  {occ_hour:02d}:00  ({day_night})",
        "Wind (Beaufort)": f"Bf {beaufort} — {wind_speed:.1f} m/s ({wind_speed_cat(wind_speed)})",
        "Gusts": f"{wind_gusts:.1f} m/s",
        "Wave Height": f"{swh:.1f} m ({swh_cat(swh)})",
        "Wave Period": f"{mwp_val:.1f} s ({mwp_cat(mwp_val)})",
        "Wave Direction": f"{mwd_val}° ({mwd_cat(mwd_val)})",
        "Temperature": f"{temperature:.1f} °C",
        "Cloud Cover": f"{cloudcover}% ({cloudcover_cat(cloudcover)})",
        "MSL Pressure": f"{msl_hpa_val} hPa ({msl_cat(msl_hpa_val)})",
    }
    df_summary = pd.DataFrame(summary.items(), columns=["Parameter", "Value"])
    st.dataframe(df_summary, use_container_width=True, hide_index=True)

st.markdown(
    """
    <p style='text-align:center; color:#2d5a7a; font-size:0.78rem; margin-top:30px;'>
        Model: best_model.pkl · Trained on 4,068 maritime accident records ·
        4-class severity classification · Powered by scikit-learn
    </p>
    """,
    unsafe_allow_html=True,
)
