import streamlit as st
import pandas as pd
import joblib
import os
from datetime import datetime, time

# =====================================================
# PAGE CONFIGURATION
# =====================================================

st.set_page_config(
    page_title="CycleSense | Demand Intelligence",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# =====================================================
# CUSTOM UI DESIGN (VIBRANT, NO EMOJIS)
# =====================================================

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&display=swap');

html, body, [class*="css"] {
    font-family: 'Plus Jakarta Sans', -apple-system, BlinkMacSystemFont, sans-serif;
}

.stApp {
    background: linear-gradient(135deg, #EEF2FF 0%, #F0FDFA 50%, #F8FAFC 100%);
}

.block-container {
    max-width: 1120px;
    padding-top: 2rem;
    padding-bottom: 3rem;
}

header[data-testid="stHeader"] {
    background: transparent;
}

/* Vibrant Hero Banner */
.hero {
    background: linear-gradient(125deg, #312E81 0%, #4F46E5 45%, #06B6D4 100%);
    padding: 42px 44px;
    border-radius: 24px;
    color: #FFFFFF;
    margin-bottom: 28px;
    box-shadow: 0 20px 40px -12px rgba(79, 70, 229, 0.35);
    position: relative;
    overflow: hidden;
}

.hero-tag {
    display: inline-block;
    background: rgba(255, 255, 255, 0.16);
    border: 1px solid rgba(255, 255, 255, 0.28);
    color: #ECFEFF;
    font-size: 11px;
    font-weight: 700;
    letter-spacing: 0.12em;
    text-transform: uppercase;
    padding: 6px 14px;
    border-radius: 999px;
    margin-bottom: 16px;
}

.hero h1 {
    color: #FFFFFF;
    font-size: 42px;
    font-weight: 800;
    letter-spacing: -0.02em;
    margin: 0 0 10px 0;
    line-height: 1.1;
}

.hero p {
    color: #E0E7FF;
    font-size: 16px;
    font-weight: 400;
    margin: 0;
    max-width: 600px;
    line-height: 1.5;
}

/* Section Headers */
.section-header {
    display: flex;
    align-items: center;
    gap: 12px;
    margin-top: 8px;
    margin-bottom: 16px;
}

.section-badge {
    background: linear-gradient(135deg, #4F46E5, #06B6D4);
    color: #FFFFFF;
    font-size: 12px;
    font-weight: 800;
    padding: 4px 10px;
    border-radius: 8px;
    letter-spacing: 0.05em;
}

.section-label {
    color: #1E1B4B;
    font-size: 20px;
    font-weight: 800;
    letter-spacing: -0.01em;
}

/* Form Card */
div[data-testid="stForm"] {
    background: #FFFFFF;
    padding: 32px;
    border-radius: 22px;
    border: 1px solid #E0E7FF;
    box-shadow: 0 10px 30px -10px rgba(49, 46, 129, 0.08);
}

/* Day Type Status Pill */
.status-pill {
    display: inline-flex;
    align-items: center;
    gap: 8px;
    padding: 10px 16px;
    border-radius: 10px;
    font-weight: 700;
    font-size: 14px;
    width: 100%;
    margin-top: 2px;
}

.status-working {
    background: #ECFEFF;
    color: #0E7490;
    border: 1px solid #A5F3FC;
}

.status-off {
    background: #F5F3FF;
    color: #6D28D9;
    border: 1px solid #DDD6FE;
}

.dot {
    width: 9px;
    height: 9px;
    border-radius: 50%;
    display: inline-block;
}

.dot-cyan { background: #06B6D4; }
.dot-violet { background: #8B5CF6; }

/* Vibrant Submit Button */
div[data-testid="stButton"] button,
div[data-testid="stFormSubmitButton"] button {
    background: linear-gradient(95deg, #4F46E5 0%, #7C3AED 50%, #EC4899 100%);
    color: #FFFFFF;
    border: none;
    border-radius: 12px;
    height: 54px;
    font-weight: 700;
    font-size: 16px;
    letter-spacing: 0.02em;
    box-shadow: 0 10px 24px -6px rgba(124, 58, 237, 0.45);
    transition: transform 0.15s ease, box-shadow 0.15s ease;
    margin-top: 10px;
}

div[data-testid="stFormSubmitButton"] button:hover {
    transform: translateY(-1px);
    box-shadow: 0 14px 28px -6px rgba(236, 72, 153, 0.45);
    color: #FFFFFF;
    border: none;
}

/* Result Cards */
.result-card {
    background: #FFFFFF;
    padding: 30px;
    border-radius: 22px;
    border: 1px solid #E0E7FF;
    min-height: 205px;
    box-shadow: 0 12px 30px -12px rgba(49, 46, 129, 0.1);
    display: flex;
    flex-direction: column;
    justify-content: space-between;
}

.result-card.accent-indigo {
    border-top: 5px solid #4F46E5;
}

.result-card.accent-high {
    border-top: 5px solid #F43F5E;
}

.result-card.accent-normal {
    border-top: 5px solid #10B981;
}

.card-eyebrow {
    color: #64748B;
    font-size: 12px;
    font-weight: 800;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    margin-bottom: 12px;
}

.result-number {
    background: linear-gradient(120deg, #312E81, #4F46E5, #06B6D4);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    font-size: 48px;
    font-weight: 800;
    line-height: 1.05;
    margin-bottom: 6px;
}

.card-sub {
    color: #64748B;
    font-size: 14px;
    margin: 0;
}

.demand-badge {
    display: inline-block;
    padding: 12px 20px;
    border-radius: 12px;
    font-weight: 800;
    font-size: 20px;
    letter-spacing: 0.03em;
    margin-bottom: 10px;
    width: fit-content;
}

.badge-high {
    background: linear-gradient(135deg, #FFE4E6, #FECDD3);
    color: #BE123C;
    border: 1px solid #FDA4AF;
}

.badge-normal {
    background: linear-gradient(135deg, #D1FAE5, #A7F3D0);
    color: #047857;
    border: 1px solid #6EE7B7;
}

.model-meta {
    margin-top: 16px;
    padding-top: 12px;
    border-top: 1px solid #F1F5F9;
    font-size: 12px;
    font-weight: 600;
    color: #94A3B8;
}

/* Divider styling */
hr {
    border: none;
    height: 1px;
    background: linear-gradient(90deg, transparent, #CBD5E1, transparent);
    margin: 26px 0;
}

/* Callout Boxes */
.insight-box {
    padding: 18px 22px;
    border-radius: 14px;
    font-size: 14px;
    font-weight: 500;
    margin-top: 12px;
    line-height: 1.5;
}

.insight-ok {
    background: #ECFDF5;
    border-left: 4px solid #10B981;
    color: #065F46;
}

.insight-warn {
    background: #FFFBEB;
    border-left: 4px solid #F59E0B;
    color: #92400E;
}

.insight-note {
    background: #EEF2FF;
    border-left: 4px solid #6366F1;
    color: #3730A3;
}

/* Footer */
.footer {
    text-align: center;
    color: #64748B;
    font-size: 12px;
    font-weight: 700;
    letter-spacing: 0.12em;
    padding-top: 32px;
    margin-top: 20px;
}

/* Slider Accent Color */
div[data-baseweb="slider"] div[role="slider"] {
    background-color: #4F46E5 !important;
}
</style>
""", unsafe_allow_html=True)

# =====================================================
# LOAD MODEL
# =====================================================

@st.cache_resource
def load_models():
    return joblib.load("model/models.joblib")


if not os.path.exists("model/models.joblib"):
    st.error("Model not found. Run train_model.py first.")
    st.stop()

models = load_models()

regression_model = models["regression_model"]
classification_model = models["classification_model"]

features = models["input_features"]
threshold = models["threshold"]

regression_name = models["regression_model_name"]
classification_name = models["classification_model_name"]

# =====================================================
# HERO SECTION
# =====================================================

st.markdown("""
<div class="hero">
    <div class="hero-tag">Demand Intelligence Platform</div>
    <h1>CycleSense</h1>
    <p>Forecast hourly bicycle rental volume and proactively detect potential fleet capacity shortages using machine learning.</p>
</div>
""", unsafe_allow_html=True)

# =====================================================
# INPUT FORM
# =====================================================

st.markdown("""
<div class="section-header">
    <span class="section-badge">01</span>
    <span class="section-label">Rental Conditions</span>
</div>
""", unsafe_allow_html=True)

now = datetime.now()

with st.form("prediction_form"):

    col1, col2 = st.columns(2)

    with col1:
        selected_date = st.date_input(
            "Prediction Date",
            value=now.date()
        )

    with col2:
        selected_time = st.time_input(
            "Prediction Hour",
            value=time(now.hour, 0)
        )

    # Dataset weekday: Sunday = 0, Monday = 1, ..., Saturday = 6
    weekday = (selected_date.weekday() + 1) % 7
    month = selected_date.month
    hour = selected_time.hour

    # Dataset season mapping
    if month in [3, 4, 5]:
        season = 1
    elif month in [6, 7, 8]:
        season = 2
    elif month in [9, 10, 11]:
        season = 3
    else:
        season = 4

    st.markdown("<hr>", unsafe_allow_html=True)

    col1, col2 = st.columns(2)

    with col1:
        holiday = st.selectbox(
            "Is it a public holiday?",
            [0, 1],
            format_func=lambda x: "No" if x == 0 else "Yes"
        )

    with col2:
        workingday = int(weekday not in [0, 6] and holiday == 0)
        st.markdown("<div style='font-size:14px; font-weight:600; color:#334155; margin-bottom:6px;'>Day Type</div>", unsafe_allow_html=True)

        if workingday:
            st.markdown("""
            <div class="status-pill status-working">
                <span class="dot dot-cyan"></span> Working Day
            </div>
            """, unsafe_allow_html=True)
        else:
            st.markdown("""
            <div class="status-pill status-off">
                <span class="dot dot-violet"></span> Weekend / Holiday
            </div>
            """, unsafe_allow_html=True)

    st.markdown("<hr>", unsafe_allow_html=True)

    st.markdown("""
    <div class="section-header">
        <span class="section-badge">02</span>
        <span class="section-label">Weather Conditions</span>
    </div>
    """, unsafe_allow_html=True)

    col1, col2 = st.columns(2)

    with col1:
        weather = st.selectbox(
            "Weather Situation",
            [1, 2, 3, 4],
            format_func=lambda x: {
                1: "Clear / Partly Cloudy",
                2: "Mist / Cloudy",
                3: "Light Rain / Snow",
                4: "Heavy Rain / Snow"
            }[x]
        )

        temp = st.slider(
            "Temperature (normalized)",
            0.0, 1.0, 0.50, 0.01
        )

        atemp = st.slider(
            "Feels-like Temperature (normalized)",
            0.0, 1.0, 0.50, 0.01
        )

    with col2:
        humidity = st.slider(
            "Humidity (normalized)",
            0.0, 1.0, 0.50, 0.01
        )

        windspeed = st.slider(
            "Wind Speed (normalized)",
            0.0, 1.0, 0.20, 0.01
        )

    st.caption(
        "Weather measurements use the normalized 0–1 scale of the training dataset."
    )

    submitted = st.form_submit_button(
        "GENERATE PREDICTION",
        use_container_width=True
    )

# =====================================================
# PREDICTION
# =====================================================

if submitted:
    st.session_state.pop("prediction_result", None)

    input_data = {
        "season": season,
        "mnth": month,
        "hr": hour,
        "holiday": holiday,
        "weekday": weekday,
        "workingday": workingday,
        "weathersit": weather,
        "temp": temp,
        "atemp": atemp,
        "hum": humidity,
        "windspeed": windspeed
    }

    input_df = pd.DataFrame(
        [[input_data[col] for col in features]],
        columns=features
    )

    if not input_df.notna().all().all():
        st.error("Please complete all input fields.")
    else:
        try:
            estimate = max(0,float(regression_model.predict(input_df)[0]))
            alert = int(classification_model.predict(input_df)[0])

            st.session_state.prediction_result = {
                "estimate": estimate,
                "alert": alert
            }
        except Exception as error:
            st.error(f"Prediction failed: {error}")

# =====================================================
# DISPLAY RESULTS
# =====================================================

if "prediction_result" in st.session_state:

    result = st.session_state.prediction_result

    st.markdown("<hr>", unsafe_allow_html=True)

    st.markdown("""
    <div class="section-header">
        <span class="section-badge">03</span>
        <span class="section-label">Prediction Results</span>
    </div>
    """, unsafe_allow_html=True)

    col1, col2 = st.columns(2)

    with col1:
        st.markdown(f"""
        <div class="result-card accent-indigo">
            <div>
                <div class="card-eyebrow">Expected Hourly Rentals</div>
                <div class="result-number">{result['estimate']:.2f}</div>
                <p class="card-sub">Estimated bicycles rented per hour</p>
            </div>
            <div class="model-meta">MODEL: {regression_name}</div>
        </div>
        """, unsafe_allow_html=True)

    with col2:
        if result["alert"] == 1:
            accent_class = "accent-high"
            badge_html = '<div class="demand-badge badge-high">HIGH DEMAND</div>'
            desc_text = "Potential capacity shortage detected."
        else:
            accent_class = "accent-normal"
            badge_html = '<div class="demand-badge badge-normal">NORMAL DEMAND</div>'
            desc_text = "Demand predicted within normal capacity."

        st.markdown(f"""
        <div class="result-card {accent_class}">
            <div>
                <div class="card-eyebrow">Capacity Alert</div>
                {badge_html}
                <p class="card-sub">{desc_text}</p>
            </div>
            <div class="model-meta">MODEL: {classification_name}</div>
        </div>
        """, unsafe_allow_html=True)

    # =================================================
    # INTERPRETATION
    # =================================================

    estimate_alert = int(result["estimate"] >= threshold)
    classifier_alert = result["alert"]

    if estimate_alert == classifier_alert:
        if classifier_alert == 1:
            st.markdown("""
            <div class="insight-box insight-ok">
                <strong>Consensus: High Demand.</strong> Both models indicate demand will meet or exceed the capacity threshold. Verify bicycle availability and rebalancing schedules.
            </div>
            """, unsafe_allow_html=True)
        else:
            st.markdown("""
            <div class="insight-box insight-ok">
                <strong>Consensus: Normal Demand.</strong> Both models indicate demand will remain comfortably below capacity.
            </div>
            """, unsafe_allow_html=True)
    else:
        st.markdown("""
        <div class="insight-box insight-warn">
            <strong>Model Divergence.</strong> The regression model estimates a numerical quantity, while the classification model predicts a separate high-demand category. Verify current conditions before taking action.
        </div>
        """, unsafe_allow_html=True)

    st.markdown(f"""
    <div class="insight-box insight-note">
        <strong>Threshold:</strong> {threshold} rentals/hour &nbsp;|&nbsp;
        <strong>Limitation:</strong> Predictions are based on historical 2011–2012 data. Shifts in demand patterns, location, or special events may affect reliability.
    </div>
    """, unsafe_allow_html=True)

# =====================================================
# FOOTER
# =====================================================

st.markdown("""
<div class="footer">
    CYCLESENSE &nbsp;|&nbsp; DATA SCIENCE LAB &nbsp;|&nbsp; AIR UNIVERSITY
</div>
""", unsafe_allow_html=True)