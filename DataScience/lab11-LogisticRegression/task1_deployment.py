import sys
from pathlib import Path
import joblib
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

FOLDER = Path(__file__).resolve().parent
DATA_FILE = FOLDER / "bank.csv"
MODEL_FILE = FOLDER / "logistic_model.joblib"


def train_model():
    df = pd.read_csv(DATA_FILE, sep=";")
    columns = ["age", "balance", "y"]
    print("Dataset rows:", len(df))
    # Checking Missing Balances and zero balances:
    # Method 1 (AI's way)
    print("Missing values:\n", df[columns].isna().sum())
    print("Zero balances:", (df["balance"] == 0).sum())
    # Method 2 (My independent check):
    # Verifying the suggested checks independently on the actual data.
    print("Missing balance (check):", len(df) - df["balance"].count())
    print("Zero balances (check):", len(df[df["balance"] == 0]))

    # Zero is a possible real balance, not automatically missing data.
    df = df.dropna(subset=columns)
    print("Rows after cleaning:", len(df))

    # Train a pipeline so scaling is saved with the classifier.
    X = df[["age", "balance"]]
    y = df["y"].map({"no": 0, "yes": 1})

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )

    model = Pipeline([
        ("scale", StandardScaler()),
        ("model", LogisticRegression(max_iter=1000))
    ])

    model.fit(X_train, y_train)
    print("Training:", len(X_train), "Testing:", len(X_test))
    print("Test accuracy:", round(model.score(X_test, y_test), 3))

    # Save the fitted pipeline for later use.
    joblib.dump(model, MODEL_FILE)
    print("Model saved:", MODEL_FILE.name)


def show_app():
    import streamlit as st

    st.set_page_config(
        page_title="Bank Subscription Predictor",
        page_icon="🏦",
        layout="wide"
    )

    # Custom CSS to style cards, badges, inputs, and the navy button
    st.markdown("""
        <style>
        .stApp {
            background-color: #f4f7fa;
        }
        .block-container {
            max-width: 1120px;
            padding-top: 2.5rem;
            padding-bottom: 2rem;
        }
        /* Style the two bordered Streamlit containers as white rounded cards */
        div[data-testid="stVerticalBlockBorderWrapper"] {
            background-color: #ffffff;
            border: 1px solid #e2e8f0 !important;
            border-radius: 18px !important;
            padding: 1.5rem 1.75rem !important;
            box-shadow: 0 4px 18px rgba(15, 23, 42, 0.04);
        }
        .step-header {
            display: flex;
            align-items: center;
            justify-content: space-between;
            margin-bottom: 1.25rem;
        }
        .step-left {
            display: flex;
            align-items: center;
            gap: 14px;
        }
        .step-badge {
            background-color: #edf2f7;
            color: #1e293b;
            font-weight: 700;
            font-size: 0.9rem;
            width: 42px;
            height: 42px;
            border-radius: 11px;
            display: flex;
            align-items: center;
            justify-content: center;
        }
        .step-title {
            font-size: 1.2rem;
            font-weight: 700;
            color: #0f172a;
            margin: 0;
            line-height: 1.25;
        }
        .step-sub {
            font-size: 0.88rem;
            color: #64748b;
            margin: 2px 0 0 0;
        }
        .req-tag {
            color: #dc2626;
            font-size: 0.82rem;
            font-weight: 500;
        }
        .field-title {
            font-weight: 700;
            font-size: 0.95rem;
            color: #0f172a;
            margin-bottom: 2px;
        }
        .field-sub {
            font-size: 0.82rem;
            color: #64748b;
            margin-bottom: 8px;
        }
        .card-divider {
            border: 0;
            border-top: 1px solid #e2e8f0;
            margin: 1.5rem 0 1.2rem 0;
        }
        .privacy-note {
            color: #64748b;
            font-size: 0.84rem;
            padding-top: 0.6rem;
        }
        /* Dark navy 'Run prediction' button */
        div.stButton > button {
            background-color: #112236 !important;
            color: #ffffff !important;
            border: none !important;
            border-radius: 12px !important;
            padding: 0.65rem 1.35rem !important;
            font-weight: 600 !important;
            font-size: 0.95rem !important;
            transition: background-color 0.2s ease;
        }
        div.stButton > button:hover {
            background-color: #1e3a5f !important;
            color: #ffffff !important;
        }
        </style>
    """, unsafe_allow_html=True)

    # On the first run, train only if the saved model is missing.
    if not MODEL_FILE.exists():
        if not DATA_FILE.exists():
            st.error("Place bank.csv beside your Python file, then rerun.")
            st.stop()
        train_model()

    # Load only a model file that you created or trust.
    model = joblib.load(MODEL_FILE)

    # Main 2-card split layout (Left: 01 Customer profile | Right: 02 Prediction result)
    left_card, right_card = st.columns([1.45, 1], gap="large")

    with left_card:
        with st.container(border=True):
            st.markdown("""
                <div class="step-header">
                    <div class="step-left">
                        <div class="step-badge">01</div>
                        <div>
                            <div class="step-title">Customer profile</div>
                            <div class="step-sub">Enter the two details used by the prediction model.</div>
                        </div>
                    </div>
                    <div class="req-tag">* Required</div>
                </div>
            """, unsafe_allow_html=True)

            in_col1, in_col2 = st.columns(2, gap="medium")

            with in_col1:
                st.markdown('<div class="field-title">Age</div><div class="field-sub">Customer age in years</div>', unsafe_allow_html=True)
                age = st.number_input(
                    "Age (years)",
                    min_value=18,
                    max_value=100,
                    value=35,
                    label_visibility="collapsed"
                )

            with in_col2:
                st.markdown('<div class="field-title">Account balance</div><div class="field-sub">Current customer balance (EUR)</div>', unsafe_allow_html=True)
                balance = st.number_input(
                    "Balance (EUR)",
                    value=1000,
                    step=100,
                    label_visibility="collapsed"
                )

            st.markdown('<hr class="card-divider">', unsafe_allow_html=True)

            foot_col1, foot_col2 = st.columns([1.4, 1])
            with foot_col1:
                st.markdown('<div class="privacy-note">🔒 Inputs stay in this preview and aren\'t saved.</div>', unsafe_allow_html=True)
            with foot_col2:
                predict_clicked = st.button("Run prediction  →", use_container_width=True)

    # Compute prediction only when the user clicks the button
    if predict_clicked:
        customer = pd.DataFrame({"age": [age], "balance": [balance]})
        prediction = model.predict(customer)[0]
        probability = float(model.predict_proba(customer)[0][1])

        ring_deg = round(probability * 360, 1)
        ring_color = "#10b981" if prediction == 1 else "#2563eb"
        pct_text = f"{probability:.2%}"
        verdict_text = f"Prediction: {'Yes' if prediction == 1 else 'No'} ({'Likely to subscribe' if prediction == 1 else 'Unlikely to subscribe'})"
        dot_color = "#10b981" if prediction == 1 else "#2563eb"
        bar_width = f"{min(max(probability * 100, 4), 100):.1f}%"
    else:
        ring_deg = 0
        ring_color = "#e2e8f0"
        pct_text = "—%"
        verdict_text = "Awaiting model"
        dot_color = "#d97706"
        bar_width = "0%"

    with right_card:
        with st.container(border=True):
            st.markdown(f"""
                <div class="step-header">
                    <div class="step-left">
                        <div class="step-badge">02</div>
                        <div>
                            <div class="step-title">Prediction result</div>
                            <div class="step-sub">Subscription likelihood</div>
                        </div>
                    </div>
                    <div title="Estimated probability of class 1 (Yes)" style="color:#64748b; font-size:1.1rem; cursor:help;">ⓘ</div>
                </div>

                <!-- Circular Donut Progress Ring -->
                <div style="display:flex; justify-content:center; margin: 1.2rem 0 1.3rem 0;">
                    <div style="
                        width: 158px;
                        height: 158px;
                        border-radius: 50%;
                        background: conic-gradient({ring_color} {ring_deg}deg, #e8eef5 0deg);
                        display: flex;
                        align-items: center;
                        justify-content: center;
                    ">
                        <div style="
                            width: 126px;
                            height: 126px;
                            border-radius: 50%;
                            background: #ffffff;
                            display: flex;
                            align-items: center;
                            justify-content: center;
                            font-size: 1.55rem;
                            font-weight: 800;
                            color: #0f172a;
                        ">
                            {pct_text}
                        </div>
                    </div>
                </div>

                <!-- Score & Class Verdict -->
                <div style="text-align:center; margin-bottom: 1.25rem;">
                    <div style="font-weight: 700; font-size: 0.95rem; color: #0f172a;">Probability score</div>
                    <div style="font-size: 0.88rem; color: #475569; margin-top: 4px; display:flex; align-items:center; justify-content:center; gap:7px;">
                        <span style="display:inline-block; width:8px; height:8px; border-radius:50%; background:{dot_color};"></span>
                        <span>{verdict_text}</span>
                    </div>
                </div>

                <!-- Lower to Higher Likelihood Bar -->
                <div style="margin-top: 0.5rem;">
                    <div style="width:100%; height:7px; background:#e8eef5; border-radius:999px; overflow:hidden;">
                        <div style="width:{bar_width}; height:100%; background:{ring_color}; border-radius:999px; transition: width 0.4s ease;"></div>
                    </div>
                    <div style="display:flex; justify-content:space-between; font-size:0.78rem; color:#64748b; margin-top:6px;">
                        <span>Lower likelihood</span>
                        <span>Higher likelihood</span>
                    </div>
                </div>
            """, unsafe_allow_html=True)


if __name__ == "__main__":
    if "--train" in sys.argv:
        if not DATA_FILE.exists():
            sys.exit("Place bank.csv beside your Python file before training.")
        train_model()
    else:
        show_app()