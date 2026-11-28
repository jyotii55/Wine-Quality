
import streamlit as st
import numpy as np
import pandas as pd
import joblib
import os

# =====================================================
# PAGE CONFIGURATION
# =====================================================

st.set_page_config(
    page_title="VINO NOIR | Wine Intelligence",
    page_icon="🍷",
    layout="wide",
    initial_sidebar_state="expanded"
)

# =====================================================
# CUSTOM CSS
# =====================================================

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Playfair+Display:wght@500;600;700&display=swap');

:root {
    --bg: #100E10;
    --panel: #191619;
    --panel2: #211B20;
    --wine: #9B405D;
    --wine-light: #C47A91;
    --text: #F4EDEB;
    --muted: #A99CA2;
    --border: #382B33;
}

.stApp {
    background: var(--bg);
    color: var(--text);
    font-family: 'DM Sans', sans-serif;
}

header[data-testid="stHeader"] {
    background: transparent;
}

[data-testid="stSidebar"] {
    background: #171216;
    border-right: 1px solid var(--border);
}

[data-testid="stSidebar"] * {
    color: var(--text);
}

.block-container {
    max-width: 1450px;
    padding-top: 2rem;
    padding-bottom: 2rem;
}

.brand {
    font-family: 'Playfair Display', serif;
    font-size: 30px;
    color: #F4DDE4;
    font-weight: 700;
    letter-spacing: 1px;
}

.brand-caption {
    font-size: 10px;
    color: var(--wine-light);
    letter-spacing: 3px;
    margin-top: 4px;
}

.hero {
    padding: 32px 36px;
    background: linear-gradient(110deg, #29151F, #482130 65%, #29151F);
    border: 1px solid #593244;
    border-radius: 17px;
    margin-bottom: 27px;
}

.hero-label {
    color: #D69BAD;
    font-size: 11px;
    font-weight: 700;
    letter-spacing: 3px;
}

.hero-title {
    font-family: 'Playfair Display', serif;
    font-size: 43px;
    color: #FFF5F4;
    margin: 9px 0;
    font-weight: 600;
}

.hero-description {
    color: #D4BEC6;
    font-size: 14px;
    margin: 0;
}

.section-heading {
    font-family: 'Playfair Display', serif;
    font-size: 26px;
    color: #F2E4E8;
    margin-bottom: 5px;
}

.section-description {
    color: var(--muted);
    font-size: 13px;
    margin-bottom: 20px;
}

.panel {
    background: var(--panel);
    border: 1px solid var(--border);
    padding: 22px;
    border-radius: 14px;
    height: 100%;
}

.panel-heading {
    color: #E7C2CE;
    font-size: 15px;
    font-weight: 700;
    letter-spacing: 0.5px;
    margin-bottom: 5px;
}

.panel-subtitle {
    color: var(--muted);
    font-size: 12px;
}

.stat-value {
    font-size: 27px;
    font-weight: 700;
    color: #F4DCE4;
    margin-top: 12px;
}

.stat-label {
    color: var(--muted);
    font-size: 12px;
}

div[data-testid="stNumberInput"] input {
    background: #211B20 !important;
    color: #F4EDEB !important;
    border: 1px solid #493540 !important;
    border-radius: 8px !important;
}

div[data-testid="stNumberInput"] label {
    color: #CFC1C6 !important;
    font-size: 12px !important;
}

div[data-testid="stForm"] {
    background: var(--panel);
    border: 1px solid var(--border);
    border-radius: 14px;
    padding: 23px;
}

.stButton button,
.stFormSubmitButton button {
    background: #87364F !important;
    color: white !important;
    border: 1px solid #A24C68 !important;
    border-radius: 9px !important;
    font-weight: 700 !important;
    min-height: 47px;
    transition: 0.2s ease;
}

.stButton button:hover,
.stFormSubmitButton button:hover {
    background: #A64D69 !important;
    border-color: #C77A92 !important;
}

.result-card {
    background: linear-gradient(135deg, #261A22, #321C29);
    border: 1px solid #654052;
    border-radius: 16px;
    padding: 28px;
    text-align: center;
}

.result-label {
    color: #D3A0B1;
    font-size: 11px;
    letter-spacing: 3px;
    font-weight: 700;
}

.result-value {
    font-family: 'Playfair Display', serif;
    color: #F7E6EB;
    font-size: 34px;
    margin-top: 14px;
}

.result-note {
    color: #C8B2BB;
    font-size: 13px;
    margin-top: 9px;
}

div[data-testid="stMetric"] {
    background: #211B20;
    border: 1px solid var(--border);
    border-radius: 11px;
    padding: 16px;
}

div[data-testid="stMetricLabel"] {
    color: var(--muted);
}

div[data-testid="stMetricValue"] {
    color: #F4DCE4;
}

div[data-testid="stProgressBar"] > div {
    background: #49303D;
}

div[data-testid="stProgressBar"] > div > div {
    background: #B65A78;
}

div[data-testid="stAlert"] {
    border-radius: 10px;
}

.footer {
    text-align: center;
    color: #796B73;
    font-size: 11px;
    padding: 30px 0 5px;
    letter-spacing: 1px;
}

hr {
    border-color: var(--border);
}

</style>
""", unsafe_allow_html=True)


# =====================================================
# LOAD TRAINED MODEL
# =====================================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "wine_model.pkl")

@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)

try:
    model = load_model()
except FileNotFoundError:
    st.error(
        "Model file not found. Please keep wine_model.pkl "
        "in the same folder as app.py."
    )
    st.stop()
except Exception as e:
    st.error(f"Unable to load model: {e}")
    st.stop()


# =====================================================
# SIDEBAR
# =====================================================

with st.sidebar:

    st.markdown(
        '<div class="brand">🍷 VINO NOIR</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="brand-caption">WINE INTELLIGENCE STUDIO</div>',
        unsafe_allow_html=True
    )

    st.divider()

    page = st.radio(
        "WORKSPACE",
        ["Dashboard", "Wine Analysis"],
        label_visibility="visible"
    )

    st.divider()

    st.markdown("### MODEL INFORMATION")

    st.markdown(
        '<span style="color:#C47A91;">●</span> '
        'Model successfully loaded',
        unsafe_allow_html=True
    )

    st.caption("Classification Engine")

    st.divider()

    st.markdown(
        '<div style="font-size:11px;color:#A99CA2;">'
        'VERSION 1.0.0<br><br>'
        'POWERED BY MACHINE LEARNING'
        '</div>',
        unsafe_allow_html=True
    )


# =====================================================
# HERO SECTION
# =====================================================

st.markdown("""
<div class="hero">
    <div class="hero-label">THE ART OF WINE INTELLIGENCE</div>
    <div class="hero-title">Vino Noir</div>
    <p class="hero-description">
        A smarter perspective on wine quality.
        Analyze chemical properties and discover
        predictions through machine learning.
    </p>
</div>
""", unsafe_allow_html=True)


# =====================================================
# DASHBOARD
# =====================================================

if page == "Dashboard":

    st.markdown(
        '<div class="section-heading">Studio Overview</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="section-description">'
        'Your wine intelligence workspace at a glance.'
        '</div>',
        unsafe_allow_html=True
    )

    c1, c2, c3 = st.columns(3)

    with c1:
        st.markdown("""
        <div class="panel">
            <div class="stat-label">ANALYSIS PARAMETERS</div>
            <div class="stat-value">11</div>
            <div class="panel-subtitle">Chemical properties</div>
        </div>
        """, unsafe_allow_html=True)

    with c2:
        st.markdown("""
        <div class="panel">
            <div class="stat-label">PREDICTION TYPE</div>
            <div class="stat-value">Binary</div>
            <div class="panel-subtitle">Good / Bad quality</div>
        </div>
        """, unsafe_allow_html=True)

    with c3:
        st.markdown("""
        <div class="panel">
            <div class="stat-label">MODEL STATUS</div>
            <div class="stat-value">Active</div>
            <div class="panel-subtitle">Trained model connected</div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    st.markdown(
        '<div class="section-heading">How it works</div>',
        unsafe_allow_html=True
    )

    c1, c2, c3 = st.columns(3)

    with c1:
        st.markdown("""
        <div class="panel">
            <div class="panel-heading">01 / INPUT</div>
            <br>
            Enter the chemical properties of your wine sample.
        </div>
        """, unsafe_allow_html=True)

    with c2:
        st.markdown("""
        <div class="panel">
            <div class="panel-heading">02 / ANALYSIS</div>
            <br>
            The trained machine learning model processes the input.
        </div>
        """, unsafe_allow_html=True)

    with c3:
        st.markdown("""
        <div class="panel">
            <div class="panel-heading">03 / RESULT</div>
            <br>
            Receive a wine quality classification and model confidence.
        </div>
        """, unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    if st.button("START WINE ANALYSIS →"):
        st.session_state["workspace_page"] = "Wine Analysis"
        st.rerun()


# =====================================================
# WINE ANALYSIS
# =====================================================

elif page == "Wine Analysis":

    st.markdown(
        '<div class="section-heading">Chemical Analysis</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="section-description">'
        'Enter the laboratory measurements of your wine sample.'
        '</div>',
        unsafe_allow_html=True
    )

    with st.form("wine_analysis_form"):

        col1, col2, col3 = st.columns(3)

        with col1:
            st.markdown(
                '<div class="panel-heading">01 — ACIDITY</div>',
                unsafe_allow_html=True
            )

            fixed_acidity = st.number_input(
                "Fixed Acidity", value=8.5, format="%.4f"
            )

            volatile_acidity = st.number_input(
                "Volatile Acidity", value=0.28, format="%.4f"
            )

            citric_acid = st.number_input(
                "Citric Acid", value=0.56, format="%.4f"
            )

            ph = st.number_input(
                "pH", value=3.30, format="%.4f"
            )

        with col2:
            st.markdown(
                '<div class="panel-heading">02 — COMPOSITION</div>',
                unsafe_allow_html=True
            )

            residual_sugar = st.number_input(
                "Residual Sugar", value=1.8, format="%.4f"
            )

            chlorides = st.number_input(
                "Chlorides", value=0.092, format="%.4f"
            )

            density = st.number_input(
                "Density", value=0.9969, format="%.4f"
            )

            sulphates = st.number_input(
                "Sulphates", value=0.75, format="%.4f"
            )

        with col3:
            st.markdown(
                '<div class="panel-heading">03 — OTHER PROPERTIES</div>',
                unsafe_allow_html=True
            )

            free_sulfur_dioxide = st.number_input(
                "Free Sulfur Dioxide", value=35.0, format="%.4f"
            )

            total_sulfur_dioxide = st.number_input(
                "Total Sulfur Dioxide", value=103.0, format="%.4f"
            )

            alcohol = st.number_input(
                "Alcohol (%)", value=12.8, format="%.4f"
            )

        st.markdown("---")

        submitted = st.form_submit_button(
            "ANALYZE WINE SAMPLE  →",
            use_container_width=True
        )

    # PREDICTION RESULT

    if submitted:

        input_data = np.array([[
            fixed_acidity,
            volatile_acidity,
            citric_acid,
            residual_sugar,
            chlorides,
            free_sulfur_dioxide,
            total_sulfur_dioxide,
            density,
            ph,
            sulphates,
            alcohol
        ]])

        try:

            prediction = model.predict(input_data)[0]

            st.markdown("---")

            st.markdown(
                '<div class="section-heading">Analysis Report</div>',
                unsafe_allow_html=True
            )

            st.markdown("<br>", unsafe_allow_html=True)

            if prediction == 1:

                result = "GOOD QUALITY"
                note = "The model classifies this sample as good quality."

            else:

                result = "BAD QUALITY"
                note = "The model classifies this sample as bad quality."

            st.markdown(f"""
            <div class="result-card">
                <div class="result-label">WINE QUALITY CLASSIFICATION</div>
                <div class="result-value">{result}</div>
                <div class="result-note">{note}</div>
            </div>
            """, unsafe_allow_html=True)

            if hasattr(model, "predict_proba"):

                probabilities = model.predict_proba(input_data)[0]

                st.markdown("<br>", unsafe_allow_html=True)

                st.markdown("### Prediction Probability")

                probability_col1, probability_col2 = st.columns(2)

                for index, (label, probability) in enumerate(
                    zip(model.classes_, probabilities)
                ):

                    with (
                        probability_col1
                        if index % 2 == 0
                        else probability_col2
                    ):

                        st.metric(
                            f"Class {label}",
                            f"{probability * 100:.2f}%"
                        )

                        st.progress(float(probability))

                predicted_probability = probabilities[
                    list(model.classes_).index(prediction)
                ]

                st.caption(
                    "Predicted class probability: "
                    f"{predicted_probability * 100:.2f}%"
                )

            else:
                st.info(
                    "This model does not provide prediction probabilities."
                )

            with st.expander("View submitted chemical values"):

                feature_names = [
                    "Fixed Acidity",
                    "Volatile Acidity",
                    "Citric Acid",
                    "Residual Sugar",
                    "Chlorides",
                    "Free Sulfur Dioxide",
                    "Total Sulfur Dioxide",
                    "Density",
                    "pH",
                    "Sulphates",
                    "Alcohol"
                ]

                report = pd.DataFrame({
                    "Chemical Property": feature_names,
                    "Input Value": input_data[0]
                })

                st.dataframe(
                    report,
                    use_container_width=True,
                    hide_index=True
                )

        except Exception as e:

            st.error(f"Prediction failed: {e}")

# =====================================================
# FOOTER
# =====================================================

st.markdown("""
<div class="footer">
    VINO NOIR &nbsp; | &nbsp; WINE INTELLIGENCE STUDIO
    <br><br>
    BUILT WITH PYTHON · SCIKIT-LEARN · STREAMLIT
</div>
""", unsafe_allow_html=True)
