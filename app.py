"""
app.py - Streamlit web app for the Explainable Multi-Disease Risk Prediction System.

Run:  streamlit run app.py
Then open the link it prints (usually http://localhost:8501).

The app does not train anything. It loads the models saved by `python -m src.train`.
"""
import json
import math

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import shap
import streamlit as st

from src.config import DISEASES, FIG_DIR, MODEL_DIR, REPORT_DIR
from src.data_prep import load_clean
from src.explain import explain, make_explainer, top_factors

st.set_page_config(page_title="Multi-Disease Risk Prediction", page_icon="🩺", layout="wide")

MODEL_NAMES = ["Logistic Regression", "Random Forest", "XGBoost"]


# ---------------------------------------------------------------- loading
@st.cache_resource
def load_bundle(disease, model_name):
    slug = model_name.lower().replace(" ", "_")
    path = MODEL_DIR / f"{disease}__{slug}.joblib"
    if not path.exists():
        return None, None
    bundle = joblib.load(path)
    return bundle, make_explainer(bundle)


@st.cache_data
def load_best():
    p = MODEL_DIR / "best_models.json"
    return json.loads(p.read_text()) if p.exists() else {}


@st.cache_data
def load_metrics():
    p = REPORT_DIR / "metrics.csv"
    return pd.read_csv(p) if p.exists() else pd.DataFrame()


@st.cache_data
def presets(disease):
    """Typical (median) input values for healthy people and for people with the disease."""
    X, y = load_clean(disease)
    out = {}
    for label, mask in [("Typical healthy person", y == 0), ("Typical person with the disease", y == 1)]:
        med = X[mask].median()
        vals = {}
        for name, f in DISEASES[disease]["features"].items():
            v = med[name]
            if f["type"] == "choice":  # snap to the nearest allowed option
                v = min(f["options"], key=lambda c: abs(c - v))
            vals[name] = v
        out[label] = vals
    return out


def number_format(step):
    decimals = max(0, -math.floor(math.log10(step)))
    return f"%.{decimals}f"


def risk_band(p):
    if p < 0.3:
        return "Low", "green"
    if p < 0.6:
        return "Moderate", "orange"
    return "High", "red"


# ---------------------------------------------------------------- sidebar
st.sidebar.title("🩺 Disease Risk Predictor")
disease = st.sidebar.selectbox("Choose a disease", list(DISEASES),
                               format_func=lambda d: DISEASES[d]["title"])
best = load_best()
default_model = best.get(disease, "XGBoost")
model_name = st.sidebar.selectbox("Model", MODEL_NAMES, index=MODEL_NAMES.index(default_model),
                                  help="The default is the model with the best cross-validated ROC-AUC.")
if model_name == default_model:
    st.sidebar.caption("✅ Best model for this disease")
st.sidebar.markdown("---")
st.sidebar.warning("Educational project only. This tool is **not** a medical diagnosis. "
                   "Please consult a doctor about any health concern.")

cfg = DISEASES[disease]
bundle, explainer = load_bundle(disease, model_name)
if bundle is None:
    st.error("No trained model found. Run `python -m src.train` first, then reload this page.")
    st.stop()

st.title(f"{cfg['title']} risk prediction")
st.caption(f"Data: {cfg['source']}. Model: {model_name}.")

tab_predict, tab_perf, tab_global, tab_about = st.tabs(
    ["🔮 Predict & explain", "📊 Model performance", "🌍 What drives risk", "ℹ️ About the data"])

# ---------------------------------------------------------------- predict
with tab_predict:
    st.subheader("Enter patient details")
    preset_name = st.radio("Start the form from", list(presets(disease)), horizontal=True,
                           help="Fills every box with the median values from the dataset. "
                                "Then change any value you like.")
    start = presets(disease)[preset_name]
    values = {}
    with st.form("patient"):
        cols = st.columns(3)
        for i, (name, f) in enumerate(cfg["features"].items()):
            col = cols[i % 3]
            if f["type"] == "number":
                values[name] = col.number_input(
                    f["label"], min_value=float(f["min"]), max_value=float(f["max"]),
                    value=float(start[name]), step=float(f["step"]),
                    format=number_format(f["step"]), key=f"{disease}_{preset_name}_{name}")
            else:
                codes = list(f["options"].keys())
                values[name] = col.selectbox(
                    f["label"], codes, index=codes.index(start[name]),
                    format_func=lambda c, o=f["options"]: o[c], key=f"{disease}_{preset_name}_{name}")
        submitted = st.form_submit_button("Predict risk", type="primary")

    if submitted:
        X = pd.DataFrame([values], columns=bundle["features"]).astype(float)
        prob = float(bundle["pipeline"].predict_proba(X)[0, 1])
        band, colour = risk_band(prob)

        c1, c2 = st.columns([1, 2])
        with c1:
            st.metric("Risk score", f"{prob*100:.1f}%")
            st.markdown(f"### :{colour}[{band} risk]")
            st.caption("Bands: Low < 30%, Moderate 30–60%, High ≥ 60%. "
                       "Models were trained with balanced class weights, so read this as a "
                       "relative risk score rather than an exact probability.")
        with c2:
            expl = explain(bundle, X, explainer)[0]
            st.markdown("**Why? Biggest factors for this patient**")
            for f in top_factors(expl, k=5):
                arrow = "🔺" if f["shap"] > 0 else "🔻"
                st.write(f"{arrow} **{f['feature']}** = {f['value']:g} → {f['effect']}")

        st.markdown("#### SHAP waterfall plot")
        st.caption("Starts from the average prediction (bottom) and shows how each feature pushed "
                   "this patient's score up (red) or down (blue) to reach the final value (top).")
        fig = plt.figure()
        shap.plots.waterfall(expl, max_display=12, show=False)
        st.pyplot(plt.gcf(), clear_figure=True)
        plt.close("all")

# ---------------------------------------------------------------- performance
with tab_perf:
    metrics = load_metrics()
    if not metrics.empty:
        m = metrics[metrics.disease == disease].drop(columns="disease").set_index("model")
        st.subheader("Comparison of the three models")
        st.dataframe(m.style.format("{:.3f}").highlight_max(axis=0, color="#c8e6c9"),
                     width="stretch")
        st.caption("cv_* = 5-fold cross-validation on the training set; the other columns are on "
                   "the 20% test set the model never saw. ROC-AUC: 0.5 = guessing, 1.0 = perfect.")
    c1, c2 = st.columns(2)
    for col, name, cap in [(c1, "roc", "ROC curves"), (c2, "confusion", "Confusion matrix (best model)")]:
        p = FIG_DIR / f"{disease}_{name}.png"
        if p.exists():
            col.image(str(p), caption=cap)

# ---------------------------------------------------------------- global SHAP
with tab_global:
    st.subheader("Which features matter most overall (best model)")
    c1, c2 = st.columns(2)
    for col, name, cap in [(c1, "shap_bar", "Average impact of each feature"),
                           (c2, "shap_beeswarm", "Each dot is one test patient: red = high value, "
                                                 "blue = low value; right = raises risk")]:
        p = FIG_DIR / f"{disease}_{name}.png"
        if p.exists():
            col.image(str(p), caption=cap)

# ---------------------------------------------------------------- about
with tab_about:
    st.markdown(f"**Source:** [{cfg['source']}]({cfg['url']})")
    st.markdown(f"- Training rows: {bundle['train_rows']:,}  \n- Test rows: {bundle['test_rows']:,}  \n"
                f"- Share of patients with the disease: {bundle['positive_rate']*100:.1f}%")
    st.markdown("**Inputs used by the model**")
    st.table(pd.DataFrame({"Column": list(cfg["features"]),
                           "Meaning": [f["label"] for f in cfg["features"].values()]}))
