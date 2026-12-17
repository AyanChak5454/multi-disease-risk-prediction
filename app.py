import hashlib
import hmac
import json
import math
import re
import secrets
import sqlite3
import time
from contextlib import closing
from pathlib import Path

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

# ---------------------------------------------------------------- design
# Every colour is fixed here, so the app looks the same in light and dark mode.
st.markdown("""
<style>
:root, .stApp { color-scheme: light !important; }

/* page */
.stApp, [data-testid="stAppViewContainer"] { background: #F3F8FC !important; color: #24384B !important; }
[data-testid="stHeader"] { background: #F3F8FC !important; }
[data-testid="stHeader"] button, [data-testid="stHeader"] span,
[data-testid="stExpandSidebarButton"] * { color: #173B5E !important; }
.block-container { padding-top: 3.5rem; max-width: 1200px; }

/* text */
.stApp h1, .stApp h2, .stApp h3, .stApp h4 { color: #173B5E !important; }
.stApp [data-testid="stMarkdownContainer"] p,
.stApp [data-testid="stMarkdownContainer"] li,
.stApp [data-testid="stWidgetLabel"] p { color: #24384B !important; }
.stApp [data-testid="stCaptionContainer"], .stApp [data-testid="stCaptionContainer"] p,
.stApp [data-testid="stImageCaption"], .stApp [data-testid="stImageCaption"] p { color: #52687C !important; }
.stApp [data-testid="stMarkdownContainer"] code { background: #E5F0F8 !important; color: #06636D !important; }

/* sidebar */
[data-testid="stSidebar"], [data-testid="stSidebar"] > div { background: #E5F0F8 !important; }
[data-testid="stSidebar"] { border-right: 1px solid #CFE0EC !important; }
[data-testid="stSidebarResizeHandle"] { background-image: none !important; }
[data-testid="stSidebar"] hr { border-color: #C3D7E5 !important; }
[data-testid="stSidebarCollapseButton"] * { color: #173B5E !important; }

/* input boxes */
.stApp [data-baseweb="input"], .stApp [data-baseweb="base-input"],
.stApp [data-baseweb="select"] > div, .stApp [data-testid="stNumberInputContainer"] {
    background: #FFFFFF !important; border-color: #BFD3E1 !important; color: #24384B !important;
}
.stApp input { background: #FFFFFF !important; color: #24384B !important;
    -webkit-text-fill-color: #24384B !important; caret-color: #24384B !important; }
.stApp input::placeholder { color: #6B7F90 !important; -webkit-text-fill-color: #6B7F90 !important; }
.stApp [data-baseweb="select"] * { color: #24384B !important; }
.stApp [data-testid="stNumberInputContainer"] button,
.stApp [data-baseweb="input"] button { background: #EAF3F9 !important; color: #173B5E !important; }
.stApp [data-testid="InputInstructions"] { color: #52687C !important; }

/* dropdown list and tooltips (drawn outside .stApp) */
[data-baseweb="popover"] > div, [data-baseweb="popover"] ul,
[data-baseweb="popover"] [role="listbox"] { background: #FFFFFF !important; }
[data-baseweb="popover"] li, [data-baseweb="popover"] [role="option"],
[data-baseweb="popover"] [role="option"] * { color: #24384B !important; }
[data-baseweb="popover"] [role="option"] { background: #FFFFFF !important; }
[data-baseweb="popover"] [role="option"]:hover,
[data-baseweb="popover"] [role="option"][aria-selected="true"] { background: #DDEFF2 !important; }
[data-testid="stTooltipContent"], [data-testid="stTooltipContent"] * {
    background: #FFFFFF !important; color: #24384B !important; }

/* the same parts in newer Streamlit versions, which use different HTML */
.stApp [data-testid="stTextInputRootElement"],
.stApp [data-testid="stSelectbox"] [role="group"] {
    background: #FFFFFF !important; border-color: #BFD3E1 !important; }
.stApp [data-testid="stTextInputRootElement"]:focus-within,
.stApp [data-testid="stSelectbox"] [role="group"]:focus-within,
.stApp [data-testid="stNumberInputContainer"]:focus-within { border-color: #087E8B !important; }
.stApp [data-testid="stTextInputRootElement"] button,
.stApp [data-testid="stSelectbox"] [role="group"] button { background: #EAF3F9 !important; }
.stApp [data-testid="stTextInputRootElement"] button *,
.stApp [data-testid="stSelectbox"] [role="group"] button,
.stApp [data-testid="stSelectbox"] [role="group"] button * { color: #173B5E !important; }
[data-testid="stSelectboxVirtualDropdown"] { background: #FFFFFF !important;
    border: 1px solid #BFD3E1 !important; }
[data-testid="stSelectboxVirtualDropdown"] [role="option"],
[data-testid="stSelectboxVirtualDropdown"] [role="option"] * { color: #24384B !important; }
[data-testid="stSelectboxVirtualDropdown"] [role="option"]:hover,
[data-testid="stSelectboxVirtualDropdown"] [role="option"][data-focused="true"],
[data-testid="stSelectboxVirtualDropdown"] [role="option"][aria-selected="true"] {
    background: #DDEFF2 !important; }
.stApp [role="tab"] > [data-rac] { background: #087E8B !important; }
.stApp [role="tablist"], .stApp [role="tablist"]::before, .stApp [role="tablist"]::after {
    border-color: #D3E2EC !important; }
.stApp [role="tablist"]::before, .stApp [role="tablist"]::after { background-color: #D3E2EC !important; }
.stApp [data-testid="stText"], .stApp [data-testid="stText"] * { color: #24384B !important; }
.stApp [data-testid="stCaptionContainer"] { opacity: 1 !important; }
.stApp [data-testid="stTooltipIcon"] svg { color: #52687C !important; stroke: #52687C !important; }
.stApp [data-testid="stAlertContainer"] { background: #FBDFDF !important; }
.stApp [data-testid="stAlertContainer"] * { color: #9B1C1C !important; }
[data-testid="stSidebar"], [data-testid="stSidebar"] > div { box-shadow: none !important; }
[data-testid="stSelectboxVirtualDropdown"] { box-shadow: 0 4px 14px rgba(23, 59, 94, 0.18) !important; }

.stApp [data-testid="stElementToolbar"], .stApp [data-testid="stElementToolbar"] div,
.stApp [data-testid="stElementToolbar"] button { background: #FFFFFF !important; }
.stApp [data-testid="stElementToolbar"] * { color: #173B5E !important; }

/* buttons */
.stApp .stButton > button, .stApp [data-testid="stFormSubmitButton"] > button {
    background: #087E8B !important; border: none !important; border-radius: 10px;
    padding: 10px 22px; font-weight: 600;
}
.stApp .stButton > button:hover, .stApp [data-testid="stFormSubmitButton"] > button:hover {
    background: #06636D !important; }
.stApp .stButton > button *, .stApp [data-testid="stFormSubmitButton"] > button * { color: #FFFFFF !important; }
.stApp button:focus-visible { outline: 3px solid #7CC4CC !important; outline-offset: 2px; }

/* tabs */
.stApp [data-baseweb="tab"] p, .stApp [role="tab"] p { color: #52687C !important; font-weight: 600; }
.stApp [role="tab"][aria-selected="true"] p { color: #087E8B !important; }
.stApp [data-baseweb="tab-highlight"] { background: #087E8B !important; }
.stApp [data-baseweb="tab-border"] { background: #D3E2EC !important; }

/* cards */
.stApp [data-testid="stForm"] { background: #FFFFFF !important; border: 1px solid #DCE8F1 !important;
    border-radius: 14px; padding: 24px; }
.stApp [data-testid="stMetric"] { background: #FFFFFF !important; padding: 15px; border-radius: 12px;
    border: 1px solid #DCE8F1; }
.stApp [data-testid="stMetric"] * { color: #173B5E !important; }
.stApp [data-testid="stImage"] img { background: #FFFFFF; border-radius: 12px; }

.hero { background: #173B5E; border-radius: 16px; padding: 26px 30px; margin-bottom: 18px; }
.stApp .hero h1 { color: #FFFFFF !important; font-size: 2rem; padding: 0; margin: 0; }
.stApp [data-testid="stMarkdownContainer"] .hero p { color: #D5E6F2 !important; margin: 6px 0 0; }
.intro ul { padding-left: 1.2rem; }
.band { display: inline-block; padding: 8px 18px; border-radius: 999px; font-weight: 700;
    font-size: 1.1rem; margin: 12px 0; }
.band-low { background: #DDF3E4; color: #17633A; }
.band-moderate { background: #FDEBCF; color: #7F4A00; }
.band-high { background: #FBDFDF; color: #9B1C1C; }

/* performance table */
.table-wrap { overflow-x: auto; background: #FFFFFF; border: 1px solid #DCE8F1; border-radius: 12px; }
.table-wrap table { border: none !important; width: 100%; border-collapse: collapse; margin: 0; }
.table-wrap thead, .table-wrap tbody, .table-wrap tr { border: none !important; }
.table-wrap th { background: #E5F0F8 !important; color: #173B5E !important; text-align: left; }
.table-wrap th, .table-wrap td { padding: 10px 14px !important; border: none !important;
    border-bottom: 1px solid #E6EEF4 !important; white-space: nowrap; }
.table-wrap td { color: #24384B; }
</style>
""", unsafe_allow_html=True)


# ---------------------------------------------------------------- user accounts
DB_PATH = Path(__file__).resolve().parent / "users.db"
EMAIL_RE = re.compile(r"[^@\s]+@[^@\s]+\.[^@\s]+")
HASH_ROUNDS = 600_000
MIN_PASSWORD = 8
MAX_PASSWORD = 128
MAX_FAILED = 5
LOCK_SECONDS = 300


def connect():
    con = sqlite3.connect(DB_PATH, timeout=10)
    con.execute("""CREATE TABLE IF NOT EXISTS users (
        email TEXT PRIMARY KEY,
        salt BLOB NOT NULL,
        password_hash BLOB NOT NULL,
        failed INTEGER NOT NULL DEFAULT 0,
        locked_until REAL NOT NULL DEFAULT 0)""")
    return con


def hash_password(password, salt):
    return hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt, HASH_ROUNDS)


def register_user(email, password, confirm):
    """Create an account. Returns an error message, or None on success."""
    email = email.strip().lower()
    if not EMAIL_RE.fullmatch(email):
        return "Enter a valid email address."
    if not MIN_PASSWORD <= len(password) <= MAX_PASSWORD:
        return f"Use a password of {MIN_PASSWORD} to {MAX_PASSWORD} characters."
    if password != confirm:
        return "The two passwords do not match."
    salt = secrets.token_bytes(16)
    try:
        with closing(connect()) as con, con:
            con.execute("INSERT INTO users (email, salt, password_hash) VALUES (?, ?, ?)",
                        (email, salt, hash_password(password, salt)))
    except sqlite3.IntegrityError:
        return "An account with this email already exists. Log in instead."
    return None


def login_user(email, password):
    """Check a login. Returns an error message, or None on success."""
    email = email.strip().lower()
    wrong = "Incorrect email or password."
    if len(password) > MAX_PASSWORD:
        return wrong
    with closing(connect()) as con, con:
        row = con.execute("SELECT salt, password_hash, failed, locked_until FROM users WHERE email = ?",
                          (email,)).fetchone()
        if row is None:
            return wrong
        salt, saved, failed, locked_until = row
        if time.time() < locked_until:
            return "Too many failed attempts. Try again in a few minutes."
        if hmac.compare_digest(hash_password(password, salt), saved):
            con.execute("UPDATE users SET failed = 0, locked_until = 0 WHERE email = ?", (email,))
            return None
        if failed + 1 >= MAX_FAILED:
            con.execute("UPDATE users SET failed = 0, locked_until = ? WHERE email = ?",
                        (time.time() + LOCK_SECONDS, email))
        else:
            con.execute("UPDATE users SET failed = failed + 1 WHERE email = ?", (email,))
        return wrong


def logout():
    st.session_state.clear()


def auth_page():
    st.markdown('<div class="hero"><h1>🩺 Multi-Disease Risk Prediction</h1>'
                '<p>Machine learning risk scores with clear explanations</p></div>',
                unsafe_allow_html=True)
    left, right = st.columns(2, gap="large")
    with left:
        names = "".join(f"<li>{cfg['title']}</li>" for cfg in DISEASES.values())
        st.markdown(f'<div class="intro"><h3>Available predictions</h3><ul>{names}</ul>'
                    '<p>Each disease has three models, and every result comes with a SHAP '
                    'explanation of the factors behind it.</p></div>', unsafe_allow_html=True)
        st.caption("Academic project. Predictions are experimental and are not a medical diagnosis.")
    with right:
        tab_login, tab_register = st.tabs(["Login", "Register"])
        with tab_login:
            with st.form("login"):
                email = st.text_input("Email", key="login_email", autocomplete="email")
                password = st.text_input("Password", type="password", key="login_password",
                                         autocomplete="current-password")
                if st.form_submit_button("Log in", type="primary"):
                    error = login_user(email, password)
                    if error:
                        st.error(error)
                    else:
                        st.session_state["user"] = email.strip().lower()
                        st.rerun()
        with tab_register:
            with st.form("register"):
                email = st.text_input("Email", key="reg_email", autocomplete="email")
                password = st.text_input(f"Password (at least {MIN_PASSWORD} characters)",
                                         type="password", key="reg_password",
                                         autocomplete="new-password")
                confirm = st.text_input("Confirm password", type="password", key="reg_confirm",
                                        autocomplete="new-password")
                if st.form_submit_button("Create account", type="primary"):
                    error = register_user(email, password, confirm)
                    if error:
                        st.error(error)
                    else:
                        st.session_state["user"] = email.strip().lower()
                        st.rerun()


# Nothing below this point runs until the user has logged in.
if "user" not in st.session_state:
    auth_page()
    st.stop()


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
        return "Low"
    if p < 0.6:
        return "Moderate"
    return "High"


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
st.sidebar.caption("Logged in as")
st.sidebar.text(st.session_state["user"])
st.sidebar.button("Log out", on_click=logout, key="logout")
st.sidebar.markdown("---")
st.sidebar.caption("Academic Project | Experimental Predictions")

cfg = DISEASES[disease]
bundle, explainer = load_bundle(disease, model_name)
if bundle is None:
    st.error("No trained model found. Run `python -m src.train` first, then reload this page.")
    st.stop()

st.markdown(f'<div class="hero"><h1>{cfg["title"]} risk prediction</h1>'
            f'<p>Model: {model_name}. Experimental result, not a medical diagnosis.</p></div>',
            unsafe_allow_html=True)

tab_predict, tab_perf, tab_global = st.tabs(
    ["🔮 Predict & explain", "📊 Model performance", "🌍 What drives risk"])

# ---------------------------------------------------------------- predict
with tab_predict:
    st.subheader("Enter patient details")
    preset_name = list(presets(disease))[0]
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
        band = risk_band(prob)

        c1, c2 = st.columns([1, 2])
        with c1:
            st.metric("Risk score", f"{prob*100:.1f}%")
            st.markdown(f'<span class="band band-{band.lower()}">{band} risk</span>',
                        unsafe_allow_html=True)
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
        m.index.name = None
        st.subheader("Comparison of the three models")
        # An HTML table, because st.dataframe changes colour with the light/dark theme.
        table = m.style.format("{:.3f}").highlight_max(axis=0, color="#c8e6c9").to_html()
        st.markdown(f'<div class="table-wrap">{table}</div>', unsafe_allow_html=True)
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
