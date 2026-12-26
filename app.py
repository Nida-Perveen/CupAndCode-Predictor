from pathlib import Path
from urllib.parse import quote

import pandas as pd
import streamlit as st
from sklearn.tree import DecisionTreeClassifier

st.set_page_config(page_title="Cup and Code Predictor", page_icon="☕", layout="centered")

DATA_FILE = Path(__file__).parent / "starbucks_satisfactory_survey.csv"

# Input fields: label -> CSV column prefix
FEATURES = {
    "Gender": "1.",
    "Age": "2.",
    "Occupation": "3.",
    "Annual income": "4.",
    "Outlet distance": "8.",
    "Membership card": "9.",
    "Quality rating": "12.",
    "Price rating": "13.",
}
# Result title -> CSV column prefix
TARGETS = {"Customer loyalty": "20.", "Spend per visit": "11.", "Visit frequency": "5."}

ORDER = {
    "Gender": ["Male", "Female"],
    "Age": ["Below 20", "From 20 to 29", "From 30 to 39", "40 and above"],
    "Occupation": ["Student", "Employed", "Self-employed", "Housewife"],
    "Annual income": ["Less than RM25,000", "RM25,000 - RM50,000", "RM50,000 - RM100,000",
                      "RM100,000 - RM150,000", "More than RM150,000"],
    "Outlet distance": ["within 1km", "1km - 3km", "more than 3km"],
    "Membership card": ["No", "Yes"],
    "Quality rating": [1, 2, 3, 4, 5],
    "Price rating": [1, 2, 3, 4, 5],
}
DISPLAY = {
    "Quality rating": {1: "1 - Very poor", 2: "2 - Poor", 3: "3 - Average", 4: "4 - Good", 5: "5 - Excellent"},
    "Price rating": {1: "1 - Very expensive", 2: "2 - Expensive", 3: "3 - Fair", 4: "4 - Affordable", 5: "5 - Very affordable"},
}

ART = """<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 220 190'>
<path d='M165 100C150 60 170 25 205 10C215 45 200 80 165 100Z' fill='#9b2c3f'/>
<path d='M110 15q-15 18 0 35M135 8q-15 22 0 45' stroke='#d9a58f' stroke-width='5' fill='none' stroke-linecap='round'/>
<ellipse cx='120' cy='158' rx='90' ry='17' fill='#f3ddc9'/>
<path d='M165 85c45-8 45 50-8 48' stroke='#f7e6d5' stroke-width='13' fill='none'/>
<path d='M55 75h130c-2 55-30 82-65 82S57 130 55 75Z' fill='#fbefe0'/>
<ellipse cx='120' cy='75' rx='65' ry='19' fill='#b96a2c'/>
<path d='M95 75q25-18 50 0q-25 18-50 0' stroke='#f6dcb4' stroke-width='4' fill='none'/>
<path d='M28 140Q35 100 65 90M58 145Q55 110 65 90' stroke='#6b3b24' stroke-width='3' fill='none'/>
<circle cx='28' cy='155' r='18' fill='#8c1029'/><circle cx='60' cy='162' r='18' fill='#a3162f'/>
<path d='M135 180l75-32' stroke='#8a4a26' stroke-width='11' stroke-linecap='round'/></svg>"""

st.markdown("""<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;600;700&family=Source+Serif+4:wght@700&display=swap');
:root {--wine:#6d0a1f; --cream:#fcf1e9; --paper:#fff8f3; --line:#ebd3c2; --ink:#4a1220;}
.stApp {background:#f6f0ea; color:var(--ink); font-family:'Inter',sans-serif;}
header[data-testid="stHeader"] {background:transparent;}
.block-container {max-width:520px; background:var(--cream); padding:3.5rem 1.25rem 2rem;
  margin-top:1rem; margin-bottom:1rem; border-radius:32px; box-shadow:0 14px 40px #6d0a1f22;}
.hero {display:flex; align-items:center; gap:8px; padding:22px 18px 38px; border-radius:24px;
  background:linear-gradient(150deg,#fde8da 45%,#d99a9c);}
.hero h1 {font-family:'Source Serif 4',serif; color:var(--wine); font-size:2.1rem; line-height:1.1; padding:0; margin:0;}
.hero p {margin:10px 0 0; font-size:.88rem; color:var(--ink);}
.hero img {width:38%;}
.strip {display:grid; grid-template-columns:repeat(3,1fr); gap:6px; background:var(--paper);
  border-radius:18px; padding:8px; margin:-24px 6px 8px; position:relative;}
.strip div {text-align:center; font-size:.78rem; font-weight:700; color:var(--wine); padding:10px 2px; border-radius:12px;}
.strip div:first-child {background:var(--wine); color:#fff;}
.strip span {display:block; font-size:1.3rem;}
[data-testid="stWidgetLabel"] p {color:var(--ink); font-size:.82rem;}
div[data-baseweb="select"] > div {background:var(--paper); border:1px solid var(--line); border-radius:14px;
  min-height:48px; color:var(--wine); font-weight:600;}
div[data-baseweb="select"] svg {fill:#b4562f;}
div[data-baseweb="popover"] ul {background:var(--paper);}
div[data-baseweb="popover"] li {color:var(--ink);}
.stButton button {background:var(--wine); color:#fff; border:0; border-radius:16px; min-height:58px; box-shadow:0 6px 16px #6d0a1f40;}
.stButton button p {font-size:1.15rem; font-weight:700; color:#fff;}
.stButton button:hover, .stButton button:focus-visible {background:#8b1530; color:#fff; outline:2px solid #d99a9c;}
.stTabs [data-baseweb="tab"] p {color:var(--wine); font-weight:600;}
.card {display:flex; gap:14px; align-items:center; background:#f8dfdc; border:1px solid #edc7c2;
  border-radius:18px; padding:14px 16px; margin-bottom:10px; color:var(--ink);}
.tick {background:var(--wine); color:#fff; border-radius:50%; min-width:42px; height:42px; display:grid; place-items:center;}
.body {flex:1;}
.body b {display:block; color:var(--wine); font-size:1.35rem;}
.body small {font-size:.8rem;}
.bar {height:10px; background:#fff8f3; border-radius:9px; overflow:hidden; margin-top:5px;}
.bar i {display:block; height:100%; background:linear-gradient(90deg,#6d0a1f,#c9606c);}
</style>""", unsafe_allow_html=True)


def find_column(df, prefix):
    return next(c for c in df.columns if c.startswith(prefix))


def encode(frame):
    """Turn each answer into its position in ORDER."""
    return pd.DataFrame({name: frame[name].map(ORDER[name].index) for name in FEATURES})


@st.cache_resource
def train_models():
    raw = pd.read_csv(DATA_FILE)
    inputs = pd.DataFrame({name: raw[find_column(raw, p)] for name, p in FEATURES.items()})
    X = encode(inputs)
    models = {}
    for title, prefix in TARGETS.items():
        tree = DecisionTreeClassifier(max_depth=4, min_samples_leaf=4, random_state=42)
        models[title] = tree.fit(X, raw[find_column(raw, prefix)])
    return models


st.markdown(
    f"""<div class="hero"><div><h1>Cup and Code Predictor</h1><p>Coffee Customer Prediction</p></div>
<img alt="Coffee cup with cherries and cinnamon" src="data:image/svg+xml,{quote(ART)}"></div>
<div class="strip"><div><span>👤</span>Loyalty</div><div><span>🛍️</span>Spending</div>
<div><span>📅</span>Visit frequency</div></div>""",
    unsafe_allow_html=True,
)

if not DATA_FILE.exists():
    st.error(f"Add {DATA_FILE.name} to the same folder as app.py.")
    st.stop()

models = train_models()
st.session_state.setdefault("history", [])
home, history = st.tabs(["🏠 Home", "🕘 History"])

with home:
    defaults = {"Age": 1, "Quality rating": 3, "Price rating": 2}
    answers = {}
    for name, options in ORDER.items():
        answers[name] = st.selectbox(
            name, options, index=defaults.get(name, 0),
            format_func=lambda v, n=name: DISPLAY.get(n, {}).get(v, str(v)),
        )

    if st.button("✨ Predict", use_container_width=True):
        row = encode(pd.DataFrame([answers]))
        record = dict(answers)
        cards = ""
        for title, model in models.items():
            proba = model.predict_proba(row)[0]
            best = proba.argmax()
            label, confidence = model.classes_[best], proba[best]
            record[title] = label
            cards += (
                f'<div class="card"><div class="tick">✓</div><div class="body">{title}<b>{label}</b>'
                f'<small>Confidence: {confidence:.0%}</small>'
                f'<div class="bar"><i style="width:{confidence:.0%}"></i></div></div></div>'
            )
        st.session_state.history.insert(0, record)
        st.markdown(cards, unsafe_allow_html=True)

with history:
    if st.session_state.history:
        st.dataframe(pd.DataFrame(st.session_state.history), hide_index=True)
    else:
        st.info("No predictions yet. Press Predict on the Home tab.")
