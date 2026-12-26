from pathlib import Path
from urllib.parse import quote

import pandas as pd
import streamlit as st
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier

st.set_page_config(page_title="Cup and Code Predictor", page_icon="☕", layout="centered")

DATA_FILE = Path(__file__).parent / "starbucks_satisfactory_survey.csv"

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

COLUMNS = ["Timestamp", "Gender", "Age", "Status", "Income", "VisitFrequency", "Method", "TimeSpend",
           "Location", "MembershipCard", "ItemPurchase", "SpendPurchase", "QualityRating", "PriceRating",
           "PromotionRating", "AmbienceRating", "WifiRating", "ServiceRating", "MeetExpectations",
           "PromotionSource", "Loyalty"]

SECTIONS = {
    "Customer": {"Gender": "Gender", "Age": "Age", "Status": "Occupation", "Income": "Annual income",
                 "MembershipCard": "Membership card", "Location": "Nearest outlet"},
    "Visit habits": {"VisitFrequency": "Visit frequency", "Method": "How they enjoy it",
                     "TimeSpend": "Time per visit", "ItemPurchase": "Usual purchase",
                     "SpendPurchase": "Spend per visit", "Loyalty": "Will keep buying"},
    "Ratings from 1 to 5": {"QualityRating": "Quality", "PriceRating": "Price", "PromotionRating": "Promotions",
                            "AmbienceRating": "Ambience", "WifiRating": "WiFi", "ServiceRating": "Service",
                            "MeetExpectations": "Meetings and hangouts"},
}
TARGETS = {"👤 Loyalty": "Loyalty", "🛍️ Spending": "SpendPurchase", "📅 Visit frequency": "VisitFrequency"}
RESULT_NAMES = {"Loyalty": "Will keep buying", "SpendPurchase": "Spend per visit",
                "VisitFrequency": "Visit frequency"}
HIDDEN = {"never", "Never ", "Never buy", "I dont like coffee"}

st.markdown("""<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;600;700&family=Source+Serif+4:wght@700&display=swap');
:root {--wine:#6d0a1f; --cream:#fcf1e9; --paper:#fff8f3; --line:#ebd3c2; --ink:#4a1220;}
.stApp {background:#f6f0ea; color:var(--ink); font-family:'Inter',sans-serif;}
header[data-testid="stHeader"] {background:transparent;}
.block-container {max-width:680px; background:var(--cream); padding:3.5rem 1.25rem 2rem;
  margin-top:1rem; margin-bottom:1rem; border-radius:32px; box-shadow:0 14px 40px #6d0a1f22;}
.hero {display:flex; align-items:center; gap:8px; padding:22px 18px 38px; border-radius:24px;
  background:linear-gradient(150deg,#fde8da 45%,#d99a9c);}
.hero h1 {font-family:'Source Serif 4',serif; color:var(--wine); font-size:2.1rem; line-height:1.1; padding:0; margin:0;}
.hero p {margin:10px 0 0; font-size:.88rem; color:var(--ink);}
.hero img {width:38%;}
[data-testid="stWidgetLabel"] p {color:var(--ink); font-size:.82rem;}
div[data-baseweb="select"] > div {background:var(--paper); border:1px solid var(--line); border-radius:14px;
  min-height:48px; color:var(--wine); font-weight:600;}
div[data-baseweb="select"] svg {fill:#b4562f;}
div[data-baseweb="popover"] ul {background:var(--paper);}
div[data-baseweb="popover"] li {color:var(--ink);}
.stButton button {background:var(--wine); color:#fff; border:0; border-radius:16px; min-height:58px; box-shadow:0 6px 16px #6d0a1f40;}
.stButton button p {font-size:1.15rem; font-weight:700; color:#fff;}
.stButton button:hover, .stButton button:focus-visible {background:#8b1530; color:#fff; outline:2px solid #d99a9c;}
.card {display:flex; gap:14px; align-items:center; background:#f8dfdc; border:1px solid #edc7c2;
  border-radius:18px; padding:14px 16px; margin-bottom:10px; color:var(--ink);}
.tick {background:var(--wine); color:#fff; border-radius:50%; min-width:42px; height:42px; display:grid; place-items:center;}
.body {flex:1;}
.body b {display:block; color:var(--wine); font-size:1.35rem;}
.body small {font-size:.8rem;}
.bar {height:10px; background:#fff8f3; border-radius:9px; overflow:hidden; margin-top:5px;}
.bar i {display:block; height:100%; background:linear-gradient(90deg,#6d0a1f,#c9606c);}
div[data-testid="stRadio"] [role="radiogroup"] {display:grid; grid-template-columns:repeat(3,1fr); gap:6px;
  background:var(--paper); border-radius:18px; padding:8px;}
div[data-testid="stRadio"] label {justify-content:center; text-align:center; margin:0; padding:12px 4px; border-radius:12px; cursor:pointer;}
div[data-testid="stRadio"] label > div:first-child {display:none;}
div[data-testid="stRadio"] label p {color:var(--wine); font-weight:700; font-size:.85rem;}
div[data-testid="stRadio"] label:has(input:checked) {background:var(--wine);}
div[data-testid="stRadio"] label:has(input:checked) p {color:#fff;}
div[data-testid="stRadio"] label:has(input:focus-visible) {outline:2px solid #c9606c;}
h3 {font-family:'Source Serif 4',serif !important; color:var(--wine) !important; font-size:1.2rem !important;}
[data-testid="stExpander"] summary p, [data-testid="stCaptionContainer"] p {color:var(--ink);}
@media (max-width:500px) {.hero img {width:30%;} .hero h1 {font-size:1.6rem;}}
</style>""", unsafe_allow_html=True)


@st.cache_resource
def load_and_train():
    """Same data preparation, split and tree settings as CupAndCode.ipynb."""
    df = pd.read_csv(DATA_FILE)
    df.columns = COLUMNS
    df = df.drop(columns=["Timestamp", "PromotionSource"])
    df["Method"] = df["Method"].fillna(df["Method"].mode()[0])

    models = {}
    for target in TARGETS.values():
        y = df[target]
        X = pd.get_dummies(df.drop(columns=[target]), drop_first=True)
        X_train, X_temp, y_train, y_temp = train_test_split(
            X, y, test_size=0.30, random_state=42, stratify=y)
        X_test, _, y_test, _ = train_test_split(
            X_temp, y_temp, test_size=1 / 3, random_state=42, stratify=y_temp)
        model = DecisionTreeClassifier(max_depth=4, random_state=42).fit(X_train, y_train)
        models[target] = (model, list(X.columns), model.score(X_test, y_test))
    return df, models


st.markdown(
    f"""<div class="hero"><div><h1>Cup and Code Predictor</h1><p>Coffee Customer Prediction</p></div>
<img alt="Coffee cup with cherries and cinnamon" src="data:image/svg+xml,{quote(ART)}"></div>""",
    unsafe_allow_html=True,
)

if not DATA_FILE.exists():
    st.error(f"Add {DATA_FILE.name} to the same folder as app.py.")
    st.stop()

df, models = load_and_train()

# Keep answers when switching tabs (a hidden widget would otherwise reset)
for fields in SECTIONS.values():
    for col in fields:
        if col in st.session_state:
            st.session_state[col] = st.session_state[col]

tab = st.radio("What to predict", list(TARGETS), horizontal=True, label_visibility="collapsed")
target = TARGETS[tab]

answers = {}
for section, fields in SECTIONS.items():
    st.subheader(section)
    cells = st.columns(2)
    visible = [(c, label) for c, label in fields.items() if c != target]
    for i, (col, label) in enumerate(visible):
        options = sorted(v for v in df[col].unique() if v not in HIDDEN)
        if col not in st.session_state:
            st.session_state[col] = df[col].mode()[0]
        answers[col] = cells[i % 2].selectbox(label, options, key=col)

if st.button(f"✨ Predict {RESULT_NAMES[target].lower()}", use_container_width=True):
    model, feature_names, accuracy = models[target]
    # No drop_first here: with one row it would erase every text answer
    row = pd.get_dummies(pd.DataFrame([answers])).reindex(columns=feature_names, fill_value=0)
    proba = model.predict_proba(row)[0]
    label, confidence = model.classes_[proba.argmax()], proba.max()
    st.markdown(
        f'<div class="card"><div class="tick">✓</div><div class="body">{RESULT_NAMES[target]}<b>{label}</b>'
        f'<small>Confidence: {confidence:.0%}</small>'
        f'<div class="bar"><i style="width:{confidence:.0%}"></i></div></div></div>',
        unsafe_allow_html=True,
    )
    st.caption(f"Model accuracy on test data: {accuracy:.0%}")
