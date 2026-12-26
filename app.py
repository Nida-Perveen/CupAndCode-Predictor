from pathlib import Path
from urllib.parse import quote

import pandas as pd
import streamlit as st
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier

st.set_page_config(page_title="Cup and Code Predictor", page_icon="☕", layout="centered")

DATA_FILE = Path(__file__).parent / "starbucks_satisfactory_survey.csv"

ART = """<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 230 200'><defs><radialGradient id='c' cx='.35' cy='.35'><stop stop-color='#c92a45'/><stop offset='1' stop-color='#6d0a1f'/></radialGradient><linearGradient id='m' x1='0' x2='1'><stop stop-color='#fffaf2'/><stop offset='1' stop-color='#e8c9ad'/></linearGradient></defs><path transform='translate(178 100) rotate(5)' d='M0 0C-20-15-18-45 0-62C18-45 20-15 0 0Z' fill='#8c2335'/><path transform='translate(178 100) rotate(5)' d='M0 0V-50' stroke='#e7b0a8' stroke-width='1.5'/><path transform='translate(182 104) rotate(48)' d='M0 0C-20-15-18-45 0-62C18-45 20-15 0 0Z' fill='#a8404c'/><path transform='translate(182 104) rotate(48)' d='M0 0V-50' stroke='#e7b0a8' stroke-width='1.5'/><path transform='translate(170 98) rotate(-32)' d='M0 0C-20-15-18-45 0-62C18-45 20-15 0 0Z' fill='#b4565c'/><path transform='translate(170 98) rotate(-32)' d='M0 0V-50' stroke='#e7b0a8' stroke-width='1.5'/><path d='M105 12c-16 17 14 24 0 43M130 4c-18 22 16 30 0 52' stroke='#d8a18b' stroke-width='4' fill='none' stroke-linecap='round'/><ellipse cx='118' cy='168' rx='90' ry='17' fill='#f6e3d0'/><ellipse cx='118' cy='164' rx='62' ry='9' fill='#e3c3a8'/><path d='M172 92c46-12 46 48-14 52' stroke='url(#m)' stroke-width='12' fill='none'/><path d='M50 80h136c-1 56-30 84-68 84S51 136 50 80Z' fill='url(#m)'/><ellipse cx='118' cy='80' rx='68' ry='21' fill='#fff7ec'/><ellipse cx='118' cy='81' rx='60' ry='16' fill='#b5672a'/><path d='M118 93c-44-10-30-30-6-20q6 3 6 7q0-4 6-7c24-10 38 10-6 20Z' fill='#f8e3bd'/><path d='M118 87c-20-6-14-13 0-6c14-7 20 0 0 6Z' fill='#c98a4b'/><path d='M24 150Q30 108 58 92M50 148Q45 112 58 92M68 165Q72 122 58 92' stroke='#5d3a22' stroke-width='2' fill='none'/><circle cx='24' cy='160' r='17' fill='url(#c)'/><ellipse cx='18' cy='154' rx='4' ry='3' fill='#fff' opacity='.55'/><circle cx='52' cy='156' r='17' fill='url(#c)'/><ellipse cx='46' cy='150' rx='4' ry='3' fill='#fff' opacity='.55'/><circle cx='68' cy='178' r='17' fill='url(#c)'/><ellipse cx='62' cy='172' rx='4' ry='3' fill='#fff' opacity='.55'/><g stroke-linecap='round' fill='none'><path d='M128 188L214 148M138 197L220 170' stroke='#8a4522' stroke-width='11'/><path d='M130 185L212 147M140 194L218 168' stroke='#c57a45' stroke-width='3'/></g></svg>"""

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

def icon(body, color="#6d0a1f"):
    svg = (f"<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='none' stroke='{color}' "
           f"stroke-width='1.8' stroke-linecap='round' stroke-linejoin='round'>{body}</svg>")
    return f'url("data:image/svg+xml,{quote(svg)}")'


ICONS = {
    "user": "<circle cx='12' cy='7' r='4'/><path d='M4 21v-2c0-7 16-7 16 0v2z'/>",
    "bag": "<path d='M5 8h14l1 13H4zM9 10V6a3 3 0 016 0v4'/>",
    "calendar": "<path d='M4 6h16v15H4zM4 10h16M8 3v5M16 3v5M8 14h1M12 14h1M16 14h1M8 17h1M12 17h1'/>",
    "cake": "<path d='M4 21h16v-7H4zM7 14v-4h10v4M4 17q4 3 8 0t8 0'/><circle cx='12' cy='5' r='2'/>",
    "wallet": "<path d='M3 7h18v13H3zM3 7l13-4v4'/><circle cx='12' cy='14' r='3'/>",
    "star": "<path d='M12 3l2.8 6 6.2.7-4.6 4.3 1.3 6.3-5.7-3.3-5.7 3.3 1.3-6.3L3 9.7 9.2 9z'/>",
    "tag": "<path d='M3 12l9-9h9v9l-9 9z'/><circle cx='16.5' cy='7.5' r='1.5'/>",
    "home": "<path d='M3 11l9-8 9 8M5 10v11h5v-6h4v6h5V10'/>",
    "clock": "<circle cx='12' cy='12' r='9'/><path d='M12 7v5l3 2'/>",
    "mark": "<path d='M6 3h12v18l-6-5-6 5z'/>",
}
# Fields shown on the main screen: column -> (label, icon)
MAIN = {"Gender": ("Gender", "user"), "Age": ("Age", "cake"), "Income": ("Income", "wallet"),
        "QualityRating": ("Quality Rating", "star"), "PriceRating": ("Price Rating", "tag")}
QUALITY = {1: "1 - Very Poor", 2: "2 - Poor", 3: "3 - Average", 4: "4 - Good", 5: "5 - Excellent"}
PRICE = {1: "Very Expensive", 2: "Expensive", 3: "Fair", 4: "Affordable", 5: "Very Affordable"}
TABS = {"Loyalty": ("Loyalty", "user"), "SpendPurchase": ("SpendPurchase", "bag"),
        "VisitFrequency": ("VisitFrequency", "calendar")}
PAGES = {"Home": "home", "History": "clock", "Saved": "mark", "Profile": "user"}

css = """
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;600;700&family=Source+Serif+4:wght@700&display=swap');
:root {--wine:#6d0a1f; --paper:#fff8f4; --line:#ecd5c6; --ink:#4a1220;}
.stApp {background:#f6f1ec; color:var(--ink); font-family:'Inter',sans-serif;}
header[data-testid="stHeader"], [data-testid="stToolbar"] {display:none;}
.block-container {max-width:440px; background:#fcf0e8; padding:0 16px 8px; margin:16px auto;
  border-radius:40px; overflow:clip; flex:0 0 auto !important; height:auto !important; box-shadow:0 0 0 7px #241a19, 0 0 0 10px #cfc6c1, 0 20px 50px #0004;}
[data-testid="stVerticalBlock"] {gap:.5rem;}
[data-testid="stElementContainer"]:has(style) {display:none;}
.hero {margin:0 -16px; padding:14px 20px 52px; position:relative;
  background:linear-gradient(155deg,#fdebdd 50%,#c9777d);}
.round {display:inline-block; border:2px solid var(--wine); border-radius:50%; width:48px; height:48px;
  background:center/58% no-repeat;}
.edit {position:absolute; right:20px; top:30px; width:30px; height:30px;}
.hero h1 {font-family:'Source Serif 4',serif; color:var(--wine); font-size:2.15rem; line-height:1.08;
  padding:0; margin:8px 0 6px; position:relative; z-index:1;}
h2, [data-testid="stMarkdown"] p {color:var(--wine) !important;}
.hero p {margin:0; font-size:.95rem;}
.hero img {position:absolute; right:4px; bottom:46px; width:39%;}
.st-key-tab {margin:-42px -4px 0; background:var(--paper); border-radius:20px; padding:8px; position:relative; z-index:3;}
.st-key-tab, .st-key-tab > div, .st-key-tab [data-testid="stRadio"], .st-key-page,
.st-key-page > div, .st-key-page [data-testid="stRadio"] {width:100% !important;}
.st-key-page {width:calc(100% + 32px) !important; max-width:none !important;}
.card {margin-bottom:16px;}
[role="radiogroup"] {display:flex !important; flex-wrap:nowrap !important; gap:4px !important; width:100%;}
[role="radiogroup"] > div {flex:1 1 0; min-width:0;}
label[data-testid="stRadioOption"] {width:100%; margin:0; padding:8px 2px; display:flex; flex-direction:column;
  align-items:center; justify-content:center; border-radius:12px; cursor:pointer;}
label[data-testid="stRadioOption"] > div > div:not([data-testid="stMarkdownContainer"]) {display:none;}
label[data-testid="stRadioOption"] > div {justify-content:center; padding:0; margin:0;}
label[data-testid="stRadioOption"] p {color:var(--wine); font-weight:600; font-size:.8rem; text-align:center; margin:0;}
label[data-testid="stRadioOption"]::before {content:""; width:26px; height:26px; margin-bottom:3px;
  background:center/contain no-repeat;}
.st-key-tab label:has(input:checked) {background:var(--wine);}
.st-key-tab label:has(input:checked) p {color:#fff;}
.st-key-page {margin:8px -16px -8px; background:var(--paper); border-top:1px solid var(--line); padding:4px 12px 12px;}
.st-key-page label p {color:#8a6a60; font-size:.75rem;}
.st-key-page label:has(input:checked) p {color:var(--wine);}
label[data-testid="stRadioOption"]:has(input:focus-visible) {outline:2px solid #c9606c;}
.react-aria-ComboBox > div {background:var(--paper) !important; border:1px solid var(--line) !important;
  border-radius:14px !important; min-height:44px;}
.react-aria-ComboBox input, .react-aria-ComboBox button {color:var(--wine) !important; font-weight:700; background:transparent !important;}
.react-aria-ComboBox button {color:#b4562f !important;}
[role="listbox"], [data-testid="stSelectboxVirtualDropdown"] {background:var(--paper) !important;}
[role="option"] {color:var(--ink) !important;}
[data-testid="stWidgetLabel"] p, [data-testid="stExpander"] summary p,
[data-testid="stCaptionContainer"] p {color:var(--ink);}
[data-testid="stExpander"] details {border-color:var(--line); border-radius:14px; background:var(--paper);}
.card {animation:rise .35s ease-out;}
@keyframes rise {from {opacity:0; transform:translateY(8px);}}
@media (prefers-reduced-motion:reduce) {.card {animation:none;}}
@media (max-width:500px) {.block-container {max-width:100%; margin:0 auto; border-radius:0; box-shadow:none;}
  .hero h1 {font-size:1.75rem;} .hero img {width:36%;}}
.stButton button {background:var(--wine); border:0; border-radius:16px; min-height:54px; box-shadow:0 6px 14px #6d0a1f45;}
.stButton button p {color:#fff !important; font-size:1.15rem; font-weight:700;}
.stButton button:hover, .stButton button:focus-visible {background:#8b1530; outline:2px solid #d99a9c;}
.stButton button[data-testid="stBaseButton-tertiary"] {background:transparent; box-shadow:none; border:1.5px solid var(--wine); min-height:44px;}
.stButton button[data-testid="stBaseButton-tertiary"] p {color:var(--wine) !important; font-size:1rem;}
.card {display:flex; gap:16px; align-items:center; background:#f8dedb; border:1px solid #edc7c2;
  border-radius:16px; padding:14px 16px;}
.tick {background:var(--wine); color:#fff; border-radius:50%; min-width:48px; height:48px; display:grid;
  place-items:center; font-size:1.4rem; box-shadow:0 0 0 8px #efc3c2;}
.card > div:last-child {flex:1; font-size:.85rem; margin-left:4px;}
.card b {color:var(--wine); font-size:1.3rem; margin-left:8px;}
.bar {height:12px; background:var(--paper); border-radius:9px; overflow:hidden;}
.bar i {display:block; height:100%; background:linear-gradient(90deg,#6d0a1f,#c9606c);}
"""
for i, (_, name) in enumerate(TABS.values(), 1):
    css += f'.st-key-tab [role="radiogroup"] > div:nth-child({i}) label::before {{background-image:{icon(ICONS[name])};}}'
    css += f'.st-key-tab [role="radiogroup"] > div:nth-child({i}) label:has(input:checked)::before {{background-image:{icon(ICONS[name], "#fff")};}}'
for i, name in enumerate(PAGES.values(), 1):
    css += f'.st-key-page [role="radiogroup"] > div:nth-child({i}) label::before {{background-image:{icon(ICONS[name], "#8a6a60")};}}'
    css += f'.st-key-page [role="radiogroup"] > div:nth-child({i}) label:has(input:checked)::before {{background-image:{icon(ICONS[name])};}}'
for col, (_, name) in MAIN.items():
    k = f".st-key-{col}"
    css += f"""{k} {{position:relative;}}
{k} [data-testid="stWidgetLabel"] {{position:absolute; left:54px; top:5px; z-index:2; pointer-events:none; min-height:0;}}
{k} [data-testid="stWidgetLabel"] p {{font-size:.75rem; opacity:.8;}}
{k} .react-aria-ComboBox > div {{height:54px; padding:16px 4px 0 42px;}}
{k}::after {{content:""; position:absolute; left:16px; top:14px; width:26px; height:26px; pointer-events:none;
  background:{icon(ICONS[name])} center/contain no-repeat;}}"""
st.markdown(f"<style>{css}</style>", unsafe_allow_html=True)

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


if not DATA_FILE.exists():
    st.error(f"Add {DATA_FILE.name} to the same folder as app.py.")
    st.stop()

df, models = load_and_train()
state = st.session_state
state.setdefault("history", [])
state.setdefault("saved", [])

# Keep answers when switching tabs or pages
LABELS = {c: label for fields in SECTIONS.values() for c, label in fields.items()}
for key in [*LABELS, "tab"]:
    if key in state:
        state[key] = state[key]
start = {"Gender": "Male", "QualityRating": 4, "PriceRating": 4}
for col in LABELS:
    state.setdefault(col, start.get(col, df[col].mode()[0]))


def result_card(r):
    return (f'<div class="card"><div class="tick">✓</div><div>Prediction: <b>{r["Prediction"]}</b><br>'
            f'Confidence: <b>{r["Confidence"]}</b><div class="bar"><i style="width:{r["Confidence"]}"></i></div>'
            f'</div></div>')


def field(col):
    label = MAIN[col][0] if col in MAIN else LABELS[col]
    options = sorted(v for v in df[col].unique() if v not in HIDDEN)
    names = {"QualityRating": QUALITY, "PriceRating": PRICE}.get(col, {})
    st.selectbox(label, options, key=col, format_func=lambda v: names.get(v, str(v)))


page = state.get("page", "Home")
if page == "Home":
    st.markdown(
        f"""<div class="hero"><span class="round" style='background-image:{icon(ICONS["user"])}'></span>
<span class="round edit" style='background-image:{icon("<path d='M5 19l1-5L16 4l4 4-10 10z'/>")}'></span>
<h1>Cup and Code<br>Predictor</h1><p>Coffee Customer Prediction</p>
<img alt="" src="data:image/svg+xml,{quote(ART)}"></div>""",
        unsafe_allow_html=True,
    )
    target = st.radio("What to predict", list(TABS), format_func=lambda t: TABS[t][0],
                      horizontal=True, label_visibility="collapsed", key="tab")
    for col in MAIN:
        field(col)
    with st.expander("More details"):
        for col in LABELS:
            if col not in MAIN and col != target:
                field(col)

    if st.button("✨ Predict", width="stretch"):
        model, feature_names, _ = models[target]
        answers = {c: state[c] for c in LABELS if c != target}
        # No drop_first here: with one row it would erase every text answer
        row = pd.get_dummies(pd.DataFrame([answers])).reindex(columns=feature_names, fill_value=0)
        proba = model.predict_proba(row)[0]
        state.result = {"Model": target, "Prediction": str(model.classes_[proba.argmax()]),
                        "Confidence": f"{proba.max():.0%}", "Inputs": answers}
        state.history.insert(0, {k: v for k, v in state.result.items() if k != "Inputs"})

    result = state.get("result")
    # Show the result only while it matches what is on screen
    if result and result["Model"] == target and all(state[c] == v for c, v in result["Inputs"].items()):
        st.markdown(result_card(result), unsafe_allow_html=True)
        if st.button("Save result", width="stretch", type="tertiary"):
            state.saved.insert(0, {k: v for k, v in result.items() if k != "Inputs"})
            st.toast("Result saved")
elif page in ("History", "Saved"):
    st.header(page)
    rows = state[page.lower()]
    if rows:
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
    else:
        st.write("Nothing here yet. Make a prediction on Home.")
else:
    st.header("Profile")
    st.write("Cup and Code Predictor uses 3 Decision Tree models. Accuracy on test data:")
    for name, (_, _, accuracy) in models.items():
        st.write(f"**{name}:** {accuracy:.0%}")

st.radio("Navigation", list(PAGES), horizontal=True, label_visibility="collapsed", key="page")
