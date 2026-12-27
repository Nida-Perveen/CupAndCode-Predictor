import base64, datetime as dt
import pandas as pd, streamlit as st
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier

st.set_page_config(page_title="CupAndCode Predictor", page_icon="☕")
st.markdown("""<style>
@import url('https://fonts.googleapis.com/css2?family=Playfair+Display:ital,wght@1,700&family=Inter:wght@400;600&display=swap');
.stApp{background:#f8eee1;font-family:Inter,sans-serif}header[data-testid=stHeader]{display:none}
.block-container{max-width:460px;padding:1rem 1rem 7rem}
.logo{display:flex;gap:10px;align-items:center}.logo b{font:italic 700 28px 'Playfair Display',serif;color:#3d1c10}
.logo small{display:block;letter-spacing:7px;color:#a8632a}
.card{background:#fffaf3;border:1px solid #ecdcc8;border-radius:14px;padding:12px;margin:8px 0;color:#3d1c10}
.hero{background:#4a2112;color:#fbeee0}.hero h1{color:#fff;margin:0;padding:0}
.three{display:grid;grid-template-columns:repeat(3,1fr);gap:8px}.three .card b{display:block;font-size:22px}.card small{opacity:.75}
.bars{display:flex;gap:10px;align-items:flex-end;height:150px}.bars div{flex:1;text-align:center;font-size:12px}
.bars i{display:block;border-radius:5px 5px 0 0;background:#a8632a;margin:0 3px}
.st-key-nav{position:fixed;bottom:0;left:50%;transform:translateX(-50%);width:100%!important;max-width:460px;background:#fffaf3;border-top:1px solid #ecdcc8;padding:10px;z-index:99}
.st-key-nav [role=radiogroup]{justify-content:space-between;flex-wrap:nowrap}
.st-key-nav label>div:first-child{display:none}.st-key-nav label{margin:0;padding:4px 7px;border-radius:20px}
.st-key-nav label:has(input:checked){background:#8a4b1f}.st-key-nav label:has(input:checked) p{color:#fff}
.st-key-nav p{font-size:12px}
</style>""", unsafe_allow_html=True)

def html(s): st.markdown(s, unsafe_allow_html=True)

RATINGS = ["QualityRating","PriceRating","PromotionRating","AmbienceRating","WifiRating","ServiceRating","MeetExpectations"]

@st.cache_data
def load():
    d = pd.read_csv("starbucks_satisfactory_survey.csv", encoding="latin1")
    d.columns = ["Timestamp","Gender","Age","Status","Income","VisitFrequency","Method","TimeSpend","Location",
        "MembershipCard","ItemPurchase","SpendPurchase",*RATINGS,"PromotionSource","Loyalty"]
    d = d.drop(columns=["Timestamp","PromotionSource"])
    return d.fillna(d.mode().iloc[0])

@st.cache_resource
def train():
    d, out = load(), {}
    for t in ["Loyalty","SpendPurchase","VisitFrequency"]:
        X, y = pd.get_dummies(d.drop(columns=t), drop_first=True), d[t]
        Xa, Xb, ya, yb = train_test_split(X, y, test_size=.30, random_state=42, stratify=y)
        Xt, _, yt, _ = train_test_split(Xb, yb, test_size=1/3, random_state=42, stratify=yb)
        m = DecisionTreeClassifier(max_depth=4, random_state=42).fit(Xa, ya)
        out[t] = (m, list(X.columns), m.score(Xt, yt))
    return out

df, models = load(), train()
for k, v in dict(cups=128, last=108, grams=18.75, milk=180, beans=3.0, milk_stock=20.0, waste=12).items():
    st.session_state.setdefault(k, v)
    st.session_state[k] = st.session_state[k]   # keep values across tabs
S = st.session_state

logo = '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 64 64" fill="none" stroke="#4a2112" stroke-width="4"><path d="M8 24h40c0 40-40 40-40 0zM48 28c14-2 12 18-4 16M10 60h36"/><path stroke="#a8632a" d="M28 18c-8-7 7-9 0-16M22 31l-6 6 6 6M34 31l6 6-6 6M31 29l-6 16"/></svg>'
src = base64.b64encode(logo.encode()).decode()
html(f'<div class="logo"><img width="56" src="data:image/svg+xml;base64,{src}"><div><b>CupAndCode</b><small>PREDICTOR</small></div></div>')

today = dt.date.today()
days = [today + dt.timedelta(i) for i in range(1, 8)]
factor = [1.0, 1.0, .95, 1.05, 1.35, .9, 1.15]  # Mon..Sun
week = [round(S.cups * factor[d.weekday()] / factor[today.weekday()]) for d in days]
hours = ["8a","10a","12p","2p","4p","6p"]
share = [12,18,38,22,24,14]
hourly = [round(S.cups * s / 128) for s in share]
beans = S.cups * S.grams / 1000
milk = S.cups * S.milk / 1000
items = df.ItemPurchase.str.split(";").explode().str.strip()
items = items[~items.str.lower().str.contains("never|nothing|none|n/a")].value_counts()

with st.container(key="nav"):
    page = st.radio("Menu", ["🏠 Home","📈 Forecast","☕ Predict","📦 Stock","👥 Insights"], horizontal=True, label_visibility="collapsed")

def bars(labels, vals):
    top = max(max(vals), 1)
    html('<div class="card bars">' + "".join(f'<div>{v}<i style="height:{v/top*100:.0f}px"></i>{l}</div>' for l, v in zip(labels, vals)) + '</div>')

def chart():
    top = max(max(hourly), 1)
    pts = " ".join(f"{i*60+10},{90-v/top*75:.0f}" for i, v in enumerate(hourly))
    s = f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 320 110"><polyline points="{pts}" fill="none" stroke="#e3a15c" stroke-width="3"/>' + "".join(f'<text x="{i*60+4}" y="106" font-size="11" fill="#fbeee0">{h}</text>' for i, h in enumerate(hours)) + '</svg>'
    return f'<img width="100%" src="data:image/svg+xml;base64,{base64.b64encode(s.encode()).decode()}">'

if "Home" in page:
    st.caption(f"Good day, Brew Bar · {today:%A, %B %d}")
    peak = hourly.index(max(hourly))
    change = (S.cups / S.last - 1) * 100
    html(f'<div class="card hero">Expected sales today<h1>{S.cups} cups</h1>{change:+.0f}% vs same day last week · Peak {hours[peak]}: {hourly[peak]} cups{chart()}</div>')
    html(f'<div class="three"><div class="card">☕<small> Busiest</small><b>{hours[peak]}</b></div><div class="card">🫘<small> Beans</small><b>{beans:.1f} kg</b></div><div class="card">🍃<small> Waste saved</small><b>{S.waste}%</b></div></div>')
    st.write("**Forecast, next 7 days**")
    bars([f"{d:%a}" for d in days], week)
    html(f'<div class="card">☕ <b>Top seller in survey</b><br>{items.index[0]} ({items.iloc[0]} of {len(df)} people)</div>')
    html(f'<div class="card">🕛 <b>Staff schedule</b><br>Add 1 barista around {hours[peak]}</div>')
elif "Forecast" in page:
    st.subheader("Demand forecast")
    st.number_input("Cups you expect today", 0, 5000, key="cups")
    st.number_input("Cups on the same day last week", 1, 5000, key="last")
    st.write("**By time of day** (2-hour slots)")
    bars(hours, hourly)
    st.write("**Next 7 days**")
    bars([f"{d:%a}" for d in days], week)
    st.caption("Planning estimate from your cup count and a fixed daily pattern. The survey has no sales history, so this is not a machine learning forecast.")
elif "Predict" in page:
    st.subheader("Predict a customer")
    targets = [("Loyalty","Will keep buying"),("SpendPurchase","Spend per visit"),("VisitFrequency","Visit frequency")]
    for tab, (t, title) in zip(st.tabs(["💛 Loyalty","💰 Spend","🗓️ Visits"]), targets):
        with tab, st.form(t):
            vals = {}
            for c in df.columns.drop(t):
                label = "".join(" " + x if x.isupper() else x for x in c).strip()
                if c in RATINGS:
                    vals[c] = st.slider(label, 1, 5, 3, key=f"{t}_{c}")
                else:
                    vals[c] = st.selectbox(label, sorted(df[c].astype(str).unique()), key=f"{t}_{c}")
            if st.form_submit_button(f"Predict {title.lower()}", type="primary", use_container_width=True):
                m, cols, acc = models[t]
                row = pd.get_dummies(pd.DataFrame([vals])).reindex(columns=cols, fill_value=0)
                html(f'<div class="card"><small>{title}</small><h3>{m.predict(row)[0]}</h3><small>Model test accuracy: {acc:.0%}</small></div>')
elif "Stock" in page:
    st.subheader("Inventory")
    for name, need, key, unit in [("Coffee beans", beans, "beans", "kg"), ("Milk", milk, "milk_stock", "L")]:
        st.number_input(f"{name} in stock ({unit})", 0.0, 1000.0, key=key)
        st.progress(min(S[key] / need, 1.0) if need else 1.0, text=f"Need {need:.1f} {unit} today")
        if S[key] >= need: st.success("Enough for today")
        else: st.error(f"Order at least {need - S[key]:.1f} {unit}")
    with st.expander("Recipe settings"):
        st.number_input("Grams of beans per cup", 5.0, 40.0, key="grams")
        st.number_input("Millilitres of milk per cup", 0, 500, key="milk")
        st.number_input("Waste saved this week (%)", 0, 100, key="waste")
else:
    st.subheader("Customer insights")
    a, b = st.columns(2)
    a.metric("Survey responses", len(df))
    b.metric("Will keep buying", f"{(df.Loyalty == 'Yes').mean():.0%}")
    st.write("**Average ratings (out of 5)**")
    st.bar_chart(df[RATINGS].mean().rename(lambda x: x.replace("Rating", "")), horizontal=True, color="#8a4b1f")
    st.write("**Most purchased**")
    st.bar_chart(items.head(5), horizontal=True, color="#a8632a")
    st.write("**Visit frequency**")
    st.bar_chart(df.VisitFrequency.value_counts(), color="#4a2112")
