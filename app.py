import os
os.chdir(os.path.dirname(os.path.abspath(__file__)))  # find files even if the app is in a subfolder
import base64
from datetime import datetime, timedelta, timezone
import pandas as pd, streamlit as st
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier

st.set_page_config(page_title="CupAndCode Predictor", page_icon="☕")
st.markdown("""<style>
.stApp{background:#f8eee2;color:#3d1c10}header[data-testid=stHeader]{display:none}
.block-container{max-width:430px;padding:1rem .9rem 7rem}[data-testid=stVerticalBlock]{gap:.6rem}
.row{display:flex;align-items:center;gap:10px}.row img{width:40px;mix-blend-mode:multiply}.row b{font-size:21px}
.card{background:#fdf7ef;border:1px solid #efe0cd;border-radius:14px;padding:12px}
.hero{background:linear-gradient(#4a2010,#5c2a13);color:#fbeee0;border-radius:16px;padding:14px}
.big{font-size:38px;font-weight:700}.peak{float:right;background:#8a4a24;border-radius:8px;padding:6px 10px;font-size:13px;margin-top:14px}
.three{display:grid;grid-template-columns:repeat(3,1fr);gap:8px}.three b{display:block;font-size:22px}.three small{display:block;font-size:12px}
.bars{display:flex;gap:14px;align-items:flex-end}.bars div{flex:1;text-align:center;font-size:12px}.bars i{display:block;border-radius:4px 4px 0 0}
.st-key-nav{position:fixed;bottom:0;left:50%;transform:translateX(-50%);width:100%!important;max-width:430px;background:#fdf7ef;border-top:1px solid #efe0cd;padding:6px;z-index:99}
.st-key-nav [role=radiogroup]{display:flex;flex-wrap:nowrap;width:100%;align-items:center}
.st-key-nav label{flex:1;justify-content:center;margin:0}.st-key-nav label>div>div:first-child{display:none}.st-key-nav label>div{justify-content:center;margin:0;padding:0}
.st-key-nav [role=radiogroup]>*{flex:1;justify-content:center;margin:0;min-width:0}.st-key-nav [data-testid=stElementContainer],.st-key-nav [data-testid=stRadio],.st-key-nav [role=radiogroup]{width:100%!important}.st-key-nav p{white-space:nowrap}
[data-testid=stMarkdownContainer]{margin-bottom:0}
.st-key-nav p{display:flex;flex-direction:column;align-items:center;font-size:12px;color:#8a6f60}.st-key-nav p span{font-size:25px}
.st-key-nav label:has(input:checked) *{color:#a4511d!important}
.st-key-nav [role=radiogroup]>:nth-child(3){flex:0 0 60px;height:60px;border-radius:50%;background:#8a4a1f;margin-top:-22px}
.st-key-nav [role=radiogroup]>:nth-child(3) *{color:#fff!important}
</style>""", unsafe_allow_html=True)

def html(x): st.markdown(x, unsafe_allow_html=True)
def b64(f):
    if not os.path.exists(f): return "data:image/gif;base64,R0lGODlhAQABAIAAAAAAAP///yH5BAEAAAAALAAAAAABAAEAAAIBRAA7"  # a missing picture must not stop the app
    return "data:image/jpeg;base64," + base64.b64encode(open(f,"rb").read()).decode()

html(f"""<style>
.st-key-nav [role=radiogroup]>:nth-child(3){{background:url({b64("cup.jpg")}) center/cover}}
.st-key-nav [role=radiogroup]>:nth-child(3) *{{opacity:0}}
.st-key-bell{{position:absolute;right:14px;top:50px;width:auto!important;z-index:5}}
.st-key-bell button{{border:0;background:transparent}}.st-key-bell button::after{{content:"";position:absolute;top:6px;right:22px;width:9px;height:9px;border-radius:50%;background:#e8862e}}
.st-key-rows button{{justify-content:flex-start;text-align:left;background:#fdf7ef;border:1px solid #efe0cd;min-height:58px}}
.st-key-rows button>div{{justify-content:flex-start}}
</style>""")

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
S = st.session_state
for k, v in dict(cups=128, last=108, beans=3.0, milk=20.0, waste=12).items():
    S[k] = S.get(k, v)
logo = b64("logo.png").split(",")[1]
def go(p): S.page = p

with st.container(key="nav"):
    icons = {"Home":":material/home: Home","Forecast":":material/workspaces: Forecast","Predict":":material/local_cafe:",
             "Inventory":":material/corporate_fare: Inventory","Insights":":material/group: Insights"}
    page = st.radio("Menu", list(icons), format_func=icons.get, horizontal=True, label_visibility="collapsed", key="page")

now = datetime.now(timezone(timedelta(hours=5)))
hours = ["8a","10a","12p","2p","4p","6p"]
hourly = [round(S.cups*s/128) for s in [12,18,38,22,24,14]]
peak = hourly.index(max(hourly))
factor = [1,1,.95,1.05,1.35,.9,1.15]
days = [now + timedelta(i) for i in range(1,8)]
week = [round(S.cups*factor[d.weekday()]/factor[now.weekday()]) for d in days]
beans, milk = S.cups*.01875, S.cups*.18
items = df.ItemPurchase.str.split(";").explode().str.strip()
items = items[~items.str.lower().str.contains("never|nothing|none")].value_counts()

def weekbars():
    top = max(max(week),1)
    html('<div class="card"><b>Forecast</b> Next 7 days<div class="bars">' + "".join(
        f'<div><i style="height:{v/top*110:.0f}px;background:{["#5c2a13","#8a4a24","#b06c34"][i%3]}"></i>{d:%a}</div>'
        for i,(d,v) in enumerate(zip(days,week))) + '</div></div>')

greet = "Good morning" if now.hour < 12 else "Good afternoon" if now.hour < 17 else "Good evening"
html(f'<div class="row"><img src="{b64("avatar.jpg")}" style="width:48px;height:48px;border-radius:50%;mix-blend-mode:normal"><div><b style="font-size:16px">{greet}, Brew Bar ☕</b><br><small>{now:%A, %B} {now.day}</small></div></div>')
with st.container(key="bell"):
    with st.popover(":material/notifications:"):
        st.write(f"Peak expected at {hours[peak]}: {hourly[peak]} cups")
        st.write("Coffee beans: " + ("enough for today" if S.beans >= beans else f"order {beans-S.beans:.1f} kg"))
        st.write("Milk: " + ("enough for today" if S.milk >= milk else f"order {milk-S.milk:.1f} L"))
html(f'<div class="row"><img src="data:image/png;base64,{logo}"><b>CupAndCode Predictor</b></div>')

if page == "Home":
    top = max(max(hourly),1)
    line = lambda lift: " ".join(f"{i*62+5},{100-v/top*65-lift:.0f}" for i,v in enumerate(hourly))
    svg = (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 320 125"><polygon points="5,108 {line(0)} 315,108" fill="#c8813f" opacity=".3"/>'
           f'<polyline points="{line(0)}" fill="none" stroke="#e3a15c" stroke-width="2.5"/>'
           f'<polyline points="{line(18)}" fill="none" stroke="#fbeee0" stroke-width="2" stroke-dasharray="6 5"/>'
           + "".join(f'<text x="{i*60+4}" y="122" font-size="10" fill="#e8d5c4">{h}</text>' for i,h in enumerate(hours)) + '</svg>')
    chg = (S.cups/S.last-1)*100
    html(f'<div class="hero"><span class="peak">Peak: {hours[peak]} – {hourly[peak]} cups</span><span style="color:#e3a15c">Expected sales today</span><br>'
         f'<span class="big">{S.cups}</span> cups<br><span style="color:#8fd27f">{chg:+.0f}%</span> vs last {now:%a}'
         f'<img width="100%" src="data:image/svg+xml;base64,{base64.b64encode(svg.encode()).decode()}"></div>')
    html(f'<div class="three"><div class="card">☕<small>Busiest hour</small><b>{hours[peak]}</b></div>'
         f'<div class="card">🫘<small>Beans needed</small><b>{beans:.1f} kg</b><small>{"Enough for today" if S.beans>=beans else "Order more"}</small></div>'
         f'<div class="card">🍃<small>Waste saved</small><b>{S.waste}%</b><small>This week</small></div></div>')
    weekbars()
    st.button("View all forecast ›", on_click=go, args=("Forecast",), use_container_width=True)
    with st.container(key="rows"):
        st.button(f"☕  **Top seller**  \n{items.index[0]}, {items.iloc[0]} survey buyers  ›", on_click=go, args=("Insights",), use_container_width=True)
        st.button(f"🕛  **Best staff schedule**  \nAdd 1 barista around {hours[peak]}  ›", on_click=go, args=("Forecast",), use_container_width=True)
elif page == "Forecast":
    st.number_input("Cups you expect today",0,5000,key="cups")
    st.number_input(f"Cups last {now:%A}",1,5000,key="last")
    st.bar_chart(pd.DataFrame({"Cups":hourly}, index=pd.CategoricalIndex(hours,hours,ordered=True)), color="#8a4a1f")
    weekbars()
    st.caption("Estimates from your cup count and a fixed pattern, not a machine learning forecast.")
elif page == "Predict":
    for tab,t in zip(st.tabs(["Loyalty","SpendPurchase","VisitFrequency"]), models):
        with tab, st.form(t):
            vals = {}
            for c in df.columns.drop(t):
                label = "".join(" "+x if x.isupper() else x for x in c).strip()
                opts = [1,2,3,4,5] if c in RATINGS else sorted(df[c].astype(str).unique())
                vals[c] = st.selectbox(label, opts, index=3 if c in RATINGS else 0, key=f"{t}_{c}")
            if st.form_submit_button("Predict", type="primary", use_container_width=True):
                m, cols, _ = models[t]
                row = pd.get_dummies(pd.DataFrame([vals])).reindex(columns=cols, fill_value=0)
                st.success(f"Prediction: {m.predict(row)[0]} · Confidence: {m.predict_proba(row)[0].max():.0%}")
elif page == "Inventory":
    for name,need,key,unit in [("Coffee beans",beans,"beans","kg"),("Milk",milk,"milk","L")]:
        st.number_input(f"{name} in stock ({unit})",0.0,1000.0,key=key)
        (st.success if S[key]>=need else st.error)(f"Need {need:.1f} {unit} today. " + ("Enough in stock." if S[key]>=need else f"Order {need-S[key]:.1f} {unit}."))
    st.number_input("Waste saved this week (%)",0,100,key="waste")
else:
    st.metric("Survey responses", len(df))
    st.write("**Most purchased**"); st.bar_chart(items.head(5), horizontal=True, color="#8a4a1f")
    st.write("**Average ratings**"); st.bar_chart(df[RATINGS].mean(), horizontal=True, color="#5c2a13")
