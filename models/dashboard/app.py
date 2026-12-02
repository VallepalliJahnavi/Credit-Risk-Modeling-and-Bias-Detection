import streamlit as st
from kafka import KafkaConsumer
import altair as alt
import pandas as pd
import psycopg2, requests, json, time
import plotly.express as px
import plotly.graph_objects as go
from streamlit_autorefresh import st_autorefresh

@st.cache_resource
def get_consumer():
    return KafkaConsumer(
        'credit_decisions',
        bootstrap_servers='localhost:9092',
        value_deserializer=lambda x: json.loads(x.decode('utf-8')),
        auto_offset_reset='latest',
        consumer_timeout_ms=1000
    )

consumer = get_consumer()
if "kafka_history" not in st.session_state:
    st.session_state.kafka_history = []

st.set_page_config(layout="wide")
st_autorefresh(interval=15000)

# -----------------------------
# ADVANCED UI + ANIMATIONS
# -----------------------------
st.markdown("""
<style>
html, body {
    background: linear-gradient(135deg,#020617,#0f172a);
    color: white;
}

.metric-card {
    background: linear-gradient(145deg,#111827,#1f2937);
    padding: 20px;
    border-radius: 16px;
    transition: 0.3s;
}
.metric-card:hover {
    transform: scale(1.08);
    box-shadow: 0 0 30px rgba(34,197,94,0.4);
}

.glow {
    color: #22c55e;
    text-shadow: 0 0 20px rgba(34,197,94,0.9);
}

.live-dot {
    width:10px;height:10px;border-radius:50%;
    background:#22c55e;
    animation:pulse 1.5s infinite;
}
@keyframes pulse {
    0%{opacity:1}
    100%{opacity:0; transform:scale(2)}
}
</style>
""", unsafe_allow_html=True)

st.title("💳 AI Credit Decision Platform")
st.caption("🚀 Real-time • Explainable • Fair")

# -----------------------------
# DB
# -----------------------------
conn = psycopg2.connect(
    dbname="creditdb",
    user="jahnaviv",
    password="",
    host="localhost",
    port="5432"
)

df = pd.read_sql("SELECT * FROM decisions ORDER BY timestamp DESC LIMIT 500", conn)
df["timestamp"] = pd.to_datetime(df["timestamp"])

def parse(x):
    if isinstance(x,str):
        try: return json.loads(x)
        except: return {}
    return x

df["input_json"] = df["input"].apply(parse)

# -----------------------------
# NORMALIZATION
# -----------------------------
df["Gender"] = df["input_json"].apply(lambda x: str(x.get("GENDER","")).lower()).map(
    {"m":"Male","male":"Male","f":"Female","female":"Female"}
).fillna("Unknown")

df["Marital Status"] = df["input_json"].apply(lambda x: x.get("MARITALSTATUS","Unknown"))
df["Income"] = df["input_json"].apply(lambda x: x.get("NETMONTHLYINCOME",0))
df["Delinquencies"] = df["input_json"].apply(lambda x: x.get("NUM_TIMES_DELINQUENT",0))
df["Income Bucket"] = pd.cut(df["Income"], bins=5).astype(str)

# -----------------------------
# NAV
# -----------------------------
tab1, tab2, tab3, tab4 = st.tabs([
    "📊 Overview",
    "🏦 Decision Engine",
    "⚖️ Fairness",
    "📡 Live"
])

# =====================================================
# 📊 OVERVIEW
# =====================================================
with tab1:

    st.subheader("📊 System Overview")

    c1,c2,c3,c4 = st.columns(4)
    c1.markdown(f"<div class='metric-card'>Total<br><h2>{len(df)}</h2></div>", unsafe_allow_html=True)
    c2.markdown(f"<div class='metric-card'>Avg Risk<br><h2>{round(df['score'].mean(),2)}</h2></div>", unsafe_allow_html=True)
    c3.markdown(f"<div class='metric-card'>Approval %<br><h2>{round((df['decision']=='APPROVED').mean()*100,1)}%</h2></div>", unsafe_allow_html=True)
    c4.markdown(f"<div class='metric-card'>Reject %<br><h2>{round((df['decision']=='REJECTED').mean()*100,1)}%</h2></div>", unsafe_allow_html=True)

    st.markdown("### 📈 Risk Trend")
    st.plotly_chart(px.line(df, x="timestamp", y="score", color="decision"), use_container_width=True)

    st.markdown("### 📊 Distribution")
    st.plotly_chart(px.histogram(df, x="score", color="decision"), use_container_width=True)

    st.markdown("### 📊 Decision Count")
    st.plotly_chart(px.bar(df["decision"].value_counts()), use_container_width=True)

    df["segment"] = pd.cut(df["score"], bins=[0,40,70,100], labels=["Low","Medium","High"])
    st.markdown("### 📊 Risk Segments")
    st.plotly_chart(px.bar(df["segment"].value_counts()), use_container_width=True)

# =====================================================
# DECISION ENGINE
# =====================================================
with tab2:

    st.markdown("## 🏦 Credit Application Form")

    # -----------------------------
    # 👤 Personal Information
    # -----------------------------
    st.markdown("### 👤 Personal Information")
    col1, col2, col3 = st.columns(3)

    AGE = col1.slider("Age", 18, 70, 30)
    GENDER = col2.selectbox("Gender", ["M", "F"])
    MARITALSTATUS = col3.selectbox("Marital Status", ["Single", "Married"])

    DEPENDENTS = col1.number_input("Number of Dependents", 0, 10, 0)
    EDUCATION = col2.selectbox("Education Level", ["Graduate", "Post-Graduate", "Other"])

    # -----------------------------
    # 💼 Employment
    # -----------------------------
    st.markdown("### 💼 Employment Details")
    col1, col2 = st.columns(2)

    TIME_WITH_CURR_EMPR = col1.number_input("Months with Current Employer", 0, 240, 24)
    EMPLOYMENT_TYPE = col2.selectbox("Employment Type", ["Salaried", "Self-Employed", "Unemployed"])

    # -----------------------------
    # 💰 Financial
    # -----------------------------
    st.markdown("### 💰 Financial Information")
    col1, col2, col3 = st.columns(3)

    NETMONTHLYINCOME = col1.number_input("Net Monthly Income ($)", 0, 100000, 5000)
    SAVINGS = col2.number_input("Total Savings ($)", 0, 500000, 10000)
    EXISTING_EMI = col3.number_input("Existing EMI ($)", 0, 50000, 500)

    # -----------------------------
    # 💳 Credit Behavior
    # -----------------------------
    st.markdown("### 💳 Credit Behavior")
    col1, col2, col3 = st.columns(3)

    CC_UTILIZATION = col1.slider("Credit Card Utilization", 0.0, 1.0, 0.3)
    NUM_TIMES_DELINQUENT = col2.number_input("Number of Delinquencies", 0, 50, 0)
    CREDIT_HISTORY_YEARS = col3.number_input("Credit History (Years)", 0, 30, 5)

    # -----------------------------
    # 📊 Enquiries
    # -----------------------------
    st.markdown("### 📊 Credit Enquiries")
    col1, col2 = st.columns(2)

    ENQ_L12M = col1.number_input("Enquiries Last 12 Months", 0, 50, 2)
    ENQ_L3M = col2.number_input("Enquiries Last 3 Months", 0, 20, 1)

    # -----------------------------
    # 🏦 Loan
    # -----------------------------
    st.markdown("### 🏦 Loan Request")
    col1, col2 = st.columns(2)

    LOAN_AMOUNT = col1.number_input("Requested Loan Amount ($)", 0, 1000000, 20000)
    LOAN_TYPE = col2.selectbox("Loan Type", ["Personal Loan", "Home Loan", "Auto Loan"])

    # -----------------------------
    # DATA
    # -----------------------------
    data = {
        "AGE": AGE,
        "GENDER": GENDER,
        "MARITALSTATUS": MARITALSTATUS,
        "DEPENDENTS": DEPENDENTS,
        "EDUCATION": EDUCATION,
        "TIME_WITH_CURR_EMPR": TIME_WITH_CURR_EMPR,
        "EMPLOYMENT_TYPE": EMPLOYMENT_TYPE,
        "NETMONTHLYINCOME": NETMONTHLYINCOME,
        "SAVINGS": SAVINGS,
        "EXISTING_EMI": EXISTING_EMI,
        "CC_UTILIZATION": CC_UTILIZATION,
        "NUM_TIMES_DELINQUENT": NUM_TIMES_DELINQUENT,
        "CREDIT_HISTORY_YEARS": CREDIT_HISTORY_YEARS,
        "ENQ_L12M": ENQ_L12M,
        "ENQ_L3M": ENQ_L3M,
        "LOAN_AMOUNT": LOAN_AMOUNT,
        "LOAN_TYPE": LOAN_TYPE
    }

    if st.button("🚀 Evaluate Application"):

        res = requests.post("http://127.0.0.1:8000/predict",json=data).json()
        risk = float(res["risk_score"])
        decision = res["decision"]

        color = "#22c55e" if decision=="APPROVED" else "#facc15" if decision=="REVIEW" else "#ef4444"

        fig = go.Figure(go.Indicator(
            mode="gauge+number",
            value=risk,
            title={'text': "Risk Score"},
            gauge={
                'axis': {'range':[0,100]},
                'bar': {'color': color},
                'steps': [
                    {'range':[0,40],'color':'rgba(34,197,94,0.2)'},
                    {'range':[40,70],'color':'rgba(250,204,21,0.2)'},
                    {'range':[70,100],'color':'rgba(239,68,68,0.2)'}
                ]
            }
        ))
        st.plotly_chart(fig)

        st.markdown(f"<h2 class='glow'>{decision}</h2>", unsafe_allow_html=True)

        colA,colB = st.columns(2)

        # SHAP
        with colA:
            if "top_factors" in res:
                factors = pd.DataFrame(res["top_factors"]).sort_values("impact")
                st.plotly_chart(px.bar(
                    factors,
                    x="impact",
                    y="feature",
                    orientation="h",
                    color="impact",
                    color_continuous_scale="RdYlGn"
                ), use_container_width=True)

        # LLM-style explanation
        with colB:
            summary = res.get("summary","")

            if decision=="REJECTED":
                st.error(f"🔴 High Risk\n\n{summary}")
            elif decision=="REVIEW":
                st.warning(f"🟡 Needs Review\n\n{summary}")
            else:
                st.success(f"🟢 Approved\n\n{summary}")

# =====================================================
# FAIRNESS
# =====================================================
with tab3:

    st.subheader("⚖️ Fairness & Bias Analysis")

    # -----------------------------
    # Gender vs Risk
    # -----------------------------
    st.markdown("### 👤 Risk Distribution by Gender")
    st.caption("Compare average risk scores across gender groups to detect potential bias.")
    st.plotly_chart(px.bar(df, x="Gender", y="score", color="Gender"), use_container_width=True)

    # -----------------------------
    # Income vs Risk
    # -----------------------------
    st.markdown("### 💰 Income vs Risk Relationship")
    st.caption("Analyze how applicant income impacts predicted risk across demographics.")
    st.plotly_chart(px.scatter(df, x="Income", y="score", color="Gender"), use_container_width=True)

    # -----------------------------
    # Marital Status
    # -----------------------------
    st.markdown("### 💍 Risk by Marital Status")
    st.caption("Check if marital status influences model predictions unfairly.")
    st.plotly_chart(px.box(df, x="Marital Status", y="score"), use_container_width=True)

    # -----------------------------
    # Delinquency Impact
    # -----------------------------
    st.markdown("### ⚠️ Delinquencies vs Risk")
    st.caption("Understand how past delinquencies drive risk predictions across groups.")
    st.plotly_chart(px.scatter(df, x="Delinquencies", y="score", color="Gender"), use_container_width=True)

    # -----------------------------
    # Distribution Check
    # -----------------------------
    st.markdown("### 📊 Risk Score Distribution by Gender")
    st.caption("Compare overall risk distribution across genders to detect imbalance.")
    st.plotly_chart(px.histogram(df, x="score", color="Gender"), use_container_width=True)

# =====================================================
# LIVE
# =====================================================
with tab4:

    st.subheader("📡 Real-Time Kafka Stream + History")
    st.markdown("<div class='live-dot'></div> Streaming active", unsafe_allow_html=True)

    new_messages = []

    #  SAFE POLL
    raw_msgs = consumer.poll(timeout_ms=1000)

    for tp, msgs in raw_msgs.items():
        for msg in msgs:
            new_messages.append(msg.value)

    # -----------------------------
    #  STORE IN HISTORY
    # -----------------------------
    if new_messages:
        st.session_state.kafka_history.extend(new_messages)

    # keep only last 100 (avoid memory issue)
    st.session_state.kafka_history = st.session_state.kafka_history[-100:]

    history = st.session_state.kafka_history

    if len(history) == 0:
        st.warning("No Kafka data yet")
    else:
        df_live = pd.DataFrame(history)

        # -----------------------------
        #  TABLE (PAST + LIVE)
        # -----------------------------
        st.markdown("### 📊 Decision History (Live + Past)")
        st.dataframe(
            df_live[["decision", "risk_score"]],
            use_container_width=True
        )

        # -----------------------------
        #  ANIMATED CHART
        # -----------------------------
        df_live["time_index"] = range(len(df_live))

        import altair as alt
        chart = alt.Chart(df_live).mark_circle(size=100).encode(
            x=alt.X("time_index", title="Time"),
            y=alt.Y("risk_score", title="Risk Score"),
            color=alt.Color(
                "decision:N",
                scale=alt.Scale(
                    domain=["APPROVED","REVIEW","REJECTED"],
                    range=["green","orange","red"]
                )
            ),
            tooltip=["decision","risk_score"]
        ).properties(height=300)

        st.altair_chart(chart, use_container_width=True)

        # -----------------------------
        #  LATEST DECISION
        # -----------------------------
        latest = df_live.iloc[-1]

        st.markdown("### 🚨 Latest Decision")

        if latest["decision"] == "REJECTED":
            st.error(f"🔴 REJECTED → {latest['risk_score']}")
        elif latest["decision"] == "REVIEW":
            st.warning(f"🟡 REVIEW → {latest['risk_score']}")
        else:
            st.success(f"🟢 APPROVED → {latest['risk_score']}")

        # -----------------------------
        #  RECENT EXPLANATIONS
        # -----------------------------
        st.markdown("### 🧠 Recent Decisions")

        for row in history[-5:]:

            decision = row["decision"]
            summary = row.get("summary","")

            if decision == "REJECTED":
                st.error(f"🔴 {decision} → {summary}")
            elif decision == "REVIEW":
                st.warning(f"🟡 {decision} → {summary}")
            else:
                st.success(f"🟢 {decision} → {summary}")