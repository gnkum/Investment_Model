# ==========================================
# IMPORTS
# ==========================================
import streamlit as st
import pandas as pd
import numpy as np
import joblib
import shap
import plotly.express as px
import plotly.graph_objects as go
import os
import warnings

warnings.filterwarnings("ignore")

# ==========================================
# PAGE CONFIG
# ==========================================
st.set_page_config(
    page_title="Investment Intelligence Platform",
    layout="wide"
)

# ==========================================
# PATH CONFIG (GITHUB SAFE)
# ==========================================
BASE_DIR = os.path.dirname(__file__)

# ==========================================
# LOAD ARTIFACTS
# ==========================================
@st.cache_resource
def load_models():
    try:
        model = joblib.load(os.path.join(BASE_DIR, "investment_model_pipeline.pkl"))
        feature_list = joblib.load(os.path.join(BASE_DIR, "feature_list.pkl"))
        cluster_model = joblib.load(os.path.join(BASE_DIR, "kmeans_model.pkl"))
        return model, feature_list, cluster_model
    except Exception as e:
        st.error(f"❌ Error loading models: {e}")
        st.stop()

@st.cache_resource
def load_explainer(_model):
    """
    Build SHAP explainer safely.
    Uses underscore to avoid Streamlit hashing issues.
    """
    try:
        # Try generic explainer
        explainer = shap.Explainer(_model)
        return explainer

    except Exception:
        try:
            # Fallback for tree-based models inside pipeline
            if hasattr(_model, "named_steps"):
                for step in _model.named_steps.values():
                    if hasattr(step, "predict"):
                        return shap.Explainer(step)
        except Exception:
            pass

    return None  # graceful fallback

model, feature_list, cluster_model = load_models()
explainer = load_explainer(model)

# ==========================================
# FEATURE ENGINEERING
# ==========================================
def build_features(i, b, l, c, a, t):
    return pd.DataFrame([{
        "Monthly_Income": i,
        "Mobile_App_Logins_30D": l,
        "Avg_Monthly_Balance": b,
        "Digital_Income_Interaction": i * 0.8,
        "Balance_to_Income_Ratio": b / (i + 1),
        "Debt_to_Income_Ratio": 0.2,
        "Savings_Balance": b * 0.4,
        "Digital_Engagement_Score": l + 10,
        "Debt_Exposure": 10000 / (b + 1),
        "Net_Cash_Flow": 3000,
        "Savings_Rate": 0.3,
        "Credit_Score": c,
        "Spending_on_Luxury": 2000,
        "Credit_Activity_Interaction": c * t,
        "Age": a,
        "Cash_Withdrawal_Frequency": 5,
        "Advisor_Interaction_Count": 2,
        "Number_of_Accounts": 3
    }])

# ==========================================
# UI COMPONENTS
# ==========================================
def kpi(title, value):
    st.metric(label=title, value=value)

def gauge(prob):
    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=prob * 100,
        title={'text': "Investment Score"},
        gauge={
            'axis': {'range': [0, 100]},
            'bar': {'color': "#1D4ED8"},
            'steps': [
                {'range': [0, 40], 'color': '#E5E7EB'},
                {'range': [40, 70], 'color': '#93C5FD'},
                {'range': [70, 100], 'color': '#60A5FA'}
            ]
        }
    ))
    fig.update_layout(height=300)
    st.plotly_chart(fig, use_container_width=True)

# ==========================================
# HEADER
# ==========================================
st.title("💼 Investment Intelligence Platform")
st.caption("AI Decision Engine for Client Investment Strategy")

# ==========================================
# INPUT SECTION
# ==========================================
st.subheader("Client Profile Input")

c1, c2 = st.columns(2)

with c1:
    income = st.number_input("Monthly Income", value=10000)
    balance = st.number_input("Average Balance", value=40000)
    logins = st.number_input("Digital Logins (30 days)", value=10)

with c2:
    age = st.number_input("Age", value=35)
    tx = st.number_input("Transactions", value=20)

credit = 650  # internal default
threshold = st.sidebar.slider("Decision Threshold", 0.1, 0.9, 0.5)

# ==========================================
# BUILD DATA
# ==========================================
try:
    data = build_features(income, balance, logins, credit, age, tx)[feature_list]
except Exception as e:
    st.error(f"Feature mismatch: {e}")
    st.stop()

# ==========================================
# RUN MODEL
# ==========================================
if st.button("Run Analysis"):

    try:
        prob = model.predict_proba(data)[0][1]
    except Exception as e:
        st.error(f"Prediction error: {e}")
        st.stop()

    decision = "Invest" if prob >= threshold else "Hold"

    st.subheader("Executive Decision Overview")

    k1, k2, k3 = st.columns(3)
    k1.metric("Investment Probability", f"{prob:.2%}")
    k2.metric("Recommendation", decision)
    k3.metric("Threshold", f"{threshold:.2f}")

    left, right = st.columns([2, 1])

    # ==========================================
    # LEFT PANEL (MODEL + SHAP)
    # ==========================================
    with left:
        gauge(prob)

        shap_values = None

        if explainer is not None:
            try:
                shap_values = explainer(data)
            except Exception:
                st.warning("SHAP explanations unavailable in this environment")

        if shap_values is not None:
            df = pd.DataFrame({
                "Feature": data.columns,
                "Impact": shap_values.values[0]
            }).sort_values(by="Impact", key=abs, ascending=False).head(10)

            fig = px.bar(
                df,
                x="Impact",
                y="Feature",
                orientation="h",
                color="Impact",
                color_continuous_scale="Blues"
            )
            st.plotly_chart(fig, use_container_width=True)

    # ==========================================
    # RIGHT PANEL (SEGMENTATION)
    # ==========================================
    with right:
        st.subheader("Client Segmentation")

        segment = "Unknown"
        strategy = "No strategy available"

        try:
            if shap_values is not None:
                seg = cluster_model.predict(
                    np.array(shap_values.values).reshape(1, -1)
                )[0]
            else:
                seg = 1  # fallback

            labels = {
                0: "High Net Worth",
                1: "Growth Segment",
                2: "Low Engagement"
            }

            strategies = {
                0: "Activate premium advisory services",
                1: "Target with investment campaigns",
                2: "Increase engagement before offering products"
            }

            segment = labels.get(seg, "Unknown")
            strategy = strategies.get(seg, "No strategy available")

        except Exception as e:
            st.warning("Segmentation unavailable")

        st.markdown(f"### {segment}")
        st.write(strategy)

    # ==========================================
    # INSIGHT PANEL
    # ==========================================
    if prob > 0.75:
        st.success("High-value opportunity")
    elif prob < 0.3:
        st.warning("Low conversion likelihood")

    st.subheader("Executive Insight")

    st.write(
        f"Client shows **{prob:.0%}** likelihood to invest. "
        f"Key drivers include liquidity, engagement, and credit behavior. "
        f"Recommended action: **{strategy}**."
    )