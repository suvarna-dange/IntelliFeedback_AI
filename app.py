import streamlit as st
import pandas as pd
import plotly.express as px

from src.preprocessing import load_data
from src.sentiment_analysis import train_model
from src.analytics import (
    get_sentiment_counts,
    get_sentiment_percentage,
    get_total_feedback
)

# ---------------- PAGE CONFIG ----------------
st.set_page_config(
    page_title="IntelliFeedback AI",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# ---------------- PROFESSIONAL CSS ----------------
st.markdown("""
<style>
    .block-container {
        padding-top: 1.2rem;
        padding-bottom: 1rem;
        max-width: 1400px;
    }

    h1 {
        color: #172554;
        font-weight: 800;
    }

    .subtitle {
        color: #64748b;
        font-size: 15px;
        margin-bottom: 20px;
    }

    div[data-testid="stMetric"] {
        background-color: #f8fafc;
        border: 1px solid #e2e8f0;
        padding: 15px;
        border-radius: 12px;
    }

    div[data-testid="stMetricLabel"] {
        color: #475569;
    }

    div[data-testid="stMetricValue"] {
        color: #172554;
        font-weight: bold;
    }

    h2, h3 {
        color: #172554;
    }

    section[data-testid="stSidebar"] {
        background-color: #f8fafc;
    }
</style>
""", unsafe_allow_html=True)


# ---------------- HEADER ----------------
st.title("📊 IntelliFeedback AI")

st.markdown(
    '<p class="subtitle">AI-Powered Student Feedback Analytics & Intelligence Platform</p>',
    unsafe_allow_html=True
)

st.divider()


# ---------------- DATA UPLOAD ----------------
with st.expander("📁 Upload Your Dataset", expanded=False):
    uploaded_file = st.file_uploader(
        "Upload Student Feedback CSV",
        type=["csv"]
    )

try:
    if uploaded_file is not None:
        data = load_data(uploaded_file)
    else:
        data = load_data("data/student_feedback.csv")

    required_columns = {"feedback", "sentiment"}

    if not required_columns.issubset(data.columns):
        st.error("Dataset must contain feedback and sentiment columns.")
        st.stop()

except Exception as e:
    st.error(f"Unable to load dataset: {e}")
    st.stop()


# ---------------- AI MODEL ----------------
model, vectorizer = train_model(data)


# ---------------- ANALYTICS ----------------
total = get_total_feedback(data)
counts = get_sentiment_counts(data)
percentage = get_sentiment_percentage(data)

positive = int(counts.get("Positive", 0))
negative = int(counts.get("Negative", 0))
neutral = int(counts.get("Neutral", 0))


# ---------------- METRIC CARDS ----------------
st.subheader("📌 Dashboard Overview")

col1, col2, col3, col4 = st.columns(4)

col1.metric("Total Feedback", total)
col2.metric("😊 Positive", positive)
col3.metric("😟 Negative", negative)
col4.metric("😐 Neutral", neutral)


# ---------------- CHARTS ----------------
st.divider()
st.subheader("📈 Sentiment Analytics")

chart1, chart2 = st.columns(2)

with chart1:
    st.markdown("#### Sentiment Distribution")

    chart_data = counts.reindex(
        ["Positive", "Negative", "Neutral"],
        fill_value=0
    ).reset_index()

    chart_data.columns = ["Sentiment", "Count"]

    fig_bar = px.bar(
        chart_data,
        x="Sentiment",
        y="Count",
        color="Sentiment",
        color_discrete_map={
            "Positive": "#16A34A",
            "Negative": "#DC2626",
            "Neutral": "#F59E0B"
        },
        text="Count"
    )

    fig_bar.update_layout(
        height=300,
        showlegend=False,
        margin=dict(l=10, r=10, t=20, b=10),
        plot_bgcolor="white",
        paper_bgcolor="white",
        xaxis_title="",
        yaxis_title="Number of Feedbacks"
    )

    st.plotly_chart(fig_bar, use_container_width=True)

with chart2:
    st.markdown("#### Sentiment Percentage")

    pie_data = chart_data[chart_data["Count"] > 0]

    fig_pie = px.pie(
        pie_data,
        names="Sentiment",
        values="Count",
        hole=0.48,
        color="Sentiment",
        color_discrete_map={
            "Positive": "#16A34A",
            "Negative": "#DC2626",
            "Neutral": "#F59E0B"
        }
    )

    fig_pie.update_traces(
        textposition="inside",
        textinfo="percent+label"
    )

    fig_pie.update_layout(
        height=300,
        margin=dict(l=10, r=10, t=20, b=10),
        showlegend=False
    )

    st.plotly_chart(fig_pie, use_container_width=True)


# ---------------- SENTIMENT SUMMARY ----------------
st.divider()
st.subheader("📊 Sentiment Summary")

summary_col1, summary_col2, summary_col3 = st.columns(3)

summary_col1.metric(
    "Positive Percentage",
    f"{percentage.get('Positive', 0):.1f}%"
)

summary_col2.metric(
    "Negative Percentage",
    f"{percentage.get('Negative', 0):.1f}%"
)

summary_col3.metric(
    "Neutral Percentage",
    f"{percentage.get('Neutral', 0):.1f}%"
)


# ---------------- FEEDBACK TABLE ----------------
st.divider()
st.subheader("📋 Student Feedback Records")

st.dataframe(
    data,
    use_container_width=True,
    height=250,
    hide_index=True
)

st.download_button(
    label="⬇️ Download Feedback Report",
    data=data.to_csv(index=False).encode("utf-8"),
    file_name="IntelliFeedback_Report.csv",
    mime="text/csv"
)


# ---------------- AI PREDICTION ----------------
st.divider()
st.subheader("🤖 AI Sentiment Prediction")

user_feedback = st.text_input(
    "Enter new student feedback",
    placeholder="Example: The teaching quality is excellent..."
)

if st.button("Analyze Feedback", type="primary"):

    if user_feedback.strip():

        transformed = vectorizer.transform(
            [user_feedback.lower()]
        )

        prediction = model.predict(transformed)[0]

        if prediction == "Positive":
            st.success(f"😊 Predicted Sentiment: {prediction}")

        elif prediction == "Negative":
            st.error(f"😟 Predicted Sentiment: {prediction}")

        else:
            st.info(f"😐 Predicted Sentiment: {prediction}")

    else:
        st.warning("Please enter feedback first.")


# ---------------- FOOTER ----------------
st.divider()

st.caption(
    "IntelliFeedback AI | Student Feedback Analytics Platform"
)