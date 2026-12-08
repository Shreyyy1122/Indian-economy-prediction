import joblib
from pathlib import Path

import pandas as pd
import streamlit as st


BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "economy.pkl1"
DATA_PATH = BASE_DIR / "india_macro_worldbank.csv"


@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)


@st.cache_data
def load_history():
    data = pd.read_csv(DATA_PATH)
    data["gdp_trillion"] = data["gdp_usd"] / 1e12
    return data


def predict_gdp(model, year):
    year_frame = pd.DataFrame({"year": [year]})
    return float(model.predict(year_frame)[0][0])


def format_gdp(value):
    if abs(value) >= 1e12:
        return f"${value / 1e12:.2f} trillion"
    if abs(value) >= 1e9:
        return f"${value / 1e9:.2f} billion"
    return f"${value:,.0f}"


st.set_page_config(
    page_title="India GDP Forecast",
    page_icon="IN",
    layout="wide",
)

st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Manrope:wght@700;800&display=swap');

    :html, body, [class*="css"] {
        font-family: "DM Sans", sans-serif;
    }
    .stApp {
        background: #f3f1ea;
        color: #132a25;
    }
    [data-testid="stHeader"] {
        background: transparent;
    }
    [data-testid="stSidebar"] {
        background: #132a25;
        border-right: 1px solid #24443b;
    }
    [data-testid="stSidebar"] * {
        color: #f8f5ed !important;
    }
    [data-testid="stSidebar"] [data-testid="stNumberInput"] input {
        background: #f8f5ed;
        color: #132a25 !important;
        border: 1px solid #d8d4c7;
        font-weight: 700;
    }
    .block-container {
        max-width: 1180px;
        padding-top: 2.2rem;
        padding-bottom: 3rem;
    }
    h1, h2, h3 {
        font-family: "Manrope", sans-serif;
        color: #132a25;
    }
    .eyebrow {
        color: #557166;
        font-size: 0.78rem;
        font-weight: 700;
        letter-spacing: 0.16em;
        text-transform: uppercase;
        margin-bottom: 0.45rem;
    }
    .page-title {
        font-family: "Manrope", sans-serif;
        font-size: clamp(2rem, 4vw, 3.7rem);
        line-height: 1;
        letter-spacing: -0.055em;
        margin: 0;
    }
    .subtitle {
        color: #65766f;
        font-size: 1rem;
        margin-top: 0.8rem;
    }
    .hero-card {
        background: #17382f;
        border-radius: 22px;
        padding: 1.55rem 1.7rem 1.35rem;
        min-height: 188px;
        color: #f8f5ed;
        box-shadow: 0 14px 32px rgba(19,42,37,0.10);
    }
    .hero-label {
        color: #b7c9c1;
        font-size: 0.82rem;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.11em;
    }
    .hero-value {
        color: #ffffff;
        font-family: "Manrope", sans-serif;
        font-size: clamp(2rem, 4vw, 3.15rem);
        line-height: 1.12;
        letter-spacing: -0.05em;
        margin: 0.65rem 0 0.45rem;
    }
    .hero-note {
        color: #bdd0c7;
        font-size: 0.9rem;
    }
    .metric-card {
        background: #e6e0cf;
        border: 1px solid #d7d0bc;
        border-radius: 16px;
        padding: 1.1rem 1.2rem;
        min-height: 112px;
    }
    .metric-label {
        color: #68766f;
        font-size: 0.78rem;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.08em;
    }
    .metric-value {
        color: #17382f;
        font-family: "Manrope", sans-serif;
        font-size: 1.45rem;
        font-weight: 800;
        margin-top: 0.45rem;
    }
    .panel {
        background: #fffdf7;
        border: 1px solid #dedacb;
        border-radius: 20px;
        padding: 1.25rem 1.35rem 0.65rem;
    }
    .panel-title {
        font-family: "Manrope", sans-serif;
        color: #132a25;
        font-size: 1.05rem;
        font-weight: 800;
        margin: 0 0 0.25rem;
    }
    .panel-caption {
        color: #7a877f;
        font-size: 0.82rem;
        margin-bottom: 0.55rem;
    }
    [data-testid="stMetric"] {
        background: #e6e0cf;
        border: 1px solid #d7d0bc;
        border-radius: 16px;
        padding: 1rem;
    }
    [data-testid="stMetricLabel"] {
        color: #68766f;
    }
    [data-testid="stMetricValue"] {
        color: #17382f;
    }
    [data-testid="stButton"] button {
        width: 100%;
        background: #d4f04b;
        color: #132a25;
        border: 0;
        border-radius: 10px;
        font-weight: 800;
        height: 3rem;
    }
    [data-testid="stButton"] button:hover {
        background: #c4df3c;
        color: #132a25;
        border: 0;
    }
    .stAlert {
        background: #fffdf7;
        color: #132a25;
        border-radius: 12px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

model = load_model()
history = load_history()

with st.sidebar:
    st.markdown("## Forecast")
    st.caption("Linear GDP model")
    year = st.number_input(
        "Target year",
        min_value=2025,
        max_value=2050,
        value=2026,
        step=1,
    )
    run_forecast = st.button("Generate forecast")
    st.markdown("---")
    st.caption("Model input")
    st.write("**Calendar year**")
    st.caption("Dataset: 1991–2024")

if run_forecast:
    st.session_state["selected_year"] = int(year)
selected_year = st.session_state.get("selected_year", int(year))

prediction = predict_gdp(model, selected_year)
latest = history.iloc[-1]
latest_year = int(latest["year"])
latest_gdp = float(latest["gdp_usd"])
absolute_change = prediction - latest_gdp
percent_change = (absolute_change / latest_gdp) * 100

st.markdown('<div class="eyebrow">Economic outlook / India</div>', unsafe_allow_html=True)
st.markdown('<h1 class="page-title">GDP Forecast</h1>', unsafe_allow_html=True)
st.markdown(
    '<p class="subtitle">Explore the projected gross domestic product by calendar year.</p>',
    unsafe_allow_html=True,
)

left, right = st.columns([1.55, 1], gap="large")

with left:
    st.markdown(
        f"""
        <div class="hero-card">
            <div class="hero-label">Projected GDP · {selected_year}</div>
            <div class="hero-value">{format_gdp(prediction)}</div>
            <div class="hero-note">Estimated change from {latest_year}: {percent_change:+.1f}%</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

with right:
    m1, m2 = st.columns(2)
    with m1:
        st.metric("Latest recorded", format_gdp(latest_gdp), f"FY {latest_year}")
    with m2:
        st.metric("Model horizon", f"{selected_year - latest_year:+d} yrs", f"to {selected_year}")

st.markdown("<div style='height: 1.15rem'></div>", unsafe_allow_html=True)

forecast_years = list(range(max(latest_year + 1, 2025), 2036))
forecast_frame = pd.DataFrame(
    {
        "year": forecast_years,
        "Projected GDP (USD trillions)": [
            predict_gdp(model, forecast_year) / 1e12
            for forecast_year in forecast_years
        ],
    }
).set_index("year")

chart_frame = pd.concat(
    [
        history.set_index("year")[["gdp_trillion"]].rename(
            columns={"gdp_trillion": "Historical GDP (USD trillions)"}
        ),
        forecast_frame,
    ],
    axis=1,
)

chart_frame.index = chart_frame.index.astype(int)
chart_frame = chart_frame.loc[(chart_frame.index >= 2000)]

chart_left, chart_right = st.columns([2.15, 1], gap="large")

with chart_left:
    st.markdown('<div class="panel">', unsafe_allow_html=True)
    st.markdown('<div class="panel-title">GDP trajectory</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="panel-caption">Historical data with projected trend, USD trillions</div>',
        unsafe_allow_html=True,
    )
    st.line_chart(
        chart_frame,
        height=340,
        color=["#8ca89d", "#d4f04b"],
    )
    st.markdown("</div>", unsafe_allow_html=True)

with chart_right:
    st.markdown('<div class="panel">', unsafe_allow_html=True)
    st.markdown('<div class="panel-title">Forecast summary</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="panel-caption">Values for the selected year</div>',
        unsafe_allow_html=True,
    )

    summary = forecast_frame.loc[
        forecast_frame.index.intersection([selected_year])
    ] if selected_year in forecast_frame.index else None

    if summary is not None:
        st.metric("Selected forecast", format_gdp(prediction))
    else:
        st.metric("Selected forecast", format_gdp(prediction))

    st.metric("Change vs. 2024", f"{percent_change:+.1f}%")
    st.metric("Forecast value", f"${prediction / 1e12:.2f}T")
    st.markdown("</div>", unsafe_allow_html=True)

st.caption(
    "Forecast estimates are generated by a linear regression model trained on annual GDP data. "
    "Results are indicative and should not be used as investment advice."
)
