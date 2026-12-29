"""Dashboard. Run with: streamlit run app.py"""
import pandas as pd
import streamlit as st

from backtest import download_prices, run_backtest, summarize, to_monthly
from model import evaluate
from report import sample_monthly

st.set_page_config(page_title="Sector Momentum Backtester", layout="wide")
st.title("Sector Momentum Backtester")


@st.cache_data(ttl=3600)
def real_data():
    return to_monthly(download_prices())


if st.sidebar.toggle("Use made-up sample data"):
    st.warning("SAMPLE DATA: these are not real market results.")
    monthly = sample_monthly()
else:
    monthly = real_data()

cost = st.sidebar.slider("Cost per dollar traded (%)", 0.0, 0.5, 0.1, 0.05) / 100
results, weights = run_backtest(monthly, cost)
stats = {"Strategy": summarize(results["strategy"]), "SPY": summarize(results["spy"])}

for col, name in zip(st.columns(4), stats["Strategy"]):
    a, b = stats["Strategy"][name], stats["SPY"][name]
    col.metric(name, f"{a:.1%}")
    col.caption(f"SPY: {b:.1%}")

growth = (1 + results[["strategy", "spy"]]).cumprod()
st.subheader("Growth of $1")
st.line_chart(growth)
st.subheader("Drawdown")
st.line_chart(growth / growth.cummax().clip(lower=1) - 1)

latest = weights.iloc[-1]
st.subheader(f"Picks from {weights.index[-1]:%B %Y}")
st.write(", ".join(latest[latest > 0].index))
st.subheader("Monthly allocations")
st.dataframe(weights.sort_index(ascending=False).style.format("{:.0%}"))

st.header("Machine learning comparison")
_, _, scores, tables = evaluate(monthly, cost)
for name, table in tables.items():
    st.subheader(name)
    st.dataframe(table.style.format("{:.1%}"))
st.subheader("Model quality")
st.dataframe(scores.style.format("{:.3f}"))
