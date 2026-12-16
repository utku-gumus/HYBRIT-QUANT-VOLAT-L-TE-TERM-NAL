import streamlit as st
import numpy as np
import pandas as pd
import yfinance as yf
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from train import run_pipeline

st.set_page_config(
    page_title="HYBRID QUANT VOLATILITY TERMINAL",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    .stApp { background-color: #0b0e14; color: #e2e8f0; }
    section[data-testid="stSidebar"] { background-color: #111620; border-right: 1px solid #1e293b; }
    div[data-testid="stMetric"] {
        background-color: #131926;
        border: 1px solid #1e293b;
        padding: 14px 18px;
        border-radius: 8px;
    }
    div[data-testid="stMetricValue"] { font-size: 1.65rem; font-weight: 700; color: #f8fafc; }
    .terminal-header {
        font-family: 'JetBrains Mono', 'Fira Code', monospace;
        letter-spacing: 1.5px;
        font-size: 1.35rem;
        font-weight: 700;
        color: #f8fafc;
        border-bottom: 1px solid #1e293b;
        padding-bottom: 10px;
        margin-bottom: 18px;
    }
    .badge-win {
        background-color: rgba(16, 185, 129, 0.15);
        color: #34d399;
        border: 1px solid #10b981;
        padding: 4px 10px;
        border-radius: 6px;
        font-size: 0.85rem;
        font-weight: 600;
    }
    .badge-warn {
        background-color: rgba(245, 158, 11, 0.15);
        color: #fbbf24;
        border: 1px solid #f59e0b;
        padding: 4px 10px;
        border-radius: 6px;
        font-size: 0.85rem;
        font-weight: 600;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


with st.sidebar:
    with st.form("quant_controls"):
        st.markdown("### ⚙️ PARAMETERS")
        ticker = st.text_input("TARGET TICKER :", value="NVDA").strip().upper()
        start = st.date_input("SELECT DATE TIME :", pd.to_datetime("2022-01-01"))
        macro = ["^GSPC", "^VIX", "^TNX", "DX-Y.NYB", "GC=F", "CL=F"]
        macro_selected = st.multiselect("MACRO PARAMETER", options=macro, default=["^GSPC", "^VIX", "^TNX", "DX-Y.NYB"])

        st.markdown("---")
        st.markdown("### 🧠 HİBRİT MODEL SETTINGS")
        seq_len = st.slider("WINDOW (DAY)", min_value=15, max_value=60, value=30, step=5)
        horizon = st.slider("Forecast Horizon", min_value=1, max_value=10, value=5, step=1)
        epoches = st.slider("Training", min_value=20, max_value=100, value=40, step=10)

        run_bt = st.form_submit_button("🚀 Train & Analyze the Model", use_container_width=True, type="primary")
        
def dark_layout(fig, title: str, height: int = 430):
    """Tüm Plotly grafiklerine tek yerden koyu terminal stili uygular."""
    fig.update_layout(
        title=title,
        template="plotly_dark",
        paper_bgcolor="#0b0e14",
        plot_bgcolor="#111620",
        height=height,
        margin=dict(l=20, r=20, t=45, b=20),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    return fig

@st.cache_data(ttl=3600 , max_entries=10 , show_spinner=False)
def quant_engine(ticker,macro , start , seq_len , horizon , epoches):
    raw = run_pipeline(ticker, list(macro) , start, seq_len, horizon ,epoches)
    df = yf.download(ticker, start=start , progress=False)
    if isinstance(df.columns , pd.MultiIndex):
        df.columns  = df.columns.get_level_values(0)
    raw["price_df"] = df 
    return raw 

st.markdown(f'<div class="terminal-header">⚡ HYBRID ECONOMETRIC & DEEP LEARNING VOLATILITY TERMINAL — [{ticker}]</div>',
        unsafe_allow_html=True,)

tab1,tab2,tab3, tab4 = st.tabs([
    "📊 1. Econometrics & Regime Lab",
    "⚔️ 2. Model Arena & DM Test",
    "🧠 3. Deep Learning & Attention",
    "🎯 4. Live Risk & Price Cone",
    ])

with st.spinner(f"{ticker} is being analyzed..."):
    data = quant_engine(ticker, tuple(macro), str(start), seq_len, horizon, epoches)



with tab1:
    st.subheader("EGARCH vs. Hybrid GRU + Diebold-Mariano score")

    with st.expander("ℹ️ Quantitative & Conceptual Guide: Model Mechanics, Formulas & Boundaries", expanded=False):
            eg, gr, dm = data["metrics"]["EGARCH"], data["metrics"]["Hybrid_GRU"], data["dm"]
            qlike_gain = eg["QLIKE"] - gr["QLIKE"]
            conf_pct = (1.0 - dm["p_value"]) * 100.0

            m1, m2, m3 = st.columns(3)
            m1.metric("QLIKE Gain (EGARCH − GRU)", f"{qlike_gain:+.4f}", "Target: > 0.0000")
            m2.metric("DM Confidence (1 − p)", f"{conf_pct:.1f}%", "Threshold: ≥ 95.0%")
            m3.metric("Lookback → Horizon", f"{seq_len}d → {horizon}d", f"Epochs: {epoches}")

            st.markdown("""
        | Component | Mathematical Formulation | Decision Threshold / Scale | What It Is (Functional Scope) | What It Is NOT (Boundary) |
        | :--- | :--- | :--- | :--- | :--- |
        | **EGARCH(1,1)** | $\\ln\\sigma_t^2 = \\omega + \\alpha(\|z_{t-1}\| - \\mathbb{E}\|z_{t-1}\|) + \\gamma z_{t-1} + \\beta\\ln\\sigma_{t-1}^2$ | $\\gamma < 0 \\Rightarrow$ Leverage asymmetry | Parametric econometric benchmark capturing volatility clustering | **Not** a price-direction or return forecaster |
        | **Hybrid GRU + Attention** | $\\hat{\\sigma}_{t+h} = f_\\theta(X_{t-L+1:t}) \\cdot \\text{Softmax}(W a_t)$ | Window $L = 30\\text{d}$, Horizon $h = 5\\text{d}$ | Non-linear neural model weighting high-impact macro & shock days | **Not** an automated buy/sell trading signal |
        | **QLIKE Loss** | $\\mathcal{L} = \\ln(\\hat{\\sigma}^2) + \\frac{\\sigma^2}{\\hat{\\sigma}^2}$ | $(-\\infty, +\\infty)$; lower = better | Scale-invariant loss penalizing tail-risk under-prediction | **Not** bounded at $0$ (negative values are normal) |
        | **Diebold-Mariano (HAC)** | $\\text{DM} = \\frac{\\bar{d}}{\\sqrt{\\widehat{\\text{Var}}_{\\text{HAC}}(\\bar{d})}}$ | $\\text{DM} > 1.96$ ($p < 0.05$) | Newey-West adjusted test for statistical forecast superiority | **Not** proof of risk-free or post-fee trading alpha |
        """)


    df_p = data["price_df"].copy()
    log_ret = np.log(df_p["Close"] / df_p["Close"].shift(1)).dropna()
    rv_21 = log_ret.rolling(21).std() * np.sqrt(252) * 100
    ewma_vol = log_ret.ewm(alpha=0.06).std() * np.sqrt(252) * 100
    stress_thresh = float(rv_21.quantile(0.75))

    adf_raw = data.get("adf", {})
    adf_p = adf_raw.get("p_value", adf_raw.get("pval", 0.0)) if isinstance(adf_raw, dict) else (adf_raw[1] if isinstance(adf_raw, (tuple, list)) else float(adf_raw))

    c1, c2, c3 = st.columns(3)
    c1.metric("ADF Stationarity Test (p-value)", f"{adf_p:.4f}", delta="Stationary Series (I(0))" if adf_p < 0.05 else "Birim Kök Riski")
    c2.metric("Historical Avg. Volatility (Annualized)", f"%{rv_21.mean():.2f}")
    c3.metric("Stress Regime Threshold (75th Percentile)", f"%{stress_thresh:.2f}", delta=f"Son: %{rv_21.iloc[-1]:.2f}", delta_color="inverse")

    fig1 = make_subplots(rows=2, cols=1, shared_xaxes=True, row_heights=[0.7, 0.3], vertical_spacing=0.06)
    fig1.add_trace(go.Scatter(x=rv_21.index, y=rv_21, name="Realized Vol (21G)", line=dict(color="#38bdf8")), row=1, col=1)
    fig1.add_trace(go.Scatter(x=ewma_vol.index, y=ewma_vol, name="EWMA Vol", line=dict(color="#f97316")), row=1, col=1)
    fig1.add_hline(y=stress_thresh, line_dash="dash", line_color="#ef4444", row=1, col=1)
    fig1.add_trace(go.Scatter(x=rv_21.index, y=(rv_21 / stress_thresh).clip(0, 1.5) * 50, name="Stress", fill="tozeroy", line=dict(color="#ef4444")), row=2, col=1)
    st.plotly_chart(dark_layout(fig1, f"{ticker} - Volatility & Stress Regime", height=520), use_container_width=True)


with tab2 : 
    eg ,er , dm = data["metrics"]["EGARCH"], data ["metrics"]["Hybrid_GRU"], data["dm"]

    k1, k2 , k3 , k4 = st.columns(4)
    k1.metric("EGARCH RMSE", f"{eg["RMSE"]:.3f}")
    k2.metric("HİBRİT GRU RMSE" , f"{gr["RMSE"]:.3f}", f"{gr["RMSE"] - eg["RMSE"]:.3f}",delta_color="inverse")
    k3.metric("EGARCH QLIKE", f"{eg['QLIKE']:.4f}")
    k4.metric("Hibrit GRU QLIKE", f"{gr['QLIKE']:.4f}", f"{gr['QLIKE'] - eg['QLIKE']:.4f}", delta_color="inverse")
     
    if dm["wins"] and dm["p_value"] < 0.05:
        st.success(f"DM Stat: {dm['dm_stat']:.2f} (p = {dm['p_value']:.4f}) — The hybrid GRU outperformed GARCH at a 95% confidence level.")
    else:
         st.warning(f"DM Stat: {dm['dm_stat']:.2f} (p = {dm['p_value']:.4f}) — The difference is not yet at the 95% significance threshold.")
     
    fig2 = go.Figure()
    fig2.add_trace(go.Scatter(x=data["dates_val"], y=data["y_val"], name="Realized", line=dict(color="#94a3b8")))
    fig2.add_trace(go.Scatter(x=data["dates_val"], y=data["egarch_val"], name="EGARCH", line=dict(color="#f97316", dash="dash")))
    fig2.add_trace(go.Scatter(x=data["dates_val"], y=data["gru_val"], name="Hibrit GRU", line=dict(color="#10b981", width=2.2)))
    st.plotly_chart(dark_layout(fig2, f"{ticker} — Forecast Comparison for the Test Period"), use_container_width=True)


with tab3:
    attn = np.asarray(data["attn_mean"]).flatten()
    top_idx = set(np.argsort(attn)[-5:])
    col1, col2 = st.columns(2)

    with col1:
        fig3a = go.Figure()
        fig3a.add_trace(go.Scatter(y=data["history"]["train_loss"], name="Train QLIKE", line=dict(color="#38bdf8")))
        fig3a.add_trace(go.Scatter(y=data["history"]["val_loss"], name="Val QLIKE", line=dict(color="#f97316")))
        st.plotly_chart(dark_layout(fig3a, "Training & Validation Loss"), use_container_width=True)

    with col2:
        fig3b = go.Figure(go.Bar(
            x=[f"t-{len(attn)-i}" for i in range(len(attn))],
            y=attn * 100,
            marker_color=["#10b981" if i in top_idx else "#334155" for i in range(len(attn))],
        ))
        st.plotly_chart(dark_layout(fig3b, "Temporal Attention Distribution (%)"), use_container_width=True)

with tab4:
    close = data["price_df"]["Close"].dropna().tail(60)
    last_p, last_d = float(close.iloc[-1]), close.index[-1]
    daily_vol = (data["latest_vol"] / 100.0) / np.sqrt(252)
    sigma_t = daily_vol * np.sqrt(np.arange(0, horizon + 1))

    up1, dn1 = last_p * np.exp(sigma_t), last_p * np.exp(-sigma_t)
    up2, dn2 = last_p * np.exp(2 * sigma_t), last_p * np.exp(-2 * sigma_t)
    f_dates = [last_d] + list(pd.bdate_range(last_d + pd.Timedelta(days=1), periods=horizon))

    r1, r2, r3 = st.columns(3)
    r1.metric("LAST CLOSE", f"${last_p:.2f}")
    r2.metric(f"Expected Vol({horizon}G)", f"%{data['latest_vol']:.2f}", f"Günlük: ±%{daily_vol*100:.2f}")
    r3.metric(f"{horizon}G 95% Band (±2σ))", f"${dn2[-1]:.2f} – {up2[-1]:.2f}")

    
    fig4 = go.Figure()
    fig4.add_trace(go.Scatter(x=close.index, y=close.values, name="Son 60 Gün", line=dict(color="#e2e8f0", width=2)))
    fig4.add_trace(go.Scatter(x=f_dates, y=up2, line=dict(width=0), showlegend=False))
    fig4.add_trace(go.Scatter(x=f_dates, y=dn2, line=dict(width=0), fill="tonexty", fillcolor="rgba(56,189,248,0.15)", name="±2σ (%95)"))
    fig4.add_trace(go.Scatter(x=f_dates, y=up1, line=dict(width=0), showlegend=False))
    fig4.add_trace(go.Scatter(x=f_dates, y=dn1, line=dict(width=0), fill="tonexty", fillcolor="rgba(16,185,129,0.28)", name="±1σ (%68)"))
    st.plotly_chart(dark_layout(fig4, f"{ticker} — {horizon} Daily Price Probability Cone"), use_container_width=True)
