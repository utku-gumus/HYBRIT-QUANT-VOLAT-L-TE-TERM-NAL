# ⚡ Hybrid Quant Volatility Terminal

[![Streamlit App](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://<your-app-name>.streamlit.app)
![Python](https://img.shields.io/badge/Python-3.10%2B-blue?style=flat-square&logo=python)
![PyTorch](https://img.shields.io/badge/PyTorch-Deep%20Learning-ee4c2c?style=flat-square&logo=pytorch)
![Econometrics](https://img.shields.io/badge/Econometrics-EGARCH%20%7C%20DM--HAC-10b981?style=flat-square)

An interactive quantitative finance terminal that benchmarks classical parametric econometrics (**EGARCH(1,1)**) against a multi-feature **PyTorch GRU + Temporal Attention** architecture for conditional volatility forecasting and probabilistic risk modeling.

---

## 🌐 Live Demo

> 🚀 **Launch Interactive Terminal:** [https://<your-app-name>.streamlit.app](https://hybrid-vol-terminal.streamlit.app/)  
> *(Supports real-time ticker analysis, custom macro indicators, walk-forward validation, and live probability cones directly in the browser.)*

---

## 🎯 Overview

Forecasting asset returns directly is notoriously noisy, whereas **conditional volatility exhibits strong persistence, clustering, and leverage asymmetry**. This terminal bridges traditional time-series econometrics with deep sequence modeling by training a neural network directly on the **Quasi-Likelihood (QLIKE)** loss function and validating out-of-sample forecast superiority via the **Diebold-Mariano test with Newey-West HAC standard errors**.

---

## 🏗️ Terminal Architecture (4-Tab Workspace)

1. **📊 Econometrics & Regime Lab**
   * Augmented Dickey-Fuller (**ADF**) stationarity diagnostics on log returns.
   * 21-day annualized Realized Volatility vs. Exponentially Weighted Moving Average (**EWMA**) tracking.
   * Market stress regime detection using a dynamic 75th-percentile volatility threshold.

2. **⚔️ Model Arena & Diebold-Mariano Test**
   * Head-to-head out-of-sample evaluation comparing **EGARCH(1,1)** and **Hybrid GRU + Attention** across **RMSE** and **QLIKE** metrics.
   * Automated **Diebold-Mariano (DM)** hypothesis testing adjusted with **Newey-West HAC** variance estimation to account for overlapping multi-day forecast horizons.

3. **🧠 Deep Learning & Temporal Attention**
   * Training vs. validation **QLIKE** convergence curves for overfitting diagnostics.
   * **Temporal Attention** weight distribution across the lookback window ($t-L \dots t-1$), highlighting which historical shock days drive the volatility forecast.

4. **🎯 Live Risk & Price Cone**
   * Translates the model's forward annualized volatility estimate ($\hat{\sigma}$) into multi-day **$\pm 1\sigma$ (68%)** and **$\pm 2\sigma$ (95%)** log-normal price probability cones.

---

## 📐 Mathematical & Econometric Framework

* **Asymmetric Benchmark — EGARCH(1,1):**

  $$\ln(\sigma_t^2) = \omega + \alpha \left(\vert{}z_{t-1}\vert{} - \mathbb{E}\vert{}z_{t-1}\vert{}\right) + \gamma z_{t-1} + \beta \ln(\sigma_{t-1}^2)$$

  Captures volatility clustering and the leverage effect ($\gamma < 0$).

* **Asymmetric Tail-Risk Objective — QLIKE Loss:**

  $$\mathcal{L}_{\mathrm{QLIKE}}(\sigma^2, \hat{\sigma}^2) = \ln(\hat{\sigma}^2) + \frac{\sigma^2}{\hat{\sigma}^2}$$

  Scale-invariant loss function that heavily penalizes under-predicting volatility during market stress regimes.

* **Statistical Superiority — Diebold-Mariano (HAC):**

  $$\mathrm{DM} = \frac{\bar{d}}{\sqrt{\widehat{\mathrm{Var}}_{\mathrm{HAC}}(\bar{d})}}, \quad d_t = L_{\mathrm{EGARCH}, t} - L_{\mathrm{GRU}, t}$$

  Evaluates whether the out-of-sample QLIKE loss differential is statistically significant under overlapping forecast horizons.

---

## 📂 Project Structure

```text
├── app.py              # Streamlit dark-mode UI, caching layer & Plotly visualizations
├── train.py            # End-to-end training pipeline, data alignment & walk-forward evaluation
├── model.py            # PyTorch Hybrid GRU + Temporal Attention architecture & QLIKE loss
├── econometrics.py     # EGARCH(1,1) benchmark, ADF stationarity & Diebold-Mariano (HAC) test
├── requirements.txt    # Python dependencies for local & cloud deployment
└── README.md           # Technical documentation
