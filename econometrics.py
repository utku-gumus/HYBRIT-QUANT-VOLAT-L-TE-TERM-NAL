import numpy as np
import pandas as pd
import yfinance as yf
from arch import arch_model
from statsmodels.tsa.stattools import adfuller
from statsmodels.tsa.regime_switching.markov_regression import MarkovRegression


def fetch_data(ticker_data, macro_data, start="2020-01-01"):
    df = yf.download(
        tickers=ticker_data + macro_data,
        start=start,
        progress=False,
        auto_adjust=True,
    )["Close"]

    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)

    df = df[df[macro_data[0]].notna()]
    df = df.ffill()

    log_ret = (
        (100 * np.log(df / df.shift(1)))
        .replace([np.inf, -np.inf], np.nan)
        .dropna()
    )
    return df.loc[log_ret.index], log_ret


def check_stationarity(series):
    stat, pval, *_ = adfuller(series.dropna())
    return {"adf_stat": stat, "p_value": pval, "stationary": pval < 0.05}


def fit_egarch(series, split_idx):
    garch_m = arch_model(series, vol="garch", p=1, q=1, dist="t")
    gjr_m = arch_model(series, vol="garch", p=1, o=1, q=1, dist="t")
    egarch_m = arch_model(series, vol="egarch", p=1, o=1, q=1, dist="t")

    m_garch = garch_m.fit(last_obs=split_idx, disp="off")
    m_gjr = gjr_m.fit(last_obs=split_idx, disp="off")
    m_egarch = egarch_m.fit(last_obs=split_idx, disp="off")

    f_garch = garch_m.fix(m_garch.params)
    f_gjr = gjr_m.fix(m_gjr.params)
    f_egarch = egarch_m.fix(m_egarch.params)

    vol_garch = f_garch.conditional_volatility * np.sqrt(252)
    vol_gjr = f_gjr.conditional_volatility * np.sqrt(252)
    vol_egarch = f_egarch.conditional_volatility * np.sqrt(252)
    std_resid = f_egarch.std_resid

    return vol_garch, vol_gjr, vol_egarch, std_resid


def fit_markov_regime(series):
    ms_model = MarkovRegression(
        series, k_regimes=2, trend="c", switching_variance=True
    )
    ms_fit = ms_model.fit(disp=False)

    high_reg = 1 if ms_fit.params["sigma2[1]"] > ms_fit.params["sigma2[0]"] else 0
    panic_prob = ms_fit.filtered_marginal_probabilities[high_reg]
    return panic_prob


def build_dataset(ticker_data, macro_data, start="2020-01-01", horizon=5, split_ratio=0.8):
    df, log_ret = fetch_data(ticker_data, macro_data, start=start)
    target_col = ticker_data[0]
    ret = log_ret[target_col]

    adf_res = check_stationarity(ret)
    split_idx = int(len(ret) * split_ratio)

    vol_garch, vol_gjr, vol_egarch, std_resid = fit_egarch(ret, split_idx)
    panic_prob = fit_markov_regime(ret)

    feat = pd.DataFrame(index=log_ret.index)
    feat["ret"] = ret
    feat["abs_ret"] = ret.abs()
    feat["roll_vol_20"] = ret.rolling(20).std() * np.sqrt(252)
    feat["vol_garch"] = vol_garch
    feat["vol_gjr"] = vol_gjr
    feat["vol_egarch"] = vol_egarch
    feat["std_resid"] = std_resid
    feat["panic_prob"] = panic_prob

    for m in macro_data:
        feat[f"{m}_ret"] = log_ret[m]

    feat["target_vol"] = ret.rolling(horizon).std().shift(-horizon) * np.sqrt(252)
    feat = feat.dropna()

    X = feat.drop(columns=["target_vol"]).values
    y = feat["target_vol"].values
    egarch_bench = feat["vol_egarch"].values
    dates = feat.index

    return X, y, egarch_bench, dates, adf_res


if __name__ == "__main__":
    X, y, bench, dates, adf = build_dataset(
        ["NVDA"], ["^GSPC", "^VIX", "^TNX", "DX-Y.NYB"]
    )
    print("X shape:", X.shape, "| y shape:", y.shape)
    print("ADF:", adf)
    print("Son 5 gün hedef vol (%):", np.round(y[-5:], 2))