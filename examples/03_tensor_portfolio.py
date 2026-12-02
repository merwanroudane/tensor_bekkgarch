"""TF-BEKK on a real order-3 tensor and the minimum-variance backtest of Section 8.2.

Tensor: daily returns of the Fama-French 2 x 3 Size x Book-to-Market portfolios in
four developed regions  ->  X_t in R^{4 x 2 x 3}  (region x size x value), d = 24.
Data are downloaded once from the Kenneth R. French Data Library and cached.

Design mirrors the paper: 1,050 observations, rolling window 800, re-estimation every
50 days, 250-day out-of-sample period, long-only global minimum-variance portfolios,
returns centred in each window, idiosyncratic covariance by nonlinear shrinkage.

Run:  python 03_tensor_portfolio.py            (outputs go to ./output_tensor/)

Author: Dr Merwan Roudane <merwanroudane920@gmail.com>
"""
import os
import sys

import matplotlib

matplotlib.use("Agg")
import tensor_bekkgarch as tb  # noqa: E402

OUT = sys.argv[1] if len(sys.argv) > 1 else "output_tensor"
os.makedirs(OUT, exist_ok=True)


def save_table(tab, name):
    print(tab, "\n")
    for ext in ("txt", "md", "html", "tex"):
        tab.save(os.path.join(OUT, f"{name}.{ext}"))


# ------------------------------------------------------------- Step 1: data
X, labels = tb.datasets.load_french_international(end="2026-10-30")
X = X.iloc[-1050:]                                   # 1,050 trading days, as in the paper
print(X.shape, X.index[0].date(), "->", X.index[-1].date())
print(labels, "\n")

# ------------------------------------------------- Step 2: choose the ranks
ranks_auto, ratios = tb.select_ranks(X.to_numpy() - X.to_numpy().mean(0), (4, 2, 3))
print("Eigenvalue-ratio ranks:", ranks_auto)
ranks = (2, 1, 2)                                    # r = 4 latent factors

# --------------------------------------------- Step 3: full-sample TF-BEKK fit
model = tb.TensorFactorBEKK(X, dims=(4, 2, 3), ranks=ranks, demean=True, idio="nls",
                            mode_names=["Region", "Size", "Value"], mode_labels=labels)
res = model.fit()
print(res.explained_variance().round(3), "\n")
save_table(res.loadings_table(), "table_loadings")
save_table(res.summary(), "table_factor_summary")
save_table(res.factor_results.portmanteau([6, 8, 10, 12]), "table_factor_portmanteau")
tb.savefig(res.plot_scree(), os.path.join(OUT, "fig_scree"), formats=("png",))
tb.savefig(res.factor_results.plot_volatility(title="Latent factor volatilities"),
           os.path.join(OUT, "fig_factor_volatility"), formats=("png",))
tb.savefig(res.factor_results.plot_coefficients(), os.path.join(OUT, "fig_factor_coefficients"), formats=("png",))

# --------------------------------------- Step 4: rolling GMV backtest (Table 5)
models = tb.builtin_forecasters(dims=(4, 2, 3), ranks=ranks, idio="nls")
port = tb.rolling_gmv_backtest(X, models, window=800, refit_every=50, n_test=250, verbose=True)
save_table(tb.performance_table(port), "table_performance")
tb.savefig(tb.plot_cumulative_returns(port), os.path.join(OUT, "fig_cumulative"), formats=("png",))
port.to_csv(os.path.join(OUT, "oos_portfolio_returns.csv"))
