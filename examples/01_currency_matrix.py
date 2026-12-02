"""Application 1 of Gong & Jiang (2026) on the data shipped with the package.

A 2 x 2 matrix of weekly currency returns:

                 position 1   position 2
    funding      JPY          CHF
    commodity    AUD          CAD

Mode 1 = currency group (funding vs commodity-linked), mode 2 = position in group.
Data: FRED spot rates (public domain), weekly, 2001-01-05 .. 2026-09-04.

Run:  python 01_currency_matrix.py            (outputs go to ./output_fx/)

Author: Dr Merwan Roudane <merwanroudane920@gmail.com>
"""
import os
import sys

import matplotlib

matplotlib.use("Agg")
import tensor_bekkgarch as tb  # noqa: E402

OUT = sys.argv[1] if len(sys.argv) > 1 else "output_fx"
os.makedirs(OUT, exist_ok=True)


def save_table(tab, name):
    """Print a table and save it as text, Markdown, HTML and LaTeX."""
    print(tab, "\n")
    for ext in ("txt", "md", "html", "tex"):
        tab.save(os.path.join(OUT, f"{name}.{ext}"))


# ---------------------------------------------------------------- Step 1: data
returns = tb.datasets.fx_matrix_returns()          # weekly log returns in %, vec order JPY, AUD, CHF, CAD
print(returns.head(), "\n")
print(returns.describe().round(3), "\n")

# ------------------------------------------- Step 2: conditional-mean filter
# Lowest VAR order whose residuals pass Ljung-Box at lags 4, 8, 12 (paper, Section 8.1)
p, resid, lb_path = tb.select_var_order(returns, max_p=12)
print(f"Selected VAR order: p = {p}")
print(lb_path.round(3), "\n")
save_table(tb.arch_diagnostics(resid), "table_arch_diagnostics")

fig = tb.plot_tensor_series(resid, dims=(2, 2), labels=["Japanese yen", "Australian dollar",
                                                        "Swiss franc", "Canadian dollar"],
                            ylabel="Residual return (%)")
tb.savefig(fig, os.path.join(OUT, "fig_returns"), formats=("png",))

# ------------------------------------------------ Step 3: estimate T-BEKK(1,1)
model = tb.TensorBEKK(resid, dims=(2, 2),
                      mode_names=["Currency group", "Position"],
                      mode_labels=[["Funding", "Commodity"], ["Pos.1", "Pos.2"]])
res = model.fit()                                   # Gaussian QMLE under rho(A(x)A+B(x)B) < 1

# ------------------------------------------------------------ Step 4: tables
save_table(res.summary(), "table_summary")               # full parameter table
save_table(res.matrices_table(), "table_matrices")       # Table 2 of the paper
save_table(res.portmanteau([6, 8, 10, 12]), "table_portmanteau")   # Table 3
save_table(res.spillover_tests(modes=[1, 2]), "table_spillover")    # Table 4 (+ mode 2)
si = res.spillover_intensity()
print(si.round(5), "\n")
si.round(5).to_csv(os.path.join(OUT, "table_intensity.csv"))

# ----------------------------------------------------------- Step 5: figures
figs = {
    "fig_volatility": res.plot_volatility(),
    "fig_correlations": res.plot_correlations(),
    "fig_coefficients": res.plot_coefficients(),
    "fig_mode_covariances": res.plot_mode_covariances(),
    "fig_residual_acf": res.plot_residual_acf(nlags=20),
    "fig_diagnostics": res.plot_diagnostics(),
    "fig_spillover": res.plot_spillover(),
    "fig_corr_heatmap": res.plot_covariance_heatmap(date="2008-10-24"),
}
for name, f in figs.items():
    tb.savefig(f, os.path.join(OUT, name), formats=("png",))

# ------------------------------------------------- Step 6: forecasts & extras
H_next = res.forecast(horizon=4)                    # E_T(H_{T+j}), j = 1..4
print("One-step-ahead conditional covariance H_{T+1}:\n", H_next[0].round(3), "\n")
print("Spectral radius rho(A(x)A + B(x)B):", round(res.spectral_radius, 5))
print("Log-likelihood:", round(res.llf, 3), " AIC:", round(res.aic, 3), " BIC:", round(res.bic, 3))

# Benchmark: the unrestricted vector BEKK(1,1) (m = 1, 42 parameters) and an LR comparison
full = tb.TensorBEKK(resid[["JPY", "AUD", "CHF", "CAD"]], dims=(4,)).fit()
lr = 2 * (full.llf - res.llf)
print(f"Full BEKK llf = {full.llf:.3f} (p = {full.nparams}); T-BEKK llf = {res.llf:.3f} (p = {res.nparams})")
print(f"Quasi-LR statistic for the Kronecker restriction = {lr:.3f} on {full.nparams - res.nparams} d.f.")
print(f"AIC: T-BEKK {res.aic:.2f} vs full BEKK {full.aic:.2f};  BIC: T-BEKK {res.bic:.2f} vs full BEKK {full.bic:.2f}")
