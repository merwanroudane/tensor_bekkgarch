# Changelog

## 1.0.0 (2026-12-02)

First release.

- `TensorBEKK`: T-BEKK(1,1) Gaussian QMLE under the Kronecker normalisation of Assumption 2.4 and the
  stationarity constraint (2.7); analytic score; sandwich covariance (Theorem 3.6, Corollary 3.7).
- Mode-specific restricted score (LM) tests for ARCH, GARCH and joint spillovers (eq. 4.3, Theorem 4.1).
- Spillover intensities with delta-method confidence intervals (eqs. 4.1, 4.4, Theorem 4.2).
- Portmanteau test on quadratic-form residuals with the parameter-estimation correction (Theorem 5.1).
- Mode-specific conditional covariances (Proposition 2.2), forecasts, standardised residuals.
- `TensorFactorBEKK`: modewise PCA, orientation by reference matrices, second-step QMLE (Section 6),
  covariance reconstruction with nonlinear-shrinkage idiosyncratic covariance, eigenvalue-ratio ranks.
- Monte Carlo designs of Section 7 (Table 1, Figures 1-2).
- Rolling long-only minimum-variance backtest (Section 8.2) with scalar BEKK, RiskMetrics, sample
  covariance and equal-weight benchmarks.
- Journal tables (text / LaTeX / Markdown / HTML), Parula-coloured figures.
- Shipped real dataset: weekly FRED exchange rates 2001-2026; download helpers for the paper's CME
  futures and the Fama-French international tensor.
