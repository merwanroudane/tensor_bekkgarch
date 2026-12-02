"""Exact replication of Application 1 (Tables 2-4) with the paper's own data source:
CME currency futures 6J, 6S, 6A, 6C from Yahoo Finance (needs `pip install yfinance`).

Paper (Gong & Jiang, 2026): 1,340 weekly returns, 2001-01-01 .. 2026-09-04, VAR(5)
mean filter, 1,335 residuals from 2001-02-09, T-BEKK(1,1) with 19 parameters.

Author: Dr Merwan Roudane <merwanroudane920@gmail.com>
"""
import numpy as np

import tensor_bekkgarch as tb

px = tb.datasets.load_currency_futures()                       # weekly (Friday) closes
r = (100 * np.log(px).diff()).loc["2001-01-01":"2026-09-04"].dropna()
print("weekly returns:", r.shape)                               # (1340, 4)
resid = tb.var_filter(r, 5)[["JPY", "AUD", "CHF", "CAD"]]       # vec of [[JPY, CHF], [AUD, CAD]]
print("VAR(5) residuals:", resid.shape, resid.index[0].date())   # (1335, 4) 2001-02-09

res = tb.TensorBEKK(resid, dims=(2, 2), mode_names=["Currency group", "Position"],
                    mode_labels=[["Funding", "Commodity"], ["Pos.1", "Pos.2"]]).fit()
print(res.matrices_table())                  # compare with Table 2
print(res.portmanteau([6, 8, 10, 12]))       # compare with Table 3
print(res.spillover_tests(modes=[1]))        # compare with Table 4
print(res.spillover_intensity(1))            # paper: 0.02932 and 0.00012
print("rho =", round(res.spectral_radius, 5))
