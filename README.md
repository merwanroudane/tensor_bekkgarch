<p align="center">
  <img src="https://raw.githubusercontent.com/merwanroudane/tensor_bekkgarch/main/docs/assets/banner.svg" alt="tensor_bekkgarch: Tensor-BEKK conditional covariance models in Python" width="100%">
</p>

<p align="center">
  <a href="https://merwanroudane.github.io/tensor_bekkgarch/"><b>📖 Documentation website: https://merwanroudane.github.io/tensor_bekkgarch/</b></a><br>
  <a href="https://pypi.org/project/tensor-bekkgarch/1.0.0/"><b>📦 PyPI: https://pypi.org/project/tensor-bekkgarch/1.0.0/</b></a>
</p>

# tensor_bekkgarch

[![PyPI](https://img.shields.io/pypi/v/tensor-bekkgarch.svg)](https://pypi.org/project/tensor-bekkgarch/)
[![Python](https://img.shields.io/pypi/pyversions/tensor-bekkgarch.svg)](https://pypi.org/project/tensor-bekkgarch/)
[![tests](https://github.com/merwanroudane/tensor_bekkgarch/actions/workflows/tests.yml/badge.svg)](https://github.com/merwanroudane/tensor_bekkgarch/actions)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Docs](https://img.shields.io/badge/docs-merwanroudane.github.io%2Ftensor__bekkgarch-4f46e5)](https://merwanroudane.github.io/tensor_bekkgarch/)
[![arXiv](https://img.shields.io/badge/arXiv-2609.18157-b31b1b.svg)](https://doi.org/10.48550/arXiv.2609.18157)

**tensor_bekkgarch** is a Python implementation of the **Tensor-BEKK (T-BEKK)** and
**Tensor-Factor-BEKK (TF-BEKK)** models of Gong, H. and Jiang, F. (2026), *Tensor-BEKK:
Conditional Covariance Modeling and Inference for Tensor-Valued Time Series*, arXiv:2609.18157
(<https://doi.org/10.48550/arXiv.2609.18157>).

It estimates time-varying covariance matrices for data that come as a **matrix or a tensor at
every date**. Examples: returns indexed by *region × sector*, *currency group × position*, or
*country × size × value*. It also tests the volatility spillovers **along each dimension
(mode)** of the array.

## 🔗 Links

| | |
|---|---|
| 📦 **PyPI (install)** | **https://pypi.org/project/tensor-bekkgarch/1.0.0/** · `pip install tensor-bekkgarch` |
| 📖 **Documentation website (GitHub Pages)** | **https://merwanroudane.github.io/tensor_bekkgarch/** |
| 💻 **Source code (GitHub)** | https://github.com/merwanroudane/tensor_bekkgarch |
| 📄 **Paper** | Gong & Jiang (2026), arXiv:2609.18157, https://doi.org/10.48550/arXiv.2609.18157 |
| 🧑‍💻 **Author** | **Dr Merwan Roudane** · merwanroudane920@gmail.com · https://github.com/merwanroudane |

---

## Table of contents

1. [What this package does](#1-what-this-package-does)
2. [Start from absolutely nothing (no Python experience needed)](#2-start-from-absolutely-nothing)
3. [Installation](#3-installation)
4. [Python in ten minutes for econometricians](#4-python-in-ten-minutes-for-econometricians)
5. [How your data must be arranged (the most important section)](#5-how-your-data-must-be-arranged)
6. [Your first analysis in 60 seconds](#6-your-first-analysis-in-60-seconds)
7. [Complete example with real data: the currency matrix](#7-complete-example-with-real-data-the-currency-matrix)
8. [Second real example: an order-3 equity tensor, TF-BEKK and portfolios](#8-second-real-example-an-order-3-equity-tensor-tf-bekk-and-portfolios)
9. [Reproducing the paper exactly](#9-reproducing-the-paper-exactly)
10. [Monte Carlo experiments](#10-monte-carlo-experiments)
11. [Full syntax reference](#11-full-syntax-reference)
12. [Interpreting the output, line by line](#12-interpreting-the-output-line-by-line)
13. [Using your own Excel or CSV file](#13-using-your-own-excel-or-csv-file)
14. [Exporting tables and figures to your paper](#14-exporting-tables-and-figures-to-your-paper)
15. [The method and the step → equation map](#15-the-method-and-the-step--equation-map)
16. [Practical guidance, pitfalls and troubleshooting](#16-practical-guidance-pitfalls-and-troubleshooting)
17. [What the package adds beyond the paper](#17-what-the-package-adds-beyond-the-paper)
18. [Limitations](#18-limitations)
19. [References](#19-references)
20. [Citation](#20-citation)
21. [Author and licence](#21-author-and-licence)

---

## 1. What this package does

Suppose that every week you observe a **2 × 2 matrix** of currency returns, rows = *currency
group* (funding vs commodity currencies) and columns = *position within the group*. Or every day
you observe a **4 × 2 × 3 array** of equity returns, *region × size × value*. A standard
multivariate GARCH model stacks the array into one long vector and ignores its structure. The
unrestricted BEKK model then needs $O(d^2)$ parameters, so it cannot say anything about the
*regions* or *size groups* as such.

**T-BEKK keeps the array structure.** It is the BEKK(1,1) covariance recursion for
$x_t=\mathrm{vec}(\mathcal X_t)$:

$$H_t=\Omega + A\,x_{t-1}x_{t-1}^\top A^\top + B\,H_{t-1}B^\top ,$$

with **Kronecker-structured** coefficient matrices
$\Omega=\Omega_m\otimes\cdots\otimes\Omega_1$, $A=A_m\otimes\cdots\otimes A_1$,
$B=B_m\otimes\cdots\otimes B_1$. Each small matrix $A_k$ (ARCH) and $B_k$ (GARCH) describes how
shocks and volatility are transmitted **along one mode** (dimension) of the tensor.

What you get:

| Feature | Paper reference | Function |
|---|---|---|
| Gaussian QMLE with the identification normalisation and the stationarity constraint | Eq. (3.1), Assumption 2.4, Eq. (2.7) | `TensorBEKK(...).fit()`, `tbekk()` |
| Robust (sandwich) standard errors, z-tests, confidence intervals | Theorem 3.6, Eqs. (3.3)-(3.4) | `res.summary()`, `res.bse`, `res.conf_int()` |
| Mode-specific **spillover score (LM) tests**: ARCH, GARCH, joint | Eq. (4.3), Theorem 4.1 | `res.spillover_test()`, `res.spillover_tests()` |
| **Spillover intensities** with delta-method confidence intervals | Eqs. (4.1), (4.4), Theorem 4.2 | `res.spillover_intensity()` |
| **Portmanteau test** on quadratic-form residuals, corrected for estimation | Eqs. (5.1)-(5.4), Theorem 5.1 | `res.portmanteau()` |
| Mode-specific conditional covariances | Eq. (2.5), Proposition 2.2 | `res.mode_covariances()` |
| **TF-BEKK** for large tensors: modewise PCA + latent T-BEKK | Section 6, Eqs. (6.6)-(6.12) | `TensorFactorBEKK`, `tfbekk()` |
| Monte Carlo designs of the paper | Section 7, Table 1, Figures 1-2 | `mc_qmle`, `mc_spillover`, `mc_portmanteau` |
| Minimum-variance portfolio backtest | Section 8.2, Table 5, Figure 4 | `rolling_gmv_backtest`, `performance_table` |
| Benchmarks: full BEKK, scalar BEKK, RiskMetrics, sample covariance | Section 8.2 | `TensorBEKK(dims=(d,))`, `scalar_bekk`, `riskmetrics` |
| Mean pre-filter: VAR(p) chosen by Ljung–Box | Section 8.1 | `select_var_order`, `arch_diagnostics` |
| Journal tables (text, LaTeX, Markdown, HTML, Excel) and figures (MATLAB Parula colours) | — | `.summary()`, `.to_latex()`, `.plot_*()` |
| A **real dataset shipped inside the package** (weekly FX, 2001–2026) | Application 1 | `tb.datasets.fx_matrix_returns()` |

---

## 2. Start from absolutely nothing

*Never used Python? Do these steps once. It takes about fifteen minutes.*

### Step 1: install Python (via Anaconda)

1. Go to **https://www.anaconda.com/download** and download the installer for your system
   (Windows, macOS or Linux).
2. Run the installer and accept the defaults.
   *Anaconda contains Python plus Jupyter Notebook and Spyder, two convenient programs to
   write code.*

> Alternative: plain Python from https://www.python.org/downloads/. On the **first screen** of
> the installer tick **"Add python.exe to PATH"**. Without it the commands below will not be found.

### Step 2: open a terminal (the window where you type commands)

- **Windows:** press the `Windows` key, type **Anaconda Prompt**, press `Enter`.
  (If you installed plain Python, type `cmd` instead.)
- **macOS:** press `Cmd + Space`, type **Terminal**, press `Enter`.

Type the following and press `Enter`:

```bash
python --version
```

You should see something like `Python 3.11.5`. Any version from 3.9 upwards works.

### Step 3: install this package

In the same window type:

```bash
pip install tensor-bekkgarch
```

The package page on PyPI is https://pypi.org/project/tensor-bekkgarch/1.0.0/.
`pip` downloads the package and everything it needs (numpy, scipy, pandas, matplotlib).

### Step 4: check it works

Type `python` and press `Enter`. The prompt changes to `>>>`. Now type:

```python
import tensor_bekkgarch as tb
print(tb.__version__)
```

You should see `1.0.0`. Type `exit()` to leave Python.

### Step 5: choose where you will write your code

| Tool | Best for | How to open it |
|---|---|---|
| **Jupyter Notebook** | working step by step; tables and figures appear under each cell | type `jupyter notebook` in the Anaconda Prompt; a browser opens; click *New → Python 3* |
| **Spyder** | a window like RStudio, MATLAB or EViews | type `spyder` in the Anaconda Prompt, or open it from *Anaconda Navigator* |
| **A `.py` script** | reproducible, replicable code | write the code in any text editor, save it as `analysis.py`, then run `python analysis.py` in the terminal, from the folder that contains the file |

**Recommendation for beginners: Jupyter Notebook.** Write a few lines in a cell, press
`Shift + Enter` to run them, and look at the result before you continue.

> To run a script from its folder in the terminal: `cd C:\Users\you\Documents\myproject`
> then `python analysis.py`.

---

## 3. Installation

```bash
pip install tensor-bekkgarch                 # core package
pip install "tensor-bekkgarch[all]"          # + plotly (3-D figures), yfinance (paper data), joblib (parallel Monte Carlo)
```

Latest development version from GitHub:

```bash
pip install git+https://github.com/merwanroudane/tensor_bekkgarch.git
```

Upgrade to a newer release later:

```bash
pip install --upgrade tensor-bekkgarch
```

Requirements: Python ≥ 3.9, numpy, scipy, pandas, matplotlib (installed automatically).

---

## 4. Python in ten minutes for econometricians

You need only a handful of ideas to use this package. Read this once.

```python
# 1. Comments start with '#'. Python ignores them.

# 2. 'import' loads a package and gives it a short nickname.
import numpy as np                  # numerical arrays (like MATLAB matrices)
import pandas as pd                 # data tables (like a Stata/EViews dataset)
import tensor_bekkgarch as tb       # this package; every function is then tb.something

# 3. A variable stores anything: a number, a text, a table, a fitted model.
T = 1000
name = "currency matrix"

# 4. A list is written with square brackets, a tuple with round brackets.
lags = [6, 8, 10, 12]               # list
dims = (2, 2)                       # tuple: here, the size of each mode of the tensor

# 5. Functions are called with parentheses; options are given as name=value.
X = tb.simulate_tbekk(tb.TBEKKParams.paper_design(), T=500, seed=1)

# 6. Objects have 'methods' (functions attached to them) called with a dot.
res = tb.TensorBEKK(X, dims=(2, 2)).fit()     # create a model, then fit it
print(res.summary())                           # 'summary' is a method of the results

# 7. 'print(...)' displays something. In Jupyter, the last line of a cell is shown automatically.
print(res.llf)                      # log-likelihood
print(res.theta)                    # estimated parameters (a pandas Series)
print(res.theta["A1(2,1)"])         # one parameter by name

# 8. pandas DataFrames: tables with named columns and a date index.
df = tb.datasets.fx_matrix_returns()  # a DataFrame
print(df.head())                    # first 5 rows
print(df.columns)                   # column names
print(df["JPY"].mean())             # one column
sub = df.loc["2010-01-01":"2019-12-31"]   # select a date range
```

Three rules that prevent most beginner errors:

1. **Indentation matters**: do not put spaces at the start of a line unless you are inside a block.
2. **Python counts from 0**: the first element of a list is `x[0]`. The package's printed
   labels (`A1(2,1)`, mode 1, mode 2...) follow the **paper's** 1-based numbering.
3. **Windows paths**: write `"C:/Users/you/data.xlsx"` (forward slashes) or `r"C:\Users\you\data.xlsx"`.

---

## 5. How your data must be arranged

This is the single most important section. T-BEKK models
$x_t=\mathrm{vec}(\mathcal X_t)$, and **vec stacks the columns** of the matrix: the index of
**mode 1 (rows) moves fastest**, then mode 2 (columns), then mode 3, and so on.

### A matrix (order-2 tensor)

The currency matrix of the paper is

|                         | position 1 | position 2 |
|---|---|---|
| **funding currencies**  | JPY | CHF |
| **commodity currencies**| AUD | CAD |

Mode 1 = rows (currency group), mode 2 = columns (position). Column-stacking gives

$$x_t=\mathrm{vec}(\mathcal X_t)=(\text{JPY},\ \text{AUD},\ \text{CHF},\ \text{CAD})^\top .$$

So your data table must have **one row per date** and its **columns in exactly this order**:

```text
date        JPY    AUD    CHF    CAD
2001-02-09  ...    ...    ...    ...
```

and you pass `dims=(2, 2)` (rows, columns).

### An order-3 tensor

For a region (4) × size (2) × value (3) tensor, the column order is: all regions for
(Small, Growth), then all regions for (Big, Growth), then all regions for (Small, Neutral), and so on.
The region index moves fastest and the value index slowest. Use `dims=(4, 2, 3)`.

### Let the package order the columns for you

If you are not sure, put your data in a 3-D (or 4-D...) numpy array of shape
`(T, d1, d2, ...)` and pass it directly. The package vectorises it correctly:

```python
import numpy as np
import tensor_bekkgarch as tb

# Y has shape (T, 2, 2): Y[t] is the 2 x 2 matrix observed at date t
Y = np.stack([[[df["JPY"][t], df["CHF"][t]],
               [df["AUD"][t], df["CAD"][t]]] for t in range(len(df))])
model = tb.TensorBEKK(Y)                     # dims (2, 2) are read from the shape
```

Or reorder the columns of a DataFrame with the helper below. `names[i][j]` is the series at row i, column j:

```python
names = [["JPY", "CHF"],
         ["AUD", "CAD"]]
order = [names[i][j] for j in range(2) for i in range(2)]   # column-stacking: rows fastest
X = df[order]                                               # -> JPY, AUD, CHF, CAD
```

### Other requirements

- **Centred data**: the model is for $E(\mathcal X_t\mid\mathcal F_{t-1})=0$. Either pass
  residuals of a mean model (Section 7, Step 2) or use `demean=True`.
- **No missing values**: run `df = df.dropna()` first.
- **Scale**: percentage returns (e.g. `100 * log-difference`) work best numerically.
- **Sample size**: at least 3 × (number of parameters) observations. In practice T ≥ 500 for a
  2 × 2 matrix (19 parameters).

---

## 6. Your first analysis in 60 seconds

Copy this into a Jupyter cell (or `examples/00_quickstart.py`) and run it:

```python
"""Your first T-BEKK analysis in 60 seconds (simulated 2 x 2 matrix series).

Author: Dr Merwan Roudane <merwanroudane920@gmail.com>
"""
import tensor_bekkgarch as tb

# 1. simulate 1,000 observations of a 2 x 2 matrix-valued series from the paper's design (7.1)
true = tb.TBEKKParams.paper_design()
X = tb.simulate_tbekk(true, T=1000, seed=42)        # array of shape (1000, 4): x_t = vec(X_t)

# 2. estimate the T-BEKK(1,1) model
res = tb.tbekk(X, dims=(2, 2))

# 3. look at the results
print(res.matrices_table())                          # estimates (standard errors), like Table 2
print(res.portmanteau([4, 8]))                       # model check (Section 5)
print(res.spillover_tests(modes=[2]))                # spillover tests for mode 2 (Section 4)
```

Output (real, copied from a run):

```text
=========================================================================
     QMLEs and estimated standard errors (cf. Gong & Jiang, Table 2)
=========================================================================
Component            (1,1)           (2,1)           (1,2)          (2,2)
-------------------------------------------------------------------------
C1           0.712 (0.066)   0.582 (0.050)               0  0.405 (0.046)
A1           0.398 (0.047)   0.198 (0.040)  -0.110 (0.043)  0.377 (0.046)
B1           0.548 (0.136)  -0.099 (0.095)   0.085 (0.083)  0.452 (0.071)
C2                       1   0.413 (0.047)               0  0.803 (0.044)
A2                       1  -0.370 (0.062)   0.369 (0.081)  0.819 (0.086)
B2                       1   0.384 (0.113)  -0.335 (0.108)  0.831 (0.127)
=========================================================================
Values in parentheses are sandwich SEs. Unit entries are imposed by normalisation,
and the zero entries in C_k arise from their Cholesky forms.
========================
Portmanteau diagnostic tests (Gong & Jiang, Section 5)
========================
Lag h      h = 4   h = 8
------------------------
Q_T(h)     2.056  10.649
p-value    0.725   0.222
========================
Q_T(h) = T rho_h' Psi_h^-1 rho_h on u_t = x_t' H_t^-1 x_t - d; chi2(h) under H0 (Thm 5.1).
=================================================================
   Mode-specific spillover score tests (Gong & Jiang, eq. 4.3)
=================================================================
Null hypothesis                       df  Statistic  p-value     
-----------------------------------------------------------------
H^A_0,2: off(A_2) = 0                  2     39.107    0.000  ***
H^B_0,2: off(B_2) = 0                  2      8.345    0.015   **
H^dyn_0,2: off(A_2) = off(B_2) = 0     4     45.116    0.000  ***
=================================================================
LM statistic evaluated at the restricted QMLE with sandwich V = J^-1 I J^-1;
asymptotically chi2(df) under H0 (Theorem 4.1). *** p<0.01, ** p<0.05, * p<0.10.
```

The true values in the simulation are `A1 = [[0.4, -0.1], [0.2, 0.4]]`,
`B1 = [[0.5, 0.2], [-0.15, 0.6]]`, etc. (Section 7.1 of the paper). The estimates lie within about two
standard errors of them. The portmanteau test does not reject the correctly specified model. The mode-2
spillover tests reject, because the simulated $A_2$ and $B_2$ do have off-diagonal entries.

---

## 7. Complete example with real data: the currency matrix

This reproduces **Application 1** of the paper with data **shipped inside the package**:
weekly FRED spot exchange rates (public domain) for the Japanese yen, Swiss franc, Australian
dollar and Canadian dollar, 2001-01-05 to 2026-09-04. That is **1,340 weekly returns, the same span
and count as the paper**. The paper used CME futures from Yahoo Finance; the exact
futures replication is in [Section 9](#9-reproducing-the-paper-exactly).

The full script is [`examples/01_currency_matrix.py`](examples/01_currency_matrix.py). Here it is
step by step, with its real output.

### Step 1: load the data

```python
import tensor_bekkgarch as tb

returns = tb.datasets.fx_matrix_returns()   # weekly log returns in %, columns JPY, AUD, CHF, CAD (vec order)
print(returns.head())
print(returns.describe().round(3))
```

```text
                  JPY       AUD       CHF       CAD
week_ending
2001-01-05  -1.590628  2.697112  1.098435 -0.053396
2001-01-12  -1.345128 -2.751083 -1.283471  0.240359
2001-01-19   0.446482  0.233666 -0.626403 -1.248374
2001-01-26   0.058599 -2.508766 -1.506837  0.589004
2001-02-02   1.303708  1.625161  0.951247  0.886759

            JPY       AUD       CHF       CAD
count  1340.000  1340.000  1340.000  1340.000
mean     -0.023     0.019     0.052     0.006
std       1.353     1.665     1.415     1.155
min      -5.906   -17.113   -11.725    -9.560
25%      -0.866    -0.852    -0.780    -0.618
50%      -0.057     0.128     0.010     0.028
75%       0.735     1.016     0.862     0.700
max       9.030     6.423    17.892     4.637

```

To see the raw prices and their documentation:

```python
prices = tb.datasets.load_fx_weekly()
print(tb.datasets.FX_DESCR)
```

### Step 2: remove the conditional mean (VAR filter) and check for ARCH effects

The paper fits a VAR(p) and picks **the lowest p for which every residual series passes the
Ljung–Box test at lags 4, 8 and 12** (5% level):

```python
p, resid, path = tb.select_var_order(returns, max_p=12)
print("Selected VAR order:", p)
print(path.round(3))                        # minimum Ljung-Box p-value for each p
print(tb.arch_diagnostics(resid))          # Ljung-Box on residuals (Q) and squared residuals (Q2)
```

```text
Selected VAR order: p = 6
   min LB p-value
p
0           0.002
1           0.002
2           0.006
3           0.005
4           0.012
5           0.015
6           0.265

=====================================================================================================
                     Ljung-Box tests on residuals (Q) and squared residuals (Q2)
=====================================================================================================
Series     Q(4)   p(4)    Q(8)   p(8)   Q(12)  p(12)    Q2(4)  p2(4)    Q2(8)  p2(8)   Q2(12)  p2(12)
-----------------------------------------------------------------------------------------------------
JPY       0.010  1.000  10.004  0.265  11.279  0.505   88.823  0.000  109.234  0.000  122.636   0.000
AUD       0.045  1.000   4.124  0.846   8.699  0.728  196.432  0.000  224.400  0.000  245.059   0.000
CHF       0.140  0.998   3.649  0.887   7.958  0.788    5.975  0.201   10.008  0.264   10.827   0.544
CAD       0.100  0.999   7.735  0.460  13.984  0.302  241.844  0.000  313.613  0.000  396.428   0.000
=====================================================================================================
```

The residuals show no remaining serial correlation (large `p` values). The **squared** residuals
are strongly autocorrelated for JPY, AUD and CAD (`p2 = 0.000`), which is the volatility
clustering a conditional covariance model is meant to capture. (With the futures data the paper
selects p = 5. With these spot rates the rule selects p = 6.)

Plot the filtered returns laid out like the matrix (Figure 3 of the paper):

```python
fig = tb.plot_tensor_series(resid, dims=(2, 2),
                            labels=["Japanese yen", "Australian dollar", "Swiss franc", "Canadian dollar"],
                            ylabel="Residual return (%)")
fig.savefig("returns.png", dpi=300)
```

![Filtered weekly returns](docs/assets/fx/fig_returns.png)

### Step 3: estimate the T-BEKK(1,1) model

```python
model = tb.TensorBEKK(resid, dims=(2, 2),
                      mode_names=["Currency group", "Position"],
                      mode_labels=[["Funding", "Commodity"], ["Pos.1", "Pos.2"]])
res = model.fit()
```

`mode_names` and `mode_labels` are optional. They only make tables and figures readable.
`fit()` maximises the Gaussian quasi-likelihood under the stationarity constraint
$\rho(A\otimes A+B\otimes B)<1$. It takes about 10–20 seconds.

### Step 4: the parameter table

```python
print(res.summary())
```

```text
=================================================================================
                        Tensor-BEKK Gaussian QMLE results
=================================================================================
Model           : T-BEKK(1,1), m = 2    AIC                : 16430.962
Tensor dims     : 2 x 2                 BIC                : 16529.685
Observations    : 1334                  rho(A(x)A + B(x)B) : 0.97374
Free parameters : 19                    Vector BEKK params : 42
Log-likelihood  : -8196.481             Optimiser          : L-BFGS-B (converged)
---------------------------------------------------------------------------------
Parameter         Coef.  Std.Err.         z   P>|z|   [0.025   0.975]
---------------------------------------------------------------------------------
  Currency group -- intercept factor C1
C1(1,1)       0.4353***    0.0728    5.9775  0.0000   0.2926   0.5780
C1(2,1)       0.1385***    0.0385    3.6003  0.0003   0.0631   0.2140
C1(2,2)          0.1007    0.1003    1.0033  0.3157  -0.0960   0.2973
  Currency group -- ARCH factor A1
A1(1,1)       0.3682***    0.0555    6.6346  0.0000   0.2594   0.4769
A1(2,1)       -0.0535**    0.0223   -2.3931  0.0167  -0.0973  -0.0097
A1(1,2)          0.0318    0.0369    0.8619  0.3887  -0.0406   0.1042
A1(2,2)       0.2377***    0.0357    6.6531  0.0000   0.1677   0.3077
  Currency group -- GARCH factor B1
B1(1,1)       0.8902***    0.0261   34.1230  0.0000   0.8391   0.9414
B1(2,1)       0.0244***    0.0078    3.1137  0.0018   0.0090   0.0398
B1(1,2)      -0.0380***    0.0125   -3.0420  0.0023  -0.0625  -0.0135
B1(2,2)       0.9495***    0.0084  112.9136  0.0000   0.9331   0.9660
  Position -- intercept factor C2
C2(2,1)       0.6807***    0.0517   13.1670  0.0000   0.5794   0.7820
C2(2,2)       0.5965***    0.0748    7.9722  0.0000   0.4498   0.7431
  Position -- ARCH factor A2
A2(2,1)          0.0708    0.0870    0.8143  0.4155  -0.0996   0.2413
A2(1,2)      -0.3224***    0.0774   -4.1651  0.0000  -0.4740  -0.1707
A2(2,2)       0.8959***    0.2188    4.0940  0.0000   0.4670   1.3248
  Position -- GARCH factor B2
B2(2,1)      -0.0247***    0.0087   -2.8407  0.0045  -0.0418  -0.0077
B2(1,2)        0.0390**    0.0195    1.9998  0.0455   0.0008   0.0771
B2(2,2)       1.0295***    0.0234   43.9747  0.0000   0.9836   1.0754
=================================================================================
Sandwich standard errors from V = J^-1 I J^-1 (Theorem 3.6, eqs. 3.3-3.4).
Normalisation (Assumption 2.4): (C_k)11 = (A_k)11 = (B_k)11 = 1 for k >= 2; Omega_k = C_k C_k'.
*** p<0.01, ** p<0.05, * p<0.10.
```

The same estimates in the matrix layout of **Table 2** of the paper:

```python
print(res.matrices_table())
```

```text
=========================================================================
     QMLEs and estimated standard errors (cf. Gong & Jiang, Table 2)
=========================================================================
Component            (1,1)           (2,1)           (1,2)          (2,2)
-------------------------------------------------------------------------
C1           0.435 (0.073)   0.139 (0.038)               0  0.101 (0.100)
A1           0.368 (0.055)  -0.053 (0.022)   0.032 (0.037)  0.238 (0.036)
B1           0.890 (0.026)   0.024 (0.008)  -0.038 (0.012)  0.950 (0.008)
C2                       1   0.681 (0.052)               0  0.596 (0.075)
A2                       1   0.071 (0.087)  -0.322 (0.077)  0.896 (0.219)
B2                       1  -0.025 (0.009)   0.039 (0.019)  1.029 (0.023)
=========================================================================
Values in parentheses are sandwich SEs. Unit entries are imposed by normalisation,
and the zero entries in C_k arise from their Cholesky forms.
```

### Step 5: is the model adequate? The portmanteau test (Table 3)

```python
print(res.portmanteau([6, 8, 10, 12]))
```

```text
=========================================
Portmanteau diagnostic tests (Gong & Jiang, Section 5)
=========================================
Lag h       h = 6   h = 8  h = 10  h = 12
-----------------------------------------
Q_T(h)     12.733  13.028  13.824  16.507
p-value     0.047   0.111   0.181   0.169
=========================================
Q_T(h) = T rho_h' Psi_h^-1 rho_h on u_t = x_t' H_t^-1 x_t - d; chi2(h) under H0 (Thm 5.1).
```

### Step 6: volatility spillovers along each mode (Table 4)

```python
print(res.spillover_tests(modes=[1, 2]))       # LM tests of H0: off(A_k)=0, off(B_k)=0, both
print(res.spillover_intensity())               # share of off-diagonal mass, with 95% CI
```

```text
==============================================================
 Mode-specific spillover score tests (Gong & Jiang, eq. 4.3)
==============================================================
Null hypothesis                       df  Statistic  p-value  
--------------------------------------------------------------
H^A_0,1: off(A_1) = 0                  2      0.721    0.697  
H^B_0,1: off(B_1) = 0                  2      1.199    0.549  
H^dyn_0,1: off(A_1) = off(B_1) = 0     4      0.461    0.977  
H^A_0,2: off(A_2) = 0                  2      1.620    0.445  
H^B_0,2: off(B_2) = 0                  2      1.264    0.532  
H^dyn_0,2: off(A_2) = off(B_2) = 0     4      3.398    0.493  
==============================================================
LM statistic evaluated at the restricted QMLE with sandwich V = J^-1 I J^-1;
asymptotically chi2(df) under H0 (Theorem 4.1). *** p<0.01, ** p<0.05, * p<0.10.
```

```text
        mode factor  intensity  std err  ci low  ci high
pi^A_1     1      A    0.01977  0.01967     0.0  0.05833
pi^B_1     1      B    0.00120  0.00072     0.0  0.00261
pi^A_2     2      A    0.05699  0.04014     0.0  0.13565
pi^B_2     2      B    0.00103  0.00091     0.0  0.00282
```

### Step 7: figures

```python
res.plot_volatility()          # conditional standard deviations, laid out like the matrix
res.plot_correlations()        # all conditional correlations
res.plot_coefficients()        # heatmaps of Omega_k, A_k, B_k (Parula colours, stars)
res.plot_mode_covariances()    # Sigma_{k,t}: mode-specific conditional variances (Prop. 2.2)
res.plot_residual_acf()        # ACF of the quadratic residuals with Theorem 5.1 bands
res.plot_diagnostics()         # 4-panel residual diagnostics
res.plot_spillover()           # spillover intensities with CIs
res.plot_covariance_heatmap(date="2008-10-24")   # correlation matrix on one date
```

![Conditional volatility](docs/assets/fx/fig_volatility.png)

![Mode-specific factors](docs/assets/fx/fig_coefficients.png)

![Conditional correlations](docs/assets/fx/fig_correlations.png)

![Mode-specific conditional covariances](docs/assets/fx/fig_mode_covariances.png)

![Residual ACF](docs/assets/fx/fig_residual_acf.png)

![Diagnostics](docs/assets/fx/fig_diagnostics.png)

![Spillover intensities](docs/assets/fx/fig_spillover.png)

![Correlation heatmap](docs/assets/fx/fig_corr_heatmap.png)

Every `plot_*` method returns a matplotlib `Figure`. Save it with
`fig.savefig("name.pdf")` (vector, for journals) or `fig.savefig("name.png", dpi=300)`.

### Step 8: forecasts, information criteria and the full-BEKK benchmark

```python
H_next = res.forecast(horizon=4)      # E_T(H_{T+j}), j = 1..4, array (4, 4, 4)
print(H_next[0].round(3))
print(res.spectral_radius, res.llf, res.aic, res.bic)

full = tb.TensorBEKK(resid[["JPY", "AUD", "CHF", "CAD"]], dims=(4,)).fit()   # unrestricted BEKK, 42 parameters
print("quasi-LR =", 2 * (full.llf - res.llf))
```

```text
One-step-ahead conditional covariance H_{T+1}:
 [[2.363 0.432 0.785 0.435]
 [0.432 1.31  0.45  0.667]
 [0.785 0.45  1.146 0.435]
 [0.435 0.667 0.435 0.74 ]]

Spectral radius rho(A(x)A + B(x)B): 0.97374
Log-likelihood: -8196.481  AIC: 16430.962  BIC: 16529.685
Full BEKK llf = -8053.536 (p = 42); T-BEKK llf = -8196.481 (p = 19)
Quasi-LR statistic for the Kronecker restriction = 285.890 on 23 d.f.
AIC: T-BEKK 16430.96 vs full BEKK 16191.07;  BIC: T-BEKK 16529.69 vs full BEKK 16409.30
```

On these spot-rate data the unrestricted 42-parameter BEKK attains a clearly higher likelihood and
better information criteria than the 19-parameter T-BEKK. The Kronecker restriction is therefore
statistically costly on this small system. Its value is parsimony and interpretability, and it
matters most as $d$ grows (the full BEKK has $O(d^2)$ parameters and is infeasible for $d=24$ or
$45$). Under non-Gaussian innovations the quasi-LR statistic does not have an exact $\chi^2$ limit,
so read it as descriptive.

---

## 8. Second real example: an order-3 equity tensor, TF-BEKK and portfolios

Script: [`examples/03_tensor_portfolio.py`](examples/03_tensor_portfolio.py). It mirrors
**Application 2** of the paper (Section 8.2) on public data: daily returns of the Fama–French
**2 × 3 Size × Book-to-Market portfolios in four developed regions**, downloaded on demand from the
Kenneth R. French Data Library. Each day is a **4 × 2 × 3 tensor** (region × size × value,
d = 24). There are 1,050 observations, as in the paper.

With d = 24 an unrestricted BEKK has 1,476 parameters and T-BEKK still has 71. **TF-BEKK** first
reduces the tensor to a small latent factor tensor by modewise PCA, then fits a T-BEKK to the factors.

```python
import tensor_bekkgarch as tb

X, labels = tb.datasets.load_french_international(end="2026-10-30")   # downloads once, then cached
X = X.iloc[-1050:]

ranks_auto, ratios = tb.select_ranks(X.values - X.values.mean(0), (4, 2, 3))   # eigenvalue-ratio suggestion
model = tb.TensorFactorBEKK(X, dims=(4, 2, 3), ranks=(2, 1, 2), demean=True, idio="nls",
                            mode_names=["Region", "Size", "Value"], mode_labels=labels)
res = model.fit()
print(res.explained_variance())
print(res.loadings_table())
print(res.summary())                         # the latent T-BEKK (2 x 1 x 2 factor tensor)
Sigma = res.covariance_path()                # (T+1, 24, 24): Sigma_{x,t} = R H_f,t R' + Sigma_e
```

```text
(1050, 24) 2022-10-24 -> 2026-10-30
[['N.America', 'Europe', 'Japan', 'AsiaPac'], ['Small', 'Big'], ['Growth', 'Neutral', 'Value']]

Eigenvalue-ratio ranks: (2, 1, 1)
        d_k  r_k  share
mode
Region    4    2  0.820
Size      2    1  0.922
Value     3    2  0.980

===================================
Estimated oriented loadings R_k = sqrt(d_k) U_k (eq. 6.7)
===================================
Mode / level     factor 1  factor 2
-----------------------------------
  Region (r = 2)
[1] N.America       1.620     0.583
[1] Europe          0.583     0.867
[1] Japan          -1.016     1.472
[1] AsiaPac         0.054     0.861
  Size (r = 1)
[2] Small           0.994
[2] Big             1.006
  Value (r = 2)
[3] Growth          1.584     0.341
[3] Neutral         0.341     0.946
[3] Value          -0.611     1.410
===================================
```

![Scree plot](docs/assets/tensor/fig_scree.png)

![Factor volatilities](docs/assets/tensor/fig_factor_volatility.png)

### Rolling minimum-variance portfolios (Table 5 / Figure 4 design)

The design follows the paper: an 800-day rolling window, re-estimation every 50 days, daily
covariance forecasts, and 250 out-of-sample days. Each day the portfolio is the long-only,
fully invested minimum-variance portfolio for that day's forecast.

```python
models = tb.builtin_forecasters(dims=(4, 2, 3), ranks=(2, 1, 2), idio="nls")   # TF-BEKK, scalar BEKK, RiskMetrics, sample cov.
port = tb.rolling_gmv_backtest(X, models, window=800, refit_every=50, n_test=250)
print(tb.performance_table(port))
tb.plot_cumulative_returns(port)
```

```text
==================================
Constrained portfolio performance over the 250-period out-of-sample window
==================================
Model              AV     SD    IR
----------------------------------
TF-BEKK         14.41  10.50  1.37
Scalar BEKK     12.77   8.83  1.45
RiskMetrics     17.13   8.38  2.04
Sample cov.     12.29   9.36  1.31
Equal weight    12.92  11.05  1.17
==================================
AV: annualised average return (%); SD: annualised volatility (%); IR = AV/SD.
Long-only, fully invested global minimum-variance weights from one-step covariance forecasts.
```

![Cumulative returns](docs/assets/tensor/fig_cumulative.png)

**Read this honestly.** Over this particular 250-day window and on this public tensor, TF-BEKK
does **not** give the lowest out-of-sample volatility; RiskMetrics does. The paper's Chinese
A-share tensor (where TF-BEKK ranks first) is proprietary and cannot be redistributed, so this
example is an illustration of the workflow, not a replication of Table 5. You can plug in any other
forecaster: it is just a Python function `f(train, test) -> (k, d, d)` array of one-step forecasts.

---

## 9. Reproducing the paper exactly

[`examples/02_paper_replication_futures.py`](examples/02_paper_replication_futures.py) downloads
the paper's own data (CME futures 6J, 6S, 6A, 6C from Yahoo Finance) and re-estimates Application 1.
It needs `pip install yfinance`.

```python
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
```

Result compared with Table 2 of the paper (our estimate / paper):

| Entry | this package | Gong & Jiang (2026), Table 2 |
|---|---|---|
| C1(1,1) | 0.250 (0.033) | 0.246 (0.034) |
| A1(1,1) | 0.291 (0.040) | 0.294 (0.041) |
| A1(2,1) | 0.063 (0.018) | 0.062 (0.018) |
| A1(2,2) | 0.233 (0.043) | 0.231 (0.044) |
| B1(1,1) | 0.949 (0.012) | 0.947 (0.012) |
| B1(2,1) | −0.015 (0.005) | −0.015 (0.005) |
| B1(2,2) | 0.975 (0.008) | 0.973 (0.008) |
| A2(2,1) | 0.114 (0.077) | 0.109 (0.078) |
| A2(2,2) | 0.801 (0.171) | 0.787 (0.171) |
| Q_T(6), Q_T(12) | 12.229, 17.601 | 11.819, 17.110 |
| π^A_1, π^B_1 | 0.0310, 0.00012 | 0.02932, 0.00012 |

The small remaining differences come from Yahoo Finance revising its historical futures prices and
from optimiser tolerances.

---

## 10. Monte Carlo experiments

The simulation designs of Section 7 of the paper are available as functions. They are not needed
for applied work; use them only if you want to study the finite-sample behaviour yourself.
[`examples/04_monte_carlo.py`](examples/04_monte_carlo.py) runs all of them.

```python
import tensor_bekkgarch as tb
tab = tb.mc_qmle(T=1000, reps=200, dist="normal", n_jobs=-1)          # Table 1: bias, RMSE, ASE
s1  = tb.mc_spillover("S1", taus=(0, .2, .4, .6), T=1000, reps=100)    # Figure 1: LM tests
p1  = tb.mc_portmanteau("P1", deltas=(0, .4, .8), T=1000, reps=100)    # Figure 2: portmanteau
tb.plot_rejection_curves(s1, x="tau", by="test")
```

`n_jobs=-1` uses all CPU cores (needs `joblib`). Results do not depend on `n_jobs`, because each
replication has its own random stream derived from `seed`.

---

## 11. Full syntax reference

Notation: `T` = number of dates, `d = d1 × ... × dm`, `p` = number of free parameters.

### `TensorBEKK(data, dims=None, mode_names=None, mode_labels=None, demean=False, H0="identity")`

Creates the model, eqs. (2.1)-(2.2).

| Argument | Type | Default | Meaning |
|---|---|---|---|
| `data` | array `(T, d1, ..., dm)`, or array / DataFrame `(T, d)` | — | the (centred) tensor series; 2-D data must be in vec order (Section 5) |
| `dims` | tuple of int | read from `data` | mode sizes `(d1, ..., dm)`; `(d,)` gives the classical BEKK(1,1) |
| `mode_names` | list of str | `"Mode 1"`, ... | a name per mode, used in tables and plots |
| `mode_labels` | list of lists of str | `"1"`, `"2"`, ... | level names inside each mode |
| `demean` | bool | `False` | subtract each cell's sample mean |
| `H0` | `"identity"`, `"sample"` or `(d, d)` array | `"identity"` | starting matrix $\tilde H_0$ of the recursion (paper: $I_d$, Section 3.1) |

Methods: `.fit(...)`, `.loglike(params)`, `.filter(params, data=None)`, `.starting_values()`.

### `TensorBEKK.fit(start=None, stationary=True, method="auto", maxiter=2000, tol=1e-9, n_starts=1, seed=None, verbose=False)`

Gaussian QMLE, eq. (3.1).

| Argument | Default | Meaning |
|---|---|---|
| `start` | `None` | a `TBEKKParams` with starting values; default = best of five diagonal starting points |
| `stationary` | `True` | impose $\rho(A\otimes A+B\otimes B)<1$, eq. (2.7) |
| `method` | `"auto"` | `"L-BFGS-B"` (analytic score), `"SLSQP"`, or `"auto"` (L-BFGS-B then SLSQP polish near the stationarity boundary) |
| `maxiter`, `tol` | `2000`, `1e-9` | optimiser controls |
| `n_starts` | `1` | number of extra randomly perturbed starting points (use 3–5 if in doubt) |
| `seed` | `None` | random seed for those perturbations |
| `verbose` | `False` | print optimiser progress |

Returns a **`TensorBEKKResults`** object.

### `tbekk(data, dims=None, **kwargs)`

One-call shortcut: `tbekk(X, dims=(2, 2))` is the same as `TensorBEKK(X, dims=(2, 2)).fit()`.
Model options (`mode_names`, `mode_labels`, `demean`, `H0`) and fit options can be mixed.

### `TensorBEKKResults`: what a fitted model contains

| Attribute | Type | Meaning |
|---|---|---|
| `params` | `TBEKKParams` | estimated factors: `params.C`, `params.A`, `params.B` (lists, one matrix per mode), `params.Omega`, `params.A_global`, `params.B_global` |
| `A`, `B`, `C`, `Omega` | list of arrays | shortcuts to the mode-specific matrices |
| `theta` | Series | free-parameter estimates, named like `A1(2,1)` = entry (2,1) of $A_1$ |
| `bse`, `tvalues`, `pvalues` | Series | sandwich standard errors, z statistics, two-sided p-values |
| `cov_params` | DataFrame | covariance matrix of `theta`, $\hat V_T/T$ |
| `J`, `I` | arrays `(p, p)` | $\hat J_T$ and $\hat I_T$, eqs. (3.3)-(3.4) |
| `H` | array `(T, d, d)` | filtered conditional covariance matrices $\tilde H_t(\hat\theta)$ |
| `llf`, `aic`, `bic` | float | Gaussian log-likelihood and information criteria |
| `spectral_radius` | float | $\rho(\hat A\otimes\hat A+\hat B\otimes\hat B)$; volatility persistence |
| `converged`, `qmle` | bool, object | optimiser status and details (`qmle.method`, `qmle.nit`, `qmle.elapsed`) |
| `quadratic_residuals` | array `(T,)` | $u_t=x_t^\top\tilde H_t^{-1}x_t-d$ |

| Method | Returns | Meaning |
|---|---|---|
| `summary(level=0.95)` | table | the full parameter table (print it, or `.to_latex()`, `.to_markdown()`, `.to_html()`, `.save("file.tex")`) |
| `matrices_table()` | table | Table 2 layout: every entry of $C_k, A_k, B_k$ with SE |
| `conf_int(level=0.95)` | DataFrame | Wald confidence intervals |
| `to_frame()` | DataFrame | coefficients, SE, z, p, CI in one table |
| `portmanteau(lags=(6,8,10,12), naive=False, psi="auto")` | table | $Q_T(h)$ and p-values, Theorem 5.1; `.details[h]` holds $\hat\rho_h$, $\hat\Psi_h$ |
| `residual_acf(nlags=20)` | DataFrame | $\hat\rho(\ell)$ with corrected standard errors $\sqrt{\hat\Psi_{\ell\ell}/T}$ |
| `spillover_test(mode, which="dyn")` | dict | LM test of eq. (4.3); `which` = `"A"`, `"B"` or `"dyn"`; keys `statistic`, `df`, `pvalue` |
| `spillover_tests(modes=None)` | table | Table 4: all three tests for each mode |
| `spillover_intensity(mode=None, level=0.95)` | DataFrame | $\hat\pi^A_k$, $\hat\pi^B_k$ with delta-method SE and CI (Theorem 4.2) |
| `restricted_fit(mode, which)` | dict | the restricted QMLE used by the LM test |
| `mode_covariances(mode=None)` | list of arrays `(T, d_k, d_k)` | $\Sigma_{k,t}$, eq. (2.5) |
| `conditional_volatility()` | DataFrame | $\sqrt{\mathrm{diag}\,H_t}$ |
| `conditional_correlation()` / `correlation_frame()` | array / DataFrame | conditional correlations |
| `std_resid(method="symmetric")` | DataFrame | $\hat\eta_t=\tilde H_t^{-1/2}x_t$ |
| `forecast(horizon=1)` | array `(h, d, d)` | $E_T(H_{T+j})$ |
| `unconditional_covariance()` | array `(d, d)` | implied long-run covariance |
| `plot_volatility()`, `plot_correlations()`, `plot_coefficients(colorscale="Parula")`, `plot_mode_covariances()`, `plot_residual_acf()`, `plot_diagnostics()`, `plot_spillover()`, `plot_covariance_heatmap(date=None, which="correlation")`, `plot_covariance_surface()` (plotly) | Figure | the figures of Section 7 above |

### `TBEKKParams(dims, C, A, B)`: a parameter set

| Use | Code |
|---|---|
| paper's simulation design (7.1) | `tb.TBEKKParams.paper_design()` |
| from your own matrices | `tb.TBEKKParams((2, 2), [C1, C2], [A1, A2], [B1, B2])` |
| from intercepts instead of Cholesky factors | `tb.TBEKKParams.from_matrices(Omega=[O1, O2], A=[A1, A2], B=[B1, B2])` |
| impose the normalisation (Assumption 2.4) | `P.normalized()` |
| stationarity check (2.7) | `P.spectral_radius()` |
| parameter vector / names | `P.theta`, `P.names` |
| number of free parameters | `tb.n_free_params((2, 2))` → 19 |

### `TensorFactorBEKK(data, dims=None, ranks="auto", J=None, idio="nls", demean=False, mode_names=None, mode_labels=None)`

TF-BEKK, Section 6.

| Argument | Default | Meaning |
|---|---|---|
| `ranks` | `"auto"` | factor ranks `(r1, ..., rm)`; `"auto"` uses the eigenvalue-ratio rule |
| `J` | `None` | reference matrices $J_k$ fixing the factor orientation (6.2); default: first $r_k$ columns of the identity |
| `idio` | `"nls"` | idiosyncratic covariance: `"nls"` (nonlinear shrinkage), `"lw"` (linear shrinkage), `"sample"`, `"diagonal"` |
| `demean` | `False` | centre each cell |

`.fit(**fit_kw)` returns `TFBEKKResults` with: `factor_results` (a full `TensorBEKKResults` for
the latent factors, so all of the above works on it), `loadings` ($\hat R_k$), `factors`
($\hat s_t$), `Sigma_e`, `covariance_path(data=None)`, `forecast(h)`, `explained_variance()`,
`loadings_table()`, `plot_scree()`, `summary()`.

Helper functions: `tfbekk(data, dims, ranks, ...)`, `modewise_pca(X, dims, ranks, J=None)`,
`select_ranks(X, dims, rmax=None)`.

### Simulation and Monte Carlo

| Function | Meaning |
|---|---|
| `simulate_tbekk(params, T, burn=500, dist="normal", df=10, seed=None, as_tensor=False, return_H=False)` | simulate a T-BEKK process; `dist="t"` = standardised Student t |
| `simulate_tbekk22(T, dist="normal", seed=None)` | design (7.1) |
| `spillover_design("S1" or "S2", tau)` | Designs S1/S2, Section 7.2 |
| `portmanteau_design(T, "P1" or "P2", delta, seed=None)` | lag-2 alternatives, Section 7.3 |
| `simulate_tfbekk(factor_params, dims, T, noise_sd=1.0, seed=None)` | TF-BEKK data; returns `(X, S, R)` |
| `mc_qmle(T, reps, dist, df, seed, n_jobs)` | Table 1 (bias, RMSE, ASE) |
| `mc_spillover(design, taus, T, reps, mode=2, n_jobs)` | Figure 1 rejection rates |
| `mc_portmanteau(design, deltas, T, lags, reps, n_jobs)` | Figure 2 rejection rates |
| `plot_rejection_curves(table, x, by, panel=None)` | plot such rejection rates |

### Pre-filtering, benchmarks and portfolios

| Function | Meaning |
|---|---|
| `select_var_order(Y, max_p=12, lags=(4,8,12), alpha=0.05)` | Section 8.1 rule → `(p, residuals, table)` |
| `var_filter(Y, p)` | VAR(p) residuals |
| `ljung_box(x, lags)` | Ljung–Box statistics |
| `arch_diagnostics(E, lags)` | Ljung–Box on residuals and squared residuals |
| `scalar_bekk(X)` | variance-targeted scalar BEKK (Pedersen & Rahbek, 2014) |
| `riskmetrics(X, lam=0.94)` | EWMA covariance path |
| `gmv_weights(Sigma, long_only=True)` | minimum-variance weights |
| `builtin_forecasters(dims, ranks=None, include_tbekk=False, idio="nls")` | dict of covariance forecasters |
| `rolling_gmv_backtest(returns, forecasters, window=800, refit_every=50, n_test=250)` | out-of-sample portfolio returns |
| `performance_table(port, periods=252)` | AV, SD, IR (Table 5) |
| `plot_cumulative_returns(port)` | Figure 4 |

### Datasets

| Function | Meaning |
|---|---|
| `tb.datasets.load_fx_weekly()` | shipped weekly FX prices (FRED, public domain) |
| `tb.datasets.fx_matrix_returns()` | 2 × 2 currency matrix returns, vec order |
| `tb.datasets.load_currency_futures()` | the paper's CME futures (download, needs `yfinance`) |
| `tb.datasets.load_french_international(regions, start, end)` | region × size × value tensor (download, cached) |

### Tensor utilities and colours

`vec`, `unvec`, `kron_modes`, `unfold`, `fold`, `mode_product`, `multi_mode_product`,
`cell_index`, `partial_trace`; `parula_colors(n)`, `matlab_jet_colors(n)`, `turbo_colors(n)`,
`bluered_colors(n)`, `sinha_colors(n)`, `resolve_colorscale("Parula")` (plotly),
`get_cmap("Parula")` (matplotlib), `journal_style()`, `savefig(fig, path, formats=("pdf","png"))`.

---

## 12. Interpreting the output, line by line

### The header of `summary()`

| Line | Meaning |
|---|---|
| `Model : T-BEKK(1,1), m = 2` | one lag of shocks and one of covariance; `m` = number of tensor modes |
| `Tensor dims : 2 x 2` | $d_1\times d_2$ |
| `Free parameters : 19` | after the normalisation; compare `Vector BEKK params : 42` for the unrestricted BEKK |
| `Log-likelihood`, `AIC`, `BIC` | Gaussian log-likelihood (including the $2\pi$ constant) and information criteria; compare across models fitted to the **same** data |
| `rho(A(x)A + B(x)B)` | **volatility persistence**. It must be below 1 (stationarity, eq. 2.7); close to 1 (e.g. 0.97–0.995) means slowly decaying volatility shocks |
| `Optimiser ... converged` | if you see `NOT converged`, refit with `n_starts=5` or `maxiter=5000` |

### The parameter rows

- **`C1(i,j)`**: entries of the Cholesky factor of the mode-1 intercept, $\Omega_1=C_1C_1^\top$.
  They set the *level* of the long-run covariance along mode 1. They are rarely interpreted directly.
- **`A1(i,j)`**: the **ARCH factor** of mode 1. The diagonal entries $(i,i)$ measure how strongly
  a past shock to level $i$ of mode 1 raises its own variance. An **off-diagonal** entry $(i,j)$ means
  that past shocks in level $j$ feed into the covariance of level $i$: a **short-run (ARCH)
  spillover** along mode 1.
- **`B1(i,j)`**: the **GARCH factor** of mode 1. Diagonal entries give the persistence of past
  conditional covariance; off-diagonal entries give **persistent (GARCH) spillovers**.
- **Mode 2 (`C2`, `A2`, `B2`)** has the same meaning along the second dimension. Its (1,1) entries
  are fixed to 1 by the identification normalisation (Assumption 2.4) and are therefore not listed:
  the overall scale is carried by mode 1.
- **How a cell-to-cell effect is built**: the effect of cell $(j_1,j_2)$ on cell $(i_1,i_2)$ in the
  ARCH term is $(A_1)_{i_1j_1}\times(A_2)_{i_2j_2}$ (Remark 2.1). The mode factors *multiply*.
- **Signs**: because $A$ enters as $A x x^\top A^\top$, only the *relative* signs inside a mode matter.
  The normalisation makes $(A_1)_{11}$ and $(B_1)_{11}$ positive.
- **`Std.Err.`** are **sandwich (robust) standard errors** $\hat J^{-1}\hat I\hat J^{-1}$. They are valid
  even if the innovations are not Gaussian (Theorem 3.6). **`z`** = Coef./Std.Err.; **`P>|z|`** is
  two-sided; stars: `***` 1%, `**` 5%, `*` 10%. **`[0.025 0.975]`** is the 95% confidence interval.

### The portmanteau table

$Q_T(h)$ tests whether the standardised squared "size" of the returns,
$u_t=x_t^\top\hat H_t^{-1}x_t-d$, is serially uncorrelated up to lag $h$.
**A large p-value (> 0.05) means no evidence of misspecification.** A rejection means the covariance
dynamics are not fully captured: try a mean filter with more lags, or a richer model. The test
accounts for the fact that $\theta$ was estimated (the $\Psi_h$ matrix of eq. 5.2). A naive Ljung–Box
on $u_t$ would have the wrong size. If the table notes that $\Psi_h$ was estimated by the outer-product
form, the paper's plug-in matrix was not positive definite in your sample. That is itself a hint of
misspecification (see Section 16).

### The spillover tests

| Null | Meaning of a **rejection** |
|---|---|
| $H^A_{0,k}$: off$(A_k)=0$ | there are **short-run (ARCH) shock spillovers** across the levels of mode $k$ |
| $H^B_{0,k}$: off$(B_k)=0$ | there are **persistent (GARCH) volatility spillovers** across the levels of mode $k$ |
| $H^{dyn}_{0,k}$: both | there is **some dynamic transmission** across the levels of mode $k$ |

Degrees of freedom: $d_k(d_k-1)$ for the single tests and $2d_k(d_k-1)$ for the joint test.
These are **score (LM)** tests computed at the *restricted* estimate. The paper explains why a Wald test
on the intensity would be degenerate at the null.

### The spillover intensities

$\hat\pi^A_k=\|\text{off}(\hat A_k)\|_F^2/\|\hat A_k\|_F^2\in[0,1]$: **the share of the ARCH factor
that is off-diagonal**. For example, 0.03 means 3% of the squared mass of $\hat A_1$ is cross-level
transmission. The confidence interval (Theorem 4.2) is valid **only away from zero**. When the LM test
does not reject, report the test and not the interval.

### The figures

- **Volatility**: red line = fitted conditional standard deviation of each cell; blue area =
  absolute return. Spikes (2008, 2011, January 2015 for CHF, March 2020) are the crises.
- **Coefficient heatmaps**: one row per mode, columns $\hat\Omega_k$, $\hat A_k$, $\hat B_k$; numbers
  are estimates with significance stars; the colour scale is MATLAB Parula.
- **Mode covariances**: the diagonal of $\Sigma_{k,t}$, the conditional variance of each level of
  mode $k$ summed over the other modes (eq. 2.5). It shows, for example, whether funding or commodity
  currencies drive total risk at each date.
- **Residual ACF**: bars outside the shaded band (corrected, Theorem 5.1) indicate remaining
  dependence. The dashed lines are the naive $\pm1.96/\sqrt T$ bands, shown for comparison.
- **Diagnostics**: if the model is right, $s_t=x_t^\top\hat H_t^{-1}x_t$ has mean $d$. The QQ plot
  against $\chi^2_d$ curves upward in the tail when the innovations are fat-tailed. This does not
  invalidate QMLE inference, which is robust.

---

## 13. Using your own Excel or CSV file

### A matrix-valued series (e.g. 3 regions × 2 sectors)

Suppose your Excel file `mydata.xlsx` has a `date` column and one column per series:
`US_Tech, US_Fin, EU_Tech, EU_Fin, JP_Tech, JP_Fin`.

```python
import numpy as np
import pandas as pd
import tensor_bekkgarch as tb

df = pd.read_excel("C:/Users/you/Documents/mydata.xlsx", index_col="date", parse_dates=True)
# df = pd.read_csv("C:/Users/you/Documents/mydata.csv", index_col="date", parse_dates=True)   # for a CSV file

# 1. write down the matrix: rows = mode 1 (region), columns = mode 2 (sector)
names = [["US_Tech", "US_Fin"],
         ["EU_Tech", "EU_Fin"],
         ["JP_Tech", "JP_Fin"]]
d1, d2 = 3, 2
order = [names[i][j] for j in range(d2) for i in range(d1)]   # vec order: rows fastest

# 2. returns in %, no missing values
ret = 100 * np.log(df[order]).diff().dropna()      # skip this line if your file already has returns

# 3. remove the conditional mean
p, resid, _ = tb.select_var_order(ret, max_p=8)

# 4. estimate and report
res = tb.TensorBEKK(resid, dims=(d1, d2),
                    mode_names=["Region", "Sector"],
                    mode_labels=[["US", "EU", "JP"], ["Tech", "Fin"]]).fit()
print(res.summary())
print(res.portmanteau([6, 8, 10, 12]))
print(res.spillover_tests())
res.plot_volatility()
```

### An order-3 tensor (e.g. 3 countries × 2 sizes × 2 styles)

```python
countries, sizes, styles = ["US", "EU", "JP"], ["S", "B"], ["G", "V"]
# column names in the file are like "US_S_G"
order = [f"{c}_{s}_{v}" for v in styles for s in sizes for c in countries]   # mode 1 fastest
res = tb.TensorBEKK(df[order].dropna(), dims=(3, 2, 2), demean=True,
                    mode_names=["Country", "Size", "Style"],
                    mode_labels=[countries, sizes, styles]).fit()
```

### A large tensor: use TF-BEKK

```python
res = tb.TensorFactorBEKK(df[order], dims=(3, 2, 2), ranks="auto", demean=True).fit()
print(res.explained_variance())
Sigma_next = res.forecast(1)[0]           # (d, d) one-step-ahead covariance forecast
```

Windows paths: `"C:/Users/you/file.xlsx"` or `r"C:\Users\you\file.xlsx"`. Reading `.xlsx` needs
`pip install openpyxl`.

---

## 14. Exporting tables and figures to your paper

```python
tab = res.summary()
print(tab.to_latex())                    # LaTeX (booktabs) to paste into your .tex file
tab.save("table_tbekk.tex")              # or .md, .html, .csv, .xlsx, .txt (chosen by extension)
res.matrices_table().save("table2.tex")
res.portmanteau([6, 8, 10, 12]).save("table3.tex")
res.spillover_tests().save("table4.tex")
res.to_frame().to_excel("estimates.xlsx")   # open in Excel / paste into Word

fig = res.plot_volatility()
fig.savefig("figure_vol.pdf")            # vector graphics for the journal
fig.savefig("figure_vol.png", dpi=300)   # high-resolution raster for Word / slides
tb.savefig(fig, "figure_vol")            # both at once
```

**Word users**: `tab.save("table.html")`, open the HTML file in a browser, copy the table and
paste it into Word; or `tab.save("table.xlsx")` and copy from Excel.

---

## 15. The method and the step → equation map

**Model** (eqs. 2.1-2.2): $x_t=H_t^{1/2}\eta_t$,
$H_t=\Omega+Ax_{t-1}x_{t-1}^\top A^\top+BH_{t-1}B^\top$, with Kronecker factors per mode.
**Identification** (Assumption 2.4): $\Omega_k=C_kC_k^\top$ (Cholesky), $(C_k)_{11}=(A_k)_{11}=(B_k)_{11}=1$ for $k\ge2$, $(A_1)_{11},(B_1)_{11}>0$.
**Stationarity** (2.7): $\rho(A\otimes A+B\otimes B)<1$.
**Estimation** (3.1): minimise $\tilde L_T(\theta)=T^{-1}\sum_t\{\log\det\tilde H_t+x_t^\top\tilde H_t^{-1}x_t\}$, recursion started at $x_0=0$, $\tilde H_0=I_d$.
**Inference** (Thm 3.6): $\sqrt T(\hat\theta-\theta_0)\to N(0,J_0^{-1}I_0J_0^{-1})$.
**Spillovers** (Section 4): LM tests (4.3) and intensities (4.1).
**Model check** (Section 5): $Q_T(h)$ (5.4).
**TF-BEKK** (Section 6): $\mathcal X_t=\mathcal S_t\times_1R_1\cdots\times_mR_m+\mathcal E_t$, modewise PCA (6.6), orientation (6.7), factors (6.8), latent T-BEKK QMLE (6.12).

| Code step | Paper | What it computes |
|---|---|---|
| `_tensor.vec`, `kron_modes` | Notation, eq. (2.2) | column-major vec; $M_m\otimes\cdots\otimes M_1$ |
| `_params.TBEKKParams` | Assumption 2.4 | free parameters, normalisation, $\partial\Omega,\partial A,\partial B$ |
| `_core.loglik_grad` | Section 3.1 | $\tilde L_T(\theta)$ and its analytic score (derivative recursion of (2.1)) |
| `_estimation.qmle` | eq. (3.1), (2.7) | constrained QMLE |
| `_core.filter_full` | eqs. (3.3)-(3.4) | $\hat J_T$, $\hat I_T$, per-period scores, $g_t$ |
| `_inference.sandwich` | Cor. 3.7 | $\hat V_T$ |
| `_inference.lm_statistic` | eq. (4.3) | LM statistic |
| `_inference.intensity(_gradient)` | eqs. (4.1), (4.4) | $\pi$ and $\nabla_Mg$ |
| `_inference.portmanteau_statistic` | eqs. (5.1)-(5.4) | $\hat\rho_h$, $\hat\Psi_h$, $Q_T(h)$ |
| `_tensor.partial_trace` | eq. (2.5), Prop. 2.2 | $\Sigma_{k,t}$ |
| `_factor.modewise_pca` | eqs. (6.6)-(6.7) | $\hat P_k$, $\hat U^\circ_k$ |
| `_factor.TensorFactorBEKK` | eqs. (6.8), (6.12) | factors, second-step QMLE, $\Sigma_{x,t}$ |

The full map with every derivative is in [`docs/methods.md`](docs/methods.md) and on the
[documentation site](https://merwanroudane.github.io/tensor_bekkgarch/).

---

## 16. Practical guidance, pitfalls and troubleshooting

**Sample size.** The theory is for fixed $d_1,\dots,d_m$ and $T\to\infty$. In the paper's
simulations $T=1000$ already gives reliable estimates for a 2 × 2 matrix (19 parameters). GARCH
parameters ($B_k$) need more data than ARCH parameters ($A_k$). As a rule of thumb, use T ≥ 50 × p.

**Which model?** Small arrays (d ≤ 10–12): T-BEKK directly. Larger arrays (d = 20–100):
TF-BEKK with small ranks. Below d ≈ 6 you can also compare with the unrestricted BEKK
(`dims=(d,)`) through AIC/BIC.

**Ordering of the levels within a mode.** The normalisation fixes $(A_k)_{11}=(B_k)_{11}=1$ for
$k\ge2$, so the **first level of each mode $k\ge2$ must have non-negligible own ARCH and GARCH
effects**. If an estimate looks unstable, reorder the levels so that a "typical" one comes first.

**Persistence near 1.** Daily and weekly financial data often give $\hat\rho$ of 0.98–0.997. That is
normal. The estimator stays inside the stationary region and polishes the solution with a constrained
optimiser when it is close to the boundary.

**Local optima.** BEKK likelihoods can have several local maxima. Use `fit(n_starts=5, seed=1)` and
keep the solution with the highest `llf`, or pass your own `start=`.

**Mean filtering.** Always remove the conditional mean first (`select_var_order`) or at least
demean. A neglected mean inflates the ARCH parameters.

**Portmanteau rejects / Ψ not positive definite.** This signals remaining dependence in volatility.
Typical causes: non-synchronous trading (daily data across time zones), structural breaks, or the
need for asymmetric (leverage) terms. Try weekly data, a sub-sample, or a richer mean filter.

**Common errors**

| Message | Fix |
|---|---|
| `ModuleNotFoundError: No module named 'tensor_bekkgarch'` | run `pip install tensor-bekkgarch` in the **same** Python you use (in Jupyter: `%pip install tensor-bekkgarch`) |
| `data contains NaN or infinite values` | `df = df.dropna()` |
| `dims=... implies d=... but data has ... columns` | `dims` must multiply to the number of columns |
| `T=... is too short for ... free parameters` | use more observations or a smaller tensor / TF-BEKK |
| `Normalisation ... is impossible: entry is zero` | reorder the levels of that mode (see above) |
| optimiser `NOT converged` | `fit(n_starts=5, maxiter=5000)` |
| `FileNotFoundError` when reading Excel | check the path; use forward slashes |

---

## 17. What the package adds beyond the paper

All clearly labelled as extensions, with the paper's choices kept as defaults:

1. **Automatic fallback for $\Psi_h$**: when the plug-in (5.2) is not positive definite in a given
   sample, an outer-product-of-influence-functions estimator (PSD by construction, asymptotically
   equivalent under $H_0$) is used and flagged in the table.
2. **Corrected ACF bands** $\pm z\sqrt{\hat\Psi_{\ell\ell}/T}$ for the quadratic residuals.
3. **Rank selection** for TF-BEKK by the eigenvalue-ratio criterion (Lam & Yao, 2012; Ahn &
   Horenstein, 2013). The paper treats the ranks as known.
4. **Benchmarks in one call**: unrestricted BEKK (`dims=(d,)`), variance-targeted scalar BEKK,
   RiskMetrics, sample covariance, equal weights; quasi-LR/AIC/BIC comparison with the full BEKK.
5. **Multi-step covariance forecasts** $E_T(H_{T+j})$ for T-BEKK and TF-BEKK.
6. **Mode-specific covariance paths** $\Sigma_{k,t}$ (Prop. 2.2) as a plot.
7. **A generic portfolio backtest** accepting any user covariance forecaster.
8. **Analytical nonlinear shrinkage** (Ledoit & Wolf, 2020) in the complement of the loading space,
   which guarantees a positive-definite $\Sigma_{x,t}$.

---

## 18. Limitations

- BEKK(1,1) only: the paper's T-BEKK has one ARCH and one GARCH lag. There are no asymmetric terms.
- The MF-GARCH, TDCC and GO-GARCH benchmarks of Table 5 are not implemented.
- The paper's online supplement (Assumption S.2.4, Tables S.1–S.3) was not available. The default
  TF-BEKK reference matrices $J_k=[I_{r_k};0]$ are a natural choice, and the package checks that
  $J_k^\top\hat P_kJ_k$ is invertible.
- Likelihood evaluation costs $O(T\,p\,d^3)$. T-BEKK is meant for small arrays; use TF-BEKK
  for large ones.
- Yahoo Finance and Fama–French data are downloaded on demand (not redistributed); only the FRED
  dataset is shipped.

---

## 19. References

- Gong, H. and Jiang, F. (2026). Tensor-BEKK: Conditional covariance modeling and inference for
  tensor-valued time series. arXiv:2609.18157. https://doi.org/10.48550/arXiv.2609.18157
- Engle, R. F. and Kroner, K. F. (1995). Multivariate simultaneous generalized ARCH. *Econometric
  Theory*, 11(1), 122–150. https://doi.org/10.1017/S0266466600009063
- Boussama, F., Fuchs, F. and Stelzer, R. (2011). Stationarity and geometric ergodicity of BEKK
  multivariate GARCH models. *Stochastic Processes and their Applications*, 121(10), 2331–2360.
  https://doi.org/10.1016/j.spa.2011.06.001
- Bollerslev, T. and Wooldridge, J. M. (1992). Quasi-maximum likelihood estimation and inference in
  dynamic models with time-varying covariances. *Econometric Reviews*, 11(2), 143–172.
  https://doi.org/10.1080/07474939208800229
- Comte, F. and Lieberman, O. (2003). Asymptotic theory for multivariate GARCH processes. *Journal of
  Multivariate Analysis*, 84(1), 61–84. https://doi.org/10.1016/S0047-259X(02)00009-X
- Pedersen, R. S. and Rahbek, A. (2014). Multivariate variance targeting in the BEKK–GARCH model.
  *The Econometrics Journal*, 17(1), 24–55. https://doi.org/10.1111/ectj.12019
- Kolda, T. G. and Bader, B. W. (2009). Tensor decompositions and applications. *SIAM Review*,
  51(3), 455–500. https://doi.org/10.1137/07070111X
- McLeod, A. I. and Li, W. K. (1983). Diagnostic checking ARMA time series models using
  squared-residual autocorrelations. *Journal of Time Series Analysis*, 4(4), 269–273.
  https://doi.org/10.1111/j.1467-9892.1983.tb00373.x
- Li, W. K. and Mak, T. K. (1994). On the squared residual autocorrelations in non-linear time series
  with conditional heteroskedasticity. *Journal of Time Series Analysis*, 15(6), 627–636.
  https://doi.org/10.1111/j.1467-9892.1994.tb00217.x
- Ling, S. and Li, W. K. (1997). Diagnostic checking of nonlinear multivariate time series with
  multivariate ARCH errors. *Journal of Time Series Analysis*, 18(5), 447–464.
  https://doi.org/10.1111/1467-9892.00062
- Yu, C., Li, D., Jiang, F. and Zhu, K. (2025). Matrix GARCH model: Inference and application.
  *Journal of the American Statistical Association*, 120(551), 1747–1762.
  https://doi.org/10.1080/01621459.2024.2415719
- Yu, C., Zhu, Z. and Zhu, K. (2025). Tensor dynamic conditional correlation model.
  arXiv:2502.13461. https://doi.org/10.48550/arXiv.2502.13461
- Chen, R., Yang, D. and Zhang, C.-H. (2022). Factor models for high-dimensional tensor time series.
  *Journal of the American Statistical Association*, 117(537), 94–116.
  https://doi.org/10.1080/01621459.2021.1912757
- Lam, C. and Yao, Q. (2012). Factor modeling for high-dimensional time series: inference for the
  number of factors. *Annals of Statistics*, 40(2), 694–726. https://doi.org/10.1214/12-AOS970
- Ahn, S. C. and Horenstein, A. R. (2013). Eigenvalue ratio test for the number of factors.
  *Econometrica*, 81(3), 1203–1227. https://doi.org/10.3982/ECTA8968
- Ledoit, O. and Wolf, M. (2004). A well-conditioned estimator for large-dimensional covariance
  matrices. *Journal of Multivariate Analysis*, 88(2), 365–411.
  https://doi.org/10.1016/S0047-259X(03)00096-4
- Ledoit, O. and Wolf, M. (2020). Analytical nonlinear shrinkage of large-dimensional covariance
  matrices. *Annals of Statistics*, 48(5), 3043–3065. https://doi.org/10.1214/19-AOS1921
- Lanne, M. and Saikkonen, P. (2007). A multivariate generalized orthogonal factor GARCH model.
  *Journal of Business & Economic Statistics*, 25(1), 61–75. https://doi.org/10.1198/073500106000000404
- van der Weide, R. (2002). GO-GARCH: a multivariate generalized orthogonal GARCH model. *Journal of
  Applied Econometrics*, 17(5), 549–564. https://doi.org/10.1002/jae.688
- Engle, R. F. (2002). Dynamic conditional correlation. *Journal of Business & Economic Statistics*,
  20(3), 339–350. https://doi.org/10.1198/073500102288618487
- Francq, C. and Zakoian, J.-M. (2019). *GARCH Models: Structure, Statistical Inference and Financial
  Applications*, 2nd ed. Wiley. ISBN 978-1-119-31357-4.

*(Every DOI above was checked on https://doi.org/.)*

Data: Board of Governors of the Federal Reserve System, H.10 release, via FRED (Federal Reserve Bank
of St. Louis); Kenneth R. French Data Library; Yahoo Finance.

---

## 20. Citation

If you use this package, please cite both the software and the original paper:

```bibtex
@software{roudane_tensor_bekkgarch,
  author  = {Roudane, Merwan},
  title   = {{tensor\_bekkgarch}: Tensor-BEKK conditional covariance models for tensor-valued time series in Python},
  year    = {2026},
  version = {1.0.0},
  url     = {https://github.com/merwanroudane/tensor_bekkgarch}
}

@misc{gong_jiang_2026_tbekk,
  author        = {Gong, Huan and Jiang, Feiyu},
  title         = {Tensor-{BEKK}: Conditional Covariance Modeling and Inference for Tensor-Valued Time Series},
  year          = {2026},
  eprint        = {2609.18157},
  archivePrefix = {arXiv},
  primaryClass  = {econ.EM},
  doi           = {10.48550/arXiv.2609.18157}
}
```

---

## 21. Author and licence

**Dr Merwan Roudane**
📧 merwanroudane920@gmail.com
🔗 https://github.com/merwanroudane

Released under the MIT Licence; see [LICENSE](LICENSE).
