"""tensor_bekkgarch -- Tensor-BEKK conditional covariance models for tensor-valued time series.

Python implementation of

    Gong, H. and Jiang, F. (2026). Tensor-BEKK: Conditional Covariance Modeling and
    Inference for Tensor-Valued Time Series. arXiv:2609.18157 [econ.EM].

Features: T-BEKK Gaussian QMLE with the Kronecker normalisation of Assumption 2.4,
sandwich inference (Theorem 3.6), mode-specific spillover score tests (Theorem 4.1),
spillover intensities with delta-method CIs (Theorem 4.2), the portmanteau test on
quadratic-form residuals (Theorem 5.1), the Tensor-Factor-BEKK two-step estimator
(Section 6), Monte Carlo designs (Section 7), minimum-variance portfolio backtests
(Section 8.2), journal-style tables and Parula-coloured figures.

Author: Dr Merwan Roudane <merwanroudane920@gmail.com>
"""
from ._baselines import ScalarBEKK, riskmetrics, sample_cov_path, scalar_bekk
from ._colors import (
    available_colorscales,
    bluered_colors,
    get_cmap,
    matlab_jet_colors,
    parula_colors,
    resolve_colorscale,
    sinha_colors,
    turbo_colors,
)
from ._factor import TensorFactorBEKK, TFBEKKResults, modewise_pca, select_ranks, tfbekk
from ._inference import intensity, intensity_gradient, lm_statistic, portmanteau_statistic, sandwich
from ._meanfilter import arch_diagnostics, ljung_box, select_var_order, var_filter
from ._model import TensorBEKK, TensorBEKKResults, prepare_tensor_data, tbekk
from ._montecarlo import mc_portmanteau, mc_qmle, mc_spillover
from ._params import TBEKKParams, n_free_params, spectral_radius_bekk
from ._plots import (
    journal_style,
    plot_cumulative_returns,
    plot_rejection_curves,
    plot_tensor_series,
    savefig,
)
from ._portfolio import builtin_forecasters, gmv_weights, performance_table, rolling_gmv_backtest
from ._shrinkage import analytical_nonlinear_shrinkage, cov_shrink, linear_shrinkage
from ._simulate import (
    portmanteau_design,
    simulate_tbekk,
    simulate_tbekk22,
    simulate_tfbekk,
    spillover_design,
)
from ._tables import JournalTable
from ._tensor import cell_index, fold, kron_modes, mode_product, multi_mode_product, partial_trace, unfold, unvec, vec
from . import datasets

__version__ = "1.0.0"
__author__ = "Dr Merwan Roudane"
__email__ = "merwanroudane920@gmail.com"

__all__ = [
    # models
    "TensorBEKK", "TensorBEKKResults", "tbekk", "TBEKKParams", "n_free_params", "spectral_radius_bekk",
    "TensorFactorBEKK", "TFBEKKResults", "tfbekk", "modewise_pca", "select_ranks", "prepare_tensor_data",
    # inference
    "sandwich", "lm_statistic", "intensity", "intensity_gradient", "portmanteau_statistic",
    # simulation / Monte Carlo
    "simulate_tbekk", "simulate_tbekk22", "spillover_design", "portmanteau_design", "simulate_tfbekk",
    "mc_qmle", "mc_spillover", "mc_portmanteau",
    # benchmarks and portfolios
    "ScalarBEKK", "scalar_bekk", "riskmetrics", "sample_cov_path",
    "gmv_weights", "rolling_gmv_backtest", "performance_table", "builtin_forecasters",
    "cov_shrink", "linear_shrinkage", "analytical_nonlinear_shrinkage",
    # pre-filtering
    "var_filter", "select_var_order", "ljung_box", "arch_diagnostics",
    # tensors
    "vec", "unvec", "kron_modes", "unfold", "fold", "mode_product", "multi_mode_product", "cell_index",
    "partial_trace",
    # output
    "JournalTable", "journal_style", "savefig", "plot_tensor_series", "plot_rejection_curves",
    "plot_cumulative_returns",
    "parula_colors", "matlab_jet_colors", "turbo_colors", "bluered_colors", "sinha_colors",
    "resolve_colorscale", "get_cmap", "available_colorscales",
    "datasets",
    "__version__",
]
