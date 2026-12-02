"""Journal-quality figures for T-BEKK / TF-BEKK results.

Author: Dr Merwan Roudane <merwanroudane920@gmail.com>

Every function returns the matplotlib ``Figure`` (and plotly figures for the
interactive surface) so it can be restyled or saved. Heatmaps / surfaces use the
MATLAB Parula colour scale by default.
"""
from __future__ import annotations

import itertools
from contextlib import contextmanager
from typing import Optional, Sequence

import numpy as np
import pandas as pd

from ._colors import get_cmap, parula_colors, resolve_colorscale

__all__ = [
    "journal_style",
    "plot_tensor_series",
    "plot_volatility",
    "plot_correlations",
    "plot_coefficient_heatmaps",
    "plot_mode_covariances",
    "plot_residual_acf",
    "plot_spillover_intensity",
    "plot_covariance_heatmap",
    "plot_covariance_surface",
    "plot_diagnostics",
    "plot_rejection_curves",
    "plot_cumulative_returns",
    "savefig",
]

PALETTE = ["#1f4e9c", "#d1495b", "#2a9d8f", "#e9a03b", "#6a4c93", "#3d405b", "#8ab17d", "#c06c84"]

_RC = {
    "font.family": "serif",
    "font.serif": ["DejaVu Serif", "Times New Roman", "Times"],
    "mathtext.fontset": "dejavuserif",
    "font.size": 9.5,
    "axes.titlesize": 10,
    "axes.labelsize": 9.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.color": "#d9d9d9",
    "grid.linewidth": 0.5,
    "grid.alpha": 0.8,
    "axes.edgecolor": "#444444",
    "axes.linewidth": 0.7,
    "legend.frameon": False,
    "legend.fontsize": 8.5,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
    "lines.linewidth": 1.0,
    "figure.dpi": 110,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
}


@contextmanager
def journal_style():
    """Context manager applying the package's journal style."""
    import matplotlib as mpl

    with mpl.rc_context(_RC):
        yield


def savefig(fig, path: str, formats: Sequence[str] = ("pdf", "png")) -> None:
    """Save ``fig`` as vector PDF/SVG and 300-dpi PNG (``path`` without extension)."""
    for f in formats:
        fig.savefig(f"{path}.{f}", dpi=300, bbox_inches="tight")


def _time_axis(res):
    idx = res._time_index() if hasattr(res, "_time_index") else pd.RangeIndex(res.T)
    return idx


def _grid_for(dims):
    if len(dims) == 2:
        return dims[0], dims[1]
    d = int(np.prod(dims))
    nc = min(4, d)
    return int(np.ceil(d / nc)), nc


def _cell_positions(dims):
    """(row, col) for each vec position when laying a matrix out like the paper's Fig. 3."""
    d = int(np.prod(dims))
    nr, nc = _grid_for(dims)
    out = []
    for pos in range(d):
        if len(dims) == 2:
            i, j = np.unravel_index(pos, dims, order="F")
            out.append((int(i), int(j)))
        else:
            out.append((pos // nc, pos % nc))
    return nr, nc, out


def plot_tensor_series(data, dims=None, labels=None, title: Optional[str] = None, ylabel: str = "Return (%)",
                       figsize=None, color: str = PALETTE[0]):
    """Grid of the entries of a (matrix-valued) series, laid out like the tensor (Fig. 3 of the paper).

    ``data``: DataFrame/array ``(T, d)`` in vec order with ``dims``.
    """
    import matplotlib.pyplot as plt

    df = data if isinstance(data, pd.DataFrame) else pd.DataFrame(np.asarray(data))
    dims = tuple(dims) if dims is not None else (df.shape[1],)
    labels = labels or [str(c) for c in df.columns]
    nr, nc, pos = _cell_positions(dims)
    with journal_style():
        fig, axes = plt.subplots(nr, nc, figsize=figsize or (3.4 * nc, 2.2 * nr), sharex=True, squeeze=False)
        for p, (i, j) in enumerate(pos):
            ax = axes[i, j]
            ax.plot(df.index, df.iloc[:, p], color=color, lw=0.6)
            ax.axhline(0, color="#888", lw=0.5)
            ax.set_title(labels[p])
        for ax in axes[-1]:
            ax.set_xlabel("Year")
        for ax in axes[:, 0]:
            ax.set_ylabel(ylabel)
        if title:
            fig.suptitle(title)
        fig.tight_layout()
    return fig


def plot_volatility(res, annualize: Optional[float] = None, data_overlay: bool = True, figsize=None,
                    title: Optional[str] = "Conditional volatility from the fitted T-BEKK model"):
    """Conditional standard deviations ``sqrt(diag H_t)`` laid out like the tensor, with |x_t| shaded."""
    import matplotlib.pyplot as plt

    vol = res.conditional_volatility()
    X = pd.DataFrame(res.model.X, index=vol.index, columns=vol.columns)
    k = np.sqrt(annualize) if annualize else 1.0
    nr, nc, pos = _cell_positions(res.dims)
    with journal_style():
        fig, axes = plt.subplots(nr, nc, figsize=figsize or (3.5 * nc, 2.3 * nr), sharex=True, squeeze=False)
        for p, (i, j) in enumerate(pos):
            ax = axes[i, j]
            if data_overlay:
                ax.fill_between(vol.index, 0, np.abs(X.iloc[:, p]) * k, color="#c9d6ea", lw=0, label=r"$|x_{i,t}|$")
            ax.plot(vol.index, vol.iloc[:, p] * k, color=PALETTE[1], lw=0.9, label=r"$\sqrt{h_{ii,t}}$")
            ax.set_title(vol.columns[p])
            ax.set_ylim(0, 1.6 * float(vol.iloc[:, p].max() * k))
        axes[0, 0].legend(loc="upper right")
        for ax in axes[:, 0]:
            ax.set_ylabel("Volatility")
        if title:
            fig.suptitle(title)
        fig.tight_layout()
    return fig


def plot_correlations(res, pairs: Optional[Sequence] = None, figsize=None, ncols: int = 3,
                      title: Optional[str] = "Conditional correlations"):
    """Conditional correlation paths for all (or selected) pairs of tensor cells."""
    import matplotlib.pyplot as plt

    R = res.conditional_correlation()
    lab = res.model.cell_labels
    if pairs is None:
        pairs = list(itertools.combinations(range(res.d), 2))
    pairs = pairs[:24]
    n = len(pairs)
    nc = min(ncols, n)
    nr = int(np.ceil(n / nc))
    idx = _time_axis(res)
    with journal_style():
        fig, axes = plt.subplots(nr, nc, figsize=figsize or (3.3 * nc, 2.1 * nr), sharex=True, squeeze=False)
        for a, (i, j) in enumerate(pairs):
            ax = axes[a // nc, a % nc]
            ax.plot(idx, R[:, i, j], color=PALETTE[a % len(PALETTE)], lw=0.8)
            ax.axhline(0, color="#888", lw=0.5)
            ax.set_title(f"{lab[i]} vs {lab[j]}", fontsize=8.5)
            ax.set_ylim(-1, 1)
        for a in range(n, nr * nc):
            axes[a // nc, a % nc].set_visible(False)
        if title:
            fig.suptitle(title)
        fig.tight_layout()
    return fig


def plot_coefficient_heatmaps(res, colorscale: str = "Parula", annotate: bool = True, figsize=None,
                              title: Optional[str] = "Mode-specific T-BEKK factors"):
    """Heatmaps of ``Omega_k``, ``A_k`` and ``B_k`` for each mode (rows = modes), Parula scale,
    with estimates and significance stars annotated."""
    import matplotlib.pyplot as plt
    from ._tables import stars

    m = len(res.dims)
    cmap = get_cmap(colorscale)
    pmap = {}
    for r, (k, kd, i, j) in enumerate(res.params.index):
        pmap[(k, kd, i, j)] = res.pvalues.iloc[r]
    with journal_style():
        fig, axes = plt.subplots(m, 3, figsize=figsize or (9.6, 2.9 * m), squeeze=False)
        for k in range(m):
            mats = [("Omega", res.Omega[k], r"$\hat\Omega_{%d}$" % (k + 1)),
                    ("A", res.A[k], r"$\hat A_{%d}$" % (k + 1)),
                    ("B", res.B[k], r"$\hat B_{%d}$" % (k + 1))]
            for c, (kind, M, ttl) in enumerate(mats):
                ax = axes[k, c]
                vmax = np.max(np.abs(M))
                im = ax.imshow(M, cmap=cmap, vmin=min(M.min(), 0), vmax=vmax, aspect="equal")
                ax.grid(False)
                labs = res.model.mode_labels[k]
                ax.set_xticks(range(len(labs)))
                ax.set_yticks(range(len(labs)))
                ax.set_xticklabels(labs, rotation=45 if max(len(s) for s in labs) > 4 else 0, ha="right" if max(len(s) for s in labs) > 4 else "center")
                ax.set_yticklabels(labs)
                ax.set_title(f"{ttl}  ({res.model.mode_names[k]})")
                if annotate and M.shape[0] <= 8:
                    for i in range(M.shape[0]):
                        for j in range(M.shape[1]):
                            st = stars(pmap.get((k, kind, i, j), np.nan)) if kind != "Omega" else ""
                            val = M[i, j]
                            rgba = im.cmap(im.norm(val))
                            lum = 0.299 * rgba[0] + 0.587 * rgba[1] + 0.114 * rgba[2]
                            ax.text(j, i, f"{val:.3f}{st}", ha="center", va="center", fontsize=7.5,
                                    color="black" if lum > 0.55 else "white")
                fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        if title:
            fig.suptitle(title)
        fig.tight_layout()
    return fig


def plot_mode_covariances(res, figsize=None, title: Optional[str] = "Mode-specific conditional covariances (Prop. 2.2)"):
    """Diagonal entries (variances) of ``Sigma_{k,t}``, the mode-``k`` partial trace of ``H_t`` (eq. 2.5)."""
    import matplotlib.pyplot as plt

    S = res.mode_covariances()
    m = len(S)
    idx = _time_axis(res)
    with journal_style():
        fig, axes = plt.subplots(1, m, figsize=figsize or (4.2 * m, 2.8), squeeze=False)
        for k in range(m):
            ax = axes[0, k]
            labs = res.model.mode_labels[k]
            cols = parula_colors(max(2, S[k].shape[1]) + 1)
            for i in range(S[k].shape[1]):
                ax.plot(idx, S[k][:, i, i], color=PALETTE[i % len(PALETTE)], lw=0.8, label=labs[i])
            ax.set_title(f"{res.model.mode_names[k]}: diag $\\Sigma_{{{k + 1},t}}$")
            ax.legend(ncol=min(3, len(labs)))
            del cols
        if title:
            fig.suptitle(title)
        fig.tight_layout()
    return fig


def plot_residual_acf(res, nlags: int = 20, level: float = 0.95, figsize=(6.5, 3.0),
                      title: Optional[str] = "ACF of quadratic-form residuals"):
    """``rho_hat(l)`` of ``u_t = x_t' H_t^{-1} x_t - d`` with parameter-corrected bands
    ``+/- z sqrt(Psi_ll / T)`` (Theorem 5.1) and naive ``+/- z / sqrt(T)`` bands."""
    import matplotlib.pyplot as plt
    from scipy import stats

    df = res.residual_acf(nlags)
    z = stats.norm.ppf(0.5 + level / 2)
    with journal_style():
        fig, ax = plt.subplots(figsize=figsize)
        ax.vlines(df.index, 0, df["acf"], color=PALETTE[0], lw=1.6)
        ax.plot(df.index, df["acf"], "o", color=PALETTE[0], ms=3.5)
        ax.fill_between(df.index, -z * df["se"], z * df["se"], color=PALETTE[2], alpha=0.18,
                        label=r"$\pm z\sqrt{\hat\Psi_{\ell\ell}/T}$ (Thm 5.1)")
        ax.plot(df.index, z * df["se_naive"], ls="--", color="#777", lw=0.8, label=r"$\pm z/\sqrt{T}$")
        ax.plot(df.index, -z * df["se_naive"], ls="--", color="#777", lw=0.8)
        ax.axhline(0, color="#444", lw=0.6)
        ax.set_xlabel("Lag $\\ell$")
        ax.set_ylabel(r"$\hat\rho(\ell)$")
        ax.legend(loc="upper right")
        if title:
            ax.set_title(title)
        fig.tight_layout()
    return fig


def plot_spillover_intensity(res, level: float = 0.95, figsize=None,
                             title: Optional[str] = "Spillover intensities (eq. 4.1) with delta-method CIs"):
    """Bar chart of ``pi^A_k`` and ``pi^B_k`` with Theorem 4.2 confidence intervals."""
    import matplotlib.pyplot as plt

    df = res.spillover_intensity(level=level)
    modes = sorted(df["mode"].unique())
    x = np.arange(len(modes))
    w = 0.36
    with journal_style():
        fig, ax = plt.subplots(figsize=figsize or (max(4.0, 1.5 * len(modes) + 2), 3.0))
        for s, (kind, col) in enumerate((("A", PALETTE[0]), ("B", PALETTE[1]))):
            sub = df[df["factor"] == kind].set_index("mode").loc[modes]
            err = np.vstack([sub["intensity"] - sub["ci low"], sub["ci high"] - sub["intensity"]])
            ax.bar(x + (s - 0.5) * w, sub["intensity"], w, color=col, alpha=0.85,
                   label=("ARCH " if kind == "A" else "GARCH ") + r"$\pi^{%s}_k$" % kind)
            ax.errorbar(x + (s - 0.5) * w, sub["intensity"], yerr=err, fmt="none", ecolor="#222", capsize=3, lw=0.8)
        ax.set_xticks(x)
        ax.set_xticklabels([res.model.mode_names[k - 1] for k in modes])
        ax.set_ylabel("Off-diagonal share of $\\|\\cdot\\|_F^2$")
        ax.set_ylim(bottom=0)
        ax.legend()
        if title:
            ax.set_title(title)
        fig.tight_layout()
    return fig


def plot_covariance_heatmap(res, date=None, which: str = "correlation", colorscale: str = "Parula",
                            figsize=(5.2, 4.4), title: Optional[str] = None):
    """Heatmap of ``H_t`` (or the correlation matrix) at ``date`` (default: last observation)."""
    import matplotlib.pyplot as plt

    idx = _time_axis(res)
    t = len(idx) - 1 if date is None else (idx.get_loc(pd.Timestamp(date)) if not isinstance(idx, pd.RangeIndex) else int(date))
    M = res.H[t]
    if which.startswith("corr"):
        sd = np.sqrt(np.diag(M))
        M = M / np.outer(sd, sd)
    lab = res.model.cell_labels
    with journal_style():
        fig, ax = plt.subplots(figsize=figsize)
        im = ax.imshow(M, cmap=get_cmap(colorscale), vmin=-1 if which.startswith("corr") else None,
                       vmax=1 if which.startswith("corr") else None)
        ax.grid(False)
        ax.set_xticks(range(len(lab)))
        ax.set_yticks(range(len(lab)))
        fs = 8 if len(lab) <= 12 else 5.5
        ax.set_xticklabels(lab, rotation=90, fontsize=fs)
        ax.set_yticklabels(lab, fontsize=fs)
        if len(lab) <= 8:
            for i in range(len(lab)):
                for j in range(len(lab)):
                    rgba = im.cmap(im.norm(M[i, j]))
                    lum = 0.299 * rgba[0] + 0.587 * rgba[1] + 0.114 * rgba[2]
                    ax.text(j, i, f"{M[i, j]:.2f}", ha="center", va="center", fontsize=7.5,
                            color="black" if lum > 0.55 else "white")
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        ax.set_title(title or f"Conditional {which} at {idx[t].date() if hasattr(idx[t], 'date') else idx[t]}")
        fig.tight_layout()
    return fig


def plot_covariance_surface(res, pair=(0, 1), colorscale: str = "Parula", stride: int = 1):
    """Interactive plotly surface of the conditional correlation matrix through time
    (x = cell, y = time, z = correlation of ``pair[0]`` with each cell). Requires ``plotly``."""
    try:
        import plotly.graph_objects as go
    except ImportError as exc:  # pragma: no cover
        raise ImportError("plot_covariance_surface needs plotly: pip install plotly") from exc
    R = res.conditional_correlation()[::stride]
    idx = _time_axis(res)[::stride]
    i0 = pair[0]
    z = R[:, i0, :]
    fig = go.Figure(go.Surface(z=z, x=res.model.cell_labels, y=[str(s)[:10] for s in idx],
                               colorscale=resolve_colorscale(colorscale)))
    fig.update_layout(title=f"Conditional correlations of {res.model.cell_labels[i0]} with every cell",
                      scene=dict(xaxis_title="Cell", yaxis_title="Time", zaxis_title="Correlation"),
                      template="plotly_white", height=600)
    return fig


def plot_diagnostics(res, nlags: int = 20, figsize=(9.5, 6.0)):
    """Four-panel diagnostic figure: quadratic residuals, their ACF with Theorem 5.1 bands,
    a chi-square QQ plot of ``s_t = u_t + d`` and the histogram of standardised residuals."""
    import matplotlib.pyplot as plt
    from scipy import stats

    s = res.quadratic_residuals + res.d
    idx = _time_axis(res)
    acf = res.residual_acf(nlags)
    eta = res.std_resid().to_numpy().ravel()
    with journal_style():
        fig, ax = plt.subplots(2, 2, figsize=figsize)
        a = ax[0, 0]
        a.plot(idx, s, color=PALETTE[0], lw=0.5)
        a.axhline(res.d, color=PALETTE[1], lw=0.8, ls="--", label=f"E = d = {res.d}")
        a.set_title(r"$s_t = x_t^\top \tilde H_t^{-1} x_t$")
        a.legend()
        a = ax[0, 1]
        a.vlines(acf.index, 0, acf["acf"], color=PALETTE[0], lw=1.5)
        a.fill_between(acf.index, -1.96 * acf["se"], 1.96 * acf["se"], color=PALETTE[2], alpha=0.2)
        a.axhline(0, color="#444", lw=0.6)
        a.set_title(r"ACF of $u_t$ with Theorem 5.1 bands")
        a.set_xlabel("Lag")
        a = ax[1, 0]
        q = np.sort(s)
        pp = (np.arange(1, len(q) + 1) - 0.5) / len(q)
        th = stats.chi2.ppf(pp, res.d)
        a.plot(th, q, ".", ms=2.5, color=PALETTE[0])
        lim = [0, max(th.max(), q.max())]
        a.plot(lim, lim, color=PALETTE[1], lw=0.8)
        a.set_title(r"$\chi^2_d$ QQ plot of $s_t$")
        a.set_xlabel("Theoretical quantile")
        a.set_ylabel("Sample quantile")
        a = ax[1, 1]
        a.hist(eta, bins=60, density=True, color="#c9d6ea", edgecolor="white")
        g = np.linspace(-5, 5, 300)
        a.plot(g, stats.norm.pdf(g), color=PALETTE[1], lw=1.0, label="N(0,1)")
        a.set_xlim(-6, 6)
        a.set_title(r"Standardised residuals $\hat\eta_t$")
        a.legend()
        fig.tight_layout()
    return fig


def plot_rejection_curves(table: pd.DataFrame, x: str, y: str = "rejection", by: str = "label",
                          panel: Optional[str] = None, level: float = 0.05, figsize=None, xlabel=None,
                          title: Optional[str] = None):
    """Monte Carlo rejection-rate curves as in Figures 1-2 of the paper.

    ``table`` has columns ``x``, ``y``, ``by`` and optionally ``panel`` (e.g. ``T``).
    """
    import matplotlib.pyplot as plt

    panels = [None] if panel is None else list(dict.fromkeys(table[panel]))
    markers = ["*", "x", "D", "+", "o", "s"]
    with journal_style():
        fig, axes = plt.subplots(1, len(panels), figsize=figsize or (3.4 * len(panels), 3.0), squeeze=False, sharey=True)
        for a, pv in enumerate(panels):
            ax = axes[0, a]
            sub = table if pv is None else table[table[panel] == pv]
            for s, (lab, g) in enumerate(sub.groupby(by, sort=False)):
                ax.plot(g[x], g[y], marker=markers[s % len(markers)], ms=5, lw=1.0, color=PALETTE[s % len(PALETTE)],
                        label=str(lab), mfc="none" if markers[s % len(markers)] in "Do" else None)
            ax.axhline(level, ls="--", color="#555", lw=0.8)
            ax.set_ylim(-0.02, 1.02)
            ax.set_xlabel(xlabel or x)
            if pv is not None:
                ax.set_title(f"{panel} = {pv}")
        axes[0, 0].set_ylabel("Empirical rejection rate")
        axes[0, -1].legend(loc="lower right")
        if title:
            fig.suptitle(title)
        fig.tight_layout()
    return fig


def plot_cumulative_returns(returns: pd.DataFrame, figsize=(7.2, 3.4),
                            title: Optional[str] = "Cumulative returns of constrained minimum-variance portfolios"):
    """Cumulative (simple-sum, %) portfolio returns, as in Figure 4 of the paper."""
    import matplotlib.pyplot as plt

    cum = returns.cumsum()
    with journal_style():
        fig, ax = plt.subplots(figsize=figsize)
        for s, c in enumerate(cum.columns):
            ax.plot(cum.index, cum[c], lw=1.6 if s == 0 else 1.0, color=PALETTE[s % len(PALETTE)], label=c)
        ax.axhline(0, color="#666", lw=0.6)
        ax.set_ylabel("Cumulative return (%)")
        ax.set_xlabel("Date")
        ax.legend(ncol=4, loc="upper left")
        if title:
            ax.set_title(title)
        fig.tight_layout()
    return fig
