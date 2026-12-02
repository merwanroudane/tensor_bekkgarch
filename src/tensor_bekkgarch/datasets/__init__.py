"""Real datasets shipped with (or downloadable through) ``tensor_bekkgarch``.

Author: Dr Merwan Roudane <merwanroudane920@gmail.com>

* :func:`load_fx_weekly` -- shipped, public domain (FRED / Federal Reserve H.10).
* :func:`fx_matrix_returns` -- the 2 x 2 currency matrix of Section 8.1 built from it.
* :func:`load_currency_futures` -- downloads the CME futures used in the paper
  (Yahoo Finance via ``yfinance``); not redistributed.
* :func:`load_french_international` -- downloads Fama-French international
  Size x Book-to-Market portfolios and returns a region x size x value tensor;
  not redistributed (Kenneth R. French Data Library).
"""
from __future__ import annotations

import io
import os
import zipfile
from importlib import resources
from typing import Optional, Sequence

import numpy as np
import pandas as pd

__all__ = [
    "load_fx_weekly",
    "fx_matrix_returns",
    "load_currency_futures",
    "load_french_international",
    "FX_DESCR",
]

FX_DESCR = """Weekly spot exchange rates (USD per unit of foreign currency), 2000-12-29 to 2026-09-04.

Source   : Federal Reserve Board H.10 release via FRED (St. Louis Fed); public domain.
Series   : JPY = 1/DEXJPUS, CHF = 1/DEXSZUS, AUD = DEXUSAL, CAD = 1/DEXCAUS
           (quoted like CME futures 6J, 6S, 6A, 6C: USD price of one unit).
Frequency: weekly, last available noon buying rate of each Friday-ending week.
Rows     : 1341 weekly prices -> 1340 weekly log returns (2001-01-05 .. 2026-09-04),
           the same span and count as Application 1 of Gong & Jiang (2026).
Build    : tools/build_fx_dataset.py in the source repository.
"""


def load_fx_weekly(as_frame: bool = True):
    """Weekly FX price levels (JPY, CHF, AUD, CAD in USD), shipped with the package.

    Examples
    --------
    >>> px = load_fx_weekly()
    >>> px.shape
    (1341, 4)
    """
    with resources.files(__package__).joinpath("fx_weekly.csv.gz").open("rb") as fh:
        df = pd.read_csv(fh, compression="gzip", index_col=0, parse_dates=True)
    return df if as_frame else df.to_numpy()


def _log_returns(px: pd.DataFrame) -> pd.DataFrame:
    return (100.0 * np.log(px).diff()).dropna()


def fx_matrix_returns(prices: Optional[pd.DataFrame] = None, start: str = "2001-01-01", end: str = "2026-09-04"):
    """Weekly log returns (%) of the 2 x 2 currency matrix of Section 8.1, in vec order.

    The matrix is ``[[JPY, CHF], [AUD, CAD]]``: rows = currency group (funding,
    commodity), columns = position within group. ``vec`` stacks columns, so the
    returned columns are ``JPY, AUD, CHF, CAD``.

    Examples
    --------
    >>> r = fx_matrix_returns()
    >>> list(r.columns), len(r)
    (['JPY', 'AUD', 'CHF', 'CAD'], 1340)
    """
    px = load_fx_weekly() if prices is None else prices
    r = _log_returns(px).loc[start:end]
    return r[["JPY", "AUD", "CHF", "CAD"]]


def load_currency_futures(start: str = "2000-12-01", end: str = "2026-09-05", weekly: bool = True):
    """Download CME currency futures (6J, 6S, 6A, 6C) from Yahoo Finance, as in the paper.

    Requires ``pip install yfinance`` and an internet connection. Returns weekly
    (Friday) closing prices with columns ``JPY, CHF, AUD, CAD``. Yahoo data are not
    redistributable, so they are not shipped.
    """
    try:
        import yfinance as yf
    except ImportError as exc:  # pragma: no cover
        raise ImportError("load_currency_futures needs yfinance: pip install yfinance") from exc
    tick = {"6J=F": "JPY", "6S=F": "CHF", "6A=F": "AUD", "6C=F": "CAD"}
    d = yf.download(list(tick), start=start, end=end, auto_adjust=True, progress=False)["Close"]
    d = d.rename(columns=tick)[["JPY", "CHF", "AUD", "CAD"]]
    return d.resample("W-FRI").last() if weekly else d


_FRENCH = "https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/{}_6_Portfolios_ME_BE-ME_Daily_CSV.zip"
_REGIONS = ("North_America", "Europe", "Japan", "Asia_Pacific_ex_Japan")


def _read_french_zip(raw: bytes) -> pd.DataFrame:
    z = zipfile.ZipFile(io.BytesIO(raw))
    txt = z.read(z.namelist()[0]).decode("latin-1")
    lines = txt.splitlines()
    start = next(i for i, l in enumerate(lines) if l.strip().startswith(",SMALL"))
    body = [lines[start]]
    for l in lines[start + 1:]:
        if not l.strip() or not l.strip()[0].isdigit():
            break
        body.append(l)
    df = pd.read_csv(io.StringIO("\n".join(body)), index_col=0)
    df.index = pd.to_datetime(df.index.astype(str).str.strip(), format="%Y%m%d")
    df.columns = [c.strip() for c in df.columns]
    df = df.astype(float).replace(-99.99, np.nan)
    return df


def load_french_international(regions: Sequence[str] = _REGIONS, start: Optional[str] = None,
                              end: Optional[str] = None, cache_dir: Optional[str] = None):
    """Download daily Fama-French 2 x 3 Size x B/M portfolios for several regions and stack
    them into a region x size x value tensor.

    Returns ``(X, labels)``: ``X`` is a DataFrame ``(T, d)`` in vec order (region index
    fastest, then size, then value), and ``labels`` the per-mode level names. Only dates
    on which every region has data are kept. Data: Kenneth R. French Data Library
    (downloaded on demand, cached under ``cache_dir`` or ``~/.tensor_bekkgarch``).
    """
    import urllib.request

    cache_dir = cache_dir or os.path.join(os.path.expanduser("~"), ".tensor_bekkgarch")
    os.makedirs(cache_dir, exist_ok=True)
    frames = {}
    for reg in regions:
        path = os.path.join(cache_dir, f"{reg}_6_daily.zip")
        if not os.path.exists(path):
            with urllib.request.urlopen(_FRENCH.format(reg), timeout=120) as r:
                raw = r.read()
            with open(path, "wb") as fh:
                fh.write(raw)
        with open(path, "rb") as fh:
            frames[reg] = _read_french_zip(fh.read())
    cols_size = {"SMALL": "Small", "BIG": "Big"}
    sizes = ["Small", "Big"]
    values = ["Growth", "Neutral", "Value"]
    std_cols = {"SMALL LoBM": ("Small", "Growth"), "ME1 BM2": ("Small", "Neutral"), "SMALL HiBM": ("Small", "Value"),
                "BIG LoBM": ("Big", "Growth"), "ME2 BM2": ("Big", "Neutral"), "BIG HiBM": ("Big", "Value")}
    del cols_size
    reg_names = {"North_America": "N.America", "Europe": "Europe", "Japan": "Japan", "Asia_Pacific_ex_Japan": "AsiaPac"}
    panel = {}
    for reg, df in frames.items():
        for c, (s, v) in std_cols.items():
            panel[(reg_names.get(reg, reg), s, v)] = df[c]
    wide = pd.DataFrame(panel).dropna()
    if start:
        wide = wide.loc[start:]
    if end:
        wide = wide.loc[:end]
    rl = [reg_names.get(r, r) for r in regions]
    cols = []
    for v in values:
        for s in sizes:
            for r in rl:
                cols.append((r, s, v))
    X = wide[cols]
    X.columns = [f"{r}|{s}|{v}" for (r, s, v) in cols]
    return X, [rl, sizes, values]
