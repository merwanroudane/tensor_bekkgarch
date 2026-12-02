"""Tensor algebra helpers used throughout the package.

Author: Dr Merwan Roudane <merwanroudane920@gmail.com>

Conventions (Gong & Jiang, Section 1 "Notation")
-------------------------------------------------
* ``vec(X)`` stacks the mode-1 fibres in the order of modes 2, ..., m, i.e. it
  is column-major (Fortran) vectorisation: ``X.reshape(-1, order="F")``.
* Global Kronecker matrices are ``M = M_m (x) ... (x) M_1`` (eq. 2.2), so that
  ``vec(X x_1 M_1 ... x_m M_m) = M vec(X)`` (eq. 2.3).
* The cell index of Remark 2.1 is
  ``nu(i_1..i_m) = 1 + sum_k (i_k - 1) prod_{l<k} d_l`` (1-based); in 0-based
  NumPy indexing this is ``np.ravel_multi_index(idx, dims, order="F")``.
"""
from __future__ import annotations

from functools import reduce
from typing import Sequence

import numpy as np

__all__ = [
    "vec",
    "unvec",
    "kron_modes",
    "unfold",
    "fold",
    "mode_product",
    "multi_mode_product",
    "cell_index",
    "partial_trace",
]


def vec(X: np.ndarray) -> np.ndarray:
    """Column-major vectorisation ``vec(X)`` (mode-1 index runs fastest).

    Examples
    --------
    >>> import numpy as np
    >>> vec(np.array([[1, 2], [3, 4]]))
    array([1, 3, 2, 4])
    """
    return np.asarray(X).reshape(-1, order="F")


def unvec(x: np.ndarray, dims: Sequence[int]) -> np.ndarray:
    """Inverse of :func:`vec` for a tensor with mode dimensions ``dims``.

    Examples
    --------
    >>> unvec([1, 3, 2, 4], (2, 2))
    array([[1, 2],
           [3, 4]])
    """
    return np.asarray(x).reshape(tuple(dims), order="F")


def kron_modes(mats: Sequence[np.ndarray]) -> np.ndarray:
    """Global matrix ``M_m (x) ... (x) M_1`` from the list ``[M_1, ..., M_m]`` (eq. 2.2).

    Examples
    --------
    >>> import numpy as np
    >>> kron_modes([np.eye(2), 2 * np.eye(3)]).shape
    (6, 6)
    """
    mats = [np.atleast_2d(np.asarray(M, dtype=float)) for M in mats]
    return reduce(lambda acc, M: np.kron(M, acc), mats[1:], mats[0])


def unfold(X: np.ndarray, k: int) -> np.ndarray:
    """Mode-``k`` unfolding ``X_(k)`` (0-based ``k``), Kolda & Bader (2009) ordering.

    Columns are ordered with the remaining modes in increasing order and the
    lowest remaining mode running fastest, so that
    ``(X x_1 A_1 ... x_m A_m)_(k) = A_k X_(k) (A_{-k})^T`` with
    ``A_{-k} = A_m (x) ... (x) A_{k+1} (x) A_{k-1} (x) ... (x) A_1``.

    Examples
    --------
    >>> import numpy as np
    >>> unfold(np.arange(8).reshape(2, 2, 2, order="F"), 0)
    array([[0, 2, 4, 6],
           [1, 3, 5, 7]])
    """
    X = np.asarray(X)
    return np.moveaxis(X, k, 0).reshape(X.shape[k], -1, order="F")


def fold(M: np.ndarray, k: int, dims: Sequence[int]) -> np.ndarray:
    """Inverse of :func:`unfold`.

    Examples
    --------
    >>> import numpy as np
    >>> X = np.random.default_rng(0).normal(size=(2, 3, 4))
    >>> np.allclose(fold(unfold(X, 1), 1, X.shape), X)
    True
    """
    dims = list(dims)
    shp = [dims[k]] + [d for i, d in enumerate(dims) if i != k]
    return np.moveaxis(np.asarray(M).reshape(shp, order="F"), 0, k)


def mode_product(X: np.ndarray, M: np.ndarray, k: int) -> np.ndarray:
    """Mode-``k`` product ``X x_k M`` (Kolda & Bader, 2009; Section 2.1 of the paper).

    Examples
    --------
    >>> import numpy as np
    >>> X = np.ones((2, 3)); M = np.ones((4, 2))
    >>> mode_product(X, M, 0).shape
    (4, 3)
    """
    X = np.asarray(X)
    dims = list(X.shape)
    dims[k] = M.shape[0]
    return fold(np.asarray(M) @ unfold(X, k), k, dims)


def multi_mode_product(X: np.ndarray, mats: Sequence[np.ndarray]) -> np.ndarray:
    """``X x_1 M_1 x_2 ... x_m M_m`` (eq. 2.3).

    Examples
    --------
    >>> import numpy as np
    >>> X = np.random.default_rng(1).normal(size=(2, 3))
    >>> A1, A2 = np.eye(2) * 2, np.eye(3)
    >>> np.allclose(multi_mode_product(X, [A1, A2]), 2 * X)
    True
    """
    out = np.asarray(X)
    for k, M in enumerate(mats):
        out = mode_product(out, M, k)
    return out


def cell_index(idx: Sequence[int], dims: Sequence[int]) -> int:
    """0-based vectorisation index ``nu(i_1, ..., i_m) - 1`` of Remark 2.1.

    Examples
    --------
    >>> cell_index((1, 0), (2, 2))
    1
    >>> cell_index((0, 1), (2, 2))
    2
    """
    return int(np.ravel_multi_index(tuple(idx), tuple(dims), order="F"))


def partial_trace(H: np.ndarray, dims: Sequence[int], k: int) -> np.ndarray:
    """Mode-``k`` marginal covariance: partial trace of ``H`` over all modes but ``k``.

    Implements the display below eq. (2.5):
    ``(Sigma_k)_{ij} = sum_{a_{-k}} H_{nu(i,a_{-k}), nu(j,a_{-k})}``.
    ``H`` may be ``(d, d)`` or a stack ``(T, d, d)``.

    Examples
    --------
    >>> import numpy as np
    >>> S1, S2 = np.array([[2., .5], [.5, 1.]]), np.eye(3)
    >>> H = np.kron(S2, S1)
    >>> np.allclose(partial_trace(H, (2, 3), 0), 3 * S1)
    True
    """
    dims = tuple(int(d) for d in dims)
    m = len(dims)
    H = np.asarray(H)
    lead = H.shape[:-2]
    # Fortran-order reshape: row index (i_1..i_m), column index (j_1..j_m).
    # In C-order reshape of the last axis the slowest index is i_m, so reverse.
    rdims = dims[::-1]
    Ht = H.reshape(lead + rdims + rdims)
    nl = len(lead)
    # axis of mode k in the reversed layout
    ak = m - 1 - k
    row_axes = list(range(nl, nl + m))
    col_axes = list(range(nl + m, nl + 2 * m))
    letters = "abcdefghijklmnopqrstuvwxyz"
    lead_l = "ABCDEFGH"[:nl]
    r = [letters[i] for i in range(m)]
    c = [letters[m + i] for i in range(m)]
    for i in range(m):
        if i != ak:
            c[i] = r[i]  # trace over this mode
    out = lead_l + r[ak] + c[ak]
    expr = lead_l + "".join(r) + "".join(c) + "->" + out
    del row_axes, col_axes
    return np.einsum(expr, Ht)
