"""Normalised Kronecker parameterisation of the T-BEKK model.

Author: Dr Merwan Roudane <merwanroudane920@gmail.com>

Implements eq. (2.2) and Assumption 2.4 of Gong & Jiang (2026):

* ``Omega_k = C_k C_k^T`` with ``C_k`` lower triangular, positive diagonal (2.4-i);
* ``(C_k)_11 = (A_k)_11 = (B_k)_11 = 1`` for ``k >= 2`` and
  ``(A_1)_11 > 0``, ``(B_1)_11 > 0`` (2.4-ii).

The free-parameter vector ``theta`` is ordered mode by mode and, inside each
mode, as ``vech(C_k)`` (lower triangle, column-major), ``vec(A_k)``,
``vec(B_k)`` with the normalised ``(1, 1)`` entries removed for ``k >= 2``.
This is exactly the row order of Table 1 / Table 2 of the paper; for a
``2 x 2`` matrix it gives the 19 free parameters reported there.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional, Sequence, Tuple

import numpy as np

from ._tensor import kron_modes

__all__ = ["TBEKKParams", "spectral_radius_bekk", "n_free_params"]


def n_free_params(dims: Sequence[int]) -> int:
    """Number of free T-BEKK parameters for mode dimensions ``dims``.

    Equals ``sum_k [d_k(d_k+1)/2 + 2 d_k^2] - 3(m-1)``.

    Examples
    --------
    >>> n_free_params((2, 2))
    19
    >>> n_free_params((4,))   # classical BEKK(1,1) with d = 4
    42
    """
    dims = [int(d) for d in dims]
    p = sum(d * (d + 1) // 2 + 2 * d * d for d in dims)
    return p - 3 * (len(dims) - 1)


def _bekk_operator_matrix(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    return np.kron(A, A) + np.kron(B, B)


def spectral_radius_bekk(A: np.ndarray, B: Optional[np.ndarray] = None) -> float:
    """Spectral radius ``rho(A (x) A + B (x) B)`` of condition (2.7).

    Uses the identity ``(A (x) A) vec(X) = vec(A X A^T)``: for ``d <= 20`` the
    ``d^2 x d^2`` matrix is formed and its eigenvalues computed; for larger ``d``
    an ARPACK iteration on the linear map ``X -> A X A^T + B X B^T`` is used.

    Examples
    --------
    >>> import numpy as np
    >>> round(spectral_radius_bekk(0.3 * np.eye(3), 0.9 * np.eye(3)), 4)
    0.9
    """
    A = np.asarray(A, dtype=float)
    d = A.shape[0]
    if B is None:
        B = np.zeros_like(A)
    B = np.asarray(B, dtype=float)
    if d <= 20:
        ev = np.linalg.eigvals(_bekk_operator_matrix(A, B))
        return float(np.max(np.abs(ev)))
    from scipy.sparse.linalg import LinearOperator, eigs

    def mv(v):
        X = v.reshape(d, d, order="F")
        return (A @ X @ A.T + B @ X @ B.T).reshape(-1, order="F")

    op = LinearOperator((d * d, d * d), matvec=mv, dtype=float)
    try:
        val = eigs(op, k=1, which="LM", return_eigenvectors=False, tol=1e-8, maxiter=5000)
        return float(np.abs(val[0]))
    except Exception:  # pragma: no cover - fallback power iteration on PSD cone
        X = np.eye(d)
        r = 0.0
        for _ in range(2000):
            Y = A @ X @ A.T + B @ X @ B.T
            nrm = np.linalg.norm(Y)
            r = nrm / np.linalg.norm(X)
            X = Y / nrm
        return float(r)


@dataclass
class TBEKKParams:
    """Container for the mode-specific T-BEKK factors ``{C_k, A_k, B_k}``.

    Parameters
    ----------
    dims : sequence of int
        Mode dimensions ``(d_1, ..., d_m)``.
    C, A, B : list of ndarray
        Mode-specific factors, ``C[k]`` lower triangular ``d_k x d_k``.

    Examples
    --------
    >>> import numpy as np
    >>> p = TBEKKParams.paper_design()
    >>> p.theta.size
    19
    >>> round(p.spectral_radius(), 4) < 1
    True
    """

    dims: Tuple[int, ...]
    C: List[np.ndarray]
    A: List[np.ndarray]
    B: List[np.ndarray]
    _index: Optional[list] = field(default=None, repr=False)

    def __post_init__(self):
        self.dims = tuple(int(d) for d in self.dims)
        self.C = [np.array(c, dtype=float) for c in self.C]
        self.A = [np.array(a, dtype=float) for a in self.A]
        self.B = [np.array(b, dtype=float) for b in self.B]
        if not (len(self.C) == len(self.A) == len(self.B) == len(self.dims)):
            raise ValueError("C, A and B must each contain one matrix per mode.")
        for k, d in enumerate(self.dims):
            for nm, M in (("C", self.C[k]), ("A", self.A[k]), ("B", self.B[k])):
                if M.shape != (d, d):
                    raise ValueError(f"{nm}[{k}] has shape {M.shape}, expected {(d, d)}.")
            self.C[k] = np.tril(self.C[k])

    # ------------------------------------------------------------------ layout
    @property
    def m(self) -> int:
        return len(self.dims)

    @property
    def d(self) -> int:
        return int(np.prod(self.dims))

    @staticmethod
    def free_index(dims: Sequence[int]) -> list:
        """List of ``(mode, kind, i, j)`` for each free parameter (0-based i, j)."""
        out = []
        for k, dk in enumerate(dims):
            # vech(C_k): lower triangle, column-major
            for j in range(dk):
                for i in range(j, dk):
                    if k >= 1 and i == 0 and j == 0:
                        continue
                    out.append((k, "C", i, j))
            for kind in ("A", "B"):
                for j in range(dk):
                    for i in range(dk):
                        if k >= 1 and i == 0 and j == 0:
                            continue
                        out.append((k, kind, i, j))
        return out

    @property
    def index(self) -> list:
        if self._index is None:
            self._index = self.free_index(self.dims)
        return self._index

    @staticmethod
    def names_for(dims: Sequence[int]) -> List[str]:
        return [f"{kind}{k + 1}({i + 1},{j + 1})" for (k, kind, i, j) in TBEKKParams.free_index(dims)]

    @property
    def names(self) -> List[str]:
        return self.names_for(self.dims)

    # --------------------------------------------------------------- theta io
    @property
    def theta(self) -> np.ndarray:
        mats = {"C": self.C, "A": self.A, "B": self.B}
        return np.array([mats[kind][k][i, j] for (k, kind, i, j) in self.index], dtype=float)

    @classmethod
    def from_theta(cls, theta: np.ndarray, dims: Sequence[int]) -> "TBEKKParams":
        dims = tuple(int(d) for d in dims)
        idx = cls.free_index(dims)
        theta = np.asarray(theta, dtype=float)
        if theta.size != len(idx):
            raise ValueError(f"theta has {theta.size} entries, expected {len(idx)} for dims={dims}.")
        C = [np.zeros((d, d)) for d in dims]
        A = [np.zeros((d, d)) for d in dims]
        B = [np.zeros((d, d)) for d in dims]
        for k in range(1, len(dims)):
            C[k][0, 0] = A[k][0, 0] = B[k][0, 0] = 1.0
        mats = {"C": C, "A": A, "B": B}
        for val, (k, kind, i, j) in zip(theta, idx):
            mats[kind][k][i, j] = val
        out = cls(dims, C, A, B)
        out._index = idx
        return out

    @classmethod
    def from_matrices(cls, Omega=None, A=None, B=None, C=None, normalize: bool = True) -> "TBEKKParams":
        """Build from mode-specific matrices (``Omega`` or ``C``) and normalise (Assumption 2.4)."""
        if C is None:
            if Omega is None:
                raise ValueError("Give either Omega (list) or C (list).")
            C = [np.linalg.cholesky(np.asarray(O, dtype=float)) for O in Omega]
        dims = tuple(np.asarray(c).shape[0] for c in C)
        out = cls(dims, list(C), list(A), list(B))
        return out.normalized() if normalize else out

    @classmethod
    def paper_design(cls) -> "TBEKKParams":
        """True parameter values of the Monte Carlo design (7.1), Section 7.1."""
        C1 = np.array([[0.7, 0.0], [0.5, 0.4]])
        A1 = np.array([[0.4, -0.1], [0.2, 0.4]])
        B1 = np.array([[0.5, 0.2], [-0.15, 0.6]])
        C2 = np.array([[1.0, 0.0], [0.4, 0.8]])
        A2 = np.array([[1.0, 0.3], [-0.3, 0.7]])
        B2 = np.array([[1.0, -0.3], [0.4, 0.8]])
        return cls((2, 2), [C1, C2], [A1, A2], [B1, B2])

    # ------------------------------------------------------------ normalise
    def normalized(self) -> "TBEKKParams":
        """Return an equivalent parameter set satisfying Assumption 2.4 (i)-(ii).

        Scale indeterminacy ``Omega_i -> c Omega_i, Omega_j -> Omega_j / c`` (Section 2.3)
        is removed by moving the ``(1,1)`` entries of modes ``k >= 2`` into mode 1;
        the global sign of ``A`` and ``B`` is fixed by ``(A_1)_11 > 0``, ``(B_1)_11 > 0``.
        """
        C = [np.array(c, dtype=float) for c in self.C]
        A = [np.array(a, dtype=float) for a in self.A]
        B = [np.array(b, dtype=float) for b in self.B]
        for k in range(self.m):
            # Cholesky form with positive diagonal
            Om = C[k] @ C[k].T
            C[k] = np.linalg.cholesky(Om + 1e-300 * np.eye(Om.shape[0]))
        for k in range(1, self.m):
            c = C[k][0, 0]
            C[k] = C[k] / c
            C[0] = C[0] * c
            for M in (A, B):
                a = M[k][0, 0]
                if abs(a) < 1e-12:
                    raise ValueError(
                        "Normalisation (A_k)_11 = 1 / (B_k)_11 = 1 is impossible: entry is zero "
                        f"in mode {k + 1}. Permute the coordinates of that mode."
                    )
                M[k] = M[k] / a
                M[0] = M[0] * a
        if A[0][0, 0] < 0:
            A[0] = -A[0]
        if B[0][0, 0] < 0:
            B[0] = -B[0]
        return TBEKKParams(self.dims, C, A, B)

    # --------------------------------------------------------- global matrices
    @property
    def Omega_modes(self) -> List[np.ndarray]:
        return [c @ c.T for c in self.C]

    @property
    def Omega(self) -> np.ndarray:
        """Global intercept ``Omega = Omega_m (x) ... (x) Omega_1`` (eq. 2.2)."""
        return kron_modes(self.Omega_modes)

    @property
    def A_global(self) -> np.ndarray:
        """Global ARCH matrix ``A = A_m (x) ... (x) A_1`` (eq. 2.2)."""
        return kron_modes(self.A)

    @property
    def B_global(self) -> np.ndarray:
        """Global GARCH matrix ``B = B_m (x) ... (x) B_1`` (eq. 2.2)."""
        return kron_modes(self.B)

    def spectral_radius(self) -> float:
        """``rho(A (x) A + B (x) B)`` of the stationarity condition (2.7)."""
        return spectral_radius_bekk(self.A_global, self.B_global)

    def unconditional_cov(self) -> np.ndarray:
        """``E(x_t x_t^T) = sum_j B^j ... `` solved from ``vec S = (I - A(x)A - B(x)B)^{-1} vec Omega``."""
        A, B, Om = self.A_global, self.B_global, self.Omega
        d = A.shape[0]
        if d <= 20:
            M = np.eye(d * d) - _bekk_operator_matrix(A, B)
            s = np.linalg.solve(M, Om.reshape(-1, order="F"))
            S = s.reshape(d, d, order="F")
        else:
            S = Om.copy()
            for _ in range(20000):
                S_new = Om + A @ S @ A.T + B @ S @ B.T
                if np.max(np.abs(S_new - S)) < 1e-12 * (1 + np.max(np.abs(S))):
                    S = S_new
                    break
                S = S_new
        return 0.5 * (S + S.T)

    # ----------------------------------------------------------- derivatives
    def derivative_arrays(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """``dOmega, dA, dB`` of shape ``(p, d, d)``: derivatives w.r.t. each free parameter.

        ``d Omega / d (C_k)_ij = Omega_m (x)..(x)(E_ij C_k^T + C_k E_ji)(x)..(x) Omega_1``
        and ``d A / d (A_k)_ij = A_m (x)..(x) E_ij (x)..(x) A_1`` (same for ``B``).
        """
        dims, d, idx = self.dims, self.d, self.index
        p = len(idx)
        dOm = np.zeros((p, d, d))
        dA = np.zeros((p, d, d))
        dB = np.zeros((p, d, d))
        Oms = self.Omega_modes
        for r, (k, kind, i, j) in enumerate(idx):
            E = np.zeros((dims[k], dims[k]))
            E[i, j] = 1.0
            if kind == "C":
                mats = list(Oms)
                mats[k] = E @ self.C[k].T + self.C[k] @ E.T
                dOm[r] = kron_modes(mats)
            elif kind == "A":
                mats = list(self.A)
                mats[k] = E
                dA[r] = kron_modes(mats)
            else:
                mats = list(self.B)
                mats[k] = E
                dB[r] = kron_modes(mats)
        return dOm, dA, dB

    def positions(self, mode: int, kind: str, which: str = "off") -> np.ndarray:
        """Positions in ``theta`` of the ``which`` ('off', 'diag', 'all') entries of factor ``kind`` in ``mode`` (1-based)."""
        k = int(mode) - 1
        out = []
        for r, (kk, kd, i, j) in enumerate(self.index):
            if kk != k or kd != kind:
                continue
            if which == "off" and i == j:
                continue
            if which == "diag" and i != j:
                continue
            out.append(r)
        return np.array(out, dtype=int)

    def copy(self) -> "TBEKKParams":
        return TBEKKParams(self.dims, [c.copy() for c in self.C], [a.copy() for a in self.A], [b.copy() for b in self.B])
