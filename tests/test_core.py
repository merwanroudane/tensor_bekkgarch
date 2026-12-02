"""Tests for tensor_bekkgarch (Dr Merwan Roudane)."""
import numpy as np
import pandas as pd
import pytest

import tensor_bekkgarch as tb
from tensor_bekkgarch._core import filter_full, kinds_array, loglik_grad


# ------------------------------------------------------------- tensor algebra
def test_vec_and_mode_product_identity():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(2, 3, 4))
    A = [rng.normal(size=(d, d)) for d in X.shape]
    lhs = tb.vec(tb.multi_mode_product(X, A))
    rhs = tb.kron_modes(A) @ tb.vec(X)            # vec(Y_{t-1}) = A x_{t-1}, eq. (2.3)
    assert np.allclose(lhs, rhs)


def test_unfold_identity():
    rng = np.random.default_rng(1)
    X = rng.normal(size=(2, 3, 4))
    A = [rng.normal(size=(d, d)) for d in X.shape]
    Y = tb.multi_mode_product(X, A)
    for k in range(3):
        Am = tb.kron_modes([A[l] for l in range(3) if l != k])
        assert np.allclose(tb.unfold(Y, k), A[k] @ tb.unfold(X, k) @ Am.T)


def test_cell_index_remark_2_1():
    dims = (2, 3, 4)
    A = [np.random.default_rng(k).normal(size=(d, d)) for k, d in enumerate(dims)]
    G = tb.kron_modes(A)
    i, j = (1, 2, 0), (0, 1, 3)
    val = np.prod([A[k][i[k], j[k]] for k in range(3)])
    assert np.isclose(G[tb.cell_index(i, dims), tb.cell_index(j, dims)], val)


def test_partial_trace_matches_unfolding_expectation():
    rng = np.random.default_rng(2)
    dims = (2, 3)
    L = rng.normal(size=(6, 6))
    H = L @ L.T
    # E(X_(k) X_(k)') for x ~ N(0, H) equals the partial trace (eq. 2.5)
    Z = rng.multivariate_normal(np.zeros(6), H, size=200000)
    emp = np.mean([tb.unfold(tb.unvec(z, dims), 0) @ tb.unfold(tb.unvec(z, dims), 0).T for z in Z[:20000]], axis=0)
    assert np.allclose(tb.partial_trace(H, dims, 0), emp, atol=0.35 * np.abs(H).max())


def test_proposition_2_2():
    """Sigma_{k,t} = c_k Omega_k + A_k X(A_-k'A_-k)X' A_k' + B_k W_{k,B}(H) B_k'  (eq. 2.6)."""
    rng = np.random.default_rng(3)
    P = tb.TBEKKParams.paper_design()
    dims = P.dims
    X = rng.normal(size=dims)
    L = rng.normal(size=(4, 4))
    Hp = L @ L.T
    x = tb.vec(X)
    H = P.Omega + P.A_global @ np.outer(x, x) @ P.A_global.T + P.B_global @ Hp @ P.B_global.T
    for k in range(2):
        o = 1 - k
        cO = np.trace(P.Omega_modes[o])
        Ak, Am = P.A[k], P.A[o]
        Xk = tb.unfold(X, k)
        # weighted partial trace W_{k,B}
        BtB = P.B[o].T @ P.B[o]
        W = np.zeros((2, 2))
        for i in range(2):
            for j in range(2):
                s = 0.0
                for a in range(2):
                    for b in range(2):
                        ii = [0, 0]; jj = [0, 0]
                        ii[k], ii[o] = i, a
                        jj[k], jj[o] = j, b
                        s += BtB[a, b] * Hp[tb.cell_index(ii, dims), tb.cell_index(jj, dims)]
                W[i, j] = s
        rhs = cO * P.Omega_modes[k] + Ak @ Xk @ (Am.T @ Am) @ Xk.T @ Ak.T + P.B[k] @ W @ P.B[k].T
        assert np.allclose(tb.partial_trace(H, dims, k), rhs)


# ------------------------------------------------------------- parameterisation
def test_free_parameter_count():
    assert tb.n_free_params((2, 2)) == 19          # Section 7.1
    assert tb.n_free_params((4,)) == 42            # unrestricted BEKK(1,1)
    assert tb.TBEKKParams.paper_design().theta.size == 19


def test_theta_roundtrip_and_normalisation():
    P = tb.TBEKKParams.paper_design()
    Q = tb.TBEKKParams.from_theta(P.theta, P.dims)
    assert np.allclose(Q.Omega, P.Omega) and np.allclose(Q.A_global, P.A_global)
    # rescale factors: global matrices unchanged, normalisation restores Assumption 2.4
    R = tb.TBEKKParams(P.dims, [P.C[0] / 2, P.C[1] * 2], [-P.A[0] * 3, -P.A[1] / 3], [P.B[0] / 5, P.B[1] * 5])
    N = R.normalized()
    assert np.allclose(N.Omega, P.Omega) and np.allclose(N.A_global, P.A_global) and np.allclose(N.B_global, P.B_global)
    assert np.allclose(N.theta, P.theta)


def test_paper_design_is_stationary():
    assert tb.TBEKKParams.paper_design().spectral_radius() < 1        # (2.7) checked in Section 7.1


# ------------------------------------------------------------- likelihood
def test_analytic_gradient_matches_finite_difference():
    P = tb.TBEKKParams.paper_design()
    X = tb.simulate_tbekk(P, 300, seed=4)
    k = kinds_array(P.index)

    def f(th):
        Q = tb.TBEKKParams.from_theta(th, P.dims)
        return loglik_grad(X, Q.Omega, Q.A_global, Q.B_global, np.eye(4), *Q.derivative_arrays(), k, False)[0]

    _, g = loglik_grad(X, P.Omega, P.A_global, P.B_global, np.eye(4), *P.derivative_arrays(), k, True)
    th = P.theta
    fd = np.array([(f(th + e) - f(th - e)) / 2e-6 for e in np.eye(th.size) * 1e-6])
    assert np.max(np.abs(fd - g)) < 1e-6


def test_information_equality_gaussian():
    """Gaussian eta: I_0 = 2 J_0 (Section 3.3)."""
    P = tb.TBEKKParams.paper_design()
    X = tb.simulate_tbekk(P, 20000, seed=5)
    F = filter_full(X, P.Omega, P.A_global, P.B_global, np.eye(4), *P.derivative_arrays(), kinds_array(P.index))
    rel = np.linalg.norm(F["I"] - 2 * F["J"]) / np.linalg.norm(2 * F["J"])
    assert rel < 0.08


def test_m1_reduces_to_classical_bekk():
    P = tb.TBEKKParams((3,), [np.diag([0.5, 0.4, 0.3])], [0.3 * np.eye(3)], [0.9 * np.eye(3)])
    X = tb.simulate_tbekk(P, 200, seed=6)
    m = tb.TensorBEKK(X, dims=(3,))
    assert m.nparams == 6 + 9 + 9


# ------------------------------------------------------------- estimation
@pytest.fixture(scope="module")
def fit2000():
    X = tb.simulate_tbekk22(3000, seed=11)
    return tb.TensorBEKK(X, dims=(2, 2)).fit(start=tb.TBEKKParams.paper_design())


def test_dgp_recovery(fit2000):
    true = tb.TBEKKParams.paper_design().theta
    z = (fit2000.qmle.theta - true) / fit2000.bse.to_numpy()
    assert np.max(np.abs(z)) < 4.0
    assert fit2000.converged


def test_default_starts_reach_same_optimum():
    X = tb.simulate_tbekk22(1500, seed=12)
    a = tb.TensorBEKK(X, dims=(2, 2)).fit()
    b = tb.TensorBEKK(X, dims=(2, 2)).fit(start=tb.TBEKKParams.paper_design())
    assert abs(a.llf - b.llf) < 0.5


def test_dataframe_and_tensor_inputs_identical():
    X = tb.simulate_tbekk(tb.TBEKKParams.paper_design(), 400, seed=7)
    T3 = np.stack([tb.unvec(x, (2, 2)) for x in X])
    m1 = tb.TensorBEKK(X, dims=(2, 2))
    m2 = tb.TensorBEKK(T3)
    m3 = tb.TensorBEKK(pd.DataFrame(X, columns=list("abcd")), dims=(2, 2))
    P = tb.TBEKKParams.paper_design()
    assert np.isclose(m1.loglike(P), m2.loglike(P)) and np.isclose(m1.loglike(P), m3.loglike(P))


def test_input_errors():
    with pytest.raises(ValueError):
        tb.TensorBEKK(np.full((100, 4), np.nan), dims=(2, 2))
    with pytest.raises(ValueError):
        tb.TensorBEKK(np.zeros((100, 4)), dims=(2, 3))
    with pytest.raises(ValueError):
        tb.TensorBEKK(np.random.default_rng(0).normal(size=(20, 4)), dims=(2, 2))


def test_reproducible_simulation():
    a = tb.simulate_tbekk22(100, seed=3)
    b = tb.simulate_tbekk22(100, seed=3)
    assert np.array_equal(a, b)


# ------------------------------------------------------------- inference
def test_tables_render(fit2000):
    s = fit2000.summary()
    assert "Tensor-BEKK" in str(s) and "\\toprule" in s.to_latex() and "|" in s.to_markdown()
    assert "C1" in str(fit2000.matrices_table())


def test_portmanteau_under_null(fit2000):
    tab = fit2000.portmanteau([4, 8])
    assert all(0.001 < tab.details[h]["pvalue"] for h in (4, 8))
    Psi = tab.details[8]["Psi"]
    assert np.all(np.linalg.eigvalsh(Psi) > 0)


def test_spillover_lm_df_and_intensity(fit2000):
    t = fit2000.spillover_test(1, "A")
    assert t["df"] == 2
    t2 = fit2000.spillover_test(2, "dyn")
    assert t2["df"] == 4
    # the design has off-diagonal spillover in both modes: tests should reject
    assert t2["pvalue"] < 0.05
    si = fit2000.spillover_intensity()
    assert np.all((si["intensity"] >= 0) & (si["intensity"] <= 1))


def test_intensity_example_from_paper():
    A1 = np.array([[0.294, -0.020], [0.062, 0.231]])
    assert abs(tb.intensity(A1) - 0.02932) < 5e-4        # Section 8.1 reports 0.02932


def test_intensity_gradient_fd():
    M = np.array([[0.4, 0.1], [-0.2, 0.7]])
    G = tb.intensity_gradient(M)
    E = np.zeros_like(M)
    for i in range(2):
        for j in range(2):
            E[:] = 0
            E[i, j] = 1e-6
            fd = (tb.intensity(M + E) - tb.intensity(M - E)) / 2e-6
            assert abs(fd - G[i, j]) < 1e-7


def test_forecast_converges_to_unconditional(fit2000):
    F = fit2000.forecast(2000)
    assert np.allclose(F[-1], fit2000.unconditional_covariance(), rtol=1e-3, atol=1e-4)


# ------------------------------------------------------------- TF-BEKK
def test_tfbekk_recovers_loading_space():
    fp = tb.TBEKKParams((2, 1), [np.array([[0.5, 0], [0.2, 0.4]]), [[1.0]]],
                        [np.array([[0.3, 0.05], [0.0, 0.3]]), [[1.0]]], [np.array([[0.9, 0], [0.02, 0.9]]), [[1.0]]])
    X, S, R = tb.simulate_tfbekk(fp, dims=(6, 5), T=1500, noise_sd=0.3, seed=1)
    res = tb.TensorFactorBEKK(X, dims=(6, 5), ranks=(2, 1)).fit()
    Ptrue = R[0] @ R[0].T / 6
    assert np.linalg.norm(res.pca["P"][0] - Ptrue, 2) < 0.1
    Sig = res.covariance_path()
    assert Sig.shape == (1501, 30, 30)
    assert np.all(np.linalg.eigvalsh(Sig[-1]) > 0)


def test_select_ranks_strong_factor():
    fp = tb.TBEKKParams((1, 1), [[[0.5]], [[1.0]]], [[[0.3]], [[1.0]]], [[[0.9]], [[1.0]]])
    X, S, R = tb.simulate_tfbekk(fp, dims=(5, 4), T=800, noise_sd=0.2, seed=2)
    assert tb.select_ranks(X, (5, 4))[0] == (1, 1)


# ------------------------------------------------------------- helpers
def test_gmv_and_baselines():
    w = tb.gmv_weights(np.diag([1.0, 4.0]))
    assert np.allclose(w, [0.8, 0.2], atol=1e-4)
    X = np.random.default_rng(0).normal(size=(300, 3))
    sb = tb.scalar_bekk(X)
    assert 0 <= sb.a and 0 <= sb.b and sb.a + sb.b < 1
    assert tb.riskmetrics(X).shape == (301, 3, 3)


def test_shrinkage_pd():
    E = np.random.default_rng(0).normal(size=(120, 30))
    for m in ("nls", "lw", "sample", "diagonal"):
        assert np.all(np.linalg.eigvalsh(tb.cov_shrink(E, m)) > 0)


def test_ljung_box_var_filter():
    r = tb.datasets.fx_matrix_returns()
    assert r.shape == (1340, 4)
    E = tb.var_filter(r, 5)
    assert E.shape == (1335, 4) and str(E.index[0].date()) == "2001-02-09"   # Section 8.1


def test_colors():
    assert len(tb.parula_colors(64)) == 64 and tb.parula_colors(64)[0] == "#3E26A8"
    cs = tb.resolve_colorscale("Parula", 5)
    assert cs[0][0] == 0.0 and cs[-1][0] == 1.0
