# Methods and the step → equation map

*tensor_bekkgarch* implements Gong, H. and Jiang, F. (2026), "Tensor-BEKK: Conditional Covariance
Modeling and Inference for Tensor-Valued Time Series", arXiv:2609.18157 [econ.EM]
(<https://doi.org/10.48550/arXiv.2609.18157>). Every numbered object of the paper that the library
computes is listed below with the function that computes it.

Author of the package: **Dr Merwan Roudane** (merwanroudane920@gmail.com).

## 1. Model

For an order-$m$ tensor $\mathcal X_t\in\mathbb R^{d_1\times\cdots\times d_m}$ with
$E(\mathcal X_t\mid\mathcal F_{t-1})=0$, let $x_t=\operatorname{vec}(\mathcal X_t)\in\mathbb R^d$,
$d=\prod_k d_k$ (column-major: the mode-1 index runs fastest).

$$x_t = H_t^{1/2}\eta_t,\qquad H_t=\Omega + A x_{t-1}x_{t-1}^\top A^\top + B H_{t-1}B^\top \tag{2.1}$$

$$\Omega=\Omega_m\otimes\cdots\otimes\Omega_1,\quad A=A_m\otimes\cdots\otimes A_1,\quad
B=B_m\otimes\cdots\otimes B_1 \tag{2.2}$$

Normalisation (Assumption 2.4): $\Omega_k=C_kC_k^\top$ with $C_k$ lower triangular and positive
diagonal; $(C_k)_{11}=(A_k)_{11}=(B_k)_{11}=1$ for $k\ge 2$; $(A_1)_{11}>0$, $(B_1)_{11}>0$.
The number of free parameters is $\sum_k\{d_k(d_k+1)/2+2d_k^2\}-3(m-1)$ (19 for a $2\times 2$
matrix, against 42 for the unrestricted BEKK(1,1) with $d=4$).

## 2. Step → equation map

| Paper | What it is | Code |
|---|---|---|
| Notation, §1 | $\operatorname{vec}$ stacks mode-1 fibres | `vec`, `unvec` (`_tensor.py`) |
| eq. (2.2) | Kronecker products $M_m\otimes\cdots\otimes M_1$ | `kron_modes` |
| eq. (2.3) | $\mathcal Y_{t-1}=\mathcal X_{t-1}\times_1A_1\cdots\times_mA_m$, $\operatorname{vec}\mathcal Y=Ax$ | `mode_product`, `multi_mode_product` (tested) |
| Remark 2.1 | cell index $\nu(i_1,\dots,i_m)$, $A_{\nu(i),\nu(j)}=\prod_k(A_k)_{i_kj_k}$ | `cell_index` (tested) |
| eq. (2.5) | $\Sigma_{k,t}$ = partial trace of $H_t$ | `partial_trace`, `TensorBEKKResults.mode_covariances` |
| Prop. 2.2, eq. (2.6) | decomposition of $\Sigma_{k,t}$ into intercept, ARCH, GARCH parts | verified in `tests/test_core.py::test_proposition_2_2` |
| eq. (2.7) | $\rho(A\otimes A+B\otimes B)<1$ | `spectral_radius_bekk`, `TBEKKParams.spectral_radius`; imposed during estimation |
| eq. (2.8) | stationary solution | `TBEKKParams.unconditional_cov` ($\operatorname{vec}S=(I-A\otimes A-B\otimes B)^{-1}\operatorname{vec}\Omega$) |
| Assumption 2.4 | normalisation | `TBEKKParams.normalized`, `free_index` |
| §3.1 | feasible recursion from $x_0=0$, $\tilde H_0=I_d$ | `_core._lik_grad_numpy`, `filter_full`, `covariance_path` (option `H0`) |
| §3.1 | $\tilde\ell_t=\log\det\tilde H_t+x_t^\top\tilde H_t^{-1}x_t$ | `_core.loglik_grad` |
| eq. (3.1) | $\hat\theta_T=\arg\min\tilde L_T(\theta)$ | `_estimation.qmle` (L-BFGS-B with analytic score, SLSQP polish under (2.7)) |
| Thm 3.6 / eqs. (3.3)-(3.4) | $\hat J_T$, $\hat I_T$, $\hat V_T=\hat J_T^{-1}\hat I_T\hat J_T^{-1}$ | `filter_full` (`J`, `I`), `sandwich`; SE $=\sqrt{\operatorname{diag}(\hat V_T)/T}$ |
| eq. (4.1) | $\pi^A_k=\|\operatorname{off}A_k\|_F^2/\|A_k\|_F^2$, same for $B_k$ | `intensity` |
| eq. (4.2) | $H^A_{0,k}$, $H^B_{0,k}$, $H^{dyn}_{0,k}$ | `TensorBEKKResults.restricted_fit` |
| eq. (4.3), Thm 4.1 | restricted score statistic, $\chi^2_{d_k(d_k-1)}$ / $\chi^2_{2d_k(d_k-1)}$ | `lm_statistic`, `spillover_test`, `spillover_tests` |
| eq. (4.4), Thm 4.2 | $\nabla_Mg$ and delta-method CI | `intensity_gradient`, `spillover_intensity` |
| eq. (5.1) | $S_\ell$, $\hat\kappa$, $\hat\rho(\ell)$ of $u_t=x_t^\top\tilde H_t^{-1}x_t-d$ | `portmanteau_statistic` |
| eq. (5.2) | $\Psi_h$ with $M_h$, $N_h$, $J$, $I$ | `portmanteau_statistic` |
| eq. (5.4), Thm 5.1 | $Q_T(h)=T\hat\rho_h^\top\hat\Psi_h^{-1}\hat\rho_h\to\chi^2_h$ | `TensorBEKKResults.portmanteau`, `residual_acf` |
| eq. (6.1)-(6.3) | Tucker factor model, orientation $U^\circ_k=P_kJ_k(J_k^\top P_kJ_k)^{-1/2}$ | `modewise_pca`, `TensorFactorBEKK` |
| eq. (6.6) | $\hat M_k$, $\hat P_k=\operatorname{Proj}_{r_k}(\hat M_k)$ | `modewise_second_moments`, `modewise_pca` |
| eq. (6.7) | $\hat U^\circ_k$, $\hat R^\circ_k=\sqrt{d_k}\hat U^\circ_k$ | `modewise_pca` |
| eq. (6.8) | $\hat{\mathcal S}^\circ_t=\mathcal X_t\times_k\hat U_k^{\circ\top}/\sqrt{d_k}$ | `TensorFactorBEKK.first_step` |
| eq. (6.12) | second-step QMLE on $\hat s^\circ_t$ | `TensorFactorBEKK.fit` |
| §6.1 | $\Sigma_{x,t}=R^\circ H^\circ_{f,t}R^{\circ\top}+\Sigma_e$ | `TFBEKKResults.covariance_path`, `forecast` |
| §7.1, design (7.1) | Monte Carlo DGP, Table 1 | `TBEKKParams.paper_design`, `simulate_tbekk22`, `mc_qmle` |
| §7.2 | Designs S1, S2, Figure 1 | `spillover_design`, `mc_spillover` |
| §7.3 | Designs P1, P2, Figure 2 | `portmanteau_design`, `mc_portmanteau` |
| §8.1 | VAR($p$) mean filter chosen by Ljung–Box at lags 4, 8, 12 | `select_var_order`, `var_filter`, `ljung_box` |
| §8.2 | long-only GMV with rolling re-estimation, Table 5, Figure 4 | `gmv_weights`, `rolling_gmv_backtest`, `performance_table`, `plot_cumulative_returns` |

## 3. Derivatives used by the estimator and all tests

Write $m_{t-1}=x_{t-1}x_{t-1}^\top$. For every free parameter $\theta_j$, differentiating (2.1),

$$\frac{\partial H_t}{\partial\theta_j}=\frac{\partial\Omega}{\partial\theta_j}
+\Big(\frac{\partial A}{\partial\theta_j}m_{t-1}A^\top+A\,m_{t-1}\frac{\partial A^\top}{\partial\theta_j}\Big)
+\Big(\frac{\partial B}{\partial\theta_j}H_{t-1}B^\top+BH_{t-1}\frac{\partial B^\top}{\partial\theta_j}\Big)
+B\frac{\partial H_{t-1}}{\partial\theta_j}B^\top ,$$

with $\partial\Omega/\partial(C_k)_{ij}=\Omega_m\otimes\cdots\otimes(E_{ij}C_k^\top+C_kE_{ji})\otimes\cdots\otimes\Omega_1$ and
$\partial A/\partial(A_k)_{ij}=A_m\otimes\cdots\otimes E_{ij}\otimes\cdots\otimes A_1$. Then

* score: $\partial\tilde\ell_t/\partial\theta_j=\operatorname{tr}\{(H_t^{-1}-H_t^{-1}x_tx_t^\top H_t^{-1})\partial_jH_t\}$;
* $\hat J_T$ entry $(i,j)$: $T^{-1}\sum_t\operatorname{tr}(H_t^{-1}\partial_iH_tH_t^{-1}\partial_jH_t)$, which equals the
  $D_t^\top(H_t^{-1}\otimes H_t^{-1})D_t$ form of (3.3);
* $g_{t,j}=-\operatorname{tr}(H_t^{-1}\partial_jH_t)$ (Section 5).

The analytic score agrees with central finite differences to $10^{-9}$ (test suite).

## 4. Choices the paper leaves open, and what the package does

| Item | Paper | Package default | Option |
|---|---|---|---|
| Initial $\tilde H_0$ | $I_d$ | `H0="identity"` | `"sample"` or any matrix |
| Stationarity during estimation | "estimation under the stationarity constraint" (§8.1) | imposed | `stationary=False` |
| Optimiser | not stated | L-BFGS-B + analytic score; SLSQP polish when $\hat\rho>0.995$ | `method=` |
| Starting values | not stated | best of five diagonal starts with a Kronecker intercept matched to the sample covariance | `start=`, `n_starts=` |
| Reference matrices $J_k$ (TF-BEKK) | Assumption S.2.4 (supplement) | first $r_k$ columns of $I_{d_k}$ | `J=` |
| Idiosyncratic covariance | nonlinear shrinkage (Ledoit & Wolf, 2012) | analytical nonlinear shrinkage (Ledoit & Wolf, 2020) in the $(d-r)$-dimensional complement of the loading space | `idio="lw" / "sample" / "diagonal"` |
| Factor ranks | treated as known | user-given | `ranks="auto"`: eigenvalue ratio |

## 5. Validation against the paper

* **Application 1 (Table 2-4)** re-estimated on the paper's own data source (Yahoo futures,
  `examples/02_paper_replication_futures.py`): e.g. $\hat B_1(1,1)=0.949\,(0.012)$ vs paper $0.947\,(0.012)$;
  $\hat A_1(2,1)=0.063\,(0.018)$ vs $0.062\,(0.018)$; $Q_T(12)=17.60$ vs $17.11$; $\hat\pi^A_1=0.031$ vs $0.029$.
  The remaining gaps are within what Yahoo data revisions and optimiser tolerance produce.
* **Table 1** and **Figures 1-2** reproduced by `examples/04_monte_carlo.py` (fewer replications).
* **Unit tests**: tensor identities, Remark 2.1, Proposition 2.2, gradient vs finite differences,
  information equality $I_0=2J_0$ under Gaussianity, DGP recovery, portmanteau size, LM d.f.,
  intensity of Table 2's $\hat A_1$ = 0.0293, TF-BEKK loading-space recovery.
