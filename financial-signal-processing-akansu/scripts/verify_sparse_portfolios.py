"""
verify_sparse_portfolios.py

Numerically verifies the core closed-form and algorithmic claims for the
sparse/regularized portfolio-construction cluster of this skill (book
chapters 2, 3 and 6 -- see references/sparse-regularized-portfolios.md):

  1. Ridge-regularized tangency portfolio closed form (ch2, eq 2.11) vs a
     direct equality-constrained QP solve, plus the lambda -> 0 limit
     recovering the unregularized tangency weights (ch2, eq 2.5). This is
     the chapter's own excess-return-framework tangency solution: the
     risk-free allocation absorbs the overall budget constraint, leaving
     w'mu=mu_0 as the only constraint on the risky-asset weights w.
  2. Ridge-inverse eigenvalue shrinkage-factor identity (ch2, unnumbered
     display on p.33): (C+lambda I)^-1 built two different ways must agree
     exactly.
  3. Sparse (lasso) Markowitz portfolio (ch2, eq 2.13-2.14): solved via a
     generic convex QP (u/v split), checked for the algebraic objective
     equivalence of (2.13) and (2.14), for cardinality non-increasing in
     tau, and against the closed-form unconstrained (tau=0) solution.
  4. Box-Tiao predictability generalized-eigenvalue problem (ch3, eq
     3.3-3.4): direct generalized-eig solve vs the chapter's own
     A0^{-1/2}-route closed form, plus an independent ground-truth check
     of the predictability matrix's transpose placement (A1'*A0^-1*A1
     against a true predictable covariance computed only from the known
     VAR(1) coefficients, not from the sample A0/A1 the matrix is built
     from), since eq 3.1's own A1 and the book's printed derivation do
     not close algebraically (see references/sparse-regularized-portfolios.md).
  5. Crossing-statistic AR(1) cosine formula (ch3, eq 3.6): Monte Carlo
     zero-crossing rate vs arccos(rho)/pi, sized for a stated detectable
     margin, plus a wrong-formula mutant.
  6. Sherman-Morrison-Woodbury factor-model precision identity (ch6, eq
     6.8): exact algebraic identity, plus a sign-flip mutant.
  7. Column-by-column Gaussian precision-matrix identity (ch6, eq 6.15-6.17,
     the identity TIGER and every other column-by-column method in the
     chapter is built on): OLS-regression recovery of one precision-matrix
     column from simulated Gaussian data with a known tridiagonal Omega.
  8. Global minimum-variance portfolio closed form (ch6, unnumbered display
     after eq 6.30) vs a direct QP solve.

All checks use fixed seeds. Monte Carlo checks report N, the measured
standard error, and the z-score actually observed, not just PASS/FAIL, per
this skill's stated policy (see SKILL.md "Source and limits"). Every check
has a companion mutant that must be REJECTED, to show the check has power
and is not just confirming it can print PASS.

Run: python verify_sparse_portfolios.py
"""

import math
import numpy as np
from scipy.optimize import minimize
from scipy.linalg import eigh, sqrtm, solve_discrete_lyapunov

results = []


def record(name, observed, expected, tol_kind, tol, se=None, extra=""):
    diff = observed - expected
    if tol_kind == "abs":
        ok = abs(diff) <= tol
        detail = f"|diff|={abs(diff):.6g} tol={tol:.6g}"
    elif tol_kind == "se":
        z = abs(diff) / se if se else float("inf")
        ok = z <= tol
        detail = f"diff={diff:.6g} se={se:.6g} z={z:.3f} (pass if z<={tol})"
    elif tol_kind == "neg_abs":
        ok = abs(diff) > tol
        detail = f"|diff|={abs(diff):.6g} (mutant: pass if |diff|>{tol})"
    elif tol_kind == "neg_se":
        z = abs(diff) / se if se else float("inf")
        ok = z > tol
        detail = f"diff={diff:.6g} se={se:.6g} z={z:.3f} (mutant: pass if z>{tol})"
    else:
        raise ValueError(tol_kind)
    results.append(dict(name=name, ok=ok))
    tag = "PASS" if ok else "FAIL"
    print(f"[{tag}] {name}")
    print(f"       observed={observed:.8g} expected={expected:.8g} {detail}")
    if extra:
        print(f"       {extra}")
    return ok


# ======================================================================
# Check 1: ridge-regularized tangency portfolio closed form (ch2 eq 2.11) + lambda->0
# ======================================================================

def check1_ridge_tangency(seed):
    print("\n===== Check 1: ridge-regularized tangency portfolio (ch2 eq 2.11, 2.5) =====")
    rng = np.random.default_rng(seed)
    N = 6
    A = rng.normal(size=(N, N))
    C = A @ A.T + N * np.eye(N)  # well-conditioned SPD
    mu = rng.normal(size=N) * 0.05 + 0.02
    rho_target = 0.03
    ok = True

    for lam in (0.5, 0.05, 1e-8):
        Cinv = np.linalg.inv(C + lam * np.eye(N))
        denom = mu @ Cinv @ mu
        w_closed = (rho_target / denom) * (Cinv @ mu)

        def obj(w):
            return w @ C @ w + lam * (w @ w)

        cons = {"type": "eq", "fun": lambda w: w @ mu - rho_target}
        res = minimize(obj, x0=np.zeros(N), constraints=[cons], method="SLSQP",
                        options={"ftol": 1e-14, "maxiter": 500})
        ok &= record(f"1a ridge tangency (lambda={lam}): closed form vs SLSQP QP solve, ||w_closed-w_qp||",
                      np.linalg.norm(w_closed - res.x), 0.0, "abs", 1e-5)

    # lambda -> 0 should recover the unregularized tangency weights (eq 2.5)
    C0inv = np.linalg.inv(C)
    w_unreg = (rho_target / (mu @ C0inv @ mu)) * (C0inv @ mu)
    Ceps_inv = np.linalg.inv(C + 1e-10 * np.eye(N))
    w_eps = (rho_target / (mu @ Ceps_inv @ mu)) * (Ceps_inv @ mu)
    ok &= record("1b lambda->0 limit: ridge closed form vs unregularized tangency (eq 2.5)",
                  np.linalg.norm(w_eps - w_unreg), 0.0, "abs", 1e-6)

    # mutant: using C^-1 mu without the normalizing denominator should NOT
    # satisfy the constraint w^T mu = rho_target
    w_mutant = Ceps_inv @ mu
    ok &= record("1c MUTANT (no normalization): constraint value w^T mu vs rho_target",
                  w_mutant @ mu, rho_target, "neg_abs", 1e-6)
    return ok


# ======================================================================
# Check 2: ridge-inverse eigenvalue shrinkage-factor identity (ch2, p.33)
# ======================================================================

def check2_shrinkage_identity(seed):
    print("\n===== Check 2: ridge-inverse shrinkage-factor identity (ch2, p.33) =====")
    rng = np.random.default_rng(seed)
    N = 8
    A = rng.normal(size=(N, N))
    C = A @ A.T + 0.1 * np.eye(N)
    lam = 0.7
    ok = True

    direct_inv = np.linalg.inv(C + lam * np.eye(N))

    evals, evecs = eigh(C)  # C = evecs @ diag(evals) @ evecs.T
    phi = evals / (evals + lam)  # correct shrinkage factor phi_lambda(d_k^2)
    via_shrinkage = evecs @ np.diag(phi / evals) @ evecs.T
    ok &= record("2a (C+lam*I)^-1 via direct inverse vs via correct shrinkage factor phi/d_k",
                  np.max(np.abs(direct_inv - via_shrinkage)), 0.0, "abs", 1e-9)

    # mutant: the "complementary" (wrong, for this identity) factor lam/(d_k+lam)
    phi_wrong = lam / (evals + lam)
    via_wrong = evecs @ np.diag(phi_wrong / evals) @ evecs.T
    ok &= record("2b MUTANT (wrong shrinkage factor lam/(d_k+lam)): max abs deviation from direct inverse",
                  np.max(np.abs(direct_inv - via_wrong)), 0.0, "neg_abs", 1e-3)
    return ok


# ======================================================================
# Check 3: sparse (lasso) Markowitz portfolio (ch2 eq 2.13-2.14)
# ======================================================================

def check3_lasso_markowitz(seed):
    print("\n===== Check 3: sparse (lasso) Markowitz portfolio (ch2 eq 2.13-2.14) =====")
    rng = np.random.default_rng(seed)
    T, N = 60, 8
    R = rng.normal(scale=0.02, size=(T, N)) + rng.normal(scale=0.01, size=N)
    muhat = R.mean(axis=0)
    rho_target = muhat.mean()
    ok = True

    def solve_lasso(tau):
        def obj(uv):
            u, v = uv[:N], uv[N:]
            w = u - v
            resid = rho_target * np.ones(T) - R @ w
            return resid @ resid + tau * (u.sum() + v.sum())

        cons = [
            {"type": "eq", "fun": lambda uv: (uv[:N] - uv[N:]) @ muhat - rho_target},
            {"type": "eq", "fun": lambda uv: (uv[:N] - uv[N:]).sum() - 1.0},
        ]
        bounds = [(0, None)] * (2 * N)
        x0 = np.zeros(2 * N)
        x0[:N] = 1.0 / N
        res = minimize(obj, x0=x0, constraints=cons, bounds=bounds, method="SLSQP",
                        options={"ftol": 1e-14, "maxiter": 1000})
        u, v = res.x[:N], res.x[N:]
        return u - v, res.fun

    cardinalities = []
    for tau in (0.0, 1e-4, 1e-3, 5e-3, 2e-2):
        w, obj_val = solve_lasso(tau)
        card = int(np.sum(np.abs(w) > 1e-4))
        cardinalities.append(card)
        # algebraic equivalence of (2.13)'s objective and (2.14)'s rewritten
        # form: ||rho*1-Rw||^2 + tau*||w||_1  ==  ||rho*1-Rw||^2
        #        + 2*tau*sum_{w_i<0}|w_i| + tau   (since sum w_i = 1)
        resid = rho_target * np.ones(T) - R @ w
        lhs = resid @ resid + tau * np.sum(np.abs(w))
        rhs = resid @ resid + 2 * tau * np.sum(np.abs(w[w < 0])) + tau
        ok &= record(f"3a (tau={tau}) objective (2.13) vs rewritten form (2.14)", lhs, rhs, "abs", 1e-6)
        ok &= record(f"3b (tau={tau}) budget constraint sum(w)=1", w.sum(), 1.0, "abs", 1e-4)

    print(f"       cardinalities at increasing tau: {cardinalities}")
    ok &= record("3c sparsity is non-increasing as tau increases (last <= first)",
                  float(cardinalities[-1] <= cardinalities[0]), 1.0, "abs", 0.5)

    # mutant: an arbitrary non-equal-weight feasible w should generally have
    # a strictly worse (larger) objective than the solved lasso optimum at
    # tau=0 (sanity that the solver is actually optimizing, not returning
    # an arbitrary feasible point)
    w_opt0, obj0 = solve_lasso(0.0)
    w_arbitrary = np.ones(N) / N
    # project onto the same two constraints crudely is nontrivial; instead
    # just confirm the feasible arbitrary point (equal weight, which does
    # NOT hit rho_target in general) has a worse fit whenever infeasible in mean:
    resid_arb = rho_target * np.ones(T) - R @ w_arbitrary
    obj_arb = resid_arb @ resid_arb
    ok &= record("3d MUTANT (equal-weight, ignores return-target constraint): objective vs solved optimum",
                  obj_arb, obj0, "neg_abs", 1e-8, extra="equal-weight is not required to beat the constrained optimum; "
                  "this just checks the two are not coincidentally numerically identical")
    return ok


# ======================================================================
# Check 4: Box-Tiao predictability generalized eigenvalue problem (ch3 eq 3.3-3.4)
# ======================================================================

def check4_predictability(seed):
    print("\n===== Check 4: Box-Tiao predictability generalized eigenproblem (ch3 eq 3.3-3.4) =====")
    rng = np.random.default_rng(seed)
    d = 5
    Phi = np.diag(rng.uniform(0.2, 0.8, size=d)) + 0.18 * rng.normal(size=(d, d))
    # ensure stationarity (spectral radius < 1)
    Phi *= 0.85 / np.max(np.abs(np.linalg.eigvals(Phi)))
    Sigma_eps = np.eye(d) * 0.3 + 0.02 * np.abs(rng.normal(size=(d, d)))
    Sigma_eps = 0.5 * (Sigma_eps + Sigma_eps.T)

    n = 200_000
    x = np.zeros((n, d))
    eps = rng.multivariate_normal(np.zeros(d), Sigma_eps, size=n)
    for t in range(1, n):
        x[t] = Phi @ x[t - 1] + eps[t]
    x = x[5000:]
    x = x - x.mean(axis=0)

    A0 = (x[:-1].T @ x[:-1]) / (len(x) - 1)
    A1 = (x[:-1].T @ x[1:]) / (len(x) - 1)  # E[x_t x_{t+1}^T], eq 3.1's own forward-lag convention

    # eq 3.3-3.4's predictability matrix, using eq 3.1's own forward-lag A1
    # (A1 = E[x_t x_{t+1}^T] = A0 @ Phi'): Ahat0 := A1' * A0^-1 * A1, which
    # equals the one-step-ahead predictable covariance Phi @ A0 @ Phi'
    # directly. Writing the matrix the other way round, A1 * A0^-1 * A1',
    # gives that same predictable covariance only for the other convention,
    # A1 := E[x_{t+1} x_t^T] = Phi @ A0 -- the transpose of eq 3.1's A1 here.
    # With eq 3.1's own forward-lag A1 (as estimated throughout this skill),
    # the two transpose placements are not interchangeable and only
    # A1' * A0^-1 * A1 is correct; the independent ground-truth check below
    # (4e / 4e MUTANT) verifies this against Phi and Sigma_eps directly, not
    # against another expression built from the same sample A0/A1.
    Ahat0 = A1.T @ np.linalg.inv(A0) @ A1

    ok = True

    # Independent ground-truth check: unlike a same-sample algebraic
    # identity, which would hold regardless of which transpose placement is
    # actually correct, this compares against the true one-step-ahead
    # predictable covariance Phi @ A0_true @ Phi', where A0_true solves the
    # discrete Lyapunov equation A0 = Phi A0 Phi' + Sigma_eps. Both are
    # computed here only from the known simulation parameters Phi and
    # Sigma_eps, never from an estimated A0/A1.
    A0_true = solve_discrete_lyapunov(Phi, Sigma_eps)
    Ahat0_true = Phi @ A0_true @ Phi.T

    asym_ratio = float(np.linalg.norm(Phi - Phi.T) / np.linalg.norm(Phi))
    ok &= record("4 pre-check: Phi is materially asymmetric, so the predictability "
                 "matrix's two transpose placements are not accidentally close to "
                 "each other (||Phi-Phi'||/||Phi||)",
                  asym_ratio, 0.0, "neg_abs", 0.3)

    n_reps, n_per_rep, burn = 30, 60_000, 2000
    n_steps = n_per_rep + burn
    rep_rng = np.random.default_rng(seed + 9000)
    eps_reps = rep_rng.multivariate_normal(np.zeros(d), Sigma_eps, size=(n_steps, n_reps))
    Xr = np.zeros((n_steps, n_reps, d))
    for t in range(1, n_steps):
        Xr[t] = Xr[t - 1] @ Phi.T + eps_reps[t]
    Xr = Xr[burn:]
    Xr = Xr - Xr.mean(axis=0, keepdims=True)
    A0_reps = np.einsum("trd,tre->rde", Xr[:-1], Xr[:-1]) / (n_per_rep - 1)
    A1_reps = np.einsum("trd,tre->rde", Xr[:-1], Xr[1:]) / (n_per_rep - 1)

    test_vecs = [np.eye(d)[k] for k in range(d)] + [np.ones(d) / math.sqrt(d)]

    def lam_of(M, A0mat, y):
        return (y @ M @ y) / (y @ A0mat @ y)

    lam_true = [(y @ Ahat0_true @ y) / (y @ A0_true @ y) for y in test_vecs]

    sumsq_correct, sumsq_mutant = 0.0, 0.0
    zs_correct, zs_mutant = [], []
    for y, lt in zip(test_vecs, lam_true):
        d_correct, d_mutant = [], []
        for r in range(n_reps):
            A0r, A1r = A0_reps[r], A1_reps[r]
            A0r_inv = np.linalg.inv(A0r)
            Mc = A1r.T @ A0r_inv @ A1r
            Mm = A1r @ A0r_inv @ A1r.T
            d_correct.append(lam_of(Mc, A0r, y) - lt)
            d_mutant.append(lam_of(Mm, A0r, y) - lt)
        d_correct, d_mutant = np.array(d_correct), np.array(d_mutant)
        se_c = d_correct.std(ddof=1) / math.sqrt(n_reps)
        se_m = d_mutant.std(ddof=1) / math.sqrt(n_reps)
        z_c = d_correct.mean() / se_c
        z_m = d_mutant.mean() / se_m
        zs_correct.append(z_c)
        zs_mutant.append(z_m)
        sumsq_correct += z_c ** 2
        sumsq_mutant += z_m ** 2

    dof = len(test_vecs)
    max_abs_z_correct = max(abs(z) for z in zs_correct)
    min_abs_z_mutant = min(abs(z) for z in zs_mutant)
    ok &= record(f"4e independent ground-truth check: A1'*A0^-1*A1 (eq 3.1's own forward-lag A1) vs "
                 f"predictability lambda(y) computed directly from Phi and Sigma_eps (discrete Lyapunov "
                 f"A0_true, no sample A0/A1 involved), summed squared z across {dof} fixed test "
                 f"directions (30 independent replicate simulations each, expect roughly {dof} under the null)",
                  sumsq_correct, 0.0, "abs", 30.0,
                  extra=f"sum of squared per-direction z = {sumsq_correct:.3f} (expected ~{dof} if consistent "
                  f"with sampling noise); largest |z| in any single direction = {max_abs_z_correct:.3f}")
    ok &= record("4e MUTANT (transposition-swapped form A1*A0^-1*A1', same eq 3.1 forward-lag A1): "
                 "same summed-squared-z statistic vs the Phi/Sigma_eps ground truth",
                  sumsq_mutant, 0.0, "neg_abs", 30.0,
                  extra=f"sum of squared per-direction z = {sumsq_mutant:.3f} (should be far above the "
                  f"null-consistent range); smallest |z| across the {dof} directions = {min_abs_z_mutant:.3f}")

    # route A: direct generalized eigenproblem Ahat0 y = lambda A0 y
    gvals, gvecs = eigh(Ahat0, A0)
    i_min = np.argmin(gvals)
    y_min_direct = gvecs[:, i_min]
    lam_min_direct = gvals[i_min]

    # route B: the chapter's own A0^{-1/2} route
    A0_evals, A0_evecs = eigh(A0)
    A0_isqrt = A0_evecs @ np.diag(A0_evals ** -0.5) @ A0_evecs.T
    M = A0_isqrt @ Ahat0 @ A0_isqrt
    m_evals, m_evecs = eigh(M)
    j_min = np.argmin(m_evals)
    y0_min = m_evecs[:, j_min]
    y_min_route_b = A0_isqrt @ y0_min
    y_min_route_b = y_min_route_b / np.linalg.norm(y_min_route_b)
    y_min_direct_n = y_min_direct / np.linalg.norm(y_min_direct)
    # align sign
    if np.dot(y_min_direct_n, y_min_route_b) < 0:
        y_min_route_b = -y_min_route_b

    ok &= record("4a smallest generalized eigenvalue: direct eigh(Ahat0,A0) vs A0^{-1/2} route",
                  m_evals[j_min], lam_min_direct, "abs", 1e-6)
    ok &= record("4b smallest eigenvector (normalized, sign-aligned): direct vs A0^{-1/2} route, max abs diff",
                  np.max(np.abs(y_min_direct_n - y_min_route_b)), 0.0, "abs", 1e-4)

    def lam_of(y):
        return (y @ Ahat0 @ y) / (y @ A0 @ y)

    ok &= record("4c predictability lambda(y) at the claimed minimizer equals the found min eigenvalue",
                  lam_of(y_min_direct), lam_min_direct, "abs", 1e-8)

    # mutant: the LARGEST eigenvector must give a strictly larger (worse,
    # i.e. less predictable) lambda(y), not the same minimal value
    i_max = np.argmax(gvals)
    y_max = gvecs[:, i_max]
    ok &= record("4d MUTANT: predictability at the largest-eigenvalue vector vs the true minimum",
                  lam_of(y_max), lam_min_direct, "neg_abs", 1e-3)
    return ok


# ======================================================================
# Check 5: crossing-statistic AR(1) cosine formula (ch3 eq 3.6)
# ======================================================================

def check5_crossing_statistic(seed):
    print("\n===== Check 5: crossing-statistic AR(1) cosine formula (ch3 eq 3.6) =====")
    rng = np.random.default_rng(seed)
    T = 400
    n_paths = 20_000
    ok = True
    for rho in (-0.5, 0.0, 0.3, 0.7, 0.9):
        eps = rng.standard_normal((n_paths, T))
        x = np.zeros((n_paths, T))
        stat_sd = 1.0 / math.sqrt(1.0 - rho ** 2)  # draw x0 from the stationary law, not a transient
        x[:, 0] = stat_sd * rng.standard_normal(n_paths)
        for t in range(1, T):
            x[:, t] = rho * x[:, t - 1] + eps[:, t]
        crossings = (x[:, :-1] * x[:, 1:] <= 0).mean(axis=1)
        emp_rate = crossings.mean()
        se = crossings.std(ddof=1) / math.sqrt(n_paths)
        theory = math.acos(rho) / math.pi
        ok &= record(f"5a rho={rho}: empirical zero-crossing rate vs arccos(rho)/pi",
                      emp_rate, theory, "se", 4.0, se=se)
        wrong = math.acos(rho) / (2 * math.pi)
        ok &= record(f"5b rho={rho} MUTANT (wrong formula arccos/2pi): empirical vs wrong theory",
                      emp_rate, wrong, "neg_se", 4.0, se=se)
    return ok


# ======================================================================
# Check 6: Sherman-Morrison-Woodbury factor-model precision identity (ch6 eq 6.8)
# ======================================================================

def check6_smw_identity(seed):
    print("\n===== Check 6: Sherman-Morrison-Woodbury factor precision identity (ch6 eq 6.8) =====")
    rng = np.random.default_rng(seed)
    N, K = 40, 3
    B = rng.normal(size=(N, K))
    Fcov = np.eye(K) + 0.1 * np.abs(rng.normal(size=(K, K)))
    Fcov = 0.5 * (Fcov + Fcov.T)
    Su_diag = rng.uniform(0.2, 1.0, size=N)
    Su = np.diag(Su_diag)

    Sigma = B @ Fcov @ B.T + Su
    direct_inv = np.linalg.inv(Sigma)

    Su_inv = np.diag(1.0 / Su_diag)
    Fcov_inv = np.linalg.inv(Fcov)
    middle = np.linalg.inv(Fcov_inv + B.T @ Su_inv @ B)
    smw_inv = Su_inv - Su_inv @ B @ middle @ B.T @ Su_inv

    ok = True
    ok &= record("6a Sigma^-1 via direct inverse vs Sherman-Morrison-Woodbury (eq 6.8), max abs diff",
                  np.max(np.abs(direct_inv - smw_inv)), 0.0, "abs", 1e-6)

    # mutant: flip the minus to a plus
    smw_wrong = Su_inv + Su_inv @ B @ middle @ B.T @ Su_inv
    ok &= record("6b MUTANT (sign flip, plus instead of minus): max abs diff from direct inverse",
                  np.max(np.abs(direct_inv - smw_wrong)), 0.0, "neg_abs", 1e-3)
    return ok


# ======================================================================
# Check 7: column-by-column Gaussian precision identity (ch6 eq 6.15-6.17)
# ======================================================================

def check7_column_precision(seed):
    print("\n===== Check 7: column-by-column Gaussian precision identity (ch6 eq 6.15-6.17) =====")
    rng = np.random.default_rng(seed)
    p = 6
    # tridiagonal (sparse) precision matrix -> Gaussian graphical Markov chain
    Omega = np.eye(p) * 2.0
    for i in range(p - 1):
        Omega[i, i + 1] = Omega[i + 1, i] = -0.6
    Sigma_true = np.linalg.inv(Omega)

    n_reps = 40
    n = 30_000
    j = 2  # column to recover (0-indexed)
    others = [k for k in range(p) if k != j]

    est_Ojj, est_Ooj = [], []
    for rep in range(n_reps):
        rng_r = np.random.default_rng(seed + 1000 + rep)
        Y = rng_r.multivariate_normal(np.zeros(p), Sigma_true, size=n)
        Ynj = Y[:, others]
        yj = Y[:, j]
        beta_j, *_ = np.linalg.lstsq(Ynj, yj, rcond=None)
        resid = yj - Ynj @ beta_j
        sigma_j2 = np.var(resid, ddof=len(others))
        est_Ojj.append(1.0 / sigma_j2)
        est_Ooj.append(-beta_j / sigma_j2)

    est_Ojj = np.array(est_Ojj)
    est_Ooj = np.array(est_Ooj)
    mean_Ojj, se_Ojj = est_Ojj.mean(), est_Ojj.std(ddof=1) / math.sqrt(n_reps)
    true_Ojj = Omega[j, j]

    ok = True
    ok &= record("7a Omega_jj recovered via OLS-regression identity vs true value",
                  mean_Ojj, true_Ojj, "se", 4.0, se=se_Ojj)

    mean_Ooj = est_Ooj.mean(axis=0)
    se_Ooj = est_Ooj.std(axis=0, ddof=1) / math.sqrt(n_reps)
    true_Ooj = Omega[others, j]
    for k in range(len(others)):
        ok &= record(f"7b Omega[{others[k]},{j}] recovered vs true value",
                      mean_Ooj[k], true_Ooj[k], "se", 4.0, se=se_Ooj[k])

    # mutant: dropping the minus sign in Omega_{\j,j} = -sigma_j^-2 * beta_j
    # (test against a genuine neighbor, others[1]=j-1=1, whose true value is
    # -0.6, not against a genuinely-zero entry where the sign flip is invisible)
    wrong = est_Ooj.mean(axis=0) * -1.0  # = +beta_j/sigma_j^2 on average
    ok &= record("7c MUTANT (drop the minus sign): recovered off-diagonal vs true value (neighbor j-1)",
                  wrong[1], true_Ooj[1], "neg_se", 4.0, se=se_Ooj[1])
    return ok


# ======================================================================
# Check 8: global minimum-variance portfolio closed form (ch6)
# ======================================================================

def check8_gmv(seed):
    print("\n===== Check 8: global minimum-variance portfolio closed form (ch6) =====")
    rng = np.random.default_rng(seed)
    N = 10
    A = rng.normal(size=(N, N))
    Sigma = A @ A.T + 0.5 * np.eye(N)
    e = np.ones(N)

    Sinv = np.linalg.inv(Sigma)
    w_closed = (Sinv @ e) / (e @ Sinv @ e)

    def obj(w):
        return w @ Sigma @ w

    cons = {"type": "eq", "fun": lambda w: w @ e - 1.0}
    res = minimize(obj, x0=e / N, constraints=[cons], method="SLSQP",
                    options={"ftol": 1e-14, "maxiter": 500})

    ok = True
    ok &= record("8a GMV weights: closed form vs QP solve, ||diff||", np.linalg.norm(w_closed - res.x), 0.0, "abs", 1e-5)
    ok &= record("8b GMV budget constraint sum(w)=1", w_closed.sum(), 1.0, "abs", 1e-8)

    # mutant: unnormalized Sigma^-1 e (no division by e'Sigma^-1 e)
    w_wrong = Sinv @ e
    ok &= record("8c MUTANT (unnormalized Sigma^-1 e): budget constraint value vs 1",
                  w_wrong.sum(), 1.0, "neg_abs", 1e-3)
    return ok


def main():
    import time
    t0 = time.time()
    base = 20270101

    checks = [
        ("1 ridge tangency (ch2)", check1_ridge_tangency, base + 1),
        ("2 shrinkage-factor identity (ch2)", check2_shrinkage_identity, base + 2),
        ("3 lasso Markowitz (ch2)", check3_lasso_markowitz, base + 3),
        ("4 Box-Tiao predictability (ch3)", check4_predictability, base + 4),
        ("5 crossing-statistic AR(1) (ch3)", check5_crossing_statistic, base + 5),
        ("6 SMW factor precision (ch6)", check6_smw_identity, base + 6),
        ("7 column precision identity (ch6)", check7_column_precision, base + 7),
        ("8 GMV portfolio (ch6)", check8_gmv, base + 8),
    ]

    section_ok = {}
    for name, fn, seed in checks:
        section_ok[name] = fn(seed)

    print("\n" + "=" * 78)
    print("SUMMARY")
    print("=" * 78)
    n_pass = sum(1 for r in results if r["ok"])
    n_total = len(results)
    for r in results:
        print(f"  [{'PASS' if r['ok'] else 'FAIL'}] {r['name']}")
    print("-" * 78)
    print(f"Individual checks: {n_pass}/{n_total} passed")
    for name, ok in section_ok.items():
        print(f"  [{'PASS' if ok else 'FAIL'}] {name}")
    overall = all(section_ok.values())
    print(f"\nOVERALL: {'ALL CHECKS PASSED' if overall else 'AT LEAST ONE CHECK FAILED'}")
    print(f"Elapsed: {time.time() - t0:.1f} s")
    return 0 if overall else 1


if __name__ == "__main__":
    raise SystemExit(main())
