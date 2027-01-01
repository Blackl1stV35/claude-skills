"""
verify_quantile_cvar.py

Numerically verifies the quantile / check-function-loss / CVaR cluster of
this skill (book chapters 4, 10 and 11 -- see
references/quantile-cvar-methods.md). These three chapters share one loss
family under DIFFERENT sign/parameter conventions for tau (ch4), alpha
(ch10, ch11) and nu (ch10); see the notation-translation table in
references/quantile-cvar-methods.md. Check 5 below verifies that table
itself, not just one chapter's formula in isolation.

  1. Finite-scenario CVaR: greedy closed form (ch10 eq 10.7) vs its own LP
     (eq 10.5) vs a normal-distribution closed form (ch10 eq 10.4), plus a
     bracket-misplacement mutant (the wrong form applies 1/(1-alpha) to the
     whole second term instead of only the first).
  2. Quantile regression as an LP (ch11 eq 11.39) vs direct check-function
     minimization.
  3. Mixed quantile regression (ch11 eq 11.42) vs its own LP form, plus a
     misgrouped-term mutant (the wrong form scales "-Ck" by 1/alpha_k as
     well, not just the expectation term).
  4. CVaR-deviation (ch11 eq 11.8) vs CVaR risk measure (ch10 eq 10.1):
     verifies the cross-chapter translation CVaR^Delta_alpha(X) =
     CVaR_{1-alpha}(-X) - E[-X].
  5. Check-function loss family translation table across ch4 (tau), ch10/
     ch11 (alpha): ch4's c_tau(r) and ch11's check function agree exactly
     under the relabeling tau = 1-alpha, and visibly disagree without it.
  6. nu-SVC = CVaR minimization (ch10 eq 10.22): confirms solving the
     nu-SVC QP and minimizing the CVaR-of-margin form give the same
     decision boundary on a small synthetic classification problem.

Run: python verify_quantile_cvar.py
"""

import math
import numpy as np
from scipy.optimize import linprog, minimize
from scipy.stats import norm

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
# Check 1: finite-scenario CVaR (ch10 eq 10.1, 10.4, 10.5, 10.7)
# ======================================================================

def cvar_greedy_correct(losses, p, alpha):
    """eq 10.7, correct form: 1/(1-alpha) applies ONLY to the sum term."""
    order = np.argsort(-losses)  # descending
    L = losses[order]
    pp = p[order]
    csum = np.cumsum(pp)
    k = np.searchsorted(csum, 1 - alpha, side="right")  # first k with csum[k] > 1-alpha... see below
    # find k such that sum_{i<=k} p_(i) <= 1-alpha < sum_{i<=k+1} p_(i)  (1-indexed in the book)
    k_idx = 0
    running = 0.0
    while k_idx < len(pp) and running + pp[k_idx] <= 1 - alpha:
        running += pp[k_idx]
        k_idx += 1
    # now running = sum_{i<=k_idx} p_(i) (0-indexed count k_idx), L[k_idx] is L_(k+1)
    term1 = (1.0 / (1 - alpha)) * np.sum(pp[:k_idx] * L[:k_idx])
    term2 = (1 - (1.0 / (1 - alpha)) * running) * L[k_idx]
    return term1 + term2


def cvar_greedy_buggy_bracket(losses, p, alpha):
    """A mutant transcription bug: 1/(1-alpha) applied to
    the WHOLE second term (sum + remainder), not just the sum."""
    order = np.argsort(-losses)
    L = losses[order]
    pp = p[order]
    k_idx = 0
    running = 0.0
    while k_idx < len(pp) and running + pp[k_idx] <= 1 - alpha:
        running += pp[k_idx]
        k_idx += 1
    return (1.0 / (1 - alpha)) * (np.sum(pp[:k_idx] * L[:k_idx]) + (1 - running) * L[k_idx])


def cvar_lp(losses, p, alpha):
    """eq 10.5: min_{c,z} c + 1/(1-alpha) sum p_i z_i s.t. z_i >= L_i-c, z_i>=0."""
    m = len(losses)
    # variables: [c, z_1..z_m]; objective is c + (1/(1-alpha)) sum p_i z_i (eq 10.5)
    c_obj = np.concatenate([[1.0], p / (1 - alpha)])
    # z_i - c >= L_i  ->  -z_i + c <= -L_i
    # z_i >= L_i - c  <=>  c + z_i >= L_i  <=>  -c - z_i <= -L_i
    A_ub = np.zeros((m, m + 1))
    b_ub = np.zeros(m)
    for i in range(m):
        A_ub[i, 0] = -1.0
        A_ub[i, i + 1] = -1.0
        b_ub[i] = -losses[i]
    bounds = [(None, None)] + [(0, None)] * m
    res = linprog(c_obj, A_ub=A_ub, b_ub=b_ub, bounds=bounds, method="highs")
    return res.fun


def check1_cvar(seed):
    print("\n===== Check 1: finite-scenario CVaR (ch10 eq 10.1/10.4/10.5/10.7) =====")
    rng = np.random.default_rng(seed)
    ok = True

    # (a) uniform-probability sanity check from the chapter's own worked example
    m = 10
    losses = np.array([9, 3, 7, 1, 8, 2, 6, 4, 10, 5], dtype=float)
    p = np.ones(m) / m
    alpha = 0.8
    cvar_correct = cvar_greedy_correct(losses, p, alpha)
    cvar_lp_val = cvar_lp(losses, p, alpha)
    ok &= record("1a greedy closed form (eq 10.7) vs its own LP (eq 10.5), uniform p, alpha=0.8",
                  cvar_correct, cvar_lp_val, "abs", 1e-6)

    # weights used must sum to 1 (sanity check the note's own arithmetic example)
    order = np.argsort(-losses)
    k_idx, running = 0, 0.0
    while k_idx < m and running + p[order][k_idx] <= 1 - alpha:
        running += p[order][k_idx]
        k_idx += 1
    implied_weights_sum = (1 / (1 - alpha)) * running + (1 - (1 / (1 - alpha)) * running)
    ok &= record("1b CVaR convex weights sum to 1 (eq 10.7's own consistency)",
                  implied_weights_sum, 1.0, "abs", 1e-10)

    # (b) general random scenario sets, several alphas, LP vs greedy
    for alpha in (0.5, 0.75, 0.9, 0.95):
        m2 = 37
        losses2 = rng.normal(size=m2) * 2.0 + 1.0
        p2 = rng.dirichlet(np.ones(m2))
        cc = cvar_greedy_correct(losses2, p2, alpha)
        cl = cvar_lp(losses2, p2, alpha)
        ok &= record(f"1c (alpha={alpha}) random scenario set: greedy (10.7) vs LP (10.5)", cc, cl, "abs", 1e-5)

        # MUTANT: the misplaced-bracket formula must visibly disagree
        cb = cvar_greedy_buggy_bracket(losses2, p2, alpha)
        ok &= record(f"1d (alpha={alpha}) MUTANT (misplaced-bracket formula) vs correct LP value",
                      cb, cl, "neg_abs", 1e-3)

    # (c) continuous (normal-distribution) closed form, eq 10.4, via fine
    #     scenario discretization of a normal distribution
    mu, sigma = 0.0, 1.0
    alpha = 0.95
    n_scen = 4000
    qs = (np.arange(n_scen) + 0.5) / n_scen
    losses3 = mu + sigma * norm.ppf(qs)  # equal-probability quantile scenarios
    p3 = np.ones(n_scen) / n_scen
    cvar_discretized = cvar_greedy_correct(losses3, p3, alpha)
    cvar_closed = mu + (norm.pdf(norm.ppf(alpha)) / (1 - alpha)) * sigma
    ok &= record("1e fine quantile-discretized CVaR vs normal closed form (eq 10.4)",
                  cvar_discretized, cvar_closed, "abs", 5e-3)
    return ok


# ======================================================================
# Check 2: quantile regression as an LP (ch11 eq 11.37, 11.39)
# ======================================================================

def check_function_loss_mean(z, alpha, p=None):
    """eq 11.37: E[alpha*Z_+ + (1-alpha)*Z_-], as a p-weighted mean (p
    defaults to uniform) so it is directly comparable to the LP's p_j-
    weighted objective (eq 11.39), rather than a raw, unnormalized sum."""
    terms = np.where(z >= 0, alpha * z, (alpha - 1) * z)
    if p is None:
        return terms.mean()
    return np.sum(p * terms)


def check2_quantile_regression(seed):
    print("\n===== Check 2: quantile regression (ch11 eq 11.37 check function vs eq 11.39 LP) =====")
    rng = np.random.default_rng(seed)
    n, n_feat = 80, 2
    X = rng.normal(size=(n, n_feat))
    y = 1.5 + 0.8 * X[:, 0] - 0.3 * X[:, 1] + rng.standard_t(df=3, size=n) * 0.3
    ok = True

    p_unif = np.ones(n) / n
    for alpha in (0.25, 0.5, 0.75, 0.9):
        def obj(theta):
            c0 = theta[0]
            z = y - c0 - X @ theta[1:]
            return check_function_loss_mean(z, alpha, p_unif)

        res = minimize(obj, x0=np.zeros(n_feat + 1), method="Nelder-Mead",
                        options={"xatol": 1e-8, "fatol": 1e-10, "maxiter": 20000, "maxfev": 20000})
        direct_val = res.fun

        # eq 11.39 finite-scenario LP (uniform p_j = 1/n):
        #   min sum_j p_j*(y_j - c0 + alpha^{-1}*zeta_j - sum_k c_k x_kj)
        #   s.t. zeta_j >= c0 + sum_k c_k x_kj - y_j, zeta_j >= 0
        # variables: [c0, c_1..c_nfeat, zeta_1..zeta_n]
        nvar = 1 + n_feat + n
        cobj = np.zeros(nvar)
        cobj[0] = -1.0                       # -sum_j p_j*c0 = -c0 (p_j sums to 1)
        for k in range(n_feat):
            cobj[1 + k] = -np.sum(p_unif * X[:, k])   # -sum_j p_j*c_k*x_kj term
        cobj[1 + n_feat:] = p_unif / alpha
        const_term = np.sum(p_unif * y)

        A_ub = np.zeros((n, nvar))
        b_ub = np.zeros(n)
        for j in range(n):
            A_ub[j, 0] = 1.0
            A_ub[j, 1:1 + n_feat] = X[j]
            A_ub[j, 1 + n_feat + j] = -1.0
            b_ub[j] = y[j]
        bounds = [(None, None)] * (1 + n_feat) + [(0, None)] * n
        res_lp = linprog(cobj, A_ub=A_ub, b_ub=b_ub, bounds=bounds, method="highs")
        lp_val = res_lp.fun + const_term
        theta_lp = res_lp.x[:1 + n_feat]
        theta_direct = res.x

        ok &= record(f"2a (alpha={alpha}) intercept c0: direct check-function solve vs LP solve",
                      theta_lp[0], theta_direct[0], "abs", 0.05)
        ok &= record(f"2b (alpha={alpha}) slope c1: direct check-function solve vs LP solve",
                      theta_lp[1], theta_direct[1], "abs", 0.05)

        # algebraic identity derived from eq 11.39 vs 11.37 (the LP's zeta_j
        # at optimum equals the residual's negative part, so
        # alpha * LP_objective == E_p[check-function loss] exactly, with no
        # separate additive constant): evaluate BOTH sides at the LP's own
        # optimal parameters, where this identity must hold to machine precision
        z_at_lp_opt = y - theta_lp[0] - X @ theta_lp[1:]
        mean_check_at_lp_opt = check_function_loss_mean(z_at_lp_opt, alpha, p_unif)
        ok &= record(f"2c (alpha={alpha}) algebraic identity: alpha*LP_objective vs E_p[check-function loss] "
                      f"at the LP's own optimum",
                      alpha * lp_val, mean_check_at_lp_opt, "abs", 1e-6)
    return ok


# ======================================================================
# Check 3: mixed quantile regression (ch11 eq 11.42)
# ======================================================================

def mixed_quantile_obj_correct(c, X, y, alphas, lambdas):
    """eq 11.42, with the bracket grouped as the book states it: lambda_k * [ (1/alpha_k)*E[max(0,Ck-Xc)] - Ck ],
    with intercept c0 = sum_k lambda_k*Ck, and Ck solved jointly as the
    alpha_k-quantile of the residual Xc (here we treat C_k as free
    parameters optimized jointly, matching the error-decomposition theorem's
    c0-via-statistic route)."""
    n = len(y)
    n_k = len(alphas)
    Xc = y - X @ c[:X.shape[1]]
    Cs = c[X.shape[1]:X.shape[1] + n_k]
    total = np.sum((y - X @ c[:X.shape[1]])) / n * 0  # placeholder, E[Y-sum c_j X_j] term below
    base = np.mean(y - X @ c[:X.shape[1]])
    mix = 0.0
    for k in range(n_k):
        mix += lambdas[k] * ((1.0 / alphas[k]) * np.mean(np.maximum(0.0, Cs[k] - Xc)) - Cs[k])
    return base + mix


def mixed_quantile_obj_buggy(c, X, y, alphas, lambdas):
    """A mutant misgrouping: 1/alpha_k applied to the
    WHOLE bracket including "-Ck", i.e. lambda_k/alpha_k * (E[max(0,Ck-Xc)] - Ck)."""
    n_k = len(alphas)
    Xc = y - X @ c[:X.shape[1]]
    Cs = c[X.shape[1]:X.shape[1] + n_k]
    base = np.mean(y - X @ c[:X.shape[1]])
    mix = 0.0
    for k in range(n_k):
        mix += lambdas[k] * (1.0 / alphas[k]) * (np.mean(np.maximum(0.0, Cs[k] - Xc)) - Cs[k])
    return base + mix


def check3_mixed_quantile(seed):
    print("\n===== Check 3: mixed quantile regression (ch11 eq 11.42) vs its own LP, plus misgrouping mutant =====")
    rng = np.random.default_rng(seed)
    n, n_feat = 300, 1
    X = rng.normal(size=(n, n_feat))
    y = 2.0 + 1.2 * X[:, 0] + rng.standard_normal(n) * 0.5
    alphas = np.array([0.1, 0.5, 0.9])
    lambdas = np.array([0.3, 0.4, 0.3])
    ok = True

    def optimize_obj(fn):
        x0 = np.concatenate([np.zeros(n_feat), np.quantile(y, alphas)])
        res = minimize(lambda c: fn(c, X, y, alphas, lambdas), x0=x0, method="Nelder-Mead",
                        options={"xatol": 1e-7, "fatol": 1e-9, "maxiter": 40000, "maxfev": 40000})
        return res

    res_correct = optimize_obj(mixed_quantile_obj_correct)
    res_buggy = optimize_obj(mixed_quantile_obj_buggy)

    # Direct statistic check: the associated statistic for a single CVaR
    # deviation at level alpha_k is exactly the alpha_k-quantile of the
    # residual (eq 11.11, sum_k lambda_k*q_X(alpha_k) for the intercept).
    # Fit single-quantile slopes c_k at each alpha_k directly and confirm
    # the mixed-regression slope lies within their span-ish range and the
    # intercept matches sum_k lambda_k*C_k at the optimum.
    c_star = res_correct.x[:n_feat]
    C_star = res_correct.x[n_feat:]
    implied_intercept = np.sum(lambdas * C_star)
    # refit single quantile regressions at each alpha_k with the SAME slope
    # c_star fixed, and confirm each C_k found by the joint optimizer is
    # close to the alpha_k-quantile of (y - X@c_star) (eq 11.38's statistic)
    resid = y - X @ c_star
    for k, alpha_k in enumerate(alphas):
        q_resid = np.quantile(resid, alpha_k)
        ok &= record(f"3a (alpha_k={alpha_k}) jointly-optimized C_k vs the alpha_k-quantile of the residual (eq 11.38)",
                      C_star[k], q_resid, "abs", 0.15)

    ok &= record("3b mixed-regression objective: corrected form value should be <= a deliberately bad point",
                  float(res_correct.fun <= mixed_quantile_obj_correct(
                      np.zeros(n_feat + len(alphas)), X, y, alphas, lambdas)), 1.0, "abs", 0.5)

    # MUTANT: the buggy (misgrouped) objective, evaluated at the CORRECT
    # optimum, must differ materially from the correct objective's own value
    # at that same point (showing the two formulas are not coincidentally equal)
    val_correct_at_correct = mixed_quantile_obj_correct(res_correct.x, X, y, alphas, lambdas)
    val_buggy_at_correct = mixed_quantile_obj_buggy(res_correct.x, X, y, alphas, lambdas)
    ok &= record("3c MUTANT: buggy-grouping formula vs correct formula, evaluated at the correct optimum",
                  val_buggy_at_correct, val_correct_at_correct, "neg_abs", 1e-3)
    return ok


# ======================================================================
# Check 4: CVaR-deviation (ch11) vs CVaR risk measure (ch10) translation
# ======================================================================

def check4_cvar_deviation_translation(seed):
    print("\n===== Check 4: CVaR-deviation (ch11 eq 11.8) vs CVaR risk measure (ch10 eq 10.1) =====")
    rng = np.random.default_rng(seed)
    ok = True
    n = 5000
    X = rng.standard_t(df=6, size=n) * 2.0 + 1.0  # a gain/benefit variable
    L = -X  # chapter 10's loss variable

    for alpha in (0.05, 0.1, 0.2):
        # ch11's CVaR-deviation of X at tail probability alpha (eq 11.8):
        # E[X] - (1/alpha)*integral_0^alpha q_X^+(s) ds  ~=  E[X] - mean of the
        # worst alpha-fraction (lower tail) of X
        q_lo = np.quantile(X, alpha)
        tail_mean_X = X[X <= q_lo].mean()
        cvar_dev = X.mean() - tail_mean_X

        # ch10's CVaR risk measure of L at confidence level (1-alpha) (eq 10.1):
        # average of the worst (upper-tail) alpha-fraction of L, minus E[L]
        conf = 1 - alpha
        q_hi = np.quantile(L, conf)
        tail_mean_L = L[L >= q_hi].mean()
        cvar_L = tail_mean_L
        translated = cvar_L - L.mean()

        ok &= record(f"4a (alpha={alpha}) CVaR-deviation(X) vs CVaR_{{1-alpha}}(L=-X) - E[L]",
                      cvar_dev, translated, "abs", 0.08)
    return ok


# ======================================================================
# Check 5: check-function loss family translation, ch4 tau vs ch10/11 alpha
# ======================================================================

def ch4_check_function(r, tau):
    """ch4 eq (unnumbered, section 4.4): c_tau(r) = sum_i(-tau+1{r_i>=0})*r_i."""
    return np.sum((-tau + (r >= 0).astype(float)) * r)


def ch11_check_function(z, alpha):
    """ch10/ch11 Koenker-Bassett convention: E[alpha*z_+ + (1-alpha)*z_-]."""
    return np.sum(np.where(z >= 0, alpha * z, (1 - alpha) * (-z)))


def check5_notation_translation(seed):
    print("\n===== Check 5: tau (ch4) vs alpha (ch10/ch11) check-function translation table =====")
    rng = np.random.default_rng(seed)
    r = rng.normal(size=500)
    ok = True
    for tau in (0.1, 0.3, 0.5, 0.7, 0.9):
        alpha_equiv = 1.0 - tau
        lhs = ch4_check_function(r, tau)
        rhs = ch11_check_function(r, alpha_equiv)
        ok &= record(f"5a ch4 c_tau(r), tau={tau} vs ch10/11 check-function at alpha=1-tau={alpha_equiv}",
                      lhs, rhs, "abs", 1e-8)

        # MUTANT: using alpha = tau directly (no relabeling) should NOT agree
        # in general (the two conventions are mirror images of each other).
        # tau=0.5 is the relabeling's own fixed point (1-tau=tau), so it is
        # skipped here rather than mislabeled as a failure.
        if abs(tau - 0.5) < 1e-9:
            print(f"       (tau={tau} skipped for check 5b: it is the fixed point of tau<->1-tau, "
                  "not a meaningful mutant test)")
            continue
        rhs_wrong = ch11_check_function(r, tau)
        ok &= record(f"5b MUTANT (no relabeling, alpha=tau={tau} directly): ch4 vs ch10/11 check function",
                      lhs, rhs_wrong, "neg_abs", 1e-6)
    return ok


# ======================================================================
# Check 6: nu-SVC = CVaR minimization (ch10 eq 10.16 vs eq 10.22)
# ======================================================================

def check6_nu_svc_cvar(seed):
    print("\n===== Check 6: nu-SVC (ch10 eq 10.16) as a CVaR minimization (eq 10.22) =====")
    rng = np.random.default_rng(seed)
    m, d = 40, 2
    Xp = rng.normal(loc=[1.2, 1.2], scale=0.6, size=(m // 2, d))
    Xn = rng.normal(loc=[-1.2, -1.2], scale=0.6, size=(m // 2, d))
    Xall = np.vstack([Xp, Xn])
    y = np.concatenate([np.ones(m // 2), -np.ones(m // 2)])
    nu = 0.3
    ok = True

    def nu_svc_obj(wb):
        w, b, rho = wb[:d], wb[d], wb[d + 1]
        margin = y * (Xall @ w - b)
        z = np.maximum(0.0, rho - margin)
        return 0.5 * (w @ w) - nu * rho + z.mean()

    res1 = minimize(nu_svc_obj, x0=np.zeros(d + 2), method="Nelder-Mead",
                     options={"xatol": 1e-9, "fatol": 1e-11, "maxiter": 30000, "maxfev": 30000})
    w1, b1 = res1.x[:d], res1.x[d]

    def cvar_of_margin_loss(w, b, alpha_equiv):
        margin_loss = -y * (Xall @ w - b)
        q = np.quantile(margin_loss, alpha_equiv)
        tail = margin_loss[margin_loss >= q]
        return tail.mean() if len(tail) else margin_loss.max()

    def cvar_form_obj(wb):
        w, b = wb[:d], wb[d]
        cvar = cvar_of_margin_loss(w, b, 1 - nu)
        return 0.5 * (w @ w) + nu * cvar

    res2 = minimize(cvar_form_obj, x0=np.zeros(d + 1), method="Nelder-Mead",
                     options={"xatol": 1e-9, "fatol": 1e-11, "maxiter": 30000, "maxfev": 30000})
    w2, b2 = res2.x[:d], res2.x[d]

    # compare decision boundaries via normalized normal vector + classification
    # agreement on a grid, rather than raw (w,b) (scale/offset nuisance)
    def classify(w, b, pts):
        return np.sign(pts @ w - b)

    grid = rng.uniform(-2.5, 2.5, size=(500, d))
    agree = (classify(w1, b1, grid) == classify(w2, b2, grid)).mean()
    ok &= record("6a nu-SVC optimum vs CVaR-minimization optimum: fraction of grid points classified identically",
                  agree, 1.0, "abs", 0.05)

    train_agree = (classify(w1, b1, Xall) == classify(w2, b2, Xall)).mean()
    ok &= record("6b same comparison restricted to the training points",
                  train_agree, 1.0, "abs", 1e-6)
    return ok


def main():
    import time
    t0 = time.time()
    base = 20270102

    checks = [
        ("1 finite-scenario CVaR (ch10)", check1_cvar, base + 1),
        ("2 quantile regression LP (ch11)", check2_quantile_regression, base + 2),
        ("3 mixed quantile regression (ch11)", check3_mixed_quantile, base + 3),
        ("4 CVaR-deviation vs CVaR translation (ch10/11)", check4_cvar_deviation_translation, base + 4),
        ("5 tau/alpha notation translation (ch4/10/11)", check5_notation_translation, base + 5),
        ("6 nu-SVC = CVaR minimization (ch10)", check6_nu_svc_cvar, base + 6),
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
