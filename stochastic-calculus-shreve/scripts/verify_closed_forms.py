"""
verify_closed_forms.py

Numerically verifies core pricing-theory formulas from Shreve, "Stochastic
Calculus for Finance II", chapters 4, 5, 6 and 10 (plus one chapter-7 barrier
check reusing this script's Monte Carlo machinery). Companion to the
already-executed chapter 2/3/8/9/11 verify passes described in this skill's
SKILL.md "Source and limits" section.

All checks use fixed seeds (reproducible) and print an explicit PASS/FAIL
table with the actual numbers, not just a verdict. Checks 1-5 run in seconds;
check 6 (HJM drift) and check 7 (barrier) were hardened in a later pass (see
SKILL.md's "Source and limits" section) to fix two statistical-
power gaps a 4-seed sweep and mutation-test battery found, which pushes the
full run to several minutes -- see that section for the seed-sweep/mutation-test
evidence and the actual measured runtime.

Formula sources (see this skill's references/ directory for full transcription):
  1. BSM price + Greeks (ch04, eq. 4.5.19-4.5.25) vs finite differences and
     Monte Carlo (pathwise delta, bump-and-revalue price).
  2. Girsanov's theorem (ch05, Thm 5.2.3) -- price under P with an explicit
     change of measure vs direct risk-neutral simulation under P-tilde.
  3. Feynman-Kac (ch06, Thm 6.4.3) on the Vasicek process with a quadratic
     payoff -- closed-form E[discounted X_T^2] vs PDE finite-difference
     residual vs Monte Carlo simulation of the SDE.
  4. Vasicek zero-coupon bond price (ch04 solution + ch06 Hull-White ODEs
     specialized to constants) vs Monte Carlo of the short-rate SDE.
  5. CIR zero-coupon bond price (ch06, Riccati ODE closed form) vs Monte
     Carlo of the CIR short-rate SDE (exact noncentral chi-square stepping,
     plus a full-truncation Euler column for comparison).
  6. HJM no-arbitrage drift condition (ch10, Thm 10.3.1/10.3.2) -- imposing
     it reproduces a martingale discounted bond price; a zero-drift negative
     control breaks the martingale property. Hardened (n_steps, n_paths,
     T_star, sigma0) so a mutation test that scales the true drift by 0.9 (a
     10% no-arbitrage violation) is now reliably caught -- see check6_hjm.
  7. Up-and-out barrier call (ch07, eq. 7.3.19/7.3.20) with the discrete-
     monitoring continuity correction (+0.5826*sigma*sqrt(dt), Broadie-
     Glasserman-Kou) flagged by the chapter-3 Brownian-motion verify pass.
     Hardened (n_steps 60 -> 500) after a 4-seed sweep found a same-sign
     discretization bias that failed outright under one seed -- see
     check7_barrier.

Tolerance policy (fixed before the first full run, not adjusted afterward):
  - Monte Carlo vs closed form / PDE: pass if |diff| <= 4 * standard_error.
  - Deterministic / finite-difference / algebraic identities: pass if the
    residual is below an explicit absolute tolerance stated at the check.
  - Negative controls are expected to FAIL the same 4-SE criterion (or show
    an economically large multiple-of-SE gap); the script reports this
    explicitly rather than silently passing everything.
"""

import math
import numpy as np
from scipy.stats import norm
from scipy.optimize import brentq

N = norm.cdf
n_pdf = norm.pdf

# ----------------------------------------------------------------------
# Result bookkeeping
# ----------------------------------------------------------------------

results = []


def record(name, observed, expected, tol_kind, tol, se=None, extra=""):
    """tol_kind: 'abs' -> |observed-expected| <= tol
                 'se'  -> |observed-expected| <= tol * se  (se required)
                 'neg_se' -> expect the SAME se test to FAIL (negative control)
    """
    diff = observed - expected
    if tol_kind == "abs":
        ok = abs(diff) <= tol
        detail = f"|diff|={abs(diff):.6g} tol={tol:.6g}"
    elif tol_kind == "se":
        z = abs(diff) / se if se else float("inf")
        ok = z <= tol
        detail = f"diff={diff:.6g} se={se:.6g} z={z:.3f} (pass if z<={tol})"
    elif tol_kind == "neg_se":
        z = abs(diff) / se if se else float("inf")
        ok = z > tol  # control SHOULD be far off
        detail = f"diff={diff:.6g} se={se:.6g} z={z:.3f} (control: pass if z>{tol})"
    else:
        raise ValueError(tol_kind)
    results.append(dict(name=name, observed=observed, expected=expected,
                         ok=ok, detail=detail, extra=extra))
    tag = "PASS" if ok else "FAIL"
    print(f"[{tag}] {name}")
    print(f"       observed={observed:.8g}  expected={expected:.8g}  {detail}")
    if extra:
        print(f"       {extra}")
    return ok


# ----------------------------------------------------------------------
# BSM closed forms (ch04 eq. 4.5.19-4.5.25; d+/d- per ch05 eq. 5.2.32-5.2.36)
# ----------------------------------------------------------------------

def bsm_dpm(tau, x, K, r, sigma):
    dm = (math.log(x / K) + (r - 0.5 * sigma ** 2) * tau) / (sigma * math.sqrt(tau))
    dp = dm + sigma * math.sqrt(tau)
    return dp, dm


def bsm_call_price(t, x, K, T, r, sigma):
    tau = T - t
    dp, dm = bsm_dpm(tau, x, K, r, sigma)
    return x * N(dp) - math.exp(-r * tau) * K * N(dm)


def bsm_greeks_closed_form(t, x, K, T, r, sigma):
    """Closed-form delta, gamma, theta (Shreve 4.5.23-4.5.25, c_t convention),
    plus the standard (market) vega and rho formulas, which ch04's notes flag
    as stated-but-not-displayed in the book (vega) / not covered on the read
    pages (rho) -- included here as ordinary BSM formulas, not claimed as
    numbered Shreve equations."""
    tau = T - t
    dp, dm = bsm_dpm(tau, x, K, r, sigma)
    delta = N(dp)
    gamma = n_pdf(dp) / (x * sigma * math.sqrt(tau))
    # theta = c_t (calendar-time derivative); Shreve's sign convention, always negative for a call
    theta = -(sigma * x * n_pdf(dp)) / (2 * math.sqrt(tau)) - r * K * math.exp(-r * tau) * N(dm)
    vega = x * n_pdf(dp) * math.sqrt(tau)
    rho = K * tau * math.exp(-r * tau) * N(dm)
    return dict(delta=delta, gamma=gamma, theta=theta, vega=vega, rho=rho)


def vasicek_mean_var(R0, a, b, sigma, tau):
    m = math.exp(-b * tau) * R0 + (a / b) * (1 - math.exp(-b * tau))
    v = (sigma ** 2 / (2 * b)) * (1 - math.exp(-2 * b * tau))
    return m, v


def vasicek_bond_price(R0, a, b, sigma, T):
    """Closed-form Vasicek ZCB price at t=0, via ch06's Hull-White ODEs
    (C'=bC-1, A'=-aC+0.5 sigma^2 C^2) specialized to constant coefficients
    and integrated by high-precision quadrature (not Monte Carlo)."""
    from scipy.integrate import quad

    def C(s):
        return (1.0 / b) * (1.0 - math.exp(-b * (T - s)))

    A, _ = quad(lambda s: a * C(s) - 0.5 * sigma ** 2 * C(s) ** 2, 0.0, T, limit=200)
    return math.exp(-R0 * C(0.0) - A)


def cir_mean_var(R0, a, b, sigma, tau):
    m = math.exp(-b * tau) * R0 + (a / b) * (1 - math.exp(-b * tau))
    v = ((sigma ** 2 / b) * R0 * (math.exp(-b * tau) - math.exp(-2 * b * tau))
         + (a * sigma ** 2 / (2 * b ** 2)) * (1 - 2 * math.exp(-b * tau) + math.exp(-2 * b * tau)))
    return m, v


def cir_bond_price(R0, a, b, sigma, T):
    """Closed-form CIR ZCB price at t=0, ch06's Riccati-ODE closed form
    (gamma=0.5*sqrt(b^2+2 sigma^2); C, A via sinh/cosh)."""
    gamma = 0.5 * math.sqrt(b ** 2 + 2 * sigma ** 2)
    sh, ch = math.sinh(gamma * T), math.cosh(gamma * T)
    denom = gamma * ch + 0.5 * b * sh
    C = sh / denom
    A = -(2 * a / sigma ** 2) * math.log((gamma * math.exp(0.5 * b * T)) / denom)
    return math.exp(-R0 * C - A)


# ========================================================================
# Check 1: BSM price and Greeks -- finite differences + Monte Carlo
# ========================================================================

def check1_bsm(seed):
    print("\n===== Check 1: Black-Scholes-Merton price and Greeks (ch04) =====")
    S0, K, T, r, sigma = 100.0, 100.0, 1.0, 0.05, 0.20
    t0 = 0.0

    price = bsm_call_price(t0, S0, K, T, r, sigma)
    g = bsm_greeks_closed_form(t0, S0, K, T, r, sigma)
    print(f"closed-form price={price:.6f} delta={g['delta']:.6f} gamma={g['gamma']:.6f} "
          f"theta={g['theta']:.6f} vega={g['vega']:.6f} rho={g['rho']:.6f}")

    ok = True

    # --- (a) finite-difference derivatives of the closed-form price itself ---
    hS = 1e-3 * S0
    fd_delta = (bsm_call_price(t0, S0 + hS, K, T, r, sigma)
                - bsm_call_price(t0, S0 - hS, K, T, r, sigma)) / (2 * hS)
    ok &= record("1a delta: closed form vs finite difference in S",
                  fd_delta, g["delta"], "abs", 1e-6)

    fd_gamma = (bsm_call_price(t0, S0 + hS, K, T, r, sigma)
                - 2 * price
                + bsm_call_price(t0, S0 - hS, K, T, r, sigma)) / (hS ** 2)
    ok &= record("1b gamma: closed form vs finite difference in S",
                  fd_gamma, g["gamma"], "abs", 1e-4)

    ht = 1e-5
    # theta = c_t: derivative w.r.t. calendar time t (NOT w.r.t. tau=T-t)
    fd_theta = (bsm_call_price(t0 + ht, S0, K, T, r, sigma)
                - bsm_call_price(t0 - ht, S0, K, T, r, sigma)) / (2 * ht)
    ok &= record("1c theta (c_t): closed form vs finite difference in t",
                  fd_theta, g["theta"], "abs", 1e-4)

    hsig = 1e-5
    fd_vega = (bsm_call_price(t0, S0, K, T, r, sigma + hsig)
               - bsm_call_price(t0, S0, K, T, r, sigma - hsig)) / (2 * hsig)
    ok &= record("1d vega: closed form vs finite difference in sigma",
                  fd_vega, g["vega"], "abs", 1e-4)

    hr = 1e-5
    fd_rho = (bsm_call_price(t0, S0, K, T, r + hr, sigma)
              - bsm_call_price(t0, S0, K, T, r - hr, sigma)) / (2 * hr)
    ok &= record("1e rho: closed form vs finite difference in r",
                  fd_rho, g["rho"], "abs", 1e-4)

    # --- (b) Monte Carlo price (bump-and-revalue-free: direct terminal simulation) ---
    rng = np.random.default_rng(seed)
    n_paths = 400_000
    Z = rng.standard_normal(n_paths // 2)
    Z = np.concatenate([Z, -Z])  # antithetic variates
    ST = S0 * np.exp((r - 0.5 * sigma ** 2) * T + sigma * math.sqrt(T) * Z)
    disc_payoff = math.exp(-r * T) * np.maximum(ST - K, 0.0)
    mc_price = disc_payoff.mean()
    # antithetic SE: treat each antithetic pair-average as one iid sample
    pair_avg = 0.5 * (disc_payoff[:n_paths // 2] + disc_payoff[n_paths // 2:])
    se_price = pair_avg.std(ddof=1) / math.sqrt(n_paths // 2)
    ok &= record("1f price: closed form vs Monte Carlo (antithetic)",
                  mc_price, price, "se", 4.0, se=se_price)

    # --- (c) Monte Carlo delta: pathwise estimator d(disc payoff)/dS0
    #         = exp(-rT) * 1{ST>K} * ST/S0  (since dST/dS0 = ST/S0 for GBM)
    pathwise = math.exp(-r * T) * (ST > K) * (ST / S0)
    mc_delta = pathwise.mean()
    pair_avg_d = 0.5 * (pathwise[:n_paths // 2] + pathwise[n_paths // 2:])
    se_delta = pair_avg_d.std(ddof=1) / math.sqrt(n_paths // 2)
    ok &= record("1g delta: closed form vs Monte Carlo pathwise estimator",
                  mc_delta, g["delta"], "se", 4.0, se=se_delta)

    # --- (d) Monte Carlo delta: independent bump-and-revalue check, common random numbers
    rng2 = np.random.default_rng(seed + 1)
    Zb = rng2.standard_normal(n_paths // 2)
    Zb = np.concatenate([Zb, -Zb])
    h_bump = 0.01 * S0
    ST_up = (S0 + h_bump) * np.exp((r - 0.5 * sigma ** 2) * T + sigma * math.sqrt(T) * Zb)
    ST_dn = (S0 - h_bump) * np.exp((r - 0.5 * sigma ** 2) * T + sigma * math.sqrt(T) * Zb)
    bump_delta_samples = math.exp(-r * T) * (np.maximum(ST_up - K, 0.0)
                                              - np.maximum(ST_dn - K, 0.0)) / (2 * h_bump)
    mc_bump_delta = bump_delta_samples.mean()
    pair_avg_b = 0.5 * (bump_delta_samples[:n_paths // 2] + bump_delta_samples[n_paths // 2:])
    se_bump = pair_avg_b.std(ddof=1) / math.sqrt(n_paths // 2)
    ok &= record("1h delta: closed form vs Monte Carlo bump-and-revalue (common random numbers)",
                  mc_bump_delta, g["delta"], "se", 4.0, se=se_bump)

    return ok


# ========================================================================
# Check 2: Girsanov's theorem -- real-world (explicit change of measure)
#          vs risk-neutral direct simulation of the same option price
# ========================================================================

def check2_girsanov(seed):
    print("\n===== Check 2: Girsanov's theorem, same price under two measures (ch05) =====")
    S0, K, T, r, sigma, mu = 100.0, 100.0, 1.0, 0.05, 0.20, 0.12
    n_paths = 400_000
    theta = (mu - r) / sigma
    closed_form = bsm_call_price(0.0, S0, K, T, r, sigma)

    ok = True

    # --- (a) real-world measure P, explicit Girsanov change of measure to P-tilde ---
    rng_p = np.random.default_rng(seed)
    W_T = rng_p.normal(0.0, math.sqrt(T), n_paths)
    ST_real = S0 * np.exp(sigma * W_T + (mu - 0.5 * sigma ** 2) * T)
    disc_payoff_real = math.exp(-r * T) * np.maximum(ST_real - K, 0.0)
    Z_T = np.exp(-theta * W_T - 0.5 * theta ** 2 * T)  # Radon-Nikodym derivative, eq. 5.2.3-ish

    ok &= record("2a E[Z_T] approx 1 (Z is the Radon-Nikodym derivative, EZ=1)",
                  Z_T.mean(), 1.0, "se", 4.0, se=Z_T.std(ddof=1) / math.sqrt(n_paths))

    girsanov_weighted = Z_T * disc_payoff_real
    price_girsanov = girsanov_weighted.mean()
    se_girsanov = girsanov_weighted.std(ddof=1) / math.sqrt(n_paths)

    # --- (b) risk-neutral measure P-tilde, direct simulation (independent RNG stream) ---
    rng_q = np.random.default_rng(seed + 1)
    W_T_tilde = rng_q.normal(0.0, math.sqrt(T), n_paths)
    ST_rn = S0 * np.exp(sigma * W_T_tilde + (r - 0.5 * sigma ** 2) * T)
    disc_payoff_rn = math.exp(-r * T) * np.maximum(ST_rn - K, 0.0)
    price_direct = disc_payoff_rn.mean()
    se_direct = disc_payoff_rn.std(ddof=1) / math.sqrt(n_paths)

    combined_se = math.sqrt(se_girsanov ** 2 + se_direct ** 2)
    ok &= record("2b price under P via Girsanov reweighting vs price under P-tilde directly",
                  price_girsanov, price_direct, "se", 4.0, se=combined_se,
                  extra=f"closed form={closed_form:.6f}")

    ok &= record("2c price under P via Girsanov reweighting vs closed form",
                  price_girsanov, closed_form, "se", 4.0, se=se_girsanov)
    ok &= record("2d price under P-tilde direct simulation vs closed form",
                  price_direct, closed_form, "se", 4.0, se=se_direct)

    # --- (e) negative control: UNWEIGHTED real-world discounted payoff must NOT
    #         equal the risk-neutral price (demonstrates the reweighting is essential) ---
    unweighted = disc_payoff_real.mean()
    se_unweighted = disc_payoff_real.std(ddof=1) / math.sqrt(n_paths)
    ctrl_ok = record("2e NEGATIVE CONTROL: unweighted real-world E[disc payoff] vs closed form",
                      unweighted, closed_form, "neg_se", 4.0, se=se_unweighted,
                      extra="expected to FAIL the 4-SE test: shows the Girsanov reweighting "
                            "in 2a-2c is not a no-op")
    ok &= ctrl_ok

    return ok


# ========================================================================
# Check 3: Feynman-Kac (ch06, Thm 6.4.3) on the Vasicek process, h(x)=x^2
# ========================================================================

def check3_feynman_kac(seed):
    print("\n===== Check 3: Feynman-Kac on Vasicek process, h(x)=x^2 (ch06) =====")
    a_v, b_v, sigma_v = 0.05, 0.4, 0.03
    x0, t0, T, r_fk = 0.03, 0.0, 2.0, 0.04

    def f_closed(t, x):
        tau = T - t
        m, v = vasicek_mean_var(x, a_v, b_v, sigma_v, tau)
        return math.exp(-r_fk * tau) * (m ** 2 + v)

    f0 = f_closed(t0, x0)
    print(f"closed-form f(0,x0)={f0:.8f}")

    ok = True

    # --- (a) PDE residual: f_t + (a-b x) f_x + 0.5 sigma^2 f_xx = r f, f(T,x)=x^2
    for (tt, xx) in [(0.5, 0.03), (1.0, 0.06), (1.5, 0.0)]:
        hx, ht = 1e-4, 1e-5
        f_t = (f_closed(tt + ht, xx) - f_closed(tt - ht, xx)) / (2 * ht)
        f_x = (f_closed(tt, xx + hx) - f_closed(tt, xx - hx)) / (2 * hx)
        f_xx = (f_closed(tt, xx + hx) - 2 * f_closed(tt, xx) + f_closed(tt, xx - hx)) / (hx ** 2)
        lhs = f_t + (a_v - b_v * xx) * f_x + 0.5 * sigma_v ** 2 * f_xx
        rhs = r_fk * f_closed(tt, xx)
        ok &= record(f"3a PDE residual at (t={tt},x={xx}): f_t+beta f_x+0.5 gamma^2 f_xx vs r*f",
                      lhs, rhs, "abs", 1e-5)

    # terminal condition
    ok &= record("3b terminal condition f(T,x)=x^2 at x=0.05",
                  f_closed(T - 1e-9, 0.05), 0.05 ** 2, "abs", 1e-6)

    # --- (c) Monte Carlo: Euler-Maruyama simulation of the Vasicek SDE, O(paths) memory
    rng = np.random.default_rng(seed)
    n_paths = 200_000
    n_steps = 400
    dt = T / n_steps
    X = np.full(n_paths, x0)
    sqdt = math.sqrt(dt)
    for _ in range(n_steps):
        Z = rng.standard_normal(n_paths)
        X = X + (a_v - b_v * X) * dt + sigma_v * sqdt * Z
    disc_payoff = math.exp(-r_fk * T) * X ** 2
    mc_f0 = disc_payoff.mean()
    se_f0 = disc_payoff.std(ddof=1) / math.sqrt(n_paths)
    ok &= record("3c f(0,x0): closed form vs Monte Carlo simulation of the Vasicek SDE",
                  mc_f0, f0, "se", 4.0, se=se_f0)

    return ok


# ========================================================================
# Check 4: Vasicek zero-coupon bond price -- closed form vs Monte Carlo
# ========================================================================

def check4_vasicek_bond(seed):
    print("\n===== Check 4: Vasicek zero-coupon bond price (ch04 solution, ch06 ODEs) =====")
    R0, a_v, b_v, sigma_v, T = 0.03, 0.05, 0.4, 0.02, 5.0
    ok = True

    # --- (a) sampler validation: exact-step simulated R(T) mean/var vs ch04 closed form
    rng = np.random.default_rng(seed)
    n_paths = 200_000
    n_steps = 250
    dt = T / n_steps
    R = np.full(n_paths, R0)
    decay = math.exp(-b_v * dt)
    mean_incr = (a_v / b_v) * (1 - decay)
    sd_incr = sigma_v * math.sqrt((1 - math.exp(-2 * b_v * dt)) / (2 * b_v))
    R_path_sum = np.zeros(n_paths)  # for trapezoid
    R_prev = R.copy()
    integral = np.zeros(n_paths)
    for _ in range(n_steps):
        Z = rng.standard_normal(n_paths)
        R_new = R * decay + mean_incr + sd_incr * Z
        integral += 0.5 * (R + R_new) * dt  # trapezoid
        R = R_new
    m_theory, v_theory = vasicek_mean_var(R0, a_v, b_v, sigma_v, T)
    se_mean = math.sqrt(v_theory / n_paths)  # approx (exact-step sampler has var=v_theory exactly)
    ok &= record("4a exact-step sampler E[R(T)] vs ch04 closed-form mean",
                  R.mean(), m_theory, "se", 4.0, se=R.std(ddof=1) / math.sqrt(n_paths))
    sample_var = R.var(ddof=1)
    se_var = v_theory * math.sqrt(2.0 / (n_paths - 1))
    ok &= record("4b exact-step sampler Var[R(T)] vs ch04 closed-form variance",
                  sample_var, v_theory, "se", 4.0, se=se_var)

    # --- (b) bond price: closed form vs Monte Carlo of exp(-integral R dt)
    closed = vasicek_bond_price(R0, a_v, b_v, sigma_v, T)
    D_T = np.exp(-integral)
    mc_price = D_T.mean()
    se_price = D_T.std(ddof=1) / math.sqrt(n_paths)
    ok &= record("4c Vasicek B(0,T): closed form vs Monte Carlo of short-rate SDE",
                  mc_price, closed, "se", 4.0, se=se_price)

    return ok


# ========================================================================
# Check 5: CIR zero-coupon bond price -- closed form vs Monte Carlo
# ========================================================================

def check5_cir_bond(seed):
    print("\n===== Check 5: CIR zero-coupon bond price (ch06 Riccati ODE closed form) =====")
    ok = True

    def run_case(label, R0, a_c, b_c, sigma_c, T, seed_local):
        feller = 2 * a_c / sigma_c ** 2
        print(f"-- {label}: a={a_c}, b={b_c}, sigma={sigma_c}, Feller ratio 2a/sigma^2={feller:.3f} "
              f"({'satisfied' if feller >= 1 else 'VIOLATED'})")
        rng = np.random.default_rng(seed_local)
        n_paths = 150_000
        n_steps = 250
        dt = T / n_steps

        # --- sampler validation vs ch04 closed-form mean/var, using exact
        #     noncentral-chi-square stepping (Glasserman's scheme) ---
        d = 4 * a_c / sigma_c ** 2
        c = sigma_c ** 2 * (1 - math.exp(-b_c * dt)) / (4 * b_c)
        R_exact = np.full(n_paths, R0)
        integral_exact = np.zeros(n_paths)
        for _ in range(n_steps):
            lam = (4 * b_c * math.exp(-b_c * dt) / (sigma_c ** 2 * (1 - math.exp(-b_c * dt)))) * R_exact
            X = rng.noncentral_chisquare(d, lam)
            R_new = c * X
            integral_exact += 0.5 * (R_exact + R_new) * dt
            R_exact = R_new

        m_theory, v_theory = cir_mean_var(R0, a_c, b_c, sigma_c, T)
        ok1 = record(f"5a[{label}] exact-step sampler E[R(T)] vs ch04 closed-form mean",
                      R_exact.mean(), m_theory, "se", 4.0,
                      se=R_exact.std(ddof=1) / math.sqrt(n_paths))
        se_var = v_theory * math.sqrt(2.0 / (n_paths - 1)) if v_theory > 0 else 1e-12
        ok2 = record(f"5b[{label}] exact-step sampler Var[R(T)] vs ch04 closed-form variance",
                      R_exact.var(ddof=1), v_theory, "se", 4.0, se=se_var)
        ok3 = record(f"5c[{label}] exact-step sampler min(R) >= 0 (nonnegativity preserved)",
                      float(R_exact.min() >= 0.0), 1.0, "abs", 0.5)

        closed = cir_bond_price(R0, a_c, b_c, sigma_c, T)
        D_T = np.exp(-integral_exact)
        mc_price = D_T.mean()
        se_price = D_T.std(ddof=1) / math.sqrt(n_paths)
        ok4 = record(f"5d[{label}] CIR B(0,T): closed form vs exact-step Monte Carlo",
                      mc_price, closed, "se", 4.0, se=se_price)

        # --- informational: full-truncation Euler column (reported, not gating) ---
        rng2 = np.random.default_rng(seed_local + 999)
        R_eu = np.full(n_paths, R0)
        integral_eu = np.zeros(n_paths)
        sqdt = math.sqrt(dt)
        for _ in range(n_steps):
            Rp = np.maximum(R_eu, 0.0)
            Z = rng2.standard_normal(n_paths)
            R_new = R_eu + (a_c - b_c * Rp) * dt + sigma_c * np.sqrt(Rp) * sqdt * Z
            integral_eu += 0.5 * (R_eu + R_new) * dt
            R_eu = R_new
        mc_price_eu = np.exp(-integral_eu).mean()
        print(f"       [informational] full-truncation Euler B(0,T) estimate={mc_price_eu:.6f} "
              f"(bias vs closed form={mc_price_eu - closed:.6f}); min(R) over Euler path="
              f"{R_eu.min():.6f} (can go negative under full truncation bookkeeping when Feller violated)")

        return ok1 and ok2 and ok3 and ok4

    ok &= run_case("Feller satisfied", R0=0.03, a_c=0.10, b_c=0.6, sigma_c=0.10, T=5.0, seed_local=seed)
    ok &= run_case("Feller violated", R0=0.03, a_c=0.02, b_c=0.6, sigma_c=0.30, T=5.0, seed_local=seed + 1)
    return ok


# ========================================================================
# Check 6: HJM no-arbitrage drift condition (ch10, Thm 10.3.1/10.3.2)
# ========================================================================

def check6_hjm(seed):
    print("\n===== Check 6: HJM no-arbitrage drift condition (ch10) =====")
    ok = True

    r0 = 0.03          # flat initial forward curve f(0,T)=r0
    sigma0, a_hjm = 0.08, 0.5   # sigma(t,T) = sigma0 * exp(-a*(T-t))
    T_star = 5.0
    n_steps = 400
    dt = T_star / n_steps
    n_paths = 200_000
    chunk_size = 50_000  # bounds peak memory of the (paths, remaining-tenors) curve array
    # sigma0/T_star/n_steps/n_paths were hardened in a later pass (see
    # SKILL.md's "Source and limits" section): the original
    # sigma0=0.03, T_star=3.0, n_steps=60, n_paths=150_000 setup passed the
    # zero-drift negative control by 10 SE but a mutation test that scaled the
    # true drift by 0.9 (a 10% no-arbitrage violation) was NOT caught
    # (z=0.303, far under the 4.0 threshold). Finer discretization (n_steps)
    # is what actually buys the power here: coarser dt leaves a same-sign
    # discretization bias in *both* the exact-drift and mutated-drift runs
    # that masks the real economic signal; n_steps=400 drives that shared
    # bias below the Monte Carlo noise floor (exact-drift z ~0.4-1.6 across a
    # 4-seed sweep) while the genuine 10%-drift-scaling bias survives and is
    # now reliably caught (z ~5-8 across the same 4 seeds). n_paths and
    # T_star/sigma0 were then picked to hit that power at a tolerable runtime
    # given n_steps=400's O(n_steps^2) cost (the curve array shrinks by one
    # column per step).

    def sigma_fn(tau):
        return sigma0 * np.exp(-a_hjm * tau)

    def sigma_star_fn(tau):
        return (sigma0 / a_hjm) * (1 - np.exp(-a_hjm * tau))

    # --- (a) algebraic tie-in to chapters 4/6/10: sigma(t,T)*sigma*(t,T) must equal
    #         the ch10-stated closed form (sigma0^2/a)(e^{-a tau} - e^{-2a tau})
    for tau in (0.25, 1.0, 2.5):
        lhs = sigma_fn(tau) * sigma_star_fn(tau)
        rhs = (sigma0 ** 2 / a_hjm) * (math.exp(-a_hjm * tau) - math.exp(-2 * a_hjm * tau))
        ok &= record(f"6a algebraic identity sigma*sigma_star vs ch10 closed form at tau={tau}",
                      lhs, rhs, "abs", 1e-12)

    def simulate_chunk(n_paths_local, drift_on, rng):
        curve = np.full((n_paths_local, n_steps + 1), r0, dtype=float)  # curve[:,j] = f(t_i, t_i+j*dt)
        R_path = np.zeros((n_paths_local, n_steps + 1))
        remaining = n_steps + 1
        sqdt = math.sqrt(dt)
        for i in range(n_steps):
            R_path[:, i] = curve[:, 0]
            tau = np.arange(remaining) * dt
            sig = sigma_fn(tau)
            sig_star = sigma_star_fn(tau)
            drift = sig * sig_star if drift_on else np.zeros_like(sig)
            dW = rng.standard_normal(n_paths_local) * sqdt
            new_curve = curve[:, 1:] + drift[1:] * dt + sig[1:][None, :] * dW[:, None]
            curve = new_curve
            remaining -= 1
        R_path[:, n_steps] = curve[:, 0]
        # trapezoid integral of R over [0, T_star]
        integral = dt * (0.5 * R_path[:, 0] + R_path[:, 1:-1].sum(axis=1) + 0.5 * R_path[:, -1])
        return np.exp(-integral)

    def simulate_mean_se(drift_on, child_seeds):
        # processes paths in bounded-size chunks (streaming mean/variance) so
        # n_steps=400's (n_paths, remaining) curve array never has to be
        # materialized at full n_paths width; each chunk's RNG is seeded from
        # the same per-chunk child seed regardless of drift_on, so the
        # correct-drift and zero-drift (negative-control) runs share the
        # same Brownian shocks (common random numbers), isolating the effect
        # of the drift term rather than independent Monte Carlo noise
        s, ss, n_total = 0.0, 0.0, 0
        for c, n_local in enumerate(chunk_sizes):
            rng = np.random.default_rng(child_seeds[c])
            D = simulate_chunk(n_local, drift_on, rng)
            s += D.sum()
            ss += (D ** 2).sum()
            n_total += n_local
        mean = s / n_total
        var = (ss / n_total - mean ** 2) * n_total / (n_total - 1)
        se = math.sqrt(var / n_total)
        return mean, se

    B0_Tstar = math.exp(-r0 * T_star)  # B(0,T) = exp(-int_0^T f(0,u) du), flat curve

    n_chunks = (n_paths + chunk_size - 1) // chunk_size
    chunk_sizes = [min(chunk_size, n_paths - c * chunk_size) for c in range(n_chunks)]
    child_seeds = np.random.SeedSequence(seed).spawn(n_chunks)

    mc_mean, se_mean = simulate_mean_se(drift_on=True, child_seeds=child_seeds)
    ok &= record("6b E[D(T*)] under the HJM no-arbitrage drift vs B(0,T*) (martingale property)",
                  mc_mean, B0_Tstar, "se", 4.0, se=se_mean)

    mc_mean_wrong, se_mean_wrong = simulate_mean_se(drift_on=False, child_seeds=child_seeds)
    ok &= record("6c NEGATIVE CONTROL: E[D(T*)] with zero drift (HJM condition violated) vs B(0,T*)",
                  mc_mean_wrong, B0_Tstar, "neg_se", 4.0, se=se_mean_wrong,
                  extra="expected to FAIL: dropping the no-arbitrage drift breaks the martingale property")

    return ok


# ========================================================================
# Check 7: Up-and-out barrier call with BGK continuity correction (ch07)
# ========================================================================

def barrier_uao_price(x, K, B, T, r, sigma):
    if x > B:
        return 0.0

    def dpm(tau, s):
        dm = (math.log(s) + (r - 0.5 * sigma ** 2) * tau) / (sigma * math.sqrt(tau))
        dp = dm + sigma * math.sqrt(tau)
        return dp, dm

    tau = T
    dp_xK, dm_xK = dpm(tau, x / K)
    dp_xB, dm_xB = dpm(tau, x / B)
    dp_B2Kx, dm_B2Kx = dpm(tau, B ** 2 / (K * x))
    dp_Bx, dm_Bx = dpm(tau, B / x)
    power = -2 * r / sigma ** 2

    term1 = x * (N(dp_xK) - N(dp_xB))
    term2 = math.exp(-r * tau) * K * (N(dm_xK) - N(dm_xB))
    term3 = B * (x / B) ** power * (N(dp_B2Kx) - N(dp_Bx))
    term4 = math.exp(-r * tau) * K * (x / B) ** (power + 1) * (N(dm_B2Kx) - N(dm_Bx))
    return term1 - term2 - term3 + term4


def check7_barrier(seed):
    print("\n===== Check 7: Up-and-out barrier call, BGK continuity correction (ch07) =====")
    S0, K, B, r, sigma, T = 90.0, 80.0, 100.0, 0.05, 0.25, 0.25
    # n_steps was hardened from 60 to 500 in a later pass (see
    # SKILL.md's "Source and limits" section): at n_steps=60 a
    # 4-seed sweep (20270101, 1, 42, 777) found this check FAILS outright
    # under seed=42 (z=4.371), and all 4 seeds showed the SAME-SIGN gap
    # (discrete-MC price below the BGK-corrected closed form), i.e. a real
    # residual discretization bias at that step count, not symmetric noise.
    # At n_steps=500 the bias is noise-dominated (signs mixed, max z=1.478
    # across the same 4 seeds and across n_paths up to 1,500,000).
    n_steps = 500
    dt = T / n_steps
    n_paths = 400_000

    ok = True

    v_uncorrected = barrier_uao_price(S0, K, B, T, r, sigma)
    B_eff = B * math.exp(0.5826 * sigma * math.sqrt(dt))
    v_corrected = barrier_uao_price(S0, K, B_eff, T, r, sigma)
    print(f"closed form (true B)={v_uncorrected:.6f}   closed form (B_eff={B_eff:.4f})={v_corrected:.6f}")

    # --- discretely-monitored Monte Carlo of the continuously-specified GBM ---
    rng = np.random.default_rng(seed)
    S = np.full(n_paths, S0)
    breached = np.zeros(n_paths, dtype=bool)
    sqdt = math.sqrt(dt)
    for _ in range(n_steps):
        Z = rng.standard_normal(n_paths)
        S = S * np.exp((r - 0.5 * sigma ** 2) * dt + sigma * sqdt * Z)
        breached |= (S >= B)
    payoff = np.where(breached, 0.0, np.maximum(S - K, 0.0))
    disc_payoff = math.exp(-r * T) * payoff
    mc_price = disc_payoff.mean()
    se_price = disc_payoff.std(ddof=1) / math.sqrt(n_paths)
    print(f"discrete-monitoring Monte Carlo price={mc_price:.6f} (se={se_price:.6f}, n_steps={n_steps})")

    ok &= record("7a corrected closed form (B_eff) vs discrete-monitoring Monte Carlo",
                  v_corrected, mc_price, "se", 4.0, se=se_price)
    ok &= record("7b NEGATIVE CONTROL: uncorrected closed form (true B) vs discrete-monitoring Monte Carlo",
                  v_uncorrected, mc_price, "neg_se", 4.0, se=se_price,
                  extra="expected to FAIL: discrete monitoring systematically overstates the price "
                        "relative to the continuous-monitoring closed form (matches the ch03/ch07 finding)")
    return ok


# ========================================================================
# Main
# ========================================================================

def main():
    import time
    t_start = time.time()
    base_seed = 20270101  # fixed seed for full reproducibility

    checks = [
        ("1 BSM price+Greeks", check1_bsm, base_seed + 1),
        ("2 Girsanov", check2_girsanov, base_seed + 100),
        ("3 Feynman-Kac", check3_feynman_kac, base_seed + 200),
        ("4 Vasicek bond", check4_vasicek_bond, base_seed + 300),
        ("5 CIR bond", check5_cir_bond, base_seed + 400),
        ("6 HJM drift", check6_hjm, base_seed + 500),
        ("7 Barrier + BGK", check7_barrier, base_seed + 600),
    ]

    section_ok = {}
    for name, fn, seed in checks:
        section_ok[name] = fn(seed)

    elapsed = time.time() - t_start

    print("\n" + "=" * 78)
    print("SUMMARY")
    print("=" * 78)
    n_pass = sum(1 for r in results if r["ok"])
    n_total = len(results)
    for r in results:
        tag = "PASS" if r["ok"] else "FAIL"
        print(f"  [{tag}] {r['name']}")
    print("-" * 78)
    print(f"Individual checks: {n_pass}/{n_total} passed")
    print("Section results:")
    for name, ok in section_ok.items():
        print(f"  [{'PASS' if ok else 'FAIL'}] {name}")
    overall = all(section_ok.values())
    print(f"\nOVERALL: {'ALL CHECKS PASSED' if overall else 'AT LEAST ONE CHECK FAILED'}")
    print(f"Elapsed: {elapsed:.1f} s")

    return 0 if overall else 1


if __name__ == "__main__":
    raise SystemExit(main())
