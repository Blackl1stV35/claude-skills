"""
verify_ar1_kernel.py

Numerically verifies the AR(1) closed-form KLT kernel cluster of this skill
(book chapter 5 -- see references/ar1-eigen-kernel.md):

  1. The closed-form AR(1) KLT eigenvalues (eq 5.28, via the roots of the
     transcendental equation 5.29) vs a direct numerical eigendecomposition
     of the AR(1) Toeplitz autocorrelation matrix (eq 5.5).
  2. The closed-form AR(1) KLT eigenvectors (eq 5.27) vs the same direct
     eigendecomposition, up to sign.
  3. The subspace-quantization mean-squared-error formula (eq 5.94) vs a
     direct computation from a quantized eigenvector matrix.
  4. A mutant: a deliberately wrong eigenvalue formula (dropped the 1-rho^2
     numerator) must be rejected by the same comparison that passes the
     correct formula.

This chapter's own root-finding machinery (the Cauchy-integral/Fourier-
coefficient method, eq 5.30-5.80) is not reimplemented here; it is treated
as book-only derivation scaffolding, not independently re-verified by this
script. This script instead finds the roots of the same transcendental
equation (5.29) with scipy.optimize.brentq (a standard, independently-
trustworthy numerical root-finder), which is mathematically equivalent for
the purpose of checking eq 5.27-5.28's correctness -- it does not validate
the chapter's OWN claimed fast/explicit root-finding method's speed, only
the closed-form kernel formulas that routine feeds into.

Run: python verify_ar1_kernel.py
"""

import math
import numpy as np
from scipy.optimize import brentq
from scipy.linalg import eigh

results = []


def record(name, observed, expected, tol_kind, tol, extra=""):
    diff = observed - expected
    if tol_kind == "abs":
        ok = abs(diff) <= tol
        detail = f"|diff|={abs(diff):.6g} tol={tol:.6g}"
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


def ar1_autocorr_matrix(rho, N):
    idx = np.arange(N)
    return rho ** np.abs(idx[:, None] - idx[None, :])


def transcendental_roots(rho, N, n_roots):
    """Roots of eq 5.29: tan(N*omega) = -(1-rho^2)*sin(omega) /
    (cos(omega) - 2*rho + rho^2*cos(omega)), found by bracketing + brentq
    on f(omega) = (1-rho^2)*sin(omega)*cos(N*omega)
                  + (cos(omega)*(1+rho^2) - 2*rho)*sin(N*omega)
    (the same equation cleared of the tan/cot singularities, which is the
    numerically robust way to search for these particular roots)."""
    def f(omega):
        return ((1 - rho ** 2) * math.sin(omega) * math.cos(N * omega)
                 + (math.cos(omega) * (1 + rho ** 2) - 2 * rho) * math.sin(N * omega))

    roots = []
    grid = np.linspace(1e-6, math.pi - 1e-6, 200_000)
    vals = np.array([f(w) for w in grid])
    sign_changes = np.where(np.diff(np.sign(vals)) != 0)[0]
    for idx in sign_changes:
        a, b = grid[idx], grid[idx + 1]
        try:
            r = brentq(f, a, b, xtol=1e-13, rtol=1e-13)
            if not roots or abs(r - roots[-1]) > 1e-8:
                roots.append(r)
        except ValueError:
            continue
        if len(roots) >= n_roots:
            break
    return np.array(roots[:n_roots])


def closed_form_eigvals(rho, omegas):
    return (1 - rho ** 2) / (1 - 2 * rho * np.cos(omegas) + rho ** 2)


def closed_form_eigvecs(rho, omegas, N, renormalize=True, amplitude="correct"):
    # eq 5.27: A(k,n) = sqrt(2/(N+lambda_k)) * sin(omega_k*(n-(N-1)/2) + (k+1)*pi/2)
    # eq 5.27's own prefactor sqrt(2/(N+lambda_k)) is claimed to already make
    # each eigenvector a UNIT vector (given a genuine root omega_k of eq
    # 5.29) -- renormalizing by default would silently hide a wrong
    # amplitude factor, since renormalizing any nonzero vector always gives
    # unit norm regardless of the prefactor used. `renormalize=False` is
    # used by the caller to test this amplitude claim directly, before any
    # renormalization papers over it.
    lambdas = closed_form_eigvals(rho, omegas)
    K = len(omegas)
    V = np.zeros((N, K))
    raw_norms = np.zeros(K)
    for k in range(K):
        n = np.arange(N)
        arg = omegas[k] * (n - (N - 1) / 2.0) + (k + 1) * math.pi / 2.0
        if amplitude == "correct":
            prefactor = math.sqrt(2.0 / (N + lambdas[k]))
        elif amplitude == "wrong_no_two":
            prefactor = math.sqrt(1.0 / (N + lambdas[k]))  # mutant: drops the factor of 2
        else:
            raise ValueError(amplitude)
        V[:, k] = prefactor * np.sin(arg)
        raw_norms[k] = np.linalg.norm(V[:, k])
        if renormalize:
            norm = raw_norms[k]
            if norm > 1e-12:
                V[:, k] = V[:, k] / norm
    return V, lambdas, raw_norms


def check1_and_2_eigvals_eigvecs(seed):
    print("\n===== Check 1-2: AR(1) closed-form KLT eigenvalues/eigenvectors (ch5 eq 5.27-5.29) =====")
    ok = True
    for rho in (0.3, 0.6, 0.9, -0.5):
        N = 12
        R = ar1_autocorr_matrix(rho, N)
        evals_num, evecs_num = eigh(R)  # ascending order
        order = np.argsort(-evals_num)  # descending, to match k=0 is largest
        evals_num = evals_num[order]
        evecs_num = evecs_num[:, order]

        omegas = transcendental_roots(rho, N, N)
        if len(omegas) < N:
            print(f"       (rho={rho}: only found {len(omegas)}/{N} roots via grid+brentq; "
                  f"comparing the {len(omegas)} found)")

        # First, test eq 5.27's amplitude claim directly: the prefactor
        # sqrt(2/(N+lambda_k)) should already make each eigenvector a unit
        # vector, BEFORE any renormalization (renormalizing would hide a
        # wrong prefactor, since any nonzero vector renormalizes to unit
        # norm regardless of which prefactor produced it).
        _, lambdas_raw, raw_norms = closed_form_eigvecs(rho, omegas, N, renormalize=False, amplitude="correct")
        n_compare = min(len(lambdas_raw), N)
        ok &= record(f"1a0 rho={rho}: eq 5.27's own prefactor sqrt(2/(N+lambda_k)) produces unit-norm "
                     f"eigenvectors directly (no renormalization), max |norm-1|",
                      float(np.max(np.abs(raw_norms[:n_compare] - 1.0))), 0.0, "abs", 1e-6)

        # mutant: an amplitude prefactor missing the factor of 2 should NOT
        # produce unit-norm vectors
        _, _, raw_norms_wrong = closed_form_eigvecs(rho, omegas, N, renormalize=False, amplitude="wrong_no_two")
        ok &= record(f"1a0m rho={rho} MUTANT (amplitude prefactor missing factor of 2): max |norm-1|",
                      float(np.max(np.abs(raw_norms_wrong[:n_compare] - 1.0))), 0.0, "neg_abs", 0.05)

        # Now compare the (renormalized, for sign/direction purposes only)
        # closed-form eigenvectors and eigenvalues against a direct
        # numerical eigendecomposition.
        V_cf, lambdas_cf, _ = closed_form_eigvecs(rho, omegas, N, renormalize=True, amplitude="correct")
        order_cf = np.argsort(-lambdas_cf)
        lambdas_cf = lambdas_cf[order_cf]
        V_cf = V_cf[:, order_cf]

        eig_diffs = np.abs(lambdas_cf[:n_compare] - evals_num[:n_compare])
        ok &= record(f"1a rho={rho}: closed-form eigenvalues (5.28) vs numpy eigh, max abs diff over top {n_compare}",
                      float(eig_diffs.max()), 0.0, "abs", 1e-6)

        vec_diffs = []
        for k in range(n_compare):
            d_plus = np.linalg.norm(V_cf[:, k] - evecs_num[:, k])
            d_minus = np.linalg.norm(V_cf[:, k] + evecs_num[:, k])
            vec_diffs.append(min(d_plus, d_minus))
        ok &= record(f"2a rho={rho}: closed-form eigenvectors (5.27) vs numpy eigh (sign-aligned), max diff",
                      float(max(vec_diffs)), 0.0, "abs", 1e-4)

        # mutant: drop the (1-rho^2) numerator in eq 5.28
        lambdas_wrong = 1.0 / (1 - 2 * rho * np.cos(omegas) + rho ** 2)
        lambdas_wrong = np.sort(lambdas_wrong)[::-1][:n_compare]
        ok &= record(f"1b rho={rho} MUTANT (dropped (1-rho^2) numerator): eigenvalues vs numpy eigh, max abs diff",
                      float(np.max(np.abs(lambdas_wrong - evals_num[:n_compare]))), 0.0, "neg_abs", 1e-2)
    return ok


def subspace_quantization_mse(evecs, step, N):
    """eq 5.94: sigma_q,S^2 = (1/N^2) * sum_k phitilde_k^T phitilde_k,
    phitilde_k = phi_k - phihat_k, with phihat_k a midtread-quantized phi_k."""
    Phi_hat = np.round(evecs / step) * step
    phitilde = evecs - Phi_hat
    return (1.0 / N ** 2) * np.sum(phitilde * phitilde)


def check3_subspace_quantization(seed):
    print("\n===== Check 3: subspace-quantization MSE formula (ch5 eq 5.94) =====")
    ok = True
    N = 10
    rho = 0.85
    R = ar1_autocorr_matrix(rho, N)
    evals, evecs = eigh(R)

    # Two code paths computing the SAME formula (vectorized vs a per-column
    # loop) only catch an indexing/broadcast slip, not whether eq 5.94's
    # formula itself is the right one -- that needs a property the formula
    # should have but a wrong formula need not. Two such properties are used
    # here: (i) MSE must strictly decrease as the quantizer step shrinks
    # (finer quantization, less distortion), and (ii) MSE must vanish as the
    # step shrinks toward the eigenvector matrix's own numerical resolution.
    steps = [0.4, 0.2, 0.1, 0.05, 0.02, 0.01, 1e-6]
    mses = [subspace_quantization_mse(evecs, s, N) for s in steps]

    strictly_decreasing = all(mses[i] > mses[i + 1] - 1e-15 for i in range(len(mses) - 1))
    ok &= record("3a eq 5.94 MSE is non-increasing as the quantizer step shrinks (monotonicity property)",
                  float(strictly_decreasing), 1.0, "abs", 0.5,
                  extra=f"MSE by step {list(zip(steps, [round(m, 8) for m in mses]))}")
    ok &= record("3b eq 5.94 MSE vanishes as the quantizer step shrinks toward zero",
                  mses[-1], 0.0, "abs", 1e-8)

    # mutant: a formula that only sums absolute (not squared) differences is
    # a materially different quantity at an ordinary (not vanishingly fine)
    # quantizer step, where rounding errors of order `step` are large
    # enough that squaring them (eq 5.94's own definition) vs not squaring
    # them gives visibly different magnitudes
    def wrong_mse_no_square(evecs, step, N):
        Phi_hat = np.round(evecs / step) * step
        return (1.0 / N ** 2) * np.sum(np.abs(evecs - Phi_hat))

    step_for_mutant = 0.1
    wrong_mid = wrong_mse_no_square(evecs, step_for_mutant, N)
    true_mid = subspace_quantization_mse(evecs, step_for_mutant, N)
    ok &= record(f"3c MUTANT (sum of absolute, not squared, differences) at step={step_for_mutant}: vs true MSE",
                  wrong_mid, true_mid, "neg_abs", 1e-3)

    # internal consistency (implementation only, not a formula validation on
    # its own): vectorized computation vs an independent per-column loop
    step_mid = 0.05
    direct = subspace_quantization_mse(evecs, step_mid, N)
    Phi_hat_mid = np.round(evecs / step_mid) * step_mid
    total = 0.0
    for k in range(N):
        diff_k = evecs[:, k] - Phi_hat_mid[:, k]
        total += diff_k @ diff_k
    via_loop = total / (N ** 2)
    ok &= record("3d vectorized eq 5.94 computation vs an independent per-column loop (implementation check only)",
                  direct, via_loop, "abs", 1e-12)

    # mutant: omit the 1/N^2 normalization entirely
    phitilde_mid = evecs - Phi_hat_mid
    wrong_norm = np.sum(phitilde_mid * phitilde_mid)
    ok &= record("3e MUTANT (omit 1/N^2 normalization): vs the correctly normalized value",
                  wrong_norm, direct, "neg_abs", 1e-6)
    return ok


def main():
    import time
    t0 = time.time()
    base = 20270103

    checks = [
        ("1-2 AR(1) closed-form KLT kernel (ch5 eq 5.27-5.29)", check1_and_2_eigvals_eigvecs, base),
        ("3 subspace-quantization MSE (ch5 eq 5.94)", check3_subspace_quantization, base + 1),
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
