"""Own implementations for the Marcenko-Pastur denoising, optimal-number-of-clusters
(ONC) and nested clustered optimization (NCO) material referenced from
references/denoising-and-detoning.md, references/distance-metrics-and-clustering.md
and references/nested-clustered-optimization.md.

Nothing here is copied from a book listing; each routine follows the prose
description of the method and is checked against independent oracles below.
Uses numpy, scipy and scikit-learn. This module needs scikit-learn (KMeans,
silhouette_samples, adjusted_rand_score) and scipy (optimize, linalg), unlike
purged_kfold.py and labels_weights_sketches.py, which are numpy/pandas only.

Run with:  python -I -X utf8 mlam_cluster_denoise_nco.py
"""
import numpy as np
from scipy.linalg import block_diag
from scipy.optimize import minimize
from scipy.stats import norm
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score, silhouette_samples
from sklearn.neighbors import KernelDensity


# ============================================================ denoising / detoning


def cov2corr(cov):
    """Covariance matrix to correlation matrix."""
    std = np.sqrt(np.diag(cov))
    corr = cov / np.outer(std, std)
    corr = np.clip(corr, -1.0, 1.0)
    np.fill_diagonal(corr, 1.0)
    return corr


def get_eigen(corr):
    """Eigenvalues (descending) and matching eigenvectors of a symmetric matrix."""
    vals, vecs = np.linalg.eigh(corr)
    order = np.argsort(vals)[::-1]
    return vals[order], vecs[:, order]


def mp_pdf(var, q, pts):
    """Marcenko-Pastur density for a Wishart matrix with variance var and q = T/N."""
    e_min = var * (1 - np.sqrt(1.0 / q)) ** 2
    e_max = var * (1 + np.sqrt(1.0 / q)) ** 2
    e_val = np.linspace(max(e_min, 1e-12), e_max, int(pts))
    inside = np.clip((e_max - e_val) * (e_val - e_min), 0.0, None)
    pdf = q / (2 * np.pi * var * e_val) * np.sqrt(inside)
    return e_val, pdf


def fit_kde(obs, bwidth=0.01, x=None):
    """Gaussian-kernel density estimate of the observed eigenvalues, evaluated at x."""
    obs = np.asarray(obs, dtype=float).reshape(-1, 1)
    kde = KernelDensity(kernel="gaussian", bandwidth=bwidth).fit(obs)
    if x is None:
        x = np.unique(obs)
    x = np.asarray(x, dtype=float).reshape(-1, 1)
    return x.flatten(), np.exp(kde.score_samples(x))


def find_max_eval(eigenvalues, q, bwidth=0.01):
    """Fits the Marcenko-Pastur variance by minimizing the sum of squared errors
    between the theoretical density and a KDE of the observed eigenvalues, then
    returns the implied upper bound eMax and the fitted variance."""

    def sse(var):
        var = float(np.clip(var[0], 1e-6, 1 - 1e-6))
        x_th, pdf_th = mp_pdf(var, q, 1000)
        _, pdf_emp = fit_kde(eigenvalues, bwidth, x=x_th)
        return float(np.sum((pdf_emp - pdf_th) ** 2))

    res = minimize(sse, x0=np.array([0.5]), bounds=[(1e-4, 1 - 1e-4)], method="Nelder-Mead")
    var = float(np.clip(res.x[0], 1e-4, 1 - 1e-4))
    e_max = var * (1 + np.sqrt(1.0 / q)) ** 2
    return e_max, var


def replace_noise_eigenvalues(eigenvalues, n_facts):
    """Sets every eigenvalue past the signal cutoff to their shared average, which
    is the constant-residual-eigenvalue step of denoising (before rescaling)."""
    eig = eigenvalues.copy()
    if 0 <= n_facts < len(eig):
        eig[n_facts:] = eig[n_facts:].mean()
    return eig


def denoised_corr_constant(eigenvalues, eigenvectors, n_facts):
    """Constant-residual-eigenvalue denoising: replace the eigenvalues past the
    signal cutoff by their mean, reconstruct, then rescale back to unit diagonal."""
    eig = replace_noise_eigenvalues(eigenvalues, n_facts)
    pre = (eigenvectors * eig) @ eigenvectors.T
    return cov2corr(pre)


def denoised_corr_targeted(eigenvalues, eigenvectors, n_facts, alpha=0.0):
    """Targeted-shrinkage denoising: keep the signal block exactly, shrink only the
    off-diagonal part of the residual (noise) block by alpha."""
    eig_l, vec_l = eigenvalues[:n_facts], eigenvectors[:, :n_facts]
    eig_r, vec_r = eigenvalues[n_facts:], eigenvectors[:, n_facts:]
    corr_signal = (vec_l * eig_l) @ vec_l.T
    corr_noise = (vec_r * eig_r) @ vec_r.T
    return corr_signal + alpha * corr_noise + (1 - alpha) * np.diag(np.diag(corr_noise))


def detone(corr, eigenvalues, eigenvectors, n_market=1):
    """Removes the leading n_market eigenvector(s) (the market component) from a
    correlation matrix and rescales the remainder back to unit diagonal."""
    eig_m, vec_m = eigenvalues[:n_market], eigenvectors[:, :n_market]
    market = (vec_m * eig_m) @ vec_m.T
    return cov2corr(corr - market)


# ============================================================ optimal clustering (ONC)


def _obs_matrix(corr):
    """Distance-of-distances observation matrix used as KMeans input: column j of
    this matrix is asset j's vector of correlation-distances to every other asset."""
    x = np.sqrt(np.clip((1.0 - corr) / 2.0, 0.0, None))
    return x


def _cluster_tstats(silh, clusters):
    out = {}
    for c, idx in clusters.items():
        s = silh[idx]
        sd = s.std()
        out[c] = float(s.mean() / sd) if sd > 0 else -np.inf
    return out


def cluster_kmeans_base(corr, max_k=10, n_init=10, random_state=0, _reverse_quality=False):
    """One level of k-means clustering, selecting k and the init that maximizes the
    mean silhouette score divided by its own standard deviation (a t-statistic-like
    quality score). Returns (clusters, labels, silhouette scores)."""
    rng = np.random.RandomState(random_state)
    x = _obs_matrix(corr)
    n = corr.shape[0]
    max_k = max(2, min(max_k, n - 1))
    best_stat = -np.inf if not _reverse_quality else np.inf
    best_labels, best_silh = None, None
    for _ in range(n_init):
        for k in range(2, max_k + 1):
            seed = int(rng.randint(0, 2**31 - 1))
            labels = KMeans(n_clusters=k, n_init=1, random_state=seed).fit_predict(x)
            if len(np.unique(labels)) < 2:
                continue
            silh = silhouette_samples(x, labels)
            sd = silh.std()
            stat = float(silh.mean() / sd) if sd > 0 else -np.inf
            better = (stat > best_stat) if not _reverse_quality else (stat < best_stat)
            if better:
                best_stat, best_labels, best_silh = stat, labels, silh
    clusters = {int(c): np.where(best_labels == c)[0] for c in np.unique(best_labels)}
    return clusters, best_labels, best_silh


def cluster_kmeans_top(corr, max_k=None, n_init=10, random_state=0, corrected=True):
    """Recursive higher-level clustering (ONC): clusters below the mean silhouette
    t-statistic are re-split; the split is kept only if it improves quality.

    corrected=True compares the mean t-statistic of the redone clusters' own
    elements before and after the re-split (a clean before/after test).
    corrected=False reproduces the comparison actually printed in the book's
    listing, which instead compares the redone-only mean before the split against
    the mean over every post-split cluster (kept clusters included): pooling in
    the already-good kept clusters biases the comparison toward accepting the
    re-split even when the re-split itself did not help."""
    n = corr.shape[0]
    if max_k is None:
        max_k = n - 1
    clusters, labels, silh = cluster_kmeans_base(
        corr, max_k=min(max_k, n - 1), n_init=n_init, random_state=random_state
    )
    tstats = _cluster_tstats(silh, clusters)
    mean_all = float(np.mean(list(tstats.values())))
    redo = [c for c, t in tstats.items() if t < mean_all]
    if len(redo) <= 1:
        return clusters, labels

    redo_idx = np.concatenate([clusters[c] for c in redo])
    sub_corr = corr[np.ix_(redo_idx, redo_idx)]
    sub_clusters, _ = cluster_kmeans_top(
        sub_corr,
        max_k=min(max_k, len(redo_idx) - 1),
        n_init=n_init,
        random_state=random_state + 1,
        corrected=corrected,
    )
    kept = [c for c in clusters if c not in redo]
    new_clusters = {}
    for c in kept:
        new_clusters[len(new_clusters)] = clusters[c]
    first_new = len(new_clusters)
    for _, local_idx in sub_clusters.items():
        new_clusters[len(new_clusters)] = redo_idx[local_idx]

    new_labels = np.empty(n, dtype=int)
    for lab, idx in new_clusters.items():
        new_labels[idx] = lab
    new_silh = silhouette_samples(_obs_matrix(corr), new_labels)
    new_tstats = _cluster_tstats(new_silh, new_clusters)

    before_mean = float(np.mean([tstats[c] for c in redo]))
    if corrected:
        after_clusters = {lab: idx for lab, idx in new_clusters.items() if lab >= first_new}
        after_tstats = _cluster_tstats(new_silh, after_clusters)
        after_mean = float(np.mean(list(after_tstats.values()))) if after_tstats else -np.inf
    else:
        after_mean = float(np.mean(list(new_tstats.values())))

    if after_mean > before_mean:
        return new_clusters, new_labels
    return clusters, labels


def variation_of_information(labels_a, labels_b):
    """Variation of information (nats) between two partitions of the same items."""
    labels_a, labels_b = np.asarray(labels_a), np.asarray(labels_b)
    n = len(labels_a)
    a_vals = np.unique(labels_a)
    b_vals = np.unique(labels_b)
    p_a = np.array([np.mean(labels_a == v) for v in a_vals])
    p_b = np.array([np.mean(labels_b == v) for v in b_vals])
    h_a = -np.sum(p_a * np.log(p_a))
    h_b = -np.sum(p_b * np.log(p_b))
    mi = 0.0
    for av in a_vals:
        for bv in b_vals:
            cnt = np.sum((labels_a == av) & (labels_b == bv))
            if cnt > 0:
                p_joint = cnt / n
                p_a_i = np.mean(labels_a == av)
                p_b_j = np.mean(labels_b == bv)
                mi += p_joint * np.log(p_joint / (p_a_i * p_b_j))
    return h_a + h_b - 2 * mi


# ============================================================ nested clustered optimization (NCO)


def opt_port(cov, mu=None):
    """Minimum-variance weights (mu=None) or the unconstrained tangency/max-Sharpe
    weights (mu given), both normalized to sum to one."""
    inv = np.linalg.inv(cov)
    ones = np.ones((inv.shape[0], 1))
    m = ones if mu is None else np.asarray(mu, dtype=float).reshape(-1, 1)
    w = inv @ m
    w /= ones.T @ w
    return w.flatten()


def nco_from_clusters(clusters, cov, mu=None):
    """NCO's combination step given a fixed cluster assignment: intracluster
    optimal weights, then intercluster weights on the reduced covariance."""
    n = cov.shape[0]
    ids = sorted(clusters.keys())
    w_intra = np.zeros((n, len(ids)))
    for j, c in enumerate(ids):
        idx = clusters[c]
        sub_mu = None if mu is None else np.asarray(mu).flatten()[idx]
        w_intra[idx, j] = opt_port(cov[np.ix_(idx, idx)], sub_mu)
    cov_reduced = w_intra.T @ cov @ w_intra
    mu_reduced = None if mu is None else (w_intra.T @ np.asarray(mu).reshape(-1, 1)).flatten()
    w_inter = opt_port(cov_reduced, mu_reduced)
    return w_intra @ w_inter


def nco(cov, mu=None, max_k=None, n_init=10, random_state=0):
    """Full NCO pipeline: cluster the correlation matrix with ONC, then combine."""
    corr = cov2corr(cov)
    clusters, _ = cluster_kmeans_top(corr, max_k=max_k, n_init=n_init, random_state=random_state)
    return nco_from_clusters(clusters, cov, mu), clusters


def _make_block_corr(block_sizes, intra_corr, rng):
    blocks = []
    for s in block_sizes:
        b = np.full((s, s), intra_corr)
        np.fill_diagonal(b, 1.0)
        blocks.append(b)
    return block_diag(*blocks)


# ============================================================ self-tests


def _test_denoising():
    rng = np.random.default_rng(0)
    n_cols, T = 200, 2000
    q = T / n_cols

    # (a) pure noise: fitted variance near 1, almost no signal factors detected
    x_noise_only = rng.standard_normal((T, n_cols))
    corr_pure = np.corrcoef(x_noise_only, rowvar=False)
    eigenvalues, eigenvectors = get_eigen(corr_pure)
    e_max, var_fit_pure = find_max_eval(eigenvalues, q, bwidth=0.01)
    n_facts_pure = int(np.sum(eigenvalues > e_max))
    assert abs(var_fit_pure - 1.0) < 0.2, ("pure-noise fitted variance should be near 1", var_fit_pure)
    assert n_facts_pure <= max(5, int(0.05 * n_cols)), ("pure noise should show almost no signal factors", n_facts_pure)

    # (b) planted signal diluted into noise (chapter 2's mixing experiment, scaled down)
    n_fact = 20
    w = rng.standard_normal((n_cols, n_fact))
    cov_signal = w @ w.T + np.diag(rng.uniform(size=n_cols))
    corr_signal = cov2corr(cov_signal)
    x_noise = rng.standard_normal((T, n_cols))
    corr_noise = np.corrcoef(x_noise, rowvar=False)
    alpha = 0.8
    corr_mixed = alpha * corr_noise + (1 - alpha) * corr_signal
    eigenvalues, eigenvectors = get_eigen(corr_mixed)
    e_max, var_fit = find_max_eval(eigenvalues, q, bwidth=0.01)
    n_facts0 = int(np.sum(eigenvalues > e_max))
    assert abs(n_facts0 - n_fact) <= max(6, int(0.35 * n_fact)), ("signal recovery", n_facts0, n_fact)

    # (c) constant-residual method: exact invariants on the pre-rescale reconstruction
    eig_repl = replace_noise_eigenvalues(eigenvalues, n_facts0)
    assert abs(eig_repl.sum() - eigenvalues.sum()) < 1e-6, "trace must be preserved by the replacement step"
    tail = eig_repl[n_facts0:]
    assert np.allclose(tail, tail[0], atol=1e-8), "replaced noise eigenvalues must be numerically equal"
    denoised = denoised_corr_constant(eigenvalues, eigenvectors, n_facts0)
    assert np.allclose(np.diag(denoised), 1.0, atol=1e-8), "denoised correlation matrix must keep unit diagonal"

    # mutant: flipping the cutoff comparison should give a grossly wrong factor count
    n_facts_mutant = int(np.sum(eigenvalues < e_max))
    assert n_facts_mutant > n_cols - n_fact - 10 and n_facts_mutant != n_facts0, (
        "mutant cutoff direction should be clearly distinguishable from the correct one"
    )

    # (d) targeted shrinkage: unit diagonal holds exactly for any alpha, which
    # settles whether C_L + C_R reconstructs the original diagonal
    for alpha_t in (0.0, 0.3, 1.0):
        shrunk = denoised_corr_targeted(eigenvalues, eigenvectors, n_facts0, alpha=alpha_t)
        assert np.allclose(np.diag(shrunk), 1.0, atol=1e-8), ("targeted-shrinkage diagonal", alpha_t)

    # (e) detoning: removing the market component leaves the matrix exactly singular
    detoned = detone(denoised, *get_eigen(denoised), n_market=1)
    d_eig, _ = get_eigen(detoned)
    assert abs(d_eig[-1]) < 1e-6, ("detoned matrix should have a near-zero eigenvalue", d_eig[-1])
    nonzero = d_eig[np.abs(d_eig) > 1e-8]
    cond = nonzero.max() / nonzero.min()
    assert np.isfinite(cond) and cond > 0

    print(
        "denoising: pure-noise fitted var=%.3f n_facts=%d ; planted n_fact=%d recovered n_facts0=%d ; "
        "detoned condition number (nonzero eigenvalues)=%.2f" % (var_fit_pure, n_facts_pure, n_fact, n_facts0, cond)
    )


def _test_onc():
    block_sizes = [10, 10, 10, 10]
    true_labels0 = np.concatenate([[i] * s for i, s in enumerate(block_sizes)])
    n = len(true_labels0)

    ari_list, vi_list, exact_k = [], [], 0
    seeds = range(5)
    for seed in seeds:
        r = np.random.default_rng(100 + seed)
        corr = _make_block_corr(block_sizes, 0.6, r)
        perm = r.permutation(n)
        corr_shuf = corr[np.ix_(perm, perm)]
        true_shuf = true_labels0[perm]
        clusters, labels = cluster_kmeans_top(corr_shuf, max_k=min(10, n - 1), n_init=6, random_state=seed)
        ari_list.append(adjusted_rand_score(true_shuf, labels))
        vi_list.append(variation_of_information(true_shuf, labels))
        exact_k += int(len(clusters) == len(block_sizes))
    mean_ari = float(np.mean(ari_list))
    assert mean_ari > 0.85, ("ONC should recover well-separated blocks", mean_ari, ari_list)
    print(
        "ONC: mean ARI=%.3f over %d seeds (individual=%s), exact-K rate=%d/%d, mean partition VI=%.3f nats"
        % (mean_ari, len(seeds), [round(a, 3) for a in ari_list], exact_k, len(seeds), float(np.mean(vi_list)))
    )

    # accept/reject comparison: the book's printed logic vs. the corrected logic
    disagreements, trials = 0, 8
    for t in range(trials):
        r = np.random.default_rng(500 + t)
        sizes = list(r.integers(4, 9, size=int(r.integers(3, 6))))
        corr = _make_block_corr(sizes, float(r.uniform(0.3, 0.7)), r)
        n_t = corr.shape[0]
        perm = r.permutation(n_t)
        corr_shuf = corr[np.ix_(perm, perm)]
        _, labels_book = cluster_kmeans_top(corr_shuf, max_k=min(10, n_t - 1), n_init=4, random_state=t, corrected=False)
        _, labels_fixed = cluster_kmeans_top(corr_shuf, max_k=min(10, n_t - 1), n_init=4, random_state=t, corrected=True)
        if len(np.unique(labels_book)) != len(np.unique(labels_fixed)):
            disagreements += 1
    print(
        "ONC accept/reject comparison: printed-logic vs. corrected-logic give a different "
        "number of final clusters on %d/%d synthetic cases" % (disagreements, trials)
    )

    # mutant: a clustering objective that picks the WORST silhouette t-statistic
    # instead of the best should recover the true blocks far less often
    r = np.random.default_rng(999)
    corr = _make_block_corr(block_sizes, 0.6, r)
    perm = r.permutation(n)
    corr_shuf, true_shuf = corr[np.ix_(perm, perm)], true_labels0[perm]
    mutant_clusters, mutant_labels, _ = cluster_kmeans_base(
        corr_shuf, max_k=10, n_init=6, random_state=0, _reverse_quality=True
    )
    mutant_ari = adjusted_rand_score(true_shuf, mutant_labels)
    assert mutant_ari < mean_ari - 0.2, ("reversed-objective mutant should recover blocks much worse", mutant_ari, mean_ari)


def _test_nco():
    rng = np.random.default_rng(2)

    # invariant 1: singleton clusters and a single all-in-one cluster both
    # reproduce plain opt_port exactly (NCO's own combination step, independent
    # of whatever clustering produced the partition)
    n = 12
    a = rng.standard_normal((n, n))
    cov = a @ a.T + np.eye(n) * 0.5
    mu = rng.standard_normal(n)
    singleton_clusters = {i: np.array([i]) for i in range(n)}
    for test_mu in (None, mu):
        w_direct = opt_port(cov, test_mu)
        w_singleton = nco_from_clusters(singleton_clusters, cov, test_mu)
        assert np.allclose(w_direct, w_singleton, atol=1e-9), "all-singleton NCO must equal plain opt_port"
    one_cluster = {0: np.arange(n)}
    assert np.allclose(opt_port(cov, None), nco_from_clusters(one_cluster, cov, None), atol=1e-9)

    # invariant 2: on an exactly block-diagonal true covariance, NCO fed the true
    # clusters reproduces the global closed-form weights exactly
    block_sizes = [5, 5, 5]
    n2 = sum(block_sizes)
    blocks_cov, true_clusters, pos = [], {}, 0
    for c, s in enumerate(block_sizes):
        b = rng.standard_normal((s, s))
        blocks_cov.append(b @ b.T + np.eye(s) * 0.3)
        true_clusters[c] = np.arange(pos, pos + s)
        pos += s
    cov_block = block_diag(*blocks_cov)
    mu_block = rng.standard_normal(n2)
    for test_mu in (None, mu_block):
        w_direct = opt_port(cov_block, test_mu)
        w_nco = nco_from_clusters(true_clusters, cov_block, test_mu)
        assert np.allclose(w_direct, w_nco, atol=1e-8), ("block-diagonal NCO invariant failed", test_mu is not None)

    # mutant: feed the inter-cluster step the raw covariance instead of the
    # reduced cluster covariance -- breaks the invariant just checked
    def _nco_mutant(clusters, cov, mu=None):
        ids = sorted(clusters.keys())
        w_intra = np.zeros((cov.shape[0], len(ids)))
        for j, c in enumerate(ids):
            idx = clusters[c]
            w_intra[idx, j] = opt_port(cov[np.ix_(idx, idx)], None if mu is None else np.asarray(mu)[idx])
        w_inter_wrong = opt_port(cov, mu)[: len(ids)]
        w_inter_wrong = w_inter_wrong / w_inter_wrong.sum()
        return w_intra @ w_inter_wrong

    w_mut = _nco_mutant(true_clusters, cov_block, None)
    assert not np.allclose(w_mut, opt_port(cov_block, None), atol=1e-4), "mutant NCO should break the invariant"

    # scaled-down Monte Carlo: NCO vs. plain Markowitz RMSE against the true
    # weights, on a clustered covariance (N=60, T/N=2)
    n_blocks, b_size, b_corr = 6, 10, 0.5
    n3 = n_blocks * b_size
    true_corr = _make_block_corr([b_size] * n_blocks, b_corr, rng)
    std0 = rng.uniform(0.05, 0.2, n3)
    cov0 = true_corr * np.outer(std0, std0)
    mu0 = rng.normal(std0, std0)

    for case_idx, min_var_case in enumerate((True, False)):
        w0 = opt_port(cov0, None if min_var_case else mu0)
        n_obs, n_sims = 2 * n3, 100
        rmse_mkw, rmse_nco, share_mkw, share_nco = [], [], [], []
        rng2 = np.random.default_rng(1000 + case_idx)
        for _ in range(n_sims):
            x = rng2.multivariate_normal(mu0, cov0, size=n_obs)
            mu1 = x.mean(axis=0)
            cov1 = np.cov(x, rowvar=False)
            mu_use = None if min_var_case else mu1
            w_m = opt_port(cov1, mu_use)
            w_n, _ = nco(cov1, mu_use, max_k=min(n_blocks * 2, n3 - 1), n_init=3, random_state=0)
            rmse_mkw.append(float(np.sqrt(np.mean((w_m - w0) ** 2))))
            rmse_nco.append(float(np.sqrt(np.mean((w_n - w0) ** 2))))
            rc_m = w_m * (cov0 @ w_m)
            rc_n = w_n * (cov0 @ w_n)
            share_mkw.append(float(np.max(np.abs(rc_m)) / np.sum(np.abs(rc_m))))
            share_nco.append(float(np.max(np.abs(rc_n)) / np.sum(np.abs(rc_n))))
        rmse_mkw, rmse_nco = np.array(rmse_mkw), np.array(rmse_nco)
        se = np.sqrt(rmse_nco.var(ddof=1) / n_sims + rmse_mkw.var(ddof=1) / n_sims)
        z = (rmse_mkw.mean() - rmse_nco.mean()) / se if se > 0 else 0.0
        label = "min-variance" if min_var_case else "max-Sharpe"
        print(
            "NCO vs. Markowitz (%s, N=%d, T/N=2, %d sims): RMSE mean NCO=%.4f Markowitz=%.4f "
            "(ratio=%.3f, z=%.2f) ; mean max-risk-contribution-share Markowitz=%.3f NCO=%.3f"
            % (
                label,
                n3,
                n_sims,
                rmse_nco.mean(),
                rmse_mkw.mean(),
                rmse_nco.mean() / rmse_mkw.mean(),
                z,
                float(np.mean(share_mkw)),
                float(np.mean(share_nco)),
            )
        )
        assert z > 2.0, ("NCO should reduce RMSE vs. Markowitz on this clustered covariance", label, z)


def _test_ch8_effective_trials_example():
    """Reproduces the Sidak's-correction / effective-number-of-trials worked
    numbers (deflated Sharpe z-statistic, familywise alpha, power) from their
    own closed-form inputs, independent of any Monte Carlo simulation."""
    skew, kurt, t, k, freq = -3.0, 10.0, 1250, 10, 250.0
    sr = 1.25 / np.sqrt(freq)
    sr_star = 1.0 / np.sqrt(freq)
    denom = np.sqrt(1 - skew * sr + (kurt - 1) / 4.0 * sr**2)
    z = sr * np.sqrt(t - 1) / denom
    alpha1 = float(norm.cdf(-z))
    alpha_k = 1 - (1 - alpha1) ** k

    denom_normal = np.sqrt(1 + 0.5 * sr**2)
    z_normal = sr * np.sqrt(t - 1) / denom_normal
    alpha1_normal = float(norm.cdf(-z_normal))
    alpha_k_normal = 1 - (1 - alpha1_normal) ** k

    theta = sr_star * np.sqrt(t - 1) / denom
    z_alpha = float(norm.ppf((1 - alpha_k) ** (1.0 / k)))
    beta = float(norm.cdf(z_alpha - theta))
    beta_k = beta**k

    checks = [
        (z, 2.4978, 0.003),
        (alpha1, 0.0062, 0.0006),
        (alpha_k, 0.0608, 0.002),
        (alpha_k_normal, 0.0261, 0.002),
        (theta, 1.9982, 0.006),
        (beta, 0.6913, 0.006),
        (beta_k, 0.0249, 0.002),
    ]
    for observed, expected, tol in checks:
        assert abs(observed - expected) < tol, (observed, expected, tol)
    print(
        "ch.8 effective-trials worked example: z=%.4f alpha(K=1)=%.4f alpha_K(E[K]=10)=%.4f "
        "alpha_K(Normal-assumed)=%.4f theta=%.4f beta=%.4f beta_K=%.4f" % (z, alpha1, alpha_k, alpha_k_normal, theta, beta, beta_k)
    )


def _self_test():
    _test_denoising()
    _test_onc()
    _test_nco()
    _test_ch8_effective_trials_example()
    print("all tests passed")


if __name__ == "__main__":
    _self_test()
