"""Simulated reference allele frequencies, admixture vectors and genotypes,
and one replicate of the testing procedure."""

import time

import numpy as np

from Max_CBB_implementation import cbb_test


def balding_nichols_p(M, K, fst, rng, pi_range=(0.05, 0.95)):
    """
    Correlated reference allele frequencies, Balding & Nichols (1995).

    For each marker an ancestral frequency pi is drawn uniformly on pi_range,
    and the population-specific frequencies are drawn independently from
    Beta(pi (1-fst)/fst, (1-pi)(1-fst)/fst).
    """
    pi = rng.uniform(*pi_range, size=M)
    a = pi * (1 - fst) / fst
    b = (1 - pi) * (1 - fst) / fst
    p = rng.beta(a[:, None], b[:, None], size=(M, K))
    return np.clip(p, 0.01, 0.99)


def uniform_p(M, K, rng):
    """Independent reference frequencies, the design of the first part of
    the simulation study: p ~ U(0, 1) i.i.d. across markers and populations."""
    return np.clip(rng.uniform(size=(M, K)), 0.01, 0.99)


def beta_p(M, K, rng, a=0.5, b=2.0):
    """Independent but less informative reference frequencies, p ~ Beta(a, b)."""
    return np.clip(rng.beta(a, b, size=(M, K)), 0.01, 0.99)


def estimate_p(p, n_ref, rng):
    """
    Reference frequencies estimated from a panel of n_ref diploid individuals
    per population. The pseudo-count of 1/2 prevents estimates of exactly 0
    or 1, so that assumption (A2) is preserved.
    """
    Y = rng.binomial(2 * n_ref, p)
    return (Y + 0.5) / (2 * n_ref + 1)


def make_q(K, T, rng):
    """Admixture vector whose largest component equals T, the remaining mass
    being distributed uniformly over the other K-1 components."""
    k = rng.integers(K)
    rest = rng.dirichlet(np.ones(K - 1)) * (1 - T)
    return np.insert(rest, k, T)


def one_rep(args):
    """
    One replicate of the test under the Balding-Nichols design.

    args = (K, M, eps, T, fst, B, alpha, seed) with known reference
    frequencies, or the same with a trailing n_ref for estimated ones.

    Returns (reject, d_hat, seconds).
    """
    if len(args) == 8:
        K, M, eps, T, fst, B, alpha, seed = args
        n_ref = None
    else:
        K, M, eps, T, fst, B, alpha, seed, n_ref = args
    rng = np.random.default_rng(seed)
    p = balding_nichols_p(M, K, fst, rng)
    q0 = make_q(K, T, rng)
    x = rng.binomial(2, q0 @ p.T)              # genotypes from the true p
    p_use = p if n_ref is None else estimate_p(p, n_ref, rng)
    t0 = time.perf_counter()
    rej, d, xi, qh = cbb_test(x, p_use, eps, B=B, alpha=alpha, rng=rng)
    return int(rej), float(d), time.perf_counter() - t0
