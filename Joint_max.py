"""Estimation of the individual admixture and of the test statistic
max_k q_k, by EM with SQUAREM acceleration; see README.md."""

import numpy as np

EPS_CLIP = 1e-9


# ---------------------------------------------------------------------------
# maximum likelihood estimation
# ---------------------------------------------------------------------------

def _em_step(q, x, p, pT, M):
    """One EM update for a batch of R individuals."""
    loc = np.einsum('rk,mk->rm', q, p)
    loc = np.clip(loc, EPS_CLIP, 1 - EPS_CLIP)[:, None, :]
    E = x * pT / loc + (2 - x) * (1 - pT) / (1 - loc)
    qn = q * E.sum(axis=2) / (2 * M)
    return qn / qn.sum(axis=1, keepdims=True)


def em_mle(x, p, n_iter=2000, tol=1e-8, q0=None):
    """
    MLE of the individual admixture, EM with SQUAREM acceleration.

    x may be (M,) or (R, M); the return value always has shape (R, K).
    Rows that have converged are frozen, so a batch costs no more than its
    slowest member.
    """
    x = np.atleast_2d(x)
    R, M = x.shape
    K = p.shape[1]
    q = (np.full((R, K), 1.0 / K) if q0 is None
         else np.array(q0, float).reshape(R, K).copy())
    pT = p.T[None, :, :]
    x = x[:, None, :]
    act = np.ones(R, dtype=bool)
    for _ in range(n_iter):
        qa, xa = q[act], x[act]
        q1 = _em_step(qa, xa, p, pT, M)
        q2 = _em_step(q1, xa, p, pT, M)
        r = q1 - qa
        v = q2 - q1 - r
        nv = np.sqrt((v * v).sum(axis=1, keepdims=True))
        nr = np.sqrt((r * r).sum(axis=1, keepdims=True))
        a = np.where(nv > 1e-14, -nr / np.maximum(nv, 1e-14), -1.0)
        a = np.clip(a, -1e4, -1.0)
        qt = qa - 2 * a * r + a * a * v
        bad = (qt < 0).any(axis=1) | ~np.isfinite(qt).all(axis=1)
        qt = np.clip(qt, EPS_CLIP, None)
        qt /= qt.sum(axis=1, keepdims=True)
        qt[bad] = q2[bad]                      # fall back to plain EM
        qn = _em_step(qt, xa, p, pT, M)
        delta = np.abs(qn - qa).sum(axis=1)
        q[act] = qn
        idx = np.flatnonzero(act)
        act[idx[delta < tol]] = False
        if not act.any():
            break
    return q


def loglik(x, p, q):
    """Log-likelihood of one individual, up to the multinomial coefficient."""
    loc = np.clip(q @ p.T, EPS_CLIP, 1 - EPS_CLIP)
    return np.sum(x * np.log(loc) + (2 - x) * np.log(1 - loc))


def d_inf(q):
    """The test statistic, the largest admixture component."""
    return float(np.max(q))


def constrained_mle(x, p, eps):
    """
    MLE under the constraint max_k q_k = eps, computed exactly by the
    reduction described in the module docstring.
    """
    M, K = p.shape
    best, best_ll = None, -np.inf
    for k in range(K):
        others = [j for j in range(K) if j != k]
        pt = eps * p[:, [k]] + (1 - eps) * p[:, others]
        r = em_mle(x, pt)[0]
        q = np.empty(K)
        q[k] = eps
        q[others] = (1 - eps) * r
        ll = loglik(x, p, q)
        if ll > best_ll:
            best_ll, best = ll, q
    return best


# ---------------------------------------------------------------------------
# missing genotypes
# ---------------------------------------------------------------------------

def drop_missing(x, p):
    """
    Restrict the data to the successfully typed markers.

    Missing genotypes are passed as negative entries (or NaN) in x. Under the
    missing-at-random assumption both estimation and bootstrap generation use
    the reduced marker set, so the critical value adapts to the information
    that is actually available.
    """
    x = np.asarray(x, float)
    obs = np.isfinite(x) & (x >= 0)
    return x[obs].astype(int), p[obs]
