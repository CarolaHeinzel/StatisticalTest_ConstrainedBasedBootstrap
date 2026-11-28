"""Test (1) of the README, H_0: max_k q_k >= eps, by constrained
parametric bootstrap."""

import numpy as np

from Joint_max import constrained_mle, em_mle


def cbb_test_swap(x, p, eps, B=100, alpha=0.05, rng=None):
    """
    Constrained parametric bootstrap test of H_0: max_k q_k >= eps.

    Arguments are as in Max_CBB_implementation.cbb_test; eps is the threshold
    eps^s of the paper. Returns (reject, d_hat, critical_value, q_hat).
    """
    rng = np.random.default_rng() if rng is None else rng
    q_hat = em_mle(x, p)[0]
    d_hat = q_hat.max()
    # If the unconstrained MLE already lies in H_0 it is the constrained MLE.
    qq = constrained_mle(x, p, eps) if d_hat < eps else q_hat
    loc = np.clip(qq @ p.T, 0, 1)
    xb = rng.binomial(2, loc[None, :], size=(B, p.shape[0]))
    db = em_mle(xb, p, q0=np.tile(qq, (B, 1))).max(axis=1)
    # Lower alpha-quantile, because small values of the statistic speak
    # against H_0 here.
    xi = np.sort(db)[int(np.ceil(alpha * B)) - 1]
    return bool(d_hat < xi), float(d_hat), float(xi), q_hat


if __name__ == "__main__":
    from simulation import balding_nichols_p, make_q

    rng = np.random.default_rng(3)
    K, M = 5, 1000
    p = balding_nichols_p(M, K, fst=0.1, rng=rng)
    q_true = make_q(K, T=0.55, rng=rng)       # clearly admixed individual
    x = rng.binomial(2, q_true @ p.T)

    reject, d_hat, xi, q_hat = cbb_test_swap(x, p, eps=0.9, B=100, rng=rng)
    print("true admixture     ", np.round(q_true, 3))
    print("estimated admixture", np.round(q_hat, 3))
    print(f"d_hat = {d_hat:.3f}, critical value = {xi:.3f}, reject H_0: {reject}")
