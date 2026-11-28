"""Test (2) of the README, H_0: max_k q_k <= eps, by constrained
parametric bootstrap."""

import numpy as np

from Joint_max import constrained_mle, em_mle


def cbb_test(x, p, eps, B=100, alpha=0.05, rng=None):
    """
    Constrained parametric bootstrap test of H_0: max_k q_k <= eps.

    Parameters
    ----------
    x : (M,) array of reference-allele counts in {0, 1, 2}.
    p : (M, K) array of reference allele frequencies, 0 < p < 1.
    eps : predominance threshold in (1/2, 1).
    B : number of bootstrap repetitions.
    alpha : significance level.
    rng : optional numpy Generator.

    Returns
    -------
    reject : bool, True if H_0 is rejected.
    d_hat : the test statistic max_k q_hat_k.
    xi : the bootstrap critical value.
    q_hat : the unconstrained MLE of the admixture vector.
    """
    rng = np.random.default_rng() if rng is None else rng
    q_hat = em_mle(x, p)[0]
    d_hat = q_hat.max()
    # Step 2: the null-constrained estimator. If the unconstrained MLE already
    # lies in H_0 it is itself the constrained MLE.
    qq = constrained_mle(x, p, eps) if d_hat > eps else q_hat
    # Steps 3.1 to 3.3: bootstrap under the null-constrained estimator.
    loc = np.clip(qq @ p.T, 0, 1)
    xb = rng.binomial(2, loc[None, :], size=(B, p.shape[0]))
    db = em_mle(xb, p, q0=np.tile(qq, (B, 1))).max(axis=1)
    # Steps 4 and 5: empirical (1 - alpha)-quantile and decision.
    xi = np.sort(db)[int(np.floor((1 - alpha) * B)) - 1]
    return bool(d_hat > xi), float(d_hat), float(xi), q_hat


if __name__ == "__main__":
    from simulation import balding_nichols_p, make_q

    rng = np.random.default_rng(1)
    K, M = 5, 1000
    p = balding_nichols_p(M, K, fst=0.1, rng=rng)
    q_true = make_q(K, T=0.88, rng=rng)
    x = rng.binomial(2, q_true @ p.T)

    reject, d_hat, xi, q_hat = cbb_test(x, p, eps=0.75, B=100, rng=rng)
    print("true admixture     ", np.round(q_true, 3))
    print("estimated admixture", np.round(q_hat, 3))
    print(f"d_hat = {d_hat:.3f}, critical value = {xi:.3f}, reject H_0: {reject}")
