"""Both tests applied to one simulated individual, and the handling of
missing genotypes. Run with: python example.py"""

import numpy as np

from Joint_max import drop_missing
from Max_CBB_implementation import cbb_test
from Max_CBB_implementation_swap import cbb_test_swap
from simulation import balding_nichols_p, make_q

rng = np.random.default_rng(1)

K, M = 5, 1000
p = balding_nichols_p(M, K, fst=0.1, rng=rng)      # reference frequencies
q_true = make_q(K, T=0.88, rng=rng)                # the individual we simulate
x = rng.binomial(2, q_true @ p.T)                  # her genotypes, in {0,1,2}

print("true admixture      ", np.round(q_true, 3),
      " max =", round(q_true.max(), 3))

# ---------------------------------------------------------------------------
# Test (2): H_0: max_k q_k <= 0.75. Rejection is evidence FOR predominant
# single-population ancestry.
# ---------------------------------------------------------------------------
rej, d_hat, xi, q_hat = cbb_test(x, p, eps=0.75, B=100, alpha=0.05, rng=rng)
print("\nestimated admixture ", np.round(q_hat, 3))
print(f"d_hat = {d_hat:.3f}, critical value = {xi:.3f}")
print("reject H_0 (predominant single-population ancestry):", rej)

# ---------------------------------------------------------------------------
# Test (1): H_0: max_k q_k >= 0.9. Rejection is evidence FOR admixed ancestry.
# ---------------------------------------------------------------------------
rej_s, d_s, xi_s, _ = cbb_test_swap(x, p, eps=0.9, B=100, alpha=0.05, rng=rng)
print(f"\nswapped test: d_hat = {d_s:.3f}, critical value = {xi_s:.3f}")
print("reject H_0^s (admixed ancestry):", rej_s)

# ---------------------------------------------------------------------------
# Missing genotypes: pass them as -1 and drop them before testing. Both the
# estimate and the bootstrap then use the reduced marker set.
# ---------------------------------------------------------------------------
x_missing = x.astype(float).copy()
x_missing[rng.random(M) < 0.3] = -1                # 30 % drop-out
x_obs, p_obs = drop_missing(x_missing, p)
rej_m, d_m, xi_m, _ = cbb_test(x_obs, p_obs, eps=0.75, B=100, rng=rng)
print(f"\nwith {M - len(x_obs)} of {M} markers missing: d_hat = {d_m:.3f}, "
      f"critical value = {xi_m:.3f}, reject: {rej_m}")
