"""Median wall-clock time for one test decision, for M up to 10000.
Usage: python run_timing.py [out.json]"""
import json
import sys
import time

import numpy as np

from Max_CBB_implementation import cbb_test
from simulation import balding_nichols_p, make_q

MS = (50, 100, 200, 500, 1000, 2000, 5000, 10000)
KS = (2, 5)
EPS = 0.75
B = 100


def nrep(M):
    return 20 if M <= 500 else (10 if M <= 2000 else 8)


def main(out="timing.json"):
    res = {}
    for K in KS:
        for M in MS:
            ts = []
            for i in range(nrep(M)):
                rng = np.random.default_rng(hash((K, M, i)) % (2 ** 32))
                p = balding_nichols_p(M, K, 0.025, rng)
                q0 = make_q(K, 0.85, rng)
                x = rng.binomial(2, q0 @ p.T)
                t0 = time.perf_counter()
                cbb_test(x, p, EPS, B=B, rng=rng)
                ts.append(time.perf_counter() - t0)
            res[f"K{K}_M{M}"] = float(np.median(ts))
            print(f"K={K} M={M}: {np.median(ts):.2f} s "
                  f"({nrep(M)} replicates)", flush=True)
    json.dump(res, open(out, "w"), indent=1)

    print("\nTable 5")
    print("M      " + "".join(f"{M:>9}" for M in MS))
    for K in KS:
        row = "".join(f"{res[f'K{K}_M{M}']:9.2f}" for M in MS)
        print(f"K = {K}  " + row)


if __name__ == "__main__":
    main(*sys.argv[1:])
