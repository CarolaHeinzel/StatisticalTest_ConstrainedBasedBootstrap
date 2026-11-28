"""Level and power with reference allele frequencies estimated from finite
panels. Usage: python run_robustness.py [out.jsonl], then
python run_robustness.py tables out.jsonl"""
import json
import os
import sys
import time
from multiprocessing import Pool

import numpy as np

from simulation import one_rep

NREP = 200
FST = 0.025
KS = (2, 5)
MS = (100, 500)
EPSS = (0.75, 0.85, 0.95)
NREFS = (50, 500, None)          # None = known allele frequencies
B = 100
ALPHA = 0.05


def grid():
    g = []
    for K in KS:
        for eps in EPSS:
            for M in MS:
                for T in (eps, round(min(eps + 0.10, 0.99), 2)):
                    for n_ref in NREFS:
                        g.append((K, M, eps, T, n_ref))
    g.sort(key=lambda t: (t[0], t[1]))
    return g


def main(out="robustness.jsonl"):
    done = set()
    if os.path.exists(out):
        for line in open(out):
            r = json.loads(line)
            done.add((r["K"], r["M"], r["eps"], r["T"], r["n_ref"]))
    todo = [g for g in grid() if g not in done]
    print(f"{len(todo)} scenarios", flush=True)
    with Pool(2) as pool, open(out, "a") as f:
        for (K, M, eps, T, n_ref) in todo:
            args = [(K, M, eps, T, FST, B, ALPHA,
                     hash((K, M, eps, T, n_ref, i)) % (2 ** 32), n_ref)
                    for i in range(NREP)]
            t0 = time.time()
            res = np.array(pool.map(one_rep, args, chunksize=4))
            rec = dict(K=K, M=M, eps=eps, T=T, n_ref=n_ref, fst=FST, nrep=NREP,
                       reject=float(res[:, 0].mean()),
                       d_mean=float(res[:, 1].mean()),
                       sec_per_test=float(np.median(res[:, 2])))
            f.write(json.dumps(rec) + "\n")
            f.flush()
            print(f"K={K} M={M} eps={eps} T={T} n_ref={n_ref}: "
                  f"{rec['reject']:.3f} [{time.time() - t0:.0f}s]", flush=True)


def tables(path="robustness.jsonl"):
    """Print Tables 3 and 4 in the layout used in the paper."""
    D = {}
    for line in open(path):
        r = json.loads(line)
        D[(r["K"], r["M"], r["eps"], r["T"], r["n_ref"])] = r["reject"]
    for title, power in (("Table 3: level at T = eps", False),
                         ("Table 4: power at T = eps + 0.10", True)):
        print("\n" + title)
        print(f"{'K':>2} {'M':>5} {'eps':>5} {'n=50':>8} {'n=500':>8} {'known':>8}")
        for K in KS:
            for eps in EPSS:
                for M in MS:
                    T = round(min(eps + 0.10, 0.99), 2) if power else eps
                    row = [D.get((K, M, eps, T, n)) for n in NREFS]
                    cells = " ".join("     n/a" if v is None else f"{v:8.3f}"
                                     for v in row)
                    print(f"{K:>2} {M:>5} {eps:>5} {cells}")


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "tables":
        tables(*sys.argv[2:])
    else:
        main(*sys.argv[1:])
