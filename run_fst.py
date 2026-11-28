"""Level and power against the number of markers, for three levels of
population differentiation. Usage: python run_fst.py [out.jsonl]"""
import json, os, sys, time
import numpy as np
from multiprocessing import Pool
from simulation import one_rep

NREP = 100
FSTS = (0.025, 0.05, 0.1)
EPSS = (0.75, 0.85, 0.95)
MS = (100, 200, 500, 1000, 2000, 5000)


def grid():
    g = []
    for fst in FSTS:
        for K in (2, 5):
            for M in MS:
                for eps in EPSS:
                    for T in (eps, round(min(eps + 0.10, 0.99), 2)):
                        g.append((fst, K, M, eps, T))
    g.sort(key=lambda t: (t[1], t[2], -t[0]))      # cheapest first
    return g


def main(out="fst.jsonl"):
    done = set()
    if os.path.exists(out):
        for line in open(out):
            r = json.loads(line)
            done.add((r["fst"], r["K"], r["M"], r["eps"], r["T"]))
    todo = [g for g in grid() if g not in done]
    print(f"{len(todo)} scenarios", flush=True)
    with Pool(2) as pool, open(out, "a") as f:
        for (fst, K, M, eps, T) in todo:
            args = [(K, M, eps, T, fst, 100, 0.05,
                     hash((fst, K, M, eps, T, i)) % (2**32)) for i in range(NREP)]
            t0 = time.time()
            res = np.array(pool.map(one_rep, args, chunksize=4))
            rec = dict(fst=fst, K=K, M=M, eps=eps, T=T, nrep=NREP,
                       reject=float(res[:, 0].mean()), d_mean=float(res[:, 1].mean()),
                       sec_per_test=float(np.median(res[:, 2])))
            f.write(json.dumps(rec) + "\n"); f.flush()
            print(f"fst={fst} K={K} M={M} eps={eps} T={T}: {rec['reject']:.2f} "
                  f"[{time.time()-t0:.0f}s]", flush=True)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "fst.jsonl")
