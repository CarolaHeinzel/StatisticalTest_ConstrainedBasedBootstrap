# Constrained Based Bootstrap Model in the Admixture Model

This repository contains the code that corresponds to the paper [Testing for Single-Population Ancestry in the Admixture Model](https://arxiv.org/abs/2606.01990).

## Background

We consider the Admixture Model, in which we aim to consider the ancestry of the individual from population $k$, called $q^0_k$. We test the hypothesis

$$    H_0: \max_{k = 1}^K q^0_k \geq \varepsilon \text{ vs. } H_1: \max_{k = 1}^K q^0_k < \varepsilon (1) $$

and

$$    H_0: \max_{k = 1}^K q^0_k \leq \varepsilon \text{ vs. } H_1: \max_{k = 1}^K q^0_k > \varepsilon. (2)$$

Rejecting the null hypothesis of (2) is positive evidence that one reference population contributes predominantly to the individual's ancestry, while secondary contributions remain possible. Rejecting the null hypothesis of (1) is positive evidence for admixed ancestry. Both tests are calibrated by a constrained parametric bootstrap: data are generated under a null-constrained maximum likelihood estimator, and the critical value is the corresponding quantile of the bootstrap distribution of $\max_k \hat q_k$.

> **Note for users of the earlier version of this code.** The computation of the null-constrained maximum likelihood estimator and the EM iteration have changed, and results obtained with the previous implementation do not match the tables and figures of the paper. See [CHANGELOG.md](CHANGELOG.md) and the implementation notes below.

## Installation

Python 3.9 or newer, with

```
pip install -r requirements.txt
```

Only `numpy` is needed for the tests themselves; `matplotlib` is used for the figures.

## Quick start

```python
import numpy as np
from Max_CBB_implementation import cbb_test

# p: (M, K) reference allele frequencies, 0 < p < 1
# x: (M,) counts of the reference allele for one diploid individual, in {0,1,2}
reject, d_hat, critical_value, q_hat = cbb_test(x, p, eps=0.75, B=100, alpha=0.05)
```

`example.py` runs both tests on a simulated individual and shows how missing genotypes are handled:

```
python example.py
```

## Code

It contains

* `Joint_max.py`: Estimation of the individual admixture and of the test statistic $\max_k q_k$. Contains the EM iteration `em_mle`, the exact null-constrained estimator `constrained_mle`, and `drop_missing` for marker-wise missing genotypes.
* `Max_CBB_implementation.py`: Implementation of test (2), the function `cbb_test`.
* `Max_CBB_implementation_swap.py`: Implementation of test (1), the function `cbb_test_swap`.
* `Max_CBB_swap_application.py`: Application of the test to real data.
* `simulation.py`: Reference allele frequencies (Balding–Nichols, uniform, Beta), estimated reference frequencies from finite panels, admixture vectors, and one replicate of the testing procedure.
* `example.py`: Minimal usage example for a single individual.
* `run_fst.py`, `run_robustness.py`, `run_timing.py`: The simulation studies of the paper, see below.
* `Plot_Results`: Folder that contains the code to plot the results.
* `results`: Stored output of the simulation studies, and the figures produced from it.

The data is from the 1000 G Project and downloaded from the [GitHub Website of Peter Pfaffelhuber](https://github.com/pfaffelh/recent-admixture/blob/master/data/1000G/1000G_AIMsetKidd.vcf.gz).

## Reproducing the simulation studies

```
python run_fst.py                                  # writes fst.jsonl
python Plot_Results/make_fig_fst.py                # the F_ST figure
python run_robustness.py                           # writes robustness.jsonl
python run_robustness.py tables robustness.jsonl   # prints the table
python run_timing.py                               # the timing table
```

`run_fst.py` covers $F_{ST} \in \{0.025, 0.05, 0.1\}$, $K \in \{2,5\}$, thresholds $\varepsilon \in \{0.75, 0.85, 0.95\}$ and $M$ from 100 to 5000, with known reference frequencies. `run_robustness.py` compares known reference frequencies with frequencies estimated from panels of 50 and 500 diploid individuals per population. `run_timing.py` measures the wall-clock time of one test decision for $M$ up to 10000.

Both run scripts append to their output file and skip scenarios that are already present, so an interrupted run can simply be restarted. The random seeds are derived from the scenario parameters, so reruns are deterministic: `run_fst.py` reproduces `results/fst.jsonl`, and hence the $F_{ST}$ figure, exactly. For the robustness table the seed scheme of the original run was not preserved, so `run_robustness.py` reproduces it only up to Monte Carlo error, which for 200 replicates is about 0.015 at a rejection rate of 0.05; the output of a rerun is stored in `results/robustness.jsonl` and agrees with the published table in every qualitative respect. Wall-clock times additionally depend on the machine.

## Implementation notes

**Exact constrained maximum likelihood estimator.** Since $\varepsilon > 1/2$, the maximum is attained at a unique index $k$. Fixing $k$ and setting $q_k = \varepsilon$ reduces the constrained problem to an unconstrained admixture problem with $K-1$ populations and modified allele frequencies

```
p~_jim = eps * p_kim + (1 - eps) * p_jim,    j != k,
```

which is solved by the same EM iteration. Maximising over the $K$ choices of $k$ yields the constrained estimator at the cost of $K$ further EM runs. No grid is involved, so $\varepsilon$ need not be rounded to a grid value.

**Accelerated EM.** Plain EM converges slowly in this model: after 300 iterations the largest admixture component was still off by up to 0.02 in our experiments, which is of the same order as the quantities being tested. `em_mle` therefore uses SQUAREM acceleration (Varadhan & Roland, 2008) and reaches an accuracy of about 1e-9 within a few dozen steps. Individuals of a batch that have converged are frozen, so a bootstrap batch costs no more than its slowest member.

**Missing data.** Pass missing genotypes as `-1` (or `NaN`) and call `drop_missing(x, p)` before testing. Estimation and bootstrap generation then both use the reduced marker set, so the critical value adapts to the information that is actually available. This assumes that the drop-out mechanism is independent of the genotypes under the model.

**Computational cost.** One test decision with `B = 100` takes on the order of 0.03 s for $K = 2$, $M = 100$ and 1 s for $K = 5$, $M = 500$ on a single core, growing sublinearly in $M$. The bootstrap replicates are independent, so the procedure parallelises almost perfectly.

## References

Balding, D. J. and Nichols, R. A. (1995). A method for quantifying differentiation between populations at multi-allelic loci and its implications for investigating identity and paternity. *Genetica* 96, 3–12.

Varadhan, R. and Roland, C. (2008). Simple and globally convergent methods for accelerating the convergence of any EM algorithm. *Scandinavian Journal of Statistics* 35, 335–353.

### Funding Acknowledgement

Funded by the Deutsche Forschungsgemeinschaft (DFG, German Research Foundation) – Project-ID 499552394 – SFB 1597.
