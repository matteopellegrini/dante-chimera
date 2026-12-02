#!/usr/bin/env python3
"""Breed proportions for Dante WITHOUT imputation: read allele fractions at the 131,353 panel SNPs.

At ~37x the a1 read fraction estimates the pooled a1 frequency of the two cell lines; 2 x fraction is used in place
of the imputed dosage. Same reference matrix and the same non-negative lasso fit as pipeline stage 9 (global
estimate; the stage-9c HMM needs per-site diploid genotypes, which a two-genome pool does not have).

Usage: breed_from_reads.py PANEL_DIR COUNTS.tsv BREED_RESULT.json OUT.json
COUNTS.tsv: CHROM POS A1COUNT A2COUNT (panel order not required).
"""
import json, sys
import numpy as np
from scipy.optimize import nnls
from scipy.linalg import solve_triangular

LASSO = 0.3


def fit(P_v, x_v):
    # verbatim from run_dog_pipeline.sh stage 9 (non-negative lasso as a shifted normal-equation RHS)
    A = np.vstack([P_v, np.ones((1, P_v.shape[1]))])
    b = np.hstack([x_v, [1.0]])
    G = (A.T @ A).astype(np.float64)
    rhs = (A.T @ b).astype(np.float64) - 0.5 * LASSO * float(np.mean(np.diag(P_v.T @ P_v)))
    G[np.diag_indices_from(G)] += 1e-6
    R = np.linalg.cholesky(G).T
    q, _ = nnls(R, solve_triangular(R.T, rhs, lower=True))
    return q / (q.sum() + 1e-12)


def main():
    panel, counts_p, br_p, out = sys.argv[1:5]
    sites = [l.rstrip("\n").split("\t") for l in open(f"{panel}/sites.tsv")][1:]
    idx = {(c, int(p)): i for i, (c, p, a1, a2) in enumerate(sites)}
    P = np.load(f"{panel}/phat.npy"); labels = [l.strip() for l in open(f"{panel}/breeds.txt") if l.strip()]
    x = np.full(len(sites), np.nan); n = np.zeros(len(sites))
    for line in open(counts_p):
        c, p, a1c, a2c = line.split()
        i = idx.get((c, int(p)))
        if i is None: continue
        t = int(a1c) + int(a2c)
        if t >= 10:
            x[i] = 2.0 * int(a1c) / t; n[i] = t
    med = np.median(n[n > 0]); ok = ~np.isnan(x) & (n <= 2 * med)
    q = fit(P[ok], x[ok])
    reads = sorted(((labels[j], float(q[j])) for j in range(len(q)) if q[j] >= 0.01), key=lambda t: -t[1])
    br = json.load(open(br_p))
    def top(key):
        comp = br.get(key) or []
        return [(d.get("breed_name") or d.get("breed"), d["proportion"]) for d in comp if d["proportion"] >= 0.01]
    res = dict(sites_used=int(ok.sum()), median_depth=float(med),
               reads_lasso=reads, imputed_lasso_global=top("breed_composition_global"), imputed_hmm_reported=top("breed_composition"))
    json.dump(res, open(out, "w"), indent=1)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
