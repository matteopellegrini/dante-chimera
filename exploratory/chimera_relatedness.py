#!/usr/bin/env python3
"""Are the two genomes in a mixed sample related? (chimera lines share a dam; a contaminant usually doesn't)

Input: per-site read counts at Dog10K+DAP panel SNPs with population ALT frequency p:
    CHROM POS P REFCOUNT ALTCOUNT
The pooled ALT fraction is (f*g1 + (1-f)*g2)/2 for the two genotypes. Their joint prior given p follows from
IBD sharing (k0, k1, k2): IBD0 = independent HWE draws, IBD1 = one shared allele, IBD2 = identical.
Fits f, overdispersion rho and (k0, k1, k2) on a grid by maximum likelihood. Expectations:
  unrelated (1, 0, 0)   half-sib (.5, .5, 0)   full-sib (.25, .5, .25)   parent-offspring (0, 1, 0)
Population structure inflates apparent sharing (panel p is a cross-breed average), so the estimate is read
against a synthetic mixture of two unrelated dogs built the same way: --mix A.tsv B.tsv thins each dog's counts
binomially to the target depths and sums them.

Usage: chimera_relatedness.py OUT.json SAMPLE.tsv [--mix A.tsv B.tsv FRAC_B DEPTH]
"""
import json, sys
import numpy as np
from scipy.special import betaln, gammaln, logsumexp

PAIRS = [(a, b) for a in range(3) for b in range(3)]


def load(path):
    d = np.loadtxt(path, usecols=(2, 3, 4), dtype=float)
    return d[:, 0], d[:, 1].astype(int), d[:, 2].astype(int)


def mix(pa, pb, frac_b, depth, rng):
    """Synthetic mixture of two unrelated dogs: thin counts to (1-frac_b)*depth and frac_b*depth and sum."""
    pA, rA, aA = load(pa)
    pB, rB, aB = load(pb)
    n = min(len(pA), len(pB))
    assert np.allclose(pA[:n], pB[:n]), "site lists differ"
    out = []
    for r, a, share in ((rA[:n], aA[:n], 1 - frac_b), (rB[:n], aB[:n], frac_b)):
        dp = np.median((r + a)[(r + a) > 0])
        keep = min(1.0, share * depth / dp)
        out.append((rng.binomial(r, keep), rng.binomial(a, keep)))
    return pA[:n], out[0][0] + out[1][0], out[0][1] + out[1][1]


def geno_prior(p):
    q = 1 - p
    hwe = np.stack([q * q, 2 * p * q, p * p], 1)                       # sites x 3
    ibd0 = (hwe[:, :, None] * hwe[:, None, :]).reshape(len(p), 9)
    ibd2 = np.zeros((len(p), 9)); ibd2[:, [0, 4, 8]] = hwe
    # IBD1: shared allele s ~ p, each has an independent second allele
    ibd1 = np.zeros((len(p), 9))
    for s, ps in ((0, q), (1, p)):
        for o1, p1 in ((0, q), (1, p)):
            for o2, p2 in ((0, q), (1, p)):
                ibd1[:, (s + o1) * 3 + (s + o2)] += ps * p1 * p2
    return ibd0, ibd1, ibd2


def bb(k, n, p, rho):
    if rho <= 0:
        return gammaln(n + 1) - gammaln(k + 1) - gammaln(n - k + 1) + k * np.log(p) + (n - k) * np.log1p(-p)
    s = (1 - rho) / rho
    return gammaln(n + 1) - gammaln(k + 1) - gammaln(n - k + 1) + betaln(k + p * s, n - k + (1 - p) * s) - betaln(p * s, (1 - p) * s)


def fit(p, r, a, label):
    n = r + a
    med = np.median(n[n > 0])
    ok = (n >= max(4, 0.4 * med)) & (n <= 2.0 * med)
    p, k, n = np.clip(p[ok], 0.01, 0.99), a[ok], n[ok]
    if len(p) > 300_000:   # grid cost scales with sites; 300k is plenty for three IBD coefficients
        idx = np.random.default_rng(3).choice(len(p), 300_000, replace=False)
        p, k, n = p[idx], k[idx], n[idx]
    P = [x for x in geno_prior(p)]
    kgrid = [(k0, k1, round(1 - k0 - k1, 2)) for k0 in np.arange(0, 1.001, 0.05) for k1 in np.arange(0, 1.001 - k0, 0.05)]
    best = None
    profile = {}
    for f in np.round(np.arange(0.10, 0.501, 0.02), 2):
        for rho in (0.0, 0.005, 0.01, 0.02):
            pv = np.array([min(max((f * g1 + (1 - f) * g2) / 2, 0.005), 0.995) for g1, g2 in PAIRS])
            M = np.exp(bb(k[:, None], n[:, None], pv[None, :], rho))       # sites x 9
            A = [np.einsum("ij,ij->i", Pi, M) for Pi in P]                   # per IBD state
            for k0, k1, k2 in kgrid:
                ll = float(np.log(k0 * A[0] + k1 * A[1] + k2 * A[2] + 1e-300).sum())
                key = (round(float(k0), 2), round(float(k1), 2), round(float(k2), 2))
                profile[key] = max(profile.get(key, -np.inf), ll)
                if best is None or ll > best[0]:
                    best = (ll, float(f), rho, key)
    ref = {"unrelated": (1.0, 0.0, 0.0), "half-sib": (0.5, 0.5, 0.0), "full-sib": (0.25, 0.5, 0.25),
           "parent-offspring": (0.0, 1.0, 0.0)}
    named = {nm: profile[kk] - best[0] for nm, kk in ref.items()}
    k0, k1, k2 = best[3]
    res = dict(label=label, sites=int(ok.sum()), median_depth=float(med), best_f=best[1], best_rho=best[2],
               best_k=best[3], kinship=k1 / 4 + k2 / 2, loglik_rel_to_best=named)
    print(json.dumps(res), flush=True)
    return res


def main():
    out, sample = sys.argv[1], sys.argv[2]
    rng = np.random.default_rng(7)
    res = [fit(*load(sample), sample)]
    if "--mix" in sys.argv:
        i = sys.argv.index("--mix")
        a, b, frac, depth = sys.argv[i + 1], sys.argv[i + 2], float(sys.argv[i + 3]), float(sys.argv[i + 4])
        res.append(fit(*mix(a, b, frac, depth, rng), f"synthetic {1-frac:.2f}/{frac:.2f} mix of unrelated {a} + {b}"))
    json.dump(res, open(out, "w"), indent=1)


if __name__ == "__main__":
    main()
