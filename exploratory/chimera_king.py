#!/usr/bin/env python3
"""Kinship between the two genomes of a mixed sample, without population allele frequencies.

chimera_relatedness.py scores IBD against panel frequencies, so population structure leaks into it (a
synthetic mix of two unrelated dogs scored as half-sibs). Here the joint genotype classes (g1, g2) of the
two lines are estimated directly from read counts by EM - at minor fraction f each class has its own ALT
fraction (f*g1 + (1-f)*g2)/2 - and kinship is the KING-robust estimator on those class counts:
    phi = (N[1,1] - 2*(N[2,0] + N[0,2])) / (N_het1 + N_het2)
which is robust to structure: ~0 unrelated (negative if from different populations), 0.125 half-sibs,
0.25 full-sibs or parent-offspring (these two split by N[2,0]+N[0,2], zero for parent-offspring).
Sites: panel SNPs, all of them (not only variant calls, which would miss the minor line's private alleles).

Usage: chimera_king.py OUT.json DANTE.tsv MIXA.tsv MIXB.tsv   (TSV: CHROM POS P REFCOUNT ALTCOUNT)
Also runs simulated half-sib / full-sib / unrelated mixtures on the same sites and depths as positive controls.
"""
import json, os, sys
import numpy as np
from scipy.special import betaln, gammaln, logsumexp

PAIRS = [(a, b) for a in range(3) for b in range(3)]


def bb(k, n, p, rho):
    c = gammaln(n + 1) - gammaln(k + 1) - gammaln(n - k + 1)
    if rho <= 0:
        return c + k * np.log(p) + (n - k) * np.log1p(-p)
    s = (1 - rho) / rho
    return c + betaln(k + p * s, n - k + (1 - p) * s) - betaln(p * s, (1 - p) * s)


def em(k, n, f, rho, iters=200):
    pv = np.array([min(max((f * a + (1 - f) * b) / 2, 0.005), 0.995) for a, b in PAIRS])
    L = bb(k[:, None], n[:, None], pv[None, :], rho)
    w = np.full(9, 1 / 9)
    for _ in range(iters):
        lp = L + np.log(w + 1e-300)[None, :]
        tot = logsumexp(lp, axis=1)
        w_new = np.exp(lp - tot[:, None]).mean(0)
        if np.abs(w_new - w).max() < 1e-7:
            w = w_new; break
        w = w_new
    return float(logsumexp(L + np.log(w + 1e-300)[None, :], axis=1).sum()), w


def king(w):
    N = w.reshape(3, 3)
    het1, het2 = N[1, :].sum(), N[:, 1].sum()
    return float((N[1, 1] - 2 * (N[2, 0] + N[0, 2])) / (het1 + het2)), float(N[2, 0] + N[0, 2])


def analyse(k, n, label):
    med = np.median(n[n > 0])
    ok = (n >= max(4, 0.4 * med)) & (n <= 2.0 * med)
    k, n = k[ok], n[ok]
    grid = []
    for f in np.round(np.arange(0.10, 0.481, 0.02), 2):
        for rho in (0.0, 0.002, 0.005, 0.01, 0.02, 0.04, 0.08):
            ll, w = em(k, n, f, rho)
            grid.append((ll, float(f), rho, w))
    best = max(grid, key=lambda t: t[0])
    prof = {}
    for ll, f, rho, w in grid:
        if f not in prof or ll > prof[f][0]:
            prof[f] = (ll, rho, w)
    phi, opp = king(best[3])
    res = dict(label=label, sites=int(len(k)), median_depth=float(med), best_f=best[1], best_rho=best[2],
               king_phi=phi, opposite_homozygote_fraction=opp,
               class_weights={f"{a}{b}": round(float(x), 4) for (a, b), x in zip(PAIRS, best[3])},
               profile=[dict(f=f, dll=prof[f][0] - best[0], rho=prof[f][1], king_phi=king(prof[f][2])[0]) for f in sorted(prof)])
    print(f"{label}: f={best[1]} rho={best[2]} KING phi={phi:.3f} opp-hom={opp:.4f}  "
          + " ".join(f"[f{p['f']}: dLL {p['dll']:.0f}, phi {p['king_phi']:.3f}]" for p in res['profile'] if p['dll'] > -200),
          flush=True)
    return res


def load(path):
    d = np.loadtxt(path, usecols=(2, 3, 4))
    return d[:, 0], d[:, 1].astype(int), d[:, 2].astype(int)


def simulate(p, n, rel, f, rho, rng):
    m = len(p)
    hap = lambda: (rng.random(m) < p).astype(int)
    pick = lambda par: np.where(rng.random(m) < 0.5, par[0], par[1])
    dam, s1 = [hap(), hap()], [hap(), hap()]
    s2 = s1 if rel == "full-sib" else [hap(), hap()]
    if rel == "unrelated":
        g1, g2 = hap() + hap(), hap() + hap()
    else:
        g1, g2 = pick(dam) + pick(s1), pick(dam) + pick(s2)
    af = np.clip((f * g1 + (1 - f) * g2) / 2, 0.003, 0.997)
    s = (1 - rho) / rho
    return rng.binomial(n, rng.beta(af * s, (1 - af) * s)), n


def main():
    out, dante, ma, mb = sys.argv[1:5]
    rng = np.random.default_rng(11)
    res = []
    p, r, a = load(dante)
    sub = rng.choice(len(p), min(100_000, len(p)), replace=False)
    res.append(analyse(a[sub], (r + a)[sub], "Dante"))
    pa, ra, aa = load(ma); pb, rb, ab = load(mb)
    sub2 = rng.choice(len(pa), min(100_000, len(pa)), replace=False)
    for frac in (0.26, 0.36):
        da, db = np.median((ra + aa)[(ra + aa) > 0]), np.median((rb + ab)[(rb + ab) > 0])
        mixd = float(os.environ.get("MIX_DEPTH", 12))   # COSMO-SUPER 16x + UCLA-6198-Y 7x cap this near 20x
        ta, tb = min(1, (1 - frac) * mixd / da), min(1, frac * mixd / db)
        k = rng.binomial(aa, ta) + rng.binomial(ab, tb)
        n = k + rng.binomial(ra, ta) + rng.binomial(rb, tb)
        res.append(analyse(k[sub2], n[sub2], f"real unrelated pair COSMO-SUPER/UCLA-6198-Y mixed {1-frac:.2f}/{frac:.2f}"))
    n_d = (r + a)[sub]
    for rel in ("unrelated", "half-sib", "full-sib"):
        k, n = simulate(p[sub], n_d, rel, 0.26, 0.01, rng)
        res.append(analyse(k, n, f"simulated {rel}, f=0.26, Dante depths"))
    json.dump(res, open(out, "w"), indent=1)


if __name__ == "__main__":
    main()
