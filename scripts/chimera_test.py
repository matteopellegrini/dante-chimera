#!/usr/bin/env python3
"""Is a dog a chimera of two zygotes (same dam, two sires)? Read-level evidence from bcftools AD calls.

A chimera carries two genomes in proportions f and 1-f. At a variant site the pooled ALT fraction is
(f*g1 + (1-f)*g2)/2 for genotypes g1, g2 in {0,1,2}, so instead of one heterozygous peak at 0.5 the
allele-balance distribution grows extra peaks at f/2, (1-f)/2, 1-f/2 ... A single-zygote dog has
only 0.5 and 1 (plus error). Evidence computed per sample, and compared against a non-chimera control
sequenced on the same lane at similar depth (overdispersion and mapping artefacts look alike in both):

  1. ALT-fraction histogram at depth-filtered autosomal SNVs, and the fraction of sites in the
     "off-het" windows 0.10-0.35 and 0.65-0.90, where a non-chimera has little mass.
  2. Tri-allelic sites: SNVs where two different ALT alleles each have >= 3 reads and >= 10% of depth.
     Two genomes can show up to four alleles; one genome shows at most two.
  3. Mixture fraction f: profile likelihood over f (beta-binomial, overdispersion fitted per sample)
     with EM over the genotype-pair weights; LLR of best f against the single-genome model.
  4. Sex chromosomes: chrX non-PAR heterozygosity in a male (two different maternal X's), and
     heterozygous chrY sites (two different paternal Y's = two sires, the most direct evidence).

Usage: chimera_test.py OUTDIR SAMPLE=/archive/dir [SAMPLE=/archive/dir ...]
Each archive dir holds calls/<chrom>.bcf (cluster/chimera_align.sh call).
"""
import json, os, subprocess, sys
import numpy as np
from scipy.special import betaln, gammaln, logsumexp

BCFTOOLS = os.environ.get("BCFTOOLS", "bcftools")
AUTOS = [f"chr{i}" for i in range(1, 39)]
X_PAR_END = 6_590_000   # canFam4 chrX PAR boundary (approx.); non-PAR analysis starts after it


def query(bcf, snv_only=True):
    """Yield (pos, ref_count, alt_counts list, dp, qual) for SNVs."""
    fmt = "%POS\t%REF\t%ALT\t%QUAL\t[%AD]\t[%DP]\n"
    inc = ['-i', 'TYPE="snp"'] if snv_only else []
    p = subprocess.Popen([BCFTOOLS, "query", *inc, "-f", fmt, bcf], stdout=subprocess.PIPE, text=True)
    for line in p.stdout:
        pos, ref, alt, qual, ad, dp = line.rstrip("\n").split("\t")
        if "." in ad.split(",")[0]:
            continue
        ad = [int(x) for x in ad.split(",")]
        yield int(pos), ad[0], ad[1:], int(dp) if dp != "." else sum(ad), float(qual)
    p.wait()


def load(calls):
    rows, tri = [], 0
    for c in AUTOS:
        f = f"{calls}/{c}.bcf"
        if not os.path.exists(f):
            continue
        for pos, r, alts, dp, q in query(f):
            if q < 30:
                continue
            rows.append((r, alts[0], sum(alts[1:]), dp, len(alts), sorted(alts, reverse=True)[1] if len(alts) > 1 else 0))
    a = np.array(rows, dtype=np.int64)
    return dict(ref=a[:, 0], alt1=a[:, 1], alt_other=a[:, 2], dp=a[:, 3], nalt=a[:, 4], alt2=a[:, 5])


def sexchrom(calls, dp_lo, dp_hi, median_auto):
    out = {}
    for c, start in (("chrX", X_PAR_END), ("chrY", 0)):
        f = f"{calls}/{c}.bcf"
        if not os.path.exists(f):
            continue
        n = het = 0; afs = []; dps = []
        for pos, r, alts, dp, q in query(f):
            if pos < start or q < 30:
                continue
            tot = r + sum(alts)
            dps.append(tot)
            if tot < 6:
                continue
            af = alts[0] / tot
            n += 1
            if 0.15 <= af <= 0.85 and r >= 3 and alts[0] >= 3:
                het += 1; afs.append(af)
        out[c] = dict(variant_sites=n, het_sites=het, het_fraction=het / n if n else None,
                      median_depth_at_variants=float(np.median(dps)) if dps else None,
                      het_af_hist=np.histogram(afs, bins=20, range=(0, 1))[0].tolist())
    if "chrX" in out and out["chrX"]["median_depth_at_variants"]:
        out["x_to_auto_depth"] = out["chrX"]["median_depth_at_variants"] / median_auto
    return out


def bb_logpmf(k, n, p, rho):
    """Beta-binomial log pmf with mean p and overdispersion rho (vectorised over sites x components)."""
    if rho <= 0:
        return gammaln(n + 1) - gammaln(k + 1) - gammaln(n - k + 1) + k * np.log(p) + (n - k) * np.log1p(-p)
    s = (1 - rho) / rho
    a, b = p * s, (1 - p) * s
    return gammaln(n + 1) - gammaln(k + 1) - gammaln(n - k + 1) + betaln(k + a, n - k + b) - betaln(a, b)


EPS = 0.01
PAIRS = [(g1, g2) for g1 in range(3) for g2 in range(3) if (g1, g2) != (0, 0)]


def fit(k, n, f, rho, iters=60):
    """EM over genotype-pair weights at fixed f, rho. Components: error (p=EPS) + 8 genotype pairs."""
    ps = [EPS] + [min(max((f * g1 + (1 - f) * g2) / 2, EPS), 1 - EPS) for g1, g2 in PAIRS]
    # collapse identical p values (e.g. f=0.5 makes (1,0) and (0,1) the same component)
    ps = np.unique(np.round(ps, 6))
    L = bb_logpmf(k[:, None], n[:, None], ps[None, :], rho)
    w = np.full(len(ps), 1 / len(ps))
    for _ in range(iters):
        lp = L + np.log(w)[None, :]
        tot = logsumexp(lp, axis=1)
        w = np.exp(lp - tot[:, None]).mean(0) + 1e-12
        w /= w.sum()
    return float(logsumexp(L + np.log(w)[None, :], axis=1).sum()), dict(zip(np.round(ps, 4).tolist(), np.round(w, 4).tolist()))


def single_genome(k, n, rho, iters=60):
    ps = np.array([EPS, 0.5, 1 - EPS])
    L = bb_logpmf(k[:, None], n[:, None], ps[None, :], rho)
    w = np.full(3, 1 / 3)
    for _ in range(iters):
        lp = L + np.log(w)[None, :]
        tot = logsumexp(lp, axis=1)
        w = np.exp(lp - tot[:, None]).mean(0) + 1e-12
        w /= w.sum()
    return float(logsumexp(L + np.log(w)[None, :], axis=1).sum())


def analyse(name, d, outdir, rng):
    calls = f"{d}/calls"
    x = load(calls)
    med = float(np.median(x["dp"]))
    lo, hi = 0.5 * med, 1.6 * med
    ok = (x["dp"] >= lo) & (x["dp"] <= hi) & (x["dp"] >= 10)
    n = (x["ref"] + x["alt1"] + x["alt_other"])[ok]
    k = x["alt1"][ok]
    af = k / n
    hist = np.histogram(af, bins=50, range=(0, 1))[0]
    offhet = float(((af >= 0.10) & (af <= 0.35) | (af >= 0.65) & (af <= 0.90)).mean())
    het_core = float(((af > 0.35) & (af < 0.65)).mean())
    tri = (x["nalt"] >= 2) & (x["alt2"] >= 3) & (x["alt2"] >= 0.10 * x["dp"]) & (x["alt1"] >= 3) & ok
    # likelihood on a random subsample (speed). Overdispersion is refitted at every f: fixing it under the
    # single-genome model lets rho absorb the chimera's extra peaks and biases f (seen in simulation).
    idx = rng.choice(len(k), size=min(200_000, len(k)), replace=False)
    ks, ns = k[idx], n[idx]
    rhos = [0.0, 0.002, 0.005, 0.01, 0.02, 0.04]
    ll0 = {r: single_genome(ks, ns, r) for r in rhos}
    rho = max(ll0, key=ll0.get)
    prof = []
    for f in np.round(np.arange(0.02, 0.501, 0.02), 3):
        ll, w, r = max((fit(ks, ns, f, r) + (r,) for r in rhos), key=lambda t: t[0])
        prof.append((float(f), ll, w, r))
    best = max(prof, key=lambda t: t[1])
    res = dict(
        sample=name, median_depth=med, depth_window=[lo, hi], snvs_used=int(ok.sum()),
        af_hist_50bins=hist.tolist(), offhet_fraction=offhet, het_core_fraction=het_core,
        triallelic_sites=int(tri.sum()), triallelic_per_10k_snvs=float(tri.sum() / ok.sum() * 1e4),
        overdispersion_rho_single=rho, loglik_single_genome=ll0[rho],
        mixture_profile=[(f, ll) for f, ll, _, _ in prof],
        best_f=best[0], best_f_weights=best[2], best_f_rho=best[3], llr_best_vs_single=best[1] - ll0[rho],
        sex_chromosomes=sexchrom(calls, lo, hi, med),
    )
    json.dump(res, open(f"{outdir}/{name}.chimera.json", "w"), indent=1)
    return res, af


def main():
    outdir = sys.argv[1]
    os.makedirs(outdir, exist_ok=True)
    rng = np.random.default_rng(1)
    results = {}
    for arg in sys.argv[2:]:
        name, d = arg.split("=", 1)
        results[name] = analyse(name, d, outdir, rng)
        r = results[name][0]
        print(f"{name}: depth {r['median_depth']:.1f}, {r['snvs_used']} SNVs, off-het {r['offhet_fraction']:.3f}, "
              f"tri-allelic {r['triallelic_sites']} ({r['triallelic_per_10k_snvs']:.2f}/10k), "
              f"best f {r['best_f']} LLR {r['llr_best_vs_single']:.1f}, rho {r['overdispersion_rho_single']}/{r['best_f_rho']}", flush=True)
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.5))
    for name, (r, af) in results.items():
        ax[0].hist(af, bins=100, range=(0, 1), histtype="step", density=True, label=f"{name} ({r['median_depth']:.0f}x)")
        prof = np.array(r["mixture_profile"])
        ax[1].plot(prof[:, 0], prof[:, 1] - r["loglik_single_genome"], marker="o", ms=3, label=name)
    ax[0].set_xlabel("ALT read fraction (autosomal SNVs, depth-filtered)"); ax[0].set_ylabel("density"); ax[0].legend()
    ax[1].axhline(0, color="grey", lw=0.8)
    ax[1].set_xlabel("minor cell-line fraction f"); ax[1].set_ylabel("log-likelihood vs single genome"); ax[1].legend()
    fig.tight_layout(); fig.savefig(f"{outdir}/chimera_allele_balance.png", dpi=150)


if __name__ == "__main__":
    main()
