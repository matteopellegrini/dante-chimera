#!/usr/bin/env python3
"""Full sibs vs half sibs from where the chimera signal disappears along the genome.

Where the two lines are IBD2 (identical by descent on both chromosomes) their genotypes are identical, so the
pooled sample looks like one genome there: allele fractions collapse back to 0.5 / 1. Full sibs are IBD2 over
~25% of the genome, in long blocks (tens of Mb in dogs); half sibs (two sires) have essentially no IBD2, only
IBD1 (one shared haplotype), where the second, unshared haplotypes still show the mixture. So:
  full sibs  -> ~1/4 of windows look single-genome, clustered in runs
  half sibs  -> few such windows (only where both lines happen to be IBD2 through inbreeding / shared ROH)
Per window: fraction of depth-filtered SNVs with ALT fraction in 0.10-0.35 or 0.65-0.90 ("off-het").
Single-genome threshold taken from a non-chimera control's window distribution.

Usage: chimera_ibd2_windows.py OUTPREFIX WINDOW_BP DANTE_CALLS_DIR CONTROL_CALLS_DIR
"""
import json, os, subprocess, sys
import numpy as np

BCF = os.environ.get("BCFTOOLS", "bcftools")
AUTOS = [f"chr{i}" for i in range(1, 39)]


def windows(calls, wbp, target_med=None):
    """target_med: binomially thin read counts to this median depth (depth-match the control)."""
    rows = []
    for c in AUTOS:
        out = subprocess.run([BCF, "query", "-i", 'TYPE="snp" && QUAL>=30', "-f", "%POS\t[%AD]\n", f"{calls}/{c}.bcf"],
                             capture_output=True, text=True).stdout.split("\n")
        pos, r, a = [], [], []
        for line in out:
            if not line:
                continue
            p, ad = line.split("\t")
            ad = ad.split(",")
            if ad[0] == ".":
                continue
            pos.append(int(p)); r.append(int(ad[0])); a.append(int(ad[1]))
        pos, r, a = np.array(pos), np.array(r), np.array(a)
        rows.append((c, pos, r, a))
    alln = np.concatenate([x[2] + x[3] for x in rows])
    med = np.median(alln)
    if target_med and target_med < med:
        rng = np.random.default_rng(2)
        keep = target_med / med
        rows = [(c, pos, rng.binomial(r, keep), rng.binomial(a, keep)) for c, pos, r, a in rows]
        med = np.median(np.concatenate([x[2] + x[3] for x in rows]))
    res = []
    for c, pos, r, a in rows:
        n = r + a
        ok = (n >= max(10, 0.5 * med)) & (n <= 1.6 * med)
        af = a[ok] / n[ok]; ps = pos[ok]
        for w0 in range(0, int(ps.max()) + 1 if len(ps) else 0, wbp):
            m = (ps >= w0) & (ps < w0 + wbp)
            if m.sum() < 200:
                continue
            x = af[m]
            off = ((x >= 0.10) & (x <= 0.35) | (x >= 0.65) & (x <= 0.90)).mean()
            res.append((c, w0, int(m.sum()), float(off)))
    return res, float(med)


def main():
    pre, wbp, dante, ctl = sys.argv[1], int(sys.argv[2]), sys.argv[3], sys.argv[4]
    d, dmed = windows(dante, wbp)
    c, cmed = windows(ctl, wbp, target_med=dmed)
    coff = np.array([x[3] for x in c]); doff = np.array([x[3] for x in d])
    thr = float(np.quantile(coff, 0.99))       # a window below this looks like a single genome
    single = doff <= thr
    # runs of consecutive single-genome windows per chromosome
    runs, cur, prev = [], 0, None
    for (ch, w0, _, _), s in zip(d, single):
        if ch != prev and cur:
            runs.append(cur); cur = 0
        prev = ch
        if s:
            cur += 1
        elif cur:
            runs.append(cur); cur = 0
    if cur:
        runs.append(cur)
    summ = dict(window_bp=wbp, dante_median_depth=dmed, control_median_depth=cmed, windows=len(d),
                control_offhet_q50=float(np.median(coff)), control_offhet_q99=thr,
                dante_offhet_q05_q50_q95=[float(np.quantile(doff, q)) for q in (0.05, 0.5, 0.95)],
                single_genome_windows=int(single.sum()), single_genome_fraction=float(single.mean()),
                longest_single_run_windows=int(max(runs) if runs else 0),
                runs_ge_3_windows=int(sum(r >= 3 for r in runs)),
                expectation="full sibs ~0.25 of windows in long runs; half sibs ~0 (inbreeding can add some)")
    json.dump(summ, open(pre + ".json", "w"), indent=1)
    with open(pre + ".tsv", "w") as fh:
        fh.write("chrom\tstart\tsnvs\toffhet\tsingle_genome\n")
        for (ch, w0, nn, off), s in zip(d, single):
            fh.write(f"{ch}\t{w0}\t{nn}\t{off:.4f}\t{int(s)}\n")
    print(json.dumps(summ, indent=1))
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(14, 3.6))
    x = np.arange(len(d))
    ax.scatter(x, doff, s=4, c=np.where(single, "tab:red", "tab:blue"))
    ax.axhline(thr, color="grey", lw=0.8, ls="--", label="control 99th pct")
    ax.axhline(float(np.median(coff)), color="grey", lw=0.8, label="control median")
    edges = [i for i in range(1, len(d)) if d[i][0] != d[i - 1][0]]
    for e in edges:
        ax.axvline(e, color="#ddd", lw=0.5, zorder=0)
    ax.set_xlabel(f"autosomal {wbp // 1_000_000} Mb windows (chr1 → chr38)"); ax.set_ylabel("off-het SNV fraction")
    ax.set_title("Dante: windows where the mixture signal vanishes (red) would mark IBD2 between the two lines")
    ax.legend(loc="upper right", fontsize=8); fig.tight_layout(); fig.savefig(pre + ".png", dpi=150)


if __name__ == "__main__":
    main()
