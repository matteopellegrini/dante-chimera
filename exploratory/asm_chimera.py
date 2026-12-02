#!/usr/bin/env python3
"""Allele-linked methylation test: blood-only chimerism vs embryo fusion (Matteo's idea, 2026-11-19).

Under blood-only chimerism the XX line exists only as leukocytes, so bisulfite reads carrying an allele private
to the XX line come only from blood cells; reads carrying an XY-private allele come from XY epithelium + XY blood.
At CpGs that differ between blood and buccal swab, private-allele reads should then shift toward blood (XX line)
or away from it (XY line) relative to the other allele at the same SNP. Under fusion both lines carry the same
tissue mix, so there is no systematic shift. SNPs heterozygous in both lines are the null (ordinary cis ASM).

Per SNP: reads split by allele (transversion SNPs only, so conversion cannot fake an allele); per read,
methylation at panel CpGs from the read base (Watson reads: C = methylated at the C; Crick reads: G = methylated
at the G); blood-likeness of an allele group = mean over informative CpGs of sign(d) * (m - swab mean), where
d = wolf-blood mean - swab-dog mean and |d| >= DMIN. Statistic = alt-group minus ref-group blood-likeness.
WGS ALT fraction assigns the private allele to a line: < 0.25 XX line (~40% of cells), >= 0.25 XY line.

Usage: asm_chimera.py TBS_BAM WGS_SNPS.tsv TBS_DIR WOLVES_META OUT.tsv
WGS_SNPS.tsv: CHROM POS REF ALT AD (from the Dante-full bcftools calls).
"""
import sys
import numpy as np
import pandas as pd
import pysam

import os
DMIN, MINREADS, MAXDIST = float(os.environ.get("DMIN", 0.2)), 4, 150


def main():
    bam_p, snps_p, tbs, wolves_meta, out = sys.argv[1:6]
    meth = pd.read_csv(f"{tbs}/meth.tsv.gz", sep="\t", index_col=0)
    cov = pd.read_csv(f"{tbs}/cov.tsv.gz", sep="\t", index_col=0)
    meth = meth.where(cov >= 10)
    sheet = pd.read_csv(f"{tbs}/sample_sheet.tsv", sep="\t").set_index("sample")["cohort"].reindex(meth.columns)
    wm = pd.read_csv(wolves_meta, sep="\t").set_index("sample")
    blood = [s for s in meth.columns if s in wm.index] + [s for s in meth.columns if sheet[s] == "dante" and s != "DanteAge"]
    swab = [s for s in meth.columns if sheet[s] in ("embark", "dogwolf") and s not in blood]
    sw_mean = meth[swab].mean(axis=1); d = meth[blood].mean(axis=1) - sw_mean
    inf = d[d.abs() >= DMIN]
    cpg = {}                                   # (chrom, 1-based C) -> (swab mean, sign)
    for k in inf.index:
        c, p = k.split(":"); cpg[(c, int(p))] = (sw_mean[k], np.sign(inf[k]))
    by_chrom = {}
    for (c, p) in cpg:
        by_chrom.setdefault(c, []).append(p)
    for c in by_chrom:
        by_chrom[c] = np.array(sorted(by_chrom[c]))

    tv = {frozenset("AC"), frozenset("AT"), frozenset("GC"), frozenset("GT")}
    snps = pd.read_csv(snps_p, sep="\t", header=None, names=["chrom", "pos", "ref", "alt", "ad"])
    ad = snps["ad"].str.split(",", expand=True).astype(int)
    snps["n"] = ad[0] + ad[1]; snps["af"] = ad[1] / snps["n"]
    snps = snps[(snps["n"] >= 20) & snps.apply(lambda r: frozenset(r["ref"] + r["alt"]) in tv, axis=1)]
    snps["cls"] = np.select([snps["af"] < 0.10, snps["af"] < 0.25, snps["af"] <= 0.38, snps["af"] <= 0.62],
                            ["low", "private_XX", "private_XY", "het_both"], "other")
    snps = snps[snps["cls"].isin(["private_XX", "private_XY", "het_both"])]

    bam = pysam.AlignmentFile(bam_p)
    rows = []
    for r in snps.itertuples():
        near = by_chrom.get(r.chrom)
        if near is None:
            continue
        lo, hi = np.searchsorted(near, r.pos - MAXDIST), np.searchsorted(near, r.pos + MAXDIST)
        if hi <= lo:
            continue
        score = {"ref": [], "alt": []}
        for rd in bam.fetch(r.chrom, r.pos - 1, r.pos):
            if rd.is_duplicate or rd.is_secondary or rd.is_supplementary or rd.mapping_quality < 20:
                continue
            ys = rd.get_tag("YS") if rd.has_tag("YS") else "W"
            pairs = {rp: qp for qp, rp in rd.get_aligned_pairs(matches_only=True)}
            q = rd.query_sequence
            if (r.pos - 1) not in pairs:
                continue
            b = q[pairs[r.pos - 1]]
            allele = "ref" if b == r.ref else "alt" if b == r.alt else None
            if allele is None:
                continue
            vals = []
            for p in near[lo:hi]:
                mean, sgn = cpg[(r.chrom, int(p))]
                if ys.startswith("W"):
                    qp = pairs.get(p - 1); call = {"C": 1, "T": 0}.get(q[qp]) if qp is not None else None
                else:
                    qp = pairs.get(p); call = {"G": 1, "A": 0}.get(q[qp]) if qp is not None else None
                if call is not None:
                    vals.append(sgn * (call - mean))
            if vals:
                score[allele].append(np.mean(vals))
        if len(score["ref"]) >= MINREADS and len(score["alt"]) >= MINREADS:
            rows.append(dict(chrom=r.chrom, pos=r.pos, cls=r.cls, wgs_af=round(r.af, 3), n_ref=len(score["ref"]),
                             n_alt=len(score["alt"]), blood_ref=np.mean(score["ref"]), blood_alt=np.mean(score["alt"]),
                             diff=np.mean(score["alt"]) - np.mean(score["ref"])))
    R = pd.DataFrame(rows); R.to_csv(out, sep="\t", index=False)
    from scipy import stats
    print(f"informative CpGs (|wolf blood - swab| >= {DMIN}): {len(cpg)}")
    for cls, g in R.groupby("cls"):
        t = stats.wilcoxon(g["diff"]) if len(g) >= 5 else None
        print(f"{cls:11s} SNPs={len(g):4d}  mean diff (alt-ref blood-likeness) = {g['diff'].mean():+.4f}  "
              f"median {g['diff'].median():+.4f}  SD {g['diff'].std():.4f}  Wilcoxon p = {t.pvalue if t else float('nan'):.3g}")
    null = R.loc[R["cls"] == "het_both", "diff"]
    for cls in ("private_XX", "private_XY"):
        g = R.loc[R["cls"] == cls, "diff"]
        if len(g) >= 5 and len(null) >= 5:
            print(f"{cls} vs het_both null: Mann-Whitney p = {stats.mannwhitneyu(g, null).pvalue:.3g}")


if __name__ == "__main__":
    main()
