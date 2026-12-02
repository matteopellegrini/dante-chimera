#!/usr/bin/env python3
"""Dante's targeted bisulfite library (DanteAge, same buccal swab as the WGS): two chimerism readouts.

1. XX cell fraction from X-inactivation methylation. At X CpG islands subject to X inactivation, an XX cell
   carries one methylated (inactive) and one unmethylated X; an XY cell one unmethylated X. With XX cell
   fraction q, the methylated share of X copies is q / (1 + q). Calibrated on the cohort: r = (m - male) /
   (female - male) = 2q / (1 + q), so q = r / (2 - r). Sex-informative sites are those that split the swab dogs
   into two clusters; the cluster assignment is checked against the wolves of known sex (Rubbi 2022 metadata).

2. Leukocyte content of the swab. Blood (wolves, ~100% leukocytes) vs buccal swabs. Marker CpGs = sites where
   blood is near 0 and swabs vary up to high methylation (or the reverse). Since swab methylation is
   w * blood + (1 - w) * epithelium and epithelium is at most 1 (at least 0), each marker bounds w from above:
   blood-low markers give w <= 1 - m, blood-high markers give w <= m. Reported as an upper bound, plus a point
   estimate that takes the most epithelial cohort swab as 0% leukocytes (a lower bound on w).

Usage: bisulfite_chimera.py MATRIX_DIR WOLVES_META.tsv OUT.json
MATRIX_DIR holds meth.tsv.gz, cov.tsv.gz (rows = CpG 'chr:pos' key, columns = samples), sample_sheet.tsv.
"""
import json, sys
import numpy as np
import pandas as pd

X_PAR_END = 6_590_000
MINCOV = 10


def main():
    d, wolves_meta, out = sys.argv[1], sys.argv[2], sys.argv[3]
    meth = pd.read_csv(f"{d}/meth.tsv.gz", sep="\t", index_col=0)
    cov = pd.read_csv(f"{d}/cov.tsv.gz", sep="\t", index_col=0)
    sheet = pd.read_csv(f"{d}/sample_sheet.tsv", sep="\t").set_index("sample")
    wm = pd.read_csv(wolves_meta, sep="\t").set_index("sample")
    meth = meth.where(cov >= MINCOV)
    chrom = meth.index.str.split(":").str[0]
    pos = meth.index.str.split(":").str[1].str.split("-").str[0].astype(int)

    cohort = sheet["cohort"].reindex(meth.columns)
    blood = [s for s in meth.columns if s in wm.index and wm.loc[s, "tissue"] == "blood"]
    # The other 12 TBS libraries sequenced with DanteAge (cohort "dante") are wolf whole blood (Matteo, 2026-11-19):
    # same batch and prep as Dante, so they remove the batch confound from the blood reference. Sex unknown, so
    # they join the leukocyte reference only, not the X calibration.
    blood_new = [s for s in meth.columns if cohort.get(s) == "dante" and s != "DanteAge"]
    swab = [s for s in meth.columns if cohort.get(s) == "embark" or (cohort.get(s) == "dogwolf" and s not in blood)]
    res = {"n_swab_dogs": len(swab), "n_blood_wolves": len(blood)}

    # ---- 1. XX fraction from X-inactivation methylation
    X = meth[(chrom == "chrX") & (pos > X_PAR_END)]
    Xs = X[swab]
    ok = Xs.notna().mean(1) >= 0.8
    Xs = Xs[ok]
    # Seed the sex-informative sites from the wolves of known sex (blood), classify the swab dogs on them, then
    # re-select the sites within swabs (Dante's tissue) so the calibration is tissue-matched.
    wf = [s for s in blood if wm.loc[s, "sex"] == "F"]; wmale = [s for s in blood if wm.loc[s, "sex"] == "M"]
    Xw = X.loc[Xs.index]
    seed = Xw.index[((Xw[wf].mean(axis=1) - Xw[wmale].mean(axis=1)) >= 0.25) & (Xw[wmale].mean(axis=1) <= 0.15)
                    & (Xw[wf].notna().sum(axis=1) >= 3) & (Xw[wmale].notna().sum(axis=1) >= 3)]
    score0 = Xs.loc[seed].mean()
    hi = score0 > (score0.min() + score0.max()) / 2
    for _ in range(50):                       # 2-means on the 1-D score
        c1, c0 = score0[hi].mean(), score0[~hi].mean()
        new = (score0 - c0).abs() > (score0 - c1).abs()
        if (new == hi).all():
            break
        hi = new
    fem, mal = list(score0.index[hi]), list(score0.index[~hi])
    diff = Xs[fem].mean(axis=1) - Xs[mal].mean(axis=1)
    inf = diff[(diff >= 0.2) & (Xs[mal].mean(axis=1) <= 0.15)].index   # X-inactivation CGIs: ~0 in males
    res["x_seed_sites_from_wolves"] = int(len(seed))
    m_f = Xs.loc[inf, fem].mean().mean(); m_m = Xs.loc[inf, mal].mean().mean()
    sc = meth.loc[inf].mean()                 # every sample, same site set
    r = (sc - m_m) / (m_f - m_m)
    q = r / (2 - r)
    # site bootstrap for Dante
    rng = np.random.default_rng(1)
    dv = meth.loc[inf, "DanteAge"].dropna()
    boots = []
    for _ in range(2000):
        idx = rng.choice(len(inf), len(inf))
        s = list(inf[idx])
        mf = Xs.loc[s, fem].mean().mean(); mm = Xs.loc[s, mal].mean().mean()
        rr = (meth.loc[s, "DanteAge"].mean() - mm) / (mf - mm)
        boots.append(rr / (2 - rr))
    wolf_check = {s: dict(sex=wm.loc[s, "sex"], r=round(float(r[s]), 3)) for s in blood}
    res["x_inactivation"] = dict(
        sites_used=int(len(inf)), dante_sites_covered=int(len(dv)), female_mean=float(m_f), male_mean=float(m_m),
        n_female_swabs=len(fem), n_male_swabs=len(mal),
        dante_mean_meth=float(sc["DanteAge"]), dante_r=float(r["DanteAge"]),
        dante_xx_cell_fraction=float(q["DanteAge"]),
        dante_xx_ci95=[float(np.nanpercentile(boots, 2.5)), float(np.nanpercentile(boots, 97.5))],
        swab_r_female=[float(np.nanpercentile(r[fem], p)) for p in (5, 50, 95)],
        swab_r_male=[float(np.nanpercentile(r[mal], p)) for p in (5, 50, 95)],
        wolves_known_sex=wolf_check)

    # ---- 2. leukocyte content
    A = meth[(chrom != "chrX") & (chrom != "chrY")]
    bl = blood + blood_new
    b = A[bl].mean(axis=1); bsd = A[bl].std(axis=1)
    # a blood marker must hold in both wolf batches, which also screens out batch artefacts
    agree = ((A[blood].mean(axis=1) - A[blood_new].mean(axis=1)).abs() <= 0.1)
    sw = A[swab]
    okA = agree & (A[blood].notna().sum(axis=1) >= 5) & (A[blood_new].notna().sum(axis=1) >= 8) & (sw.notna().mean(1) >= 0.8) & A["DanteAge"].notna()
    lo = okA & (b <= 0.05) & (bsd <= 0.05) & (sw.quantile(0.95, axis=1) >= 0.7)    # blood unmethylated
    hi_ = okA & (b >= 0.95) & (bsd <= 0.05) & (sw.quantile(0.05, axis=1) <= 0.3)   # blood methylated
    # per-sample upper bound on leukocyte fraction from each marker family (median over markers)
    ub_lo = (1 - A[lo]).median(); ub_hi = A[hi_].median()
    # point estimate: scale each marker between blood and the most epithelial swab value
    epi_lo = sw[lo].quantile(0.98, axis=1); epi_hi = sw[hi_].quantile(0.02, axis=1)
    w_lo = ((epi_lo.values[:, None] - A[lo].values) / (epi_lo - b[lo]).values[:, None])
    w_hi = ((A[hi_].values - epi_hi.values[:, None]) / (b[hi_] - epi_hi).values[:, None])
    w = pd.Series(np.nanmedian(np.vstack([w_lo, w_hi]), axis=0), index=A.columns).clip(0, 1)
    res["leukocyte"] = dict(
        markers_blood_low=int(lo.sum()), markers_blood_high=int(hi_.sum()),
        dante_upper_bound_from_blood_low=float(ub_lo["DanteAge"]),
        dante_upper_bound_from_blood_high=float(ub_hi["DanteAge"]),
        dante_point_estimate=float(w["DanteAge"]),
        swab_point_estimate_pct=[float(np.nanpercentile(w[swab], p)) for p in (5, 25, 50, 75, 95)],
        blood_wolves_point_estimate=[round(float(w[s]), 3) for s in bl], n_blood_ref=len(bl),
        new_wolves_upper_bound_blood_low=[round(float(ub_lo[s]), 3) for s in blood_new],
        dante_rank_among_swabs=float((w[swab] < w["DanteAge"]).mean()))
    res["per_sample"] = pd.DataFrame(dict(cohort=cohort, x_r=r, xx_fraction=q, leuk=w, leuk_ub_lo=ub_lo,
                                          leuk_ub_hi=ub_hi)).round(4).reset_index().to_dict("records")
    json.dump(res, open(out, "w"), indent=1, default=str)
    print(json.dumps({k: v for k, v in res.items() if k != "per_sample"}, indent=1, default=str))


if __name__ == "__main__":
    main()
