#!/usr/bin/env python3
"""Swab composition with a DOG blood reference (GSE252908 whole-blood WGBS, 19 dogs) instead of wolf blood.

Markers = human Loyfer-atlas CpGs (markers.tsv: epi / mye / lym) whose blood side is conserved in dogs:
|dog blood WGBS mean - human whole blood (0.7 mye + 0.3 lym)| <= TOL. Then, per TBS sample:
  (a) NNLS on human epi / mye / lym profiles (as before),
  (b) a two-component estimate that uses DOG blood directly: epi = median over markers of
      (m - dog_blood) / (human_epi - dog_blood), restricted to markers with |human_epi - dog_blood| >= 0.4.
Checks: wolf blood TBS (should be ~0 epithelial) and the dog blood WGBS samples themselves (leave-one-out).

Usage: deconv_dogblood.py MARKERS.tsv DOGBLOOD_PANEL.tsv TBS_DIR OUT.tsv
"""
import sys
import numpy as np
import pandas as pd
from scipy.optimize import nnls


def main():
    mk_p, db_p, T, out = sys.argv[1:5]
    M = pd.read_csv(mk_p, sep="\t", index_col=0)
    DB = pd.read_csv(db_p, sep="\t", index_col=0)
    meth = pd.read_csv(f"{T}/meth.tsv.gz", sep="\t", index_col=0); cov = pd.read_csv(f"{T}/cov.tsv.gz", sep="\t", index_col=0)
    meth = meth.where(cov >= 10)
    sheet = pd.read_csv(f"{T}/sample_sheet.tsv", sep="\t").set_index("sample")["cohort"].reindex(meth.columns)
    wolves = [s for s in meth.columns if (s.startswith("DogWolf") and s[-1] in "MF") or (sheet[s] == "dante" and s != "DanteAge")]
    emb = [s for s in meth.columns if sheet[s] == "embark"]
    dw = [s for s in meth.columns if sheet[s] == "dogwolf" and s not in wolves and not s.endswith("UG12")]
    k = M.index.intersection(DB.index).intersection(meth.index)
    M, DB = M.loc[k], DB.loc[k]
    dbm = DB.mean(axis=1); hb = 0.7 * M["mye"] + 0.3 * M["lym"]
    print(f"human markers with dog-blood WGBS values: {len(k)}; r(dog blood, human blood) = {np.corrcoef(dbm, hb)[0,1]:.3f}")
    res = {}
    for tol in (0.1, 0.05):
        sel = k[((dbm - hb).abs() <= tol).values]
        X = M.loc[sel, ["epi", "mye", "lym"]].values
        def nn(y):
            g = ~np.isnan(y)
            if g.sum() < 10: return np.nan
            w, _ = nnls(X[g], y[g]); return w[0] / w.sum() if w.sum() else np.nan
        # two-component with dog blood directly
        span = M.loc[sel, "epi"] - dbm[sel]; use = sel[(span.abs() >= 0.4).values]
        def two(y, blood_ref):
            yy = pd.Series(y, index=sel).loc[use]; r = (yy - blood_ref.loc[use]) / (M.loc[use, "epi"] - blood_ref.loc[use])
            return float(np.nanmedian(r.clip(-0.5, 1.5)))
        est = {s: (nn(meth.loc[sel, s].values), two(meth.loc[sel, s].values, dbm[sel])) for s in meth.columns}
        E = pd.DataFrame(est, index=["epi_nnls", "epi_two"]).T
        # leave-one-out on the dog blood WGBS samples
        loo = []
        for s in DB.columns:
            ref = DB.drop(columns=s).loc[sel].mean(axis=1)
            loo.append((nn(DB.loc[sel, s].values), two(DB.loc[sel, s].values, ref)))
        loo = np.array(loo)
        q = lambda ss, c: np.round(E.loc[ss, c].quantile([.05, .5, .95]).values, 3)
        print(f"\nTOL {tol}: {len(sel)} conserved markers, {len(use)} with |human epi - dog blood| >= 0.4")
        for c, j in (("epi_nnls", 0), ("epi_two", 1)):
            print(f"  {c}: dog blood WGBS (LOO) median {np.nanmedian(loo[:, j]):.3f} [{np.nanmin(loo[:, j]):.3f}, {np.nanmax(loo[:, j]):.3f}] | "
                  f"wolf blood TBS {q(wolves, c)} | Embark swabs {q(emb, c)} | 2022 swab dogs {q(dw, c)} | Dante {E.loc['DanteAge', c]:.3f}")
        res[tol] = E
    res[0.1].to_csv(out, sep="\t")


if __name__ == "__main__":
    main()
