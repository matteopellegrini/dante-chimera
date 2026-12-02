#!/usr/bin/env python3
"""Can the dog targeted bisulfite panel be deconvolved with the human Loyfer 2023 WGBS atlas (as in Protti 2023)?

1. Lift every panel CpG canFam4 -> hg38 with the UCSC chain (a small chain walker, no liftOver binary).
2. Keep those landing on a human CpG (C at the mapped base or the base before).
3. Read human reference methylation at those CpGs: tongue epithelium (GEO .hg38.beta, wgbstools layout: uint8
   [meth, cov] per hg38 CpG in chr1..22,X,Y,M order) and blood cell types (lab copy of the atlas as bedgraph).
   The beta indexing is checked against the same monocyte sample's bedgraph.
4. Count marker CpGs: |epithelium - myeloid| or |epithelium - lymphoid| >= 0.5 with tight replicates.
5. If there are enough markers, NNLS deconvolution of every panel sample into epithelial / myeloid / lymphoid,
   reported for the blood wolves (should be ~100% blood), the swab dogs and DanteAge.

Usage: deconv_overlap.py WORKDIR TBS_DIR ATLAS_BEDGRAPH_DIR HG38_FASTA OUT_JSON
"""
import bisect, glob, gzip, json, os, re, sys
from collections import defaultdict
import numpy as np
import pandas as pd
from scipy.optimize import nnls


def load_chain(path):
    """target(canFam4) blocks per chrom: sorted lists of (tstart, tend, qchrom, qstart, qstrand, qsize, score)."""
    blocks = defaultdict(list)
    with gzip.open(path, "rt") as fh:
        for line in fh:
            if line.startswith("chain"):
                f = line.split()
                score, tname, tstart = float(f[1]), f[2], int(f[5])
                qname, qsize, qstrand, qstart = f[7], int(f[8]), f[9], int(f[10])
                t, q = tstart, qstart
                continue
            f = line.split()
            if not f:
                continue
            size = int(f[0])
            blocks[tname].append((t, t + size, qname, q, qstrand, qsize, score))
            if len(f) == 3:
                t += size + int(f[1]); q += size + int(f[2])
    out = {}
    for c, bl in blocks.items():
        bl.sort()
        out[c] = (bl, [b[0] for b in bl])
    return out


def lift(chain, chrom, pos0):
    """0-based canFam4 position -> (hg38 chrom, 0-based pos, strand) via the best-scoring covering block."""
    if chrom not in chain:
        return None
    bl, starts = chain[chrom]
    i = bisect.bisect_right(starts, pos0) - 1
    best = None
    # blocks from different chains can overlap; scan back a little for the highest-scoring cover
    for j in range(max(0, i - 50), i + 1):
        t0, t1, qn, q0, strand, qsize, score = bl[j]
        if t0 <= pos0 < t1 and (best is None or score > best[3]):
            qp = q0 + (pos0 - t0)
            if strand == "-":
                qp = qsize - 1 - qp
            best = (qn, qp, strand, score)
    return best[:3] if best else None


def hg38_seqs(fasta):
    """1-based C positions of every CpG per chrom, plus the global wgbstools index offset of each chrom."""
    order = [f"chr{i}" for i in range(1, 23)] + ["chrX", "chrY", "chrM"]
    seqs, cur, buf = {}, None, []
    op = gzip.open if fasta.endswith(".gz") else open
    with op(fasta, "rt") as fh:
        for line in fh:
            if line.startswith(">"):
                if cur in order:
                    seqs[cur] = "".join(buf).upper()
                cur, buf = line[1:].split()[0], []
            elif cur in order:
                buf.append(line.strip())
    if cur in order:
        seqs[cur] = "".join(buf).upper()
    return seqs, order


def index_cpgs(seqs, order, wanted_chroms):
    pos, offset, n = {}, {}, 0
    for c in order:
        s = seqs.get(c, "")
        p = np.array([m.start() + 1 for m in re.finditer("(?=CG)", s)], dtype=np.int64)
        offset[c] = n; n += len(p)
        if c in wanted_chroms:
            pos[c] = p
    return pos, offset, n


def read_beta(path, idx):
    a = np.fromfile(path, dtype=np.uint8).reshape(-1, 2)[idx].astype(float)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(a[:, 1] >= 4, a[:, 0] / a[:, 1], np.nan), len(np.fromfile(path, dtype=np.uint8)) // 2


def read_bedgraph(path, keys):
    """bedgraph 'chrom start end beta' (start = 0-based C) -> beta at the wanted (chrom, 1-based pos) keys."""
    want = defaultdict(set)
    for c, p in keys:
        want[c].add(p - 1)
    out = {}
    for ch in pd.read_csv(path, sep="\t", header=None, names=["c", "s", "e", "b"], chunksize=2_000_000,
                          comment="t"):    # skips a 'track ...' header line if present
        ch["s"] = pd.to_numeric(ch["s"], errors="coerce"); ch["b"] = pd.to_numeric(ch["b"], errors="coerce")
        ch = ch.dropna(subset=["s"]); ch["s"] = ch["s"].astype(np.int64)
        for c, sub in ch.groupby("c"):
            if c in want:
                m = sub[sub["s"].isin(want[c])]
                for s, b in zip(m["s"], m["b"]):
                    out[(c, s + 1)] = b
    return np.array([out.get(k, np.nan) for k in keys], dtype=float)


def main():
    work, tbs, atlas, fasta, out = sys.argv[1:6]
    os.makedirs(work, exist_ok=True)
    res = {}
    meth = pd.read_csv(f"{tbs}/meth.tsv.gz", sep="\t", index_col=0)
    cov = pd.read_csv(f"{tbs}/cov.tsv.gz", sep="\t", index_col=0)
    meth = meth.where(cov >= 10)
    keys = [(k.split(":")[0], int(k.split(":")[1])) for k in meth.index]
    res["dog_panel_cpgs"] = len(keys)
    chain = load_chain(f"{work}/canFam4ToHg38.over.chain.gz")
    lifted = [lift(chain, c, p - 1) for c, p in keys]  # panel key = 1-based C
    res["lifted"] = int(sum(x is not None for x in lifted))
    chroms = {x[0] for x in lifted if x}
    seqs, order = hg38_seqs(fasta)
    n_beta = os.path.getsize(sorted(glob.glob(f"{work}/*Tongue*.hg38.beta"))[0]) // 2
    # wgbstools' hg38 CpG index: try the chromosome sets it may have used until the count matches the beta files
    for ordr in (order, order[:-1], order[:23] + ["chrY"], order[:23]):
        cpg, offset, n_total = index_cpgs(seqs, ordr, chroms)
        if n_total == n_beta:
            break
    res["hg38_cpgs_enumerated"] = n_total; res["beta_cpgs"] = n_beta; res["chrom_order_used"] = ordr[-2:]
    rows = []
    for k, x in zip(meth.index, lifted):
        if not x or x[0] not in cpg:
            continue
        qc, qp, strand = x
        p1 = qp + 1 if strand == "+" else qp      # a minus-strand C maps to the G; the CpG's C is one base left
        arr = cpg[qc]
        j = np.searchsorted(arr, p1)
        for jj in (j, j - 1):
            if 0 <= jj < len(arr) and abs(arr[jj] - p1) <= 1:
                rows.append((k, qc, int(arr[jj]), offset[qc] + jj)); break
    m = pd.DataFrame(rows, columns=["dog", "hchr", "hpos", "hidx"]).drop_duplicates("dog")
    res["on_human_cpg"] = len(m)

    betas = sorted(glob.glob(f"{work}/*Tongue*.hg38.beta"))
    epi = []
    for b in betas:
        v, n = read_beta(b, m["hidx"].values)
        assert n == n_total, f"{b}: {n} CpGs in beta vs {n_total} enumerated - index layout mismatch"
        epi.append(v)
    epi = np.vstack(epi)
    hk = list(zip(m["hchr"], m["hpos"]))
    mono_beta, _ = read_beta(f"{work}/mono.hg38.beta", m["hidx"].values)
    mono_bg = read_bedgraph(glob.glob(f"{atlas}/*Monocytes-Z000000TP*")[0], hk)
    ok = ~np.isnan(mono_beta) & ~np.isnan(mono_bg)
    res["beta_index_check_r"] = float(np.corrcoef(mono_beta[ok], mono_bg[ok])[0, 1]) if ok.sum() > 10 else None
    res["beta_index_check_n"] = int(ok.sum())

    def group(pattern):
        fs = sorted(glob.glob(f"{atlas}/*{pattern}*"))
        return np.vstack([read_bedgraph(f, hk) for f in fs]), [os.path.basename(f) for f in fs]
    mye, _ = group("Blood-Monocytes"); gra, _ = group("Blood-Granulocytes")
    mye = np.vstack([mye, gra])
    lym, lymf = group("Blood-T-CD")
    R = pd.DataFrame({"epi": np.nanmean(epi, 0), "mye": np.nanmean(mye, 0), "lym": np.nanmean(lym, 0),
                      "epi_sd": np.nanstd(epi, 0), "mye_sd": np.nanstd(mye, 0), "lym_sd": np.nanstd(lym, 0)},
                     index=m["dog"].values)
    covd = R[["epi", "mye", "lym"]].notna().all(1)
    res["with_human_reference"] = int(covd.sum())
    tight = (R[["epi_sd", "mye_sd", "lym_sd"]].max(1) <= 0.15)
    d_em, d_el = (R["epi"] - R["mye"]).abs(), (R["epi"] - R["lym"]).abs()
    mk = covd & tight & ((d_em >= 0.5) | (d_el >= 0.5))
    res["markers_epi_vs_blood_ge0.5"] = int(mk.sum())
    res["markers_epi_vs_both_ge0.5"] = int((covd & tight & (d_em >= 0.5) & (d_el >= 0.5)).sum())
    res["markers_mye_vs_lym_ge0.5"] = int((covd & tight & ((R["mye"] - R["lym"]).abs() >= 0.5)).sum())
    R[mk].to_csv(f"{work}/markers.tsv", sep="\t")

    if mk.sum() >= 20:
        X = R.loc[mk, ["epi", "mye", "lym"]].values
        est = {}
        for s in meth.columns:
            y = meth.loc[R.index[mk], s].values
            g = ~np.isnan(y)
            if g.sum() < 10:
                continue
            w, _ = nnls(X[g], y[g]); est[s] = w / w.sum() if w.sum() > 0 else w
        E = pd.DataFrame(est, index=["epi", "mye", "lym"]).T
        sheet = pd.read_csv(f"{tbs}/sample_sheet.tsv", sep="\t").set_index("sample")["cohort"]
        E["cohort"] = sheet.reindex(E.index)
        E.to_csv(f"{work}/deconv.tsv", sep="\t")
        def summ(sel):
            e = E.loc[sel, "epi"]
            return dict(n=int(len(e)), epi_mean=float(e.mean()), epi_q=[float(x) for x in e.quantile([.05, .25, .5, .75, .95])])
        wolves_old = [s for s in E.index if s.startswith("DogWolf") and s[-1] in "MF" and E.loc[s, "cohort"] == "dogwolf"]
        res["deconv"] = dict(
            dante=E.loc["DanteAge", ["epi", "mye", "lym"]].round(3).to_dict() if "DanteAge" in E.index else None,
            embark_swabs=summ(E.index[E["cohort"] == "embark"]),
            dogwolf_swab_dogs=summ([s for s in E.index[E["cohort"] == "dogwolf"] if s not in wolves_old]),
            new_wolf_blood=summ(E.index[(E["cohort"] == "dante") & (E.index != "DanteAge")]),
            rubbi_blood_wolves=summ(wolves_old))
    json.dump(res, open(out, "w"), indent=1)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
