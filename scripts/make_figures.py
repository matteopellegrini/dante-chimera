#!/usr/bin/env python3
"""Manuscript figures from the bisulfite / swab-composition analyses (inputs already computed):
  fig_x_inactivation.png   X-inactivation methylation score of 178 swab dogs, 8 known-sex wolves and Dante
  fig_two_swabs.png        XX cell fraction in the WGS swab vs the bisulfite swab
  fig_swab_composition.png epithelial fraction (dog-blood-anchored deconvolution) by sample group, Dante marked
"""
import csv, json, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

H = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(H, "figures"); os.makedirs(OUT, exist_ok=True)
INK, MUTED, GRID = "#222222", "#6b6b6b", "#e6e6e6"
FEM, MAL, DANTE, BLOOD = "#c0504d", "#4f81bd", "#e3a21a", "#7f7f7f"
plt.rcParams.update({"font.size": 10, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED,
                     "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False, "savefig.dpi": 300})

bs = json.load(open(os.path.join(H, "bisulfite_chimera.json")))
ps = {r["index"]: r for r in bs["per_sample"]}
wolves = bs["x_inactivation"]["wolves_known_sex"]
cohort = {r["sample"]: r["cohort"] for r in csv.DictReader(open(os.environ.get("TBS_SAMPLE_SHEET", os.path.join(H, "sample_sheet.tsv"))), delimiter="\t")}
wolf_names = set(wolves) | {s for s, c in cohort.items() if c == "dante" and s != "DanteAge"} | {s for s in cohort if s.endswith("UG12")}
swabs = [s for s, c in cohort.items() if c in ("embark", "dogwolf") and s not in wolf_names and s in ps and ps[s]["x_r"] is not None]
rng = np.random.default_rng(0)

# ---- Figure: X-inactivation
xi = bs["x_inactivation"]
r = np.array([ps[s]["x_r"] for s in swabs]); fem = r > 0.4
fig, ax = plt.subplots(figsize=(6.2, 3.4))
ax.axvspan(-0.15, 0.15, color=MAL, alpha=0.06); ax.axvspan(0.65, 1.35, color=FEM, alpha=0.06)
ax.scatter(r[~fem], 1 + rng.uniform(-0.18, 0.18, (~fem).sum()), s=14, color=MAL, alpha=0.75, lw=0, label=f"swab dogs, male (n={(~fem).sum()})")
ax.scatter(r[fem], 1 + rng.uniform(-0.18, 0.18, fem.sum()), s=14, color=FEM, alpha=0.75, lw=0, label=f"swab dogs, female (n={fem.sum()})")
wr = [(v["r"], v["sex"]) for v in wolves.values() if v["sex"] in "MF" and v["r"] == v["r"]]
ax.scatter([x for x, s in wr if s == "F"], [0.45] * sum(s == "F" for _, s in wr), marker="s", s=22, facecolor="none", edgecolor=FEM, label="blood wolves, female")
ax.scatter([x for x, s in wr if s == "M"], [0.45] * sum(s == "M" for _, s in wr), marker="s", s=22, facecolor="none", edgecolor=MAL, label="blood wolves, male")
d = xi["dante_r"]; lo, hi = xi["dante_xx_ci95"]
ax.axvline(d, color=DANTE, lw=2); ax.scatter([d], [1.55], marker="v", s=70, color=DANTE, zorder=5)
ax.text(d + 0.03, 1.62, f"Dante  r = {d:.2f}\nXX cell fraction {xi['dante_xx_cell_fraction']:.2f} ({lo:.2f}–{hi:.2f})", color=INK, fontsize=9, va="bottom")
ax.set_ylim(0.2, 2.05); ax.set_yticks([0.45, 1]); ax.set_yticklabels(["wolves\n(known sex)", "buccal swab\ndogs"])
ax.set_xlabel("X-inactivation methylation score r  (male = 0, female = 1; 76 chrX CpGs)")
ax.legend(frameon=False, fontsize=7.5, loc="upper left", ncol=2, bbox_to_anchor=(0, 1.02))
ax.grid(axis="x", color=GRID, lw=0.6); ax.set_axisbelow(True)
fig.tight_layout(); fig.savefig(os.path.join(OUT, "fig_x_inactivation.png")); plt.close(fig)

# ---- Figure: two swabs
rows = [("WGS: chrX / autosome depth", 0.39, 0.383, 0.397, ""),
        ("WGS: chrY depth vs pure male", 0.40, None, None, ""),
        ("TBS: X-inactivation\nmethylation (95% CI)", xi["dante_xx_cell_fraction"], lo, hi, "")]
fig, ax = plt.subplots(figsize=(5.8, 2.6))
for i, (lab, v, a, b, note) in enumerate(rows):
    y = len(rows) - 1 - i
    if a is not None: ax.plot([a, b], [y, y], color=INK, lw=1.6)
    ax.scatter([v], [y], s=46, color=DANTE if lab.startswith("TBS") else INK, zorder=3)
ax.set_yticks(range(len(rows))); ax.set_yticklabels([r[0] for r in rows][::-1], fontsize=8.5)
ax.set_xlim(0.32, 0.50); ax.set_xticks([0.35, 0.40, 0.45, 0.50])
ax.set_xlabel("XX (female) cell fraction"); ax.grid(axis="x", color=GRID, lw=0.6); ax.set_axisbelow(True)
fig.suptitle("Two methods, same DNA: 39–43% XX cells", fontsize=10, x=0.02, ha="left", color=INK)
fig.tight_layout(); fig.savefig(os.path.join(OUT, "fig_two_methods.png")); plt.close(fig)

# ---- Figure: swab composition
dec = {r[""]: r for r in csv.DictReader(open(os.path.join(H, "deconv_dogblood.tsv")), delimiter="\t")}
wolf_rubbi = {s for s in wolves}; wolf_new = {s for s, c in cohort.items() if c == "dante" and s != "DanteAge"}
groups = [("blood wolves\n(our panel)", sorted(wolf_rubbi | wolf_new), BLOOD),
          ("Embark swabs", [s for s, c in cohort.items() if c == "embark"], MAL),
          ("2022 swab dogs", [s for s, c in cohort.items() if c == "dogwolf" and s not in wolf_names], MAL)]
fig, axs = plt.subplots(1, 2, figsize=(7.2, 3.3), sharey=True)
for ax, col, title in ((axs[0], "epi_nnls", "NNLS on human references"), (axs[1], "epi_two", "direct vs dog blood WGBS")):
    for i, (lab, ss, c) in enumerate(groups):
        v = np.array([float(dec[s][col]) for s in ss if s in dec and dec[s][col] not in ("", "nan")]) * 100
        ax.boxplot(v, positions=[i], widths=0.5, showfliers=False, medianprops=dict(color=INK), boxprops=dict(color=MUTED),
                   whiskerprops=dict(color=MUTED), capprops=dict(color=MUTED))
        ax.scatter(i + rng.uniform(-0.17, 0.17, len(v)), v, s=8, color=c, alpha=0.55, lw=0)
    dv = float(dec["DanteAge"][col]) * 100
    ax.axhline(dv, color=DANTE, lw=1.6, ls="--", zorder=0)
    ax.text(-0.45, dv + 2.5, f"Dante {dv:.0f}%", color=INK, fontsize=8.5, ha="left", bbox=dict(facecolor="white", edgecolor="none", pad=1))
    ax.set_xticks(range(len(groups))); ax.set_xticklabels([g[0] for g in groups], fontsize=8)
    ax.set_title(title, fontsize=9.5, color=INK); ax.grid(axis="y", color=GRID, lw=0.6); ax.set_axisbelow(True)
axs[0].set_ylabel("estimated epithelial cells (%)"); axs[0].set_ylim(-5, 100)
fig.suptitle("Buccal swabs are leukocyte-rich; Dante's is typical", fontsize=10, x=0.02, ha="left", color=INK)
fig.tight_layout(); fig.savefig(os.path.join(OUT, "fig_swab_composition.png")); plt.close(fig)
print("wrote", sorted(os.listdir(OUT)))
