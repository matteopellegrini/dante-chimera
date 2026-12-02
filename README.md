# XX/XY chimerism in a dog: analysis scripts

Code for the analyses in "XX/XY chimerism of two full-sibling embryos in a dog" (Pellegrini lab, MCDB, UCLA).
Raw reads: NCBI BioProject [PRJNA1571195](https://www.ncbi.nlm.nih.gov/bioproject/1571195)
(whole-genome sequencing and targeted bisulfite sequencing of buccal-swab DNA).

## Requirements
fastp, bwa-mem2, samtools, bcftools; BSBolt 1.6.0 for the bisulfite data; Python 3 with numpy, scipy, pandas,
pysam and matplotlib. The cluster scripts are written for Slurm.

## Whole-genome sequencing
| Script | What it does |
| --- | --- |
| `cluster/chimera_align.sh` | fastp → bwa-mem2 (canFam4 + KP081776.1 chrY) → fixmate/sort → markdup, in chunks; then per-chromosome bcftools calls with allele depths. Modes `align`, `merge`, `call`. |
| `scripts/chimera_test.py` | Allele-balance distribution, beta-binomial two-genome mixture likelihood (natural log; 200,000 random SNVs), tri-allelic sites, X/Y heterozygosity. Fig. 1. |
| `scripts/chimera_ibd2_windows.py` | Genome scan for windows where the mixture signal vanishes (IBD2 between the two cell lines), with a non-chimeric control setting the single-genome threshold. IBD2 figure and table. |
| `scripts/breed_from_reads.py` | Breed ancestry from read allele fractions at 131,353 panel SNPs: non-negative lasso projection onto a 318-breed allele-frequency matrix (no imputation). |

## Targeted bisulfite sequencing
| Script | What it does |
| --- | --- |
| `scripts/bisulfite_chimera.py` | X-inactivation methylation score calibrated on reference buccal swabs and known-sex wolves; XX cell fraction q = r/(2 − r) with a CpG bootstrap CI. |
| `scripts/deconv_overlap.py` | Lifts panel CpGs canFam4 → hg38 (chain walker, no liftOver binary), reads human Loyfer et al. 2023 references (GSE186458), selects epithelium-vs-blood markers, and runs NNLS deconvolution. |
| `scripts/tdf_panel.py` | Reads dog whole-blood WGBS (GSE252908, IGV .tdf, CanFam3.1) at the panel CpGs. |
| `scripts/deconv_dogblood.py` | Swab composition using markers whose blood side is conserved in dog blood WGBS; NNLS and a direct two-component estimate. |
| `scripts/make_figures.py` | X-inactivation, two-method XX-fraction and swab-composition figures. |

## Exploratory (not reported in the manuscript)
`exploratory/` holds approaches that were tried and did not calibrate on known unrelated mixtures (allele-frequency IBD
kinship, KING on deconvolved genotype classes), the allele-linked methylation test, and an intermediate
deconvolution variant. They are kept for transparency.

## Notes
Input paths, sample sheets and reference panels are given as command-line arguments or environment variables
(`WORK_ROOT`, `OUT_ROOT`, `TBS_SAMPLE_SHEET`). No owner information or credentials are included.

## License
MIT (see `LICENSE`).
