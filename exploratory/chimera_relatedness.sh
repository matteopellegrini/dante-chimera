#!/bin/bash
# Relatedness of the two genomes in Dante (analysis/chimera/chimera_relatedness.py), calibrated against a
# synthetic mixture of two unrelated dogs (COSMO-SUPER + UCLA-6198-Y) at Dante's fraction and depth.
#   sbatch -A pi_matteop -p campus -c 16 --mem=48G -t 12:00:00 -J chim_rel cluster/chimera_relatedness.sh
#SBATCH -o logs/%x.%j.log
set -euo pipefail
D="${SLURM_SUBMIT_DIR:?run via sbatch from the repo root}"; cd "$D"
export OPENBLAS_NUM_THREADS=1
B=$D/envs/genomics/bin/bcftools; PY=$D/envs/genomics/bin/python3; REF=$D/canFam4_plusY.fa
A=${OUT_ROOT:-$PWD/out}; O=$D/chimera/relatedness; mkdir -p "$O/tmp"
NPROC=${SLURM_CPUS_PER_TASK:-16}

# 1. Panel SNPs: biallelic, MAF >= 0.05, AN > 1000, every 10th site -> CHROM POS REF ALT P
if [[ ! -s $O/sites.tsv ]]; then
  for i in $(seq 1 38); do echo chr$i; done | xargs -P $NPROC -I{} sh -c \
    "$B view -G -m2 -M2 -v snps -i 'INFO/AN>1000 && INFO/AC/INFO/AN>=0.05 && INFO/AC/INFO/AN<=0.95' $D/ref_panel_v2/chr/{}.bcf \
     | $B query -f '%CHROM\t%POS\t%REF\t%ALT\t%AC\t%AN\n' | awk -v OFS='\t' 'NR%10==0 {print \$1,\$2,\$3,\$4,\$5/\$6}' > $O/tmp/{}.sites"
  for i in $(seq 1 38); do cat $O/tmp/chr$i.sites; done > $O/sites.tsv
  cut -f1,2 $O/sites.tsv > $O/targets.tsv
fi
echo "sites: $(wc -l < $O/sites.tsv)"

# 2. Read counts per sample at those sites (REF count, count of the panel ALT allele)
for S in Dante-chimera COSMO-SUPER UCLA-6198-Y; do
  [[ -s $O/$S.counts.tsv ]] && continue
  for i in $(seq 1 38); do echo chr$i; done | xargs -P $NPROC -I{} sh -c \
    "$B mpileup -f $REF -r {} -T $O/targets.tsv -q 20 -Q 20 -a FORMAT/AD -d 500 -Ou $A/$S/markdup.bam 2>/dev/null \
     | $B query -f '%CHROM\t%POS\t%REF\t%ALT\t[%AD]\n' > $O/tmp/$S.{}.ad"
  for i in $(seq 1 38); do cat $O/tmp/$S.chr$i.ad; done \
  | awk -F'\t' -v OFS='\t' 'NR==FNR {p[$1":"$2]=$5; alt[$1":"$2]=$4; next}
      ($1":"$2) in p { split($4, al, ","); split($5, ad, ","); a=0
        for (j in al) if (al[j]==alt[$1":"$2]) a=ad[j+1]
        print $1, $2, p[$1":"$2], ad[1], a }' $O/sites.tsv - > $O/$S.counts.tsv
  echo "$S: $(wc -l < $O/$S.counts.tsv) sites with reads"
done

# 3. Fit. The synthetic mix needs both dogs at the same sites, in the same order.
join -t $'\t' <(awk -v OFS='\t' '{print $1":"$2,$0}' $O/COSMO-SUPER.counts.tsv | sort -k1,1) \
              <(awk -v OFS='\t' '{print $1":"$2,$0}' $O/UCLA-6198-Y.counts.tsv | sort -k1,1) > $O/tmp/joined
cut -f2-6 $O/tmp/joined > $O/mixA.tsv; cut -f7-11 $O/tmp/joined > $O/mixB.tsv
$PY analysis/chimera/chimera_relatedness.py $O/relatedness.json $O/Dante-chimera.counts.tsv --mix $O/mixA.tsv $O/mixB.tsv 0.26 12
