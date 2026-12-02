#!/bin/bash
# Chimera study (Dante): pipeline stages 2-4 (fastp -> bwa-mem2 -> fixmate -> sort -> markdup) on
# canFam4_plusY, keeping the full BAM, then per-chromosome bcftools calls with AD for allele balance.
# campus caps jobs at 24h, too short for a ~40x genome in one task, so each sample is aligned as NCHUNK
# read-interleaved chunks (pairs stay together, streamed - nothing staged on disk) and merged afterwards.
# LIST rows: SAMPLE<TAB>R1<TAB>R2. Three modes, chained with dependencies:
#   A=$(sbatch --parsable -A pi_matteop -p campus -a 1-$((NSAMPLES*8)) -c 8 --mem=40G -t 24:00:00 -J chim_aln \
#         --constraint="$(cat cluster/avx2_constraint.txt)" cluster/chimera_align.sh align chimera/samples.tsv)
#   M=$(sbatch --parsable -A pi_matteop -p campus -a 1-$NSAMPLES -c 8 --mem=32G -t 24:00:00 -J chim_merge \
#         -d afterok:$A cluster/chimera_align.sh merge chimera/samples.tsv)
#   sbatch -A pi_matteop -p campus -a 1-$NSAMPLES -c 16 --mem=32G -t 24:00:00 -J chim_call \
#         -d afterok:$M cluster/chimera_align.sh call chimera/samples.tsv
# Outputs under $ARCH/<SAMPLE>/: markdup.bam(+.csi), flagstat.txt, chunks/*.fastp.json, calls/<chrom>.bcf
#SBATCH -o logs/%x.%A.%a.log
set -euo pipefail
D="${SLURM_SUBMIT_DIR:?run via sbatch from the repo root}"; cd "$D"
MODE=$1; LIST=$2; NCHUNK=${NCHUNK:-8}
T=$SLURM_ARRAY_TASK_ID
if [[ $MODE == align ]]; then ROW=$(( (T - 1) / NCHUNK + 1 )); K=$(( (T - 1) % NCHUNK )); else ROW=$T; fi
read -r S R1 R2 < <(sed -n "${ROW}p" "$LIST")
NPROC=${SLURM_CPUS_PER_TASK:-8}
MM="env PATH=$D/envs/genomics/bin:$PATH LD_LIBRARY_PATH=$D/envs/genomics/lib"
REF=$D/canFam4_plusY.fa
W=${WORK_ROOT:-$PWD/work}/$S; ARCH=${OUT_ROOT:-$PWD/out}/$S   # scratch and output roots; set WORK_ROOT / OUT_ROOT to relocate
mkdir -p "$W" "$ARCH/chunks"
log() { echo "[$(date '+%F %T')] $S $MODE ${K:-}: $*"; }

case $MODE in
align)
  C=$ARCH/chunks/c$K
  [[ -s $C.bam ]] && { log "already done"; exit 0; }
  log "chunk $K/$NCHUNK"
  # bwa output keeps mates adjacent, so fixmate takes it directly (the pipeline's extra sort -n is a no-op here)
  # zcat is allowed to fail so a truncated upload still aligns its readable reads (records checked in awk)
  paste <({ zcat "$R1" || true; } | paste - - - -) <({ zcat "$R2" || true; } | paste - - - -) \
  | awk -F'\t' -v k=$K -v n=$NCHUNK '(NR-1)%n==k && NF==8 && length($2)==length($4) && length($6)==length($8) && $6!="" {print $1"\n"$2"\n"$3"\n"$4"\n"$5"\n"$6"\n"$7"\n"$8}' \
  | $MM fastp --stdin --interleaved_in --stdout --detect_adapter_for_pe --trim_poly_g --trim_poly_x \
      --length_required 36 --qualified_quality_phred 20 --thread 4 \
      --json "$C.fastp.json" --html /dev/null 2>"$C.fastp.log" \
  | $MM bwa-mem2 mem -p -t $NPROC -R "@RG\tID:${S}\tSM:${S}\tPL:ILLUMINA\tLB:WGS" "$REF" /dev/stdin 2>"$C.bwa.log" \
  | $MM samtools fixmate -m -@ 2 - - \
  | $MM samtools sort -@ $NPROC -m 1G -T "${TMPDIR:-$W}/sort_c$K" -o "$C.bam.tmp"
  mv "$C.bam.tmp" "$C.bam"
  log "done"
  ;;
merge)
  [[ $(ls "$ARCH"/chunks/c*.bam | wc -l) -eq $NCHUNK ]] || { log "missing chunks"; exit 1; }
  $MM samtools merge -@ $NPROC -o - "$ARCH"/chunks/c*.bam \
  | $MM samtools markdup -@ $NPROC -T "$W/md" --write-index - "$ARCH/markdup.bam"
  $MM samtools flagstat -@ $NPROC "$ARCH/markdup.bam" > "$ARCH/flagstat.txt"
  rm -f "$ARCH"/chunks/c*.bam
  log "BAM ready: $ARCH/markdup.bam"; cat "$ARCH/flagstat.txt"
  ;;
call)
  mkdir -p "$ARCH/calls"
  cut -f1 "$REF.fai" | grep -E '^chr([0-9]+|X|Y|M)$' \
  | xargs -P $NPROC -I{} sh -c "[ -s '$ARCH/calls/{}.bcf' ] || { $MM bcftools mpileup -f '$REF' -r {} -q 20 -Q 20 \
      -a FORMAT/AD,FORMAT/DP -d 1000 -Ou '$ARCH/markdup.bam' 2>/dev/null \
    | $MM bcftools call -m -v -Ob -o '$ARCH/calls/{}.bcf.tmp' && mv '$ARCH/calls/{}.bcf.tmp' '$ARCH/calls/{}.bcf'; }"
  log "calls done: $(ls "$ARCH/calls"/*.bcf | wc -l) chromosomes"
  ;;
esac
