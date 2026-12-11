#!/bin/bash
# Pass the account and the output file on the sbatch command line (-A, -o): a #SBATCH directive cannot carry a user value.
#SBATCH -p standard -N 1 --ntasks=1 --cpus-per-task=4 --mem=24G -t 04:00:00
# 4b.1 mutation measurement, stage A: unmutated baseline, mutant generation, shard submission. Scratch only.
source ${KM_SCRATCH:-$SCRATCH}/4b1/km/common.sh
cd $CK
echo node $(hostname) job $SLURM_JOB_ID start $(date +%T)
$PY -m coverage run --source=src/hhemt -m pytest $SEL -q -p no:cacheprovider -o addopts= --junitxml=$B/base.xml -W ignore > $B/base.log 2>&1
echo BASELINE_EXIT=$?
tail -5 $B/base.log
$PY -m coverage json -o $B/cov.json -q
$PY -m pytest $SEL --collect-only -q -p no:cacheprovider -o addopts= > $B/collected.txt 2>&1
$PY $B/km/seconds.py $B/base.xml $B/collected.txt $B/seconds.json
$PY $B/km/gen_mutants.py --root $CK --coverage $B/cov.json --out $B/mutants.json --stats $B/mutant_stats.json
rm -rf $B/shards; N=$($PY $B/km/split.py $B/mutants.json $B/shards | tail -1); echo shards=$N
IDS=""
for f in $B/shards/mutants_*.json; do
  i=$(basename $f .json | sed s/mutants_//)
  id=$(sbatch --parsable $B/km/shard.sbatch $i); IDS="$IDS:$id"; echo shard $i job $id
done
sbatch --dependency=afterany$IDS $B/km/merge.sbatch
date +%T
