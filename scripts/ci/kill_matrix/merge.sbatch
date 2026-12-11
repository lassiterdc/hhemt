#!/bin/bash
# Pass the account and the output file on the sbatch command line (-A, -o): a #SBATCH directive cannot carry a user value.
#SBATCH -p standard -N 1 --ntasks=1 --cpus-per-task=1 --mem=8G -t 00:30:00
source ${KM_SCRATCH:-$SCRATCH}/4b1/km/common.sh
cd $CK
$PY $B/km/build_report.py $B $B/mutants.json $B/seconds.json $B/mutant_stats.json $(cat $B/stage_a_job.txt 2>/dev/null) $B/kill_matrix_report.json --commit $(cat $B/commit.txt 2>/dev/null) --lock d2bf60805458 --selectors $SEL
echo MERGE_EXIT=$?
