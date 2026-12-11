#!/bin/bash
# Pass the account and the output file on the sbatch command line (-A, -o): a #SBATCH directive cannot carry a user value.
#SBATCH -p standard -N 1 --ntasks=1 --cpus-per-task=2 --mem=16G -t 24:00:00
# 4b.1 mutation measurement, resharded straggler: args NAME MUTANTS CACHE [SELECTORS_FILE]
source ${KM_SCRATCH:-$SCRATCH}/4b1/km/common.sh
NAME=$1; MUT=$2; CACHE=$3; SELF=$4
cd $CK
echo node $(hostname) job $SLURM_JOB_ID reshard $NAME start $(date +%T)
mkdir -p /tmp/km_$SLURM_JOB_ID
TC=$(python3 - <<EOF
import json
py = "$HOME/.conda/envs/hhemt/bin/python"
print(json.dumps([py, "$B/km/typegate.py", "$CK", py,
 "src/hhemt/processing_analysis.py", "src/hhemt/sensitivity_analysis.py", "src/hhemt/utils.py",
 "src/hhemt/version_migration/runner.py", "src/hhemt/version_migration/versions/V0001__rename_scenario_dirs.py",
 "src/hhemt/version_migration/versions/V0017__version_provenance_stamp.py"]))
EOF
)
if [ -n "$SELF" ]; then SELS=$(cat $SELF | tr '\n' ' '); else SELS="$SEL"; fi
$PY -c "import sys;from pytest_admission.cli import main;sys.exit(main(sys.argv[1:]))" kill-matrix --root $CK --package hhemt --mutants $MUT --seconds $B/seconds.json --cache $CACHE --output $B/matrix_$NAME.json --scratch /tmp/km_$SLURM_JOB_ID --type-check "$TC" $SELS
echo MATRIX_EXIT=$?
date +%T
