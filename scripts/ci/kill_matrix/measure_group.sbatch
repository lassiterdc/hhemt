#!/bin/bash
# Pass the account and the output file on the sbatch command line (-A, -o): a #SBATCH directive cannot carry a user value.
# One shard of measure_group.py, as an array task: sbatch --array=0-N measure_group.sbatch ROOT NODES WORK SITE
# SITE is a directory holding mutmut (pip install --no-deps --target SITE mutmut==3.8.1).
#SBATCH -p standard -N 1 --ntasks=1 --cpus-per-task=2 --mem=12G -t 04:00:00
unset CI HHEMT_ALLOW_INSTALLED HHEMT_COMPILE_VENUE XDG_CACHE_HOME
export HDF5_USE_FILE_LOCKING=FALSE
ROOT=$1
cd "$ROOT"
export PYTHONPATH=$4
"$HOME/.conda/envs/hhemt/bin/python" scripts/ci/kill_matrix/measure_group.py run "$ROOT" "$2" "$3" "$SLURM_ARRAY_TASK_ID"
echo MATRIX_EXIT=$?
