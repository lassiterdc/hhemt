module load miniforge 2>/dev/null || module load miniforge/26.9.4
unset CI HHEMT_ALLOW_INSTALLED XDG_CACHE_HOME
export HDF5_USE_FILE_LOCKING=FALSE
B=${KM_SCRATCH:-$SCRATCH}/4b1
CK=$B/checkout
export PYTHONPATH=$B/site
PY="conda run --no-capture-output -n hhemt python"
SEL="tests/test_version_migration_golden.py tests/test_review_1j3_memory_budget_review.py tests/test_consolidation_linear_work_review.py tests/test_experiment_consolidation_memory_review.py"
