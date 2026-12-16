# Files

- [Ensemble workflow lifecycle](ensemble-lifecycle.md) - Follow a configured ensemble from CLI or Toolkit through generated Snakemake rules, isolated runners, consolidation, reporting, and launch-versus-completion results.
- [Case studies and DOI reproduction](experiment-reproduction.md) - Distinguish template-based case acquisition from runnable-bundle ingest, including input materialization, schema checks, external HPC profiles, image rebuilding, and reprex validation limits.
- [EDA and sensitivity verification](exploratory-analysis.md) - In-process exploratory calculations, exact and magnitude comparison boundaries, persisted verdicts and artifacts, and their reporting and bundle integration.
- [Reporting, render bundles, and experiment combination](reporting-and-portable-bundles.md) - Select report renderer sets, consume portable bundles without rerunning simulations, and combine compatible completed experiments.
- [Reprocessing, invalidation, and data retention](reprocessing-and-retention.md) - Choose a rebuild floor, understand mtime and log invalidation, and preserve recovery guarantees when raw or per-scenario data is removed.
- [Sensitivity members and synthetic experiments](sensitivity-and-synthetic-experiments.md) - Trace sensitivity member identities and reusable system targets, primary aggregation, synthetic input generation, and descriptor-driven experiment execution.
- [Time-series consolidation and recovery](time-series-consolidation.md) - Follow fixed-layout event writes, verification and two-pass recovery into the analysis Zarr, and distinguish them from HEC-RAS native-mesh peak consolidation.
