# Select a model and compute configuration

## Goal

Use one sensitivity analysis to compare model physics, network detail, DEM resolution,
and compute configurations over the same events. Select models on the analysis.

## Prerequisites

- A configured system and sensitivity analysis with fixed forcing and events.
- A runnable SWMM file for each network-detail version.
- A compute venue with the selected solvers installed.

## Key references

- [Fill the configs](config-filling.md).
- [Use a runnable SWMM model](using-a-runnable-swmm-model.md).
- [Reporting sets](../reference/reporting-sets.md).

## Configure the experiment

List the adapters in the analysis YAML, for example:

```yaml
adapter_keys: [triton, tritonswmm, swmm]
toggle_sensitivity_analysis: true
sensitivity_analysis: inputs/members.csv
report:
  reporting_set: [sensitivity, model_selection]
  model_selection:
    base_adapter_key: tritonswmm
    base_member_id: fine_serial
```

Both `base_adapter_key` and `base_member_id` are required. The toolkit infers no finest
resolution or coupled-model base. The adapter must be listed, the member must be in
the sensitivity table, and that pair must not be skipped. A shared base resolves to
the class head. Each report page prints the requested member, adapter, and resolved
head so the reference is unambiguous.

Build a sensitivity table using `system.SWMM_model` for the network-file axis and
`system.target_dem_resolution` for the nominal cell-size axis. Each network-detail
version is a separate runnable SWMM file. Cross the network and resolution axes with the analysis compute
fields, such as `analysis.run_mode`, `analysis.n_mpi_procs`, and
`analysis.n_omp_threads`. Include a serial configuration. Keep forcing and events
fixed. Run a small event first before committing the full event ensemble.

## Inspect the run plan

Run preflight before launch. The printed plan and `sensitivity_classes.json` list
every member and adapter pair as a head, shared with a named head, or skipped with a
reason. An adapter with no support for a requested parallel form is skipped.
Members whose effective inputs are equal for an adapter share a class and run once,
at the first member in table order. For example, network-only runs can share across
surface-resolution settings. A shared pair represents the head's run and adds no
cost.

## Run and read the report

Execute the normal workflow on the selected venue. The **Key Results → Model
Selection** section has 4 pages:

1. **Run matrix.** The page shows every pair, the disposition, head, and skip reason.
2. **Benchmarking.** Wall time and compute cost per head member and adapter, summed
   over events. Device-hours are elapsed hours times configured GPU count, or total
   MPI ranks times OpenMP threads for CPU configurations. Device-hours differ from
   currency and scheduler billing units.
3. **Hydraulic comparison.** RMSE against the configured base for peak surface depth,
   conduit flow, and conduit flow/depth ratios. A quantity not declared by an adapter
   is absent, never zero. Coarser rasters use the guarded DEM-resolution kernel on
   the finer grid, including when the configured base itself is coarser. Network
   comparisons require matching named elements. Depth is above each run's local
   bed. The comparison leaves differences in underlying bed elevation unreconciled.
4. **Selection.** One point per head configuration, accuracy against compute
   cost. Diamonds mark points no other point improves in both dimensions, with a
   strict improvement in at least one dimension. Quantities have separate panels. Points with
   no common quantity are shown in a cost-only panel without a ranking. A difference from a
   modeled base is not an error against observations or proof of physical accuracy.

Choose among the non-dominated configurations using the accuracy and cost relevant
to the study. Retain the report, class table, configuration files, and network files
with the analysis so the choice can be reproduced.
