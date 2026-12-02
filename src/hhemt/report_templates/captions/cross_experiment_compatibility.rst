Each row is a combined experiment. The columns give the experiment's role, the models run, the number of members, and the builds that produced the experiment. The role is clean or resume. The models are the adapters in the analysis config. They are shown by label and joined by "+" when the members ran several models. The page says "model not recorded" when the consolidated tree is missing or holds no model. The builds are the hhemt build that wrote the bundle, the hhemt build that produced the data, and the solver build. A note under the table says that the hhemt build and the solver build are the same in every row, or that they differ. The combine stops before this page exists when the experiments are incompatible, so every experiment listed was accepted. When no experiment is recorded, the page says so.

**Sources:**

{{ snakemake.params.source_paths_rst }}
