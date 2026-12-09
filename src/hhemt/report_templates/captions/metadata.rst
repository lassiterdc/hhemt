Experiment provenance and reproduction metadata for **{{ snakemake.config.analysis_id }}**:

- **Provenance**: the provenance record of the analysis: dataset identity and license,
  toolkit git-SHA, container environment and its SIF digest, input file digests, the model
  runs of an analysis that is not a sweep, and the consolidated outputs with their CF
  variable dictionary. The verifiability anchors at the top give the git-SHA of the code
  that consolidated the data, the SIF sha256 and the input digests. The provenance chain
  names the builds that simulated, processed, consolidated and rendered the data. The
  producer's hostname and wall-clock are excluded. A part the analysis did not record is
  stated as not recorded.
- **Data Availability**: whether the post-processing reclaim was recorded and is consistent.
  An absent timeseries or raw output is a recorded reclaim, not a loss.
- **Licensing**: the license of every input dataset and every program, in a Data table and
  a Software table, each grouped so that items sharing a license share a row. Data lists each
  retrieved layer under the license its retrieval manifest records, with the statements the
  manifest quotes, each user-supplied layer under the license the configuration declares,
  and each prebuilt model directory's datasets. A license that is not recorded reads
  *unknown*. Software lists each adapter's programs from the license declaration in the
  provenance record, and hhemt. The tables report what was recorded and enforce nothing; the
  declarations are the toolkit's reading of the terms and are not legal advice.
- **Reproduction Guide**: every configuration field grouped by what a reproducer must do
  with the field: *supply* (producer-specific, never bundled), *amend* (HPC-specific, bundled but
  machine-dependent), or *keep* (experiment-defining). Values shown are schema descriptions
  and placeholders only, never the producer's configuration.

**Sources:**

{{ snakemake.params.source_paths_rst }}
