How the modeling surface of analysis **{{ snakemake.config.analysis_id }}** was built.

The analysis bound a copy of the surface provenance record when the analysis took up the prepared surface, and the page below is drawn from that copy. The page lists each preparation stage's inputs, operations, and outputs with checksums, the storage-fill records with fill and top-of-storage elevations, the data-year intervals of the inputs, the acknowledgement the configuration gave for the year intervals, and every input whose data year is ``unknown``. A surface prepared later leaves the page unchanged. The sources below name the copy and the checksum file that holds the checksum of the copy.

**Sources:**

{{ snakemake.params.source_paths_rst }}
