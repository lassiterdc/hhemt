"""Public-data retrieval before workflow submission (DR-11).

Use ``registry.get_descriptor(key)`` to resolve a lazy source implementation, then
``fetcher.fetch(descriptor, bbox_4326, cache_dir, options)`` to publish inputs.
The bbox is fixed from the prepared-grid extent or buffered watershed bounds by
the caller, never inferred from a source that has not yet been fetched.

Each descriptor is a frozen ``base.SourceDescriptor``. Its callable downloads to
the supplied private staging directory and returns a list of paths beneath it.
The fetcher publishes those files through ``.part`` names, and publishes
``manifest.json`` last with ``descriptor_key``, quoted ``license_statements``,
``license_applied``, ``license_reason`` and ``files`` (relative path -> SHA-256).
Consumers must refuse absent manifests and mismatched checksums; existence alone
is not a successful fetch. Source discovery for ``us_3dep_1m`` must normalize
records' LiDAR project to ``project`` and call ``base.select_project_records``
before downloading, refusing a multi-project response without ``options.project``.

A new source needs one descriptor module and its ``registry.DESCRIPTOR_MODULES``
entry; the fetcher has no source-specific transport or endpoint dispatch.
"""
