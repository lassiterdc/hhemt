"""Cross-experiment bundle metadata-compatibility checker (PIP-1, Phase 1).

Reads each input bundle's identity surface, compares the bundles field-by-field,
and classifies every divergence into a ``CompatibilitySeverity`` keyed on the
field's ADR-10 USER/HPC/EXPERIMENT taxonomy bucket.

DISTINCT from ADR-17's bug-registry ``severity`` (output-invalidation):
``CompatibilitySeverity`` is COMBINE-ADMISSIBILITY (can these N experiments
share one report?). See the decision doc
``compatibilityseverity is orthogonal to adr17 severity``.

Read surface (as-built, Phase 5). The pre-foundation skeleton assumed the ADR-6
embedded JSON-LD core carried the identity fields; the LANDED foundation does not. The
comparison surface is therefore sourced from each bundle's ``cfg_system.yaml``
(``target_dem_resolution``) + ``cfg_analysis.yaml`` (``weather_events_to_simulate``,
``sensitivity_analysis`` and the model selection ``adapter_keys``, written by
``_emit.emit_relative_config_pair``), plus
``schemaVersion`` from the co-located ``ro-crate-metadata.json`` for version-skew. Phase 5
additionally bundles ``case.yaml`` (the CaseManifest, copied by ``_emit._copy_supporting_files``
from the analysis's ``case_manifest_yaml`` arg) so ``case_name`` is now sourced and classifies
BLOCKING via ``_EXPERIMENT_IDENTITY_FIELDS`` (two different case studies refuse to combine), and
a SCRUBBED ``hpc_system_config.identity.yaml`` (emitted by ``_emit._emit_hpc_identity`` carrying
only the allow-listed ``partitions`` + ``gpu_allocation_flavor``) so the compute-config surface
now reaches the checker over a REAL read and classifies INFORMATIONAL via the ``_classify`` "hpc"
branch (UVA vs Frontier is expected, non-blocking). Always-divergent identifiers (``analysis_id``,
toolkit git-sha) are EXCLUDED from the divergence surface; ``analysis_id`` is kept only as the
bundle LABEL.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from enum import StrEnum
from pathlib import Path

from hhemt.version_migration.constants import BUNDLE_MANIFEST_FILENAME

# blocked-on-FOUNDATION (A2) — RESOLVED: the landed taxonomy is
# ``hhemt.config.reprex_taxonomy.field_bucket``. It is bound via a FUNCTION-LOCAL
# import in ``_field_bucket`` below (a top-level import would form a cycle once
# Phase 3 wires this module into ``bundle.__init__`` — see the reprex_taxonomy
# docstring).

# Bundle-relative filenames of the checker's read surface.
_CFG_SYSTEM_FILENAME = "cfg_system.yaml"
_CFG_ANALYSIS_FILENAME = "cfg_analysis.yaml"
_ROCRATE_FILENAME = "ro-crate-metadata.json"
_CASE_MANIFEST_FILENAME = "case.yaml"
_HPC_IDENTITY_FILENAME = "hpc_system_config.identity.yaml"

#: Fields sourced from the SCRUBBED hpc_system_config.identity.yaml. The first fields
#: to reach _classify's "hpc" branch over a REAL read. A divergence is INFORMATIONAL
#: (UVA vs Frontier), never blocking.
_HPC_IDENTITY_COMPARISON_FIELDS: tuple[str, ...] = (
    "partitions",
    "gpu_allocation_flavor",
)
_HPC_IDENTITY_FIELDS: frozenset[str] = frozenset(_HPC_IDENTITY_COMPARISON_FIELDS)

# Curated comparison surface (the bundled identity + sensitivity fields). Kept
# small and explicit so the divergence report stays signal-rich rather than
# flooding on every incidental config difference. Extend here (not in the
# classifier) when a new bundled identity field warrants comparison.
_CFG_SYSTEM_COMPARISON_FIELDS: tuple[str, ...] = (
    "target_dem_resolution",
    # pinned solver: a different sha = a different experiment (BLOCKING via _EXPERIMENT_IDENTITY_FIELDS)
    "TRITONSWMM_branch_key",
)
_CFG_ANALYSIS_COMPARISON_FIELDS: tuple[str, ...] = (
    "weather_events_to_simulate",
    "sensitivity_analysis",
    # The model selection is one analysis-level list since layout 35 (ADR-3, ADR-4): an
    # experiment identity field, so two arms that run different adapters are two experiments.
    "adapter_keys",
)

# Keys returned by ``_read_jsonld_core`` that label a bundle but must NEVER be
# compared for divergence (they are always-divergent between two distinct bundles).
_RESERVED_LABEL_FIELDS: frozenset[str] = frozenset({"analysis_id"})


class CompatibilitySeverity(StrEnum):
    """Combine-admissibility severity (NOT ADR-17 output-invalidation severity)."""

    INFORMATIONAL = "informational"  # expected divergence (HPC bucket): UVA vs Frontier
    WARNING = "warning"  # surfaced, non-blocking (sensitivity axis; version-skew)
    BLOCKING = "blocking"  # aborts the combine (EXPERIMENT-IDENTITY, or USER bucket)


@dataclass(frozen=True)
class CompatibilityDivergence:
    field_name: str
    bucket: str  # "user" | "hpc" | "experiment"
    severity: CompatibilitySeverity
    bundle_a: str  # analysis_id of the left bundle
    bundle_b: str
    value_a: object
    value_b: object


@dataclass
class CompatibilityReport:
    divergences: list[CompatibilityDivergence] = field(default_factory=list)

    @property
    def blocking(self) -> list[CompatibilityDivergence]:
        return [d for d in self.divergences if d.severity is CompatibilitySeverity.BLOCKING]

    @property
    def is_compatible(self) -> bool:
        return not self.blocking


# Experiment-IDENTITY fields whose divergence is BLOCKING (different experiment
# entirely). Sensitivity-axis fields (columns/rows) are WARNING. This realizes
# the research-reproducibility threshold (A2 severity decision).
#
# ``case_name`` is retained defensively: it is not bundled today (so
# ``_read_jsonld_core`` never sources it), but if a future phase copies
# ``case.yaml`` into the bundle the field will correctly classify as BLOCKING
# without a taxonomy change here.
_EXPERIMENT_IDENTITY_FIELDS: frozenset[str] = frozenset(
    {
        "case_name",
        "weather_events_to_simulate",
        # The model selection, keyed on the analysis's one adapter list (layout 35, ADR-4).
        # Two arms that list different adapters are two experiments.
        "adapter_keys",
        # A different pinned TRITON sha is a different solver, so an UNDECLARED cross-sha combine is
        # BLOCKING: combining two arms at different solver versions without saying so would publish a
        # silently-wrong North-Star figure. A DECLARED split (combine_bundle(declare_solver_split=True))
        # downgrades this one field to WARNING, which admits the combine while leaving the divergence
        # visible in the report — non-silence is the property this guard protects, not the refusal.
        # A split pin is a legitimate design: running the clean arm at a fix's ANCESTOR and the resume
        # arm at the fix makes a bit-identical result evidence for BOTH the fix working AND no
        # regression against that ancestor, which one shared pin cannot show.
        "TRITONSWMM_branch_key",
    }
)


def _field_bucket(field_name: str) -> str:
    """Return the ADR-10 taxonomy bucket for a field.

    Delegates config Path fields (``weather_events_to_simulate``,
    ``sensitivity_analysis``) to the landed ``reprex_taxonomy.field_bucket`` via a
    FUNCTION-LOCAL import (a top-level import forms an import cycle once Phase 3
    wires this module into ``bundle.__init__`` — see the reprex_taxonomy
    docstring). ``field_bucket`` is Path-field-scoped and raises ``KeyError`` on
    every non-path field (``adapter_keys``, ``target_dem_resolution``, ``schemaVersion``,
    identity fields); those default to the "experiment" surface, with identity
    handled in ``_classify`` via ``_EXPERIMENT_IDENTITY_FIELDS``. There is no HPC
    classification path over a real read (no HPC field reaches the checker).
    """
    from hhemt.config.reprex_taxonomy import field_bucket  # function-local: avoids the bundle.__init__ import cycle

    if field_name in _HPC_IDENTITY_FIELDS:
        return "hpc"  # compute-divergence surface (bundled hpc_system_config.identity.yaml)
    try:
        return field_bucket(field_name)  # config Path fields only
    except KeyError:
        return "experiment"  # non-path fields default to the experiment surface; identity handled in _classify


def _classify(field_name: str, bucket: str) -> CompatibilitySeverity:
    if bucket == "user":
        return CompatibilitySeverity.BLOCKING  # impossible under zero-user-info
    if bucket == "hpc":
        return CompatibilitySeverity.INFORMATIONAL  # expected (UVA vs Frontier)
    # experiment bucket:
    if field_name in _EXPERIMENT_IDENTITY_FIELDS:
        return CompatibilitySeverity.BLOCKING  # different experiment
    return CompatibilitySeverity.WARNING  # sensitivity column/row divergence


def _load_yaml(path: Path) -> dict:
    """Load a bundled cfg YAML into a dict; return {} if the file is absent."""
    if not path.exists():
        return {}
    import yaml  # function-local, mirroring _emit.py's deferred yaml import

    loaded = yaml.safe_load(path.read_text())
    return loaded if isinstance(loaded, dict) else {}


def _rocrate_schema_version(rocrate_path: Path) -> object | None:
    """Return the root Dataset's ``schemaVersion`` (=layout_version) from the
    co-located RO-Crate sidecar, or None if the sidecar is absent/unparseable.

    The root Dataset is the ``@id == "./"`` entity per ``metadata.build_analysis_crate``.
    """
    try:
        doc = json.loads(rocrate_path.read_text())
    except (json.JSONDecodeError, OSError):
        return None
    for entity in doc.get("@graph", []):
        if entity.get("@id") == "./":
            return entity.get("schemaVersion")
    return None


def _bundle_label(bundle_root: Path) -> str:
    """Return a stable label for a bundle (its ``analysis_id`` from
    ``bundle_manifest.json``), falling back to the bundle directory name.

    Used ONLY to label divergences — never compared for divergence.
    """
    manifest = bundle_root / BUNDLE_MANIFEST_FILENAME
    if manifest.exists():
        try:
            aid = json.loads(manifest.read_text()).get("analysis_id")
        except (json.JSONDecodeError, OSError):
            aid = None
        if aid:
            return str(aid)
    return bundle_root.name


def _read_jsonld_core(bundle_root: Path) -> dict:
    """Build a flat {field_name: value} comparison dict for one bundle.

    Sources the curated identity + sensitivity surface from the bundle's
    ``cfg_system.yaml`` (``target_dem_resolution``) and ``cfg_analysis.yaml``
    (``weather_events_to_simulate``, ``sensitivity_analysis`` and the model selection,
    ``adapter_keys``), plus ``schemaVersion`` from the RO-Crate sidecar when present
    (version-skew).
    Always-divergent identifiers (``analysis_id``, toolkit git-sha) are EXCLUDED
    from the divergence surface; ``analysis_id`` is returned only under the
    reserved ``"analysis_id"`` key that ``check_bundle_compatibility`` uses for
    labeling, never for divergence. Phase 5 additionally sources ``case_name`` from
    the bundled ``case.yaml`` (BLOCKING) and the scrubbed compute-config fields from
    ``hpc_system_config.identity.yaml`` (INFORMATIONAL); see the module docstring.

    A missing cfg file yields no fields from it (not an error) — the checker
    compares whatever identity surface each bundle actually carries.
    """
    sysd = _load_yaml(bundle_root / _CFG_SYSTEM_FILENAME)
    anad = _load_yaml(bundle_root / _CFG_ANALYSIS_FILENAME)

    core: dict = {}
    for fname in _CFG_SYSTEM_COMPARISON_FIELDS:
        if fname in sysd:
            core[fname] = sysd[fname]
    for fname in _CFG_ANALYSIS_COMPARISON_FIELDS:
        if fname in anad:
            core[fname] = anad[fname]

    hpcd = _load_yaml(bundle_root / _HPC_IDENTITY_FILENAME)
    for fname in _HPC_IDENTITY_COMPARISON_FIELDS:
        if fname in hpcd:
            core[fname] = hpcd[fname]

    cased = _load_yaml(bundle_root / _CASE_MANIFEST_FILENAME)
    if "case_name" in cased:
        core["case_name"] = cased["case_name"]  # BLOCKING (already in _EXPERIMENT_IDENTITY_FIELDS)

    rocrate = bundle_root / _ROCRATE_FILENAME
    if rocrate.exists():
        schema_version = _rocrate_schema_version(rocrate)
        if schema_version is not None:
            core["schemaVersion"] = schema_version

    # Reserved label — never compared (see _RESERVED_LABEL_FIELDS).
    core["analysis_id"] = _bundle_label(bundle_root)
    return core


#: Paired model-arm field (F1). tritonswmm FIRST (longer token) — mirrors
#: combined_snakefile_generator._MODEL_TOKENS. Kept local (leaf-safe); a future refactor may
#: lift _base_experiment / _MODEL_TOKENS to a shared bundle leaf consumed by both modules.
_MODEL_TOKENS: tuple[str, ...] = ("_tritonswmm", "_triton")
#: The ONE field that separates the model arms of one experiment now that the selection is an
#: analysis-level list: the two arms' ``adapter_keys`` differ, and nothing else about them does.
_PAIRED_MODEL_SELECTION: frozenset[str] = frozenset({"adapter_keys"})


def _base_experiment(eid: str) -> str:
    """The analysis-id with its trailing model token stripped (synth_cc_clean_triton and
    synth_cc_clean_tritonswmm both collapse to synth_cc_clean). Mirrors
    combined_snakefile_generator._base_experiment (kept local to keep this module leaf-safe)."""
    for _tok in _MODEL_TOKENS:
        if eid.endswith(_tok):
            return eid[: -len(_tok)]
    return eid


def _downgrade_paired_model_arms(report: CompatibilityReport, eids: list[str]) -> None:
    """Auto-detect (F1): downgrade the paired model-arm divergence from BLOCKING to WARNING
    for the WHOLE combine set — and ONLY when — (a) the ONLY blocking-classified divergence
    anywhere is ``adapter_keys`` (no other experiment-identity field blocks) AND (b) the eids
    genuinely collapse to fewer base experiments than eids (some base carries >=2 model arms).
    This admits a both-models combine (one experiment's two arms, or the 4-way clean/resume x
    triton/tritonswmm) while two unrelated single-arm experiments (expA_triton +
    expB_tritonswmm: 2 bases == 2 eids, no collapse) STILL block."""
    all_blocking = {d.field_name for d in report.divergences if d.severity is CompatibilitySeverity.BLOCKING}
    real_collapse = len({_base_experiment(e) for e in eids}) < len(eids)
    if not (all_blocking and all_blocking <= _PAIRED_MODEL_SELECTION and real_collapse):
        return
    report.divergences = [
        CompatibilityDivergence(
            field_name=d.field_name,
            bucket=d.bucket,
            severity=CompatibilitySeverity.WARNING,  # both-arms-of-one-experiment: admissible (F1)
            bundle_a=d.bundle_a,
            bundle_b=d.bundle_b,
            value_a=d.value_a,
            value_b=d.value_b,
        )
        if (d.field_name in _PAIRED_MODEL_SELECTION and d.severity is CompatibilitySeverity.BLOCKING)
        else d
        for d in report.divergences
    ]


def check_bundle_compatibility(
    bundle_roots: list[Path],
    *,
    declare_solver_split: bool = False,
) -> CompatibilityReport:
    """Compare N bundles' metadata pairwise; return a CompatibilityReport.

    Iterates each pair, unions their comparison field sets (excluding reserved
    label keys), and emits a CompatibilityDivergence (classified via _classify)
    for each field whose values differ. R2/R3: callers abort on report.blocking.

    ``declare_solver_split`` is the operator asserting that the bundles run DIFFERENT
    pinned solvers on purpose. It downgrades the ``TRITONSWMM_branch_key`` divergence
    from BLOCKING to WARNING — the divergence is still reported, so the combined report
    still carries it. Default False keeps an accidental cross-sha combine refused.
    """
    report = CompatibilityReport()
    roots = sorted(bundle_roots)
    cores = {r: _read_jsonld_core(r) for r in roots}
    for i, a in enumerate(roots):
        for b in roots[i + 1 :]:
            ca, cb = cores[a], cores[b]
            comparison_fields = (set(ca) | set(cb)) - _RESERVED_LABEL_FIELDS
            for fname in sorted(comparison_fields):
                va, vb = ca.get(fname), cb.get(fname)
                if va != vb:
                    bucket = _field_bucket(fname)
                    report.divergences.append(
                        CompatibilityDivergence(
                            field_name=fname,
                            bucket=bucket,
                            severity=_classify(fname, bucket),
                            bundle_a=ca.get("analysis_id", str(a)),
                            bundle_b=cb.get("analysis_id", str(b)),
                            value_a=va,
                            value_b=vb,
                        )
                    )
    # ORDER IS THE MECHANISM. This runs BEFORE _downgrade_paired_model_arms because that function
    # relaxes the model selection only when `all_blocking <= _PAIRED_MODEL_SELECTION`. Leaving the
    # sha BLOCKING here would keep it in `all_blocking`, fail that subset test, and re-block the
    # paired model selection too — so a 4-way clean/resume x triton/tritonswmm combine that worked at
    # a shared pin would stop working, for a reason the error text never names. Downgrading first
    # shrinks `all_blocking` back to the selection field and the existing test passes untouched.
    if declare_solver_split:
        report.divergences = [
            CompatibilityDivergence(
                field_name=d.field_name,
                bucket=d.bucket,
                severity=CompatibilitySeverity.WARNING,
                bundle_a=d.bundle_a,
                bundle_b=d.bundle_b,
                value_a=d.value_a,
                value_b=d.value_b,
            )
            if d.field_name == "TRITONSWMM_branch_key"
            else d
            for d in report.divergences
        ]
    _downgrade_paired_model_arms(report, [cores[r].get("analysis_id", str(r)) for r in roots])
    return report
