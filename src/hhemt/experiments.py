"""
Turn a case study or a published bundle into a runnable TRITON-SWMM experiment.

System and analysis configs should not have to be assembled by hand to
run a known example or to reproduce someone else's published run. The module builds a
ready ``TRITON_SWMM_experiment`` with system and analysis by either route below. ``from_case_study`` fills
the config templates of an in-repo case study, such as Norfolk coastal flooding, and
fetches the data from the HydroShare or Zenodo host of the case. ``from_doi`` fetches a
published reprex bundle by DOI or PID, reconstitutes the configs of the bundle, and secures
the container images that the experiment needs by placing or rebuilding the images.

Generic API for any case study:

```python
from hhemt.experiments import TRITON_SWMM_experiment
from hhemt.constants import *

# Load any case study
example = TRITON_SWMM_experiment.from_case_study(
    case_name="norfolk_coastal_flooding",
    system_config_template="template_system_config.yaml",
    analysis_config_template="template_analysis_config.yaml",
    case_config_filename="case.yaml",
    weather_events_to_simulate="hurricane_irene_event_index.csv",
    analysis_description="Single Simulation of Hurricane Irene 8-27-2011",
    # hhemt_sha is the commit you run: `git rev-parse HEAD`
    hhemt_sha="REPLACE-WITH-THE-FULL-40-HEX-HHEMT-COMMIT",
)
system = example.system
```

Case-specific API through convenience wrappers:

```python
from hhemt.experiments import NorfolkIreneExperiment

# Load the Norfolk example
# hhemt_sha is the commit you run: `git rev-parse HEAD`
norfolk = NorfolkIreneExperiment.load(hhemt_sha="REPLACE-WITH-THE-FULL-40-HEX-HHEMT-COMMIT")
system = norfolk.system
```

Adding a new case study takes a thin wrapper class:

```python
class MiamiExample:
    @classmethod
    def load(cls, download_if_exists=False, example_data_dir=None, *, hhemt_sha):
        return TRITON_SWMM_experiment.from_case_study(
            case_name="miami_flooding",
            system_config_template="template_system_config.yaml",
            analysis_config_template="template_analysis_config.yaml",
            case_config_filename="case.yaml",
            weather_events_to_simulate="miami_event_index.csv",
            analysis_description="Miami flooding example",
            download_if_exists=download_if_exists,
            example_data_dir=example_data_dir,
            hhemt_sha=hhemt_sha,
        )
```

Test infrastructure, such as synthetic weather and isolated test directories, lives in
tests/fixtures/.
"""

import sys
import time
import warnings
from importlib.resources import files
from pathlib import Path
from zipfile import ZipFile

import bagit
import yaml

import hhemt.constants as cnst
from hhemt.analysis import TRITONSWMM_analysis
from hhemt.bundle._archive import extract_zip
from hhemt.system import TRITONSWMM_system
from hhemt.utils import (
    fast_rmtree,
    fill_template,
    get_package_data_root,
    get_package_root,
    read_yaml,
    write_yaml,
)

with warnings.catch_warnings():
    # Only ignore the pkg_resources deprecation warning
    warnings.filterwarnings(
        "ignore",
        category=UserWarning,
        message=r".*pkg_resources is deprecated.*",
    )
    try:
        from hsclient import HydroShare
    except ImportError:
        HydroShare = None

import hashlib
import json
import re

from hhemt.config.case_manifest import CaseManifest
from hhemt.config.loaders import (
    load_system_config,
    load_system_config_from_dict,
)
from hhemt.config.system import system_config
from hhemt.exceptions import ConfigurationError, ProcessingError

#: The published surface of this module. The API reference (`docs/reference/api.md`
#: and its `api-*.md` pages) renders `::: hhemt.experiments`, and `scripts/check_autodoc_coverage.py` reads this list
#: two ways. Its anchor check takes the expected set from `__all__` when one is declared,
#: falling back to the module's public top-level defs, so this list pins that set to
#: exactly these names rather than to whatever is defined at module level. Its docstring
#: check reads `__all__` ONLY, so without this list no symbol here would be checked for an
#: empty docstring.
__all__ = [
    "TRITON_SWMM_experiment",
    "NorfolkIreneExperiment",
    "NorfolkObservedExperiment",
]


class TRITON_SWMM_experiment:
    """
    Generic example loader for TRITON-SWMM case studies.

    Provides both low-level initialization from YAML paths and high-level
    class methods for loading case studies from configuration templates.

    Attributes
    ----------
    system : TRITONSWMM_system
        Configured system instance with the analysis loaded.
    """

    def __init__(
        self,
        cfg_system_yaml: Path,
        cfg_analysis_yaml: Path,
        case_name: str | None = None,
        hpc_system_config_yaml: Path | None = None,
    ):
        """
        Initialize an experiment from system and analysis configuration files.

        Args:
            cfg_system_yaml: Path to system configuration YAML
            cfg_analysis_yaml: Path to analysis configuration YAML
            case_name: In-repo case-study name, used to resolve the repository's
                ``test_data/{case_name}/`` tree, which is not package data, so it is
                present only in a source checkout. ``None`` for a DOI-ingested bundle
                (``from_doi``), which carries no in-repo test-data tree — the
                ``retrieve_test_data_directory`` lookup is skipped and
                ``test_case_directory`` is ``None``; ``from_doi`` sets
                ``bundle_root`` instead.
            hpc_system_config_yaml: Path to the per-cluster ``hpc_system_config.yaml``.
                The bundle NEVER carries this: the reproducer's HPC-specific config is an
                external input by design, because it names the reproducer's own cluster,
                account and image root. So ``from_doi`` acquires it and passes it here.
                REQUIRED for a container-mode experiment (``execution_environment:
                container``): the ContainerSpec that renders ``apptainer exec {sif}`` lives
                on it (``config/hpc_system.py::ContainerSpec``). ``None`` (default) is the
                native path: the analysis gets no HPC config, so no ContainerSpec resolves
                and no container prefix is applied.
        """
        self.system = TRITONSWMM_system(cfg_system_yaml)
        self.analysis = TRITONSWMM_analysis(
            analysis_config_yaml=cfg_analysis_yaml,
            system=self.system,
            hpc_system_config_yaml=hpc_system_config_yaml,
        )
        # Link back, mirroring the link-back in `Toolkit.from_configs` and in the
        # test-case-builder fixture.
        # Without it the `TRITONSWMM_system.analysis` property raises RuntimeError ("No
        # analysis defined") and `Toolkit(exp.system)` is impossible (Toolkit.__init__
        # reads system.analysis).
        # This constructor was the sole system+analysis pair-builder omitting it.
        self.system._analysis = self.analysis
        self.test_case_directory = self.retrieve_test_data_directory(case_name) if case_name is not None else None
        self.bundle_root: Path | None = None

    @classmethod
    def retrieve_test_data_directory(cls, case_name: str):
        """Locate the on-disk directory holding a case study's example data.

        Parameters
        ----------
        case_name : str
            Case-study directory name under ``test_data``, e.g.
            ``"norfolk_coastal_flooding"``.

        Returns
        -------
        Path
            The ``test_data/{case_name}/`` directory under the repository root of a
            src-layout checkout, namely the parent of the ``src`` directory that holds the ``hhemt`` package.
            ``test_data/`` is not package data, so from an installed wheel the path is absent.
            The path is returned whether or not the path exists. The function
            creates or downloads no file.
        """
        test_data_dir = files(cnst.APP_NAME).parents[1].joinpath(f"test_data/{case_name}/")  # type: ignore
        return test_data_dir

    @classmethod
    def from_case_study(
        cls,
        case_name: str,
        system_config_template: str,
        analysis_config_template: str,
        case_config_filename: str,
        weather_events_to_simulate: str,
        analysis_description: str,
        download_if_exists: bool = False,
        example_data_dir: Path | None = None,
        *,
        hhemt_sha: str,
    ):
        """
        Load a case study example from configuration templates.

        The method is the high-level API for loading any case study and handles:
        - Template filling with data directory paths
        - Data download from the HydroShare or Zenodo host named in the case manifest
        - System and analysis configuration generation

        Parameters
        ----------
        case_name : str
            Case study name, for example ``norfolk_coastal_flooding``.
        system_config_template : str
            System config filename, for example ``template_system_config.yaml``.
        analysis_config_template : str
            Analysis config filename, for example ``template_analysis_config.yaml``.
        case_config_filename : str
            Case metadata filename, for example ``case.yaml``.
        weather_events_to_simulate : str
            Filename of the weather-event index CSV, resolved beside the template's
            placeholder weather path, for example ``hurricane_irene_event_index.csv``.
        analysis_description : str
            Free-text description written verbatim into the generated analysis config.
        download_if_exists : bool, default False
            Re-download the case study's data from the host of the case even when the data is already present.
        example_data_dir : Path or None
            Override for the data storage location, when one is given.
        hhemt_sha : str
            REQUIRED and keyword-only. The FULL 40-hex hhemt commit this experiment runs,
            written into the ``hhemt_sha`` field of the generated analysis config over the
            non-40-hex placeholder of the template. The Norfolk placeholder reads
            ``REPLACE-WITH-THE-FULL-40-HEX-HHEMT-COMMIT``.
            No default exists, because the analysis refuses to construct when the running
            toolkit is at a different commit.

        Returns
        -------
        TRITON_SWMM_experiment
            Instance with the system and analysis loaded.

        Examples
        --------
        The example passes the required parameters. On first use the call fetches the
        case study's data from the host of the case into the example data directory. A later call
        finds the data present and skips the fetch unless ``download_if_exists=True``.

        ```python
        from hhemt.constants import (
            NORFOLK_ANALYSIS_CONFIG,
            NORFOLK_CASE_CONFIG,
            NORFOLK_EX,
            NORFOLK_SYSTEM_CONFIG,
        )
        example = TRITON_SWMM_experiment.from_case_study(
            case_name=NORFOLK_EX,
            system_config_template=NORFOLK_SYSTEM_CONFIG,
            analysis_config_template=NORFOLK_ANALYSIS_CONFIG,
            case_config_filename=NORFOLK_CASE_CONFIG,
            weather_events_to_simulate="hurricane_irene_event_index.csv",
            analysis_description="Single Simulation of Hurricane Irene 8-27-2011",
            # hhemt_sha is the commit you run: `git rev-parse HEAD`
            hhemt_sha="REPLACE-WITH-THE-FULL-40-HEX-HHEMT-COMMIT",
        )
        ```

        For the shipped Norfolk case, ``NorfolkIreneExperiment.load()`` wraps this call.
        """
        cfg_system_yaml = cls._load_case_system_config(
            case_name=case_name,
            system_config_template=system_config_template,
            case_config_filename=case_config_filename,
            download_if_exists=download_if_exists,
            example_data_dir=example_data_dir,
        )
        cfg_analysis_yaml = cls._load_case_analysis_config(
            case_name=case_name,
            analysis_config_template=analysis_config_template,
            cfg_system_yaml=cfg_system_yaml,
            weather_events_to_simulate=weather_events_to_simulate,
            analysis_description=analysis_description,
            hhemt_sha=hhemt_sha,
            example_data_dir=example_data_dir,
        )

        return cls(cfg_system_yaml, cfg_analysis_yaml, case_name)

    @classmethod
    def from_doi(
        cls,
        doi: str | None = None,
        *,
        pid: str | None = None,
        host: str,
        expected_sha256: str | None = None,
        target_dir: Path | None = None,
        software_dir: Path | None = None,
        hpc_system_config_yaml: Path | None = None,
        validate: bool = True,
        sif_build_config_yaml: Path | None = None,
    ) -> "TRITON_SWMM_experiment":
        """Fetch a published reprex bundle by DOI or PID, reconstitute the bundle, and return
        a runnable experiment.

        Under the self-contained-by-default contract the emitted bundle carries every
        config-declared simulation input at the bundle-relative location of the input, so a
        self-contained bundle reconstitutes to inputs that all exist on disk. The result is
        a from-scratch runnable experiment, dependent externally only on the
        reproducer's account-specific and HPC-specific configs and, for a container-mode
        bundle, on the container images. The bundle carries the producer
        manifest of each image but no ``.def`` recipe and no image. Ingest keeps an image
        already present under the reproducer's ``container.sif_root`` or rebuilds the image on
        this checkout. A bundle emitted with a ``bundle_exclude_config`` opt-out
        carries the excluded inputs by reference, via an ``input_deposit`` block per
        input. On ingest an input whose block carries a ``contentUrl`` is fetched and
        sha256-verified. An input whose block has no ``contentUrl`` holds licensed or restricted
        data and is not fetched, and the ingest stops with a ``ProcessingError`` that names
        the citation of the input and the path to place the input at.

        A trust boundary applies. Ingesting a DOI and running the experiment executes shell derived from the
        fetched config, so ingest only deposits you trust. ``expected_sha256`` pins the
        integrity of the fetched bundle zip.

        Parameters
        ----------
        doi : str or None
            The bundle's DOI, for example ``'10.5281/zenodo.123456'``. Give either
            ``doi`` or ``pid``.
        pid : str or None
            The host-native id, either a Zenodo record id or a HydroShare resource id.
        host : {'zenodo', 'hydroshare'}
            Required, with no default. The sibling case-study fetch defaults to
            hydroshare, and DOI entry points with opposite host defaults would be
            a trap.
        expected_sha256 : str or None
            Sha256 pin on the fetched bundle zip.
        target_dir : Path or None
            Directory to fetch into. Defaults to a fresh temporary directory.
        software_dir : Path or None
            Target-side directory for the toolkit-owned SWMM and TRITON build
            directories. Defaults to ``{bundle_root}/software``. The directories are build
            outputs the toolkit creates at setup and no bundled inputs, and they
            must be non-null for ``TRITONSWMM_system`` to construct.
        hpc_system_config_yaml : Path or None
            Path to your cluster's ``hpc_system_config.yaml``. The file is read only from
            this argument. No environment variable is consulted, and None means no HPC
            config, the native path. The bundle never carries the file, because the file describes
            the cluster of the reproducer, including the partitions, the account, and the container-image
            directory. The config is required for a container-mode bundle, because the
            ContainerSpec that renders ``apptainer exec {sif}`` lives on the config.
            Start from the shape sketched in the bundle's ``hpc_system_config.template.yaml``.

            On the container path ``from_doi`` writes a derived copy at
            ``{software_dir}/hpc_system_config.resolved.yaml`` whose
            ``container.sif_root`` names the directory this run resolves the images
            under, and hands the analysis that path. A derived file is required, and an
            in-memory edit fails, because every downstream consumer re-loads the YAML
            from the path, including ``run_simulation_runner.main``, so an in-memory
            repoint would never reach the ``apptainer exec`` invocation in
            ``run_simulation.prepare_simulation_command``. Your original config is
            never modified. How the images arrive under that root is the
            ``sif_build_config_yaml`` entry below.
        validate : bool, default True
            Run preflight validation on the reconstituted experiment before returning,
            mirroring ``Toolkit.from_configs``. Validation makes a container-mode
            bundle fail closed, with no silent degradation to a native run, because
            ``preflight_validate`` calls ``_validate_container_config``. The function errors
            when ``execution_environment == "container"`` and no ContainerSpec
            resolves. Without the config the workflow builder sets an empty container prefix
            in ``SnakemakeWorkflowBuilder.__init__`` and the experiment runs natively
            while reporting success. Pass False only to inspect a bundle you do not
            intend to run.
        sif_build_config_yaml : Path or None, default None
            The reproducer's ``sif_build_config``, covering the build venue and resources. REQUIRED when the
            bundle's carried images are not already present under the reproducer's
            ``container.sif_root``: each missing image is REBUILT through the same transaction
            the producer used, on THIS checkout. The checkout must be at the carried ``hhemt_sha``,
            and ``ConfigurationError`` refuses a different commit or a wheel install.
        """
        from hhemt.bundle._reprex import extract_reprex_bundle

        if not (doi or pid):
            raise ConfigurationError(
                field="doi",
                message="from_doi requires either `doi` or `pid`.",
                config_path=None,
            )
        if host not in ("zenodo", "hydroshare"):
            raise ConfigurationError(
                field="host",
                message=f"host must be 'zenodo' or 'hydroshare', got {host!r}.",
                config_path=None,
            )

        if target_dir is None:
            import tempfile

            target_dir = Path(tempfile.mkdtemp(prefix="hhemt_ingest_"))
        else:
            target_dir = Path(target_dir)
            target_dir.mkdir(parents=True, exist_ok=True)

        zip_path = cls._fetch_bundle_zip(
            host,
            doi=doi,
            pid=pid,
            res_identifier=pid,
            dest=target_dir,
            expected_sha256=expected_sha256,
        )
        bundle_root = extract_reprex_bundle(zip_path)
        return cls._reconstitute_from_bundle_root(
            bundle_root,
            software_dir=software_dir,
            hpc_system_config_yaml=hpc_system_config_yaml,
            validate=validate,
            sif_build_config_yaml=sif_build_config_yaml,
        )

    @classmethod
    def from_bundle_zip(
        cls,
        zip_path: Path,
        *,
        target_dir: Path | None = None,
        software_dir: Path | None = None,
        hpc_system_config_yaml: Path | None = None,
        validate: bool = True,
        sif_build_config_yaml: Path | None = None,
    ) -> "TRITON_SWMM_experiment":
        """Reconstitute a reprex bundle from a LOCAL zip and return a runnable experiment.

        The call needs no DOI and no network access.

        The deposited zip is reconstituted directly, so a reproducer can check the deposit end to end, and the
        producer can check the deposit before depositing the zip. Everything after the extraction follows the path of
        ``from_doi``, ``_reconstitute_from_bundle_root``. Both entry points therefore share the schema guard,
        the ``mainEntity`` gate, the materialize-or-fail input check, the container-image handling, and the
        validation.

        Parameters
        ----------
        zip_path : Path
            The emitted bundle zip. The call reads the zip and never modifies the zip.
        target_dir : Path or None
            Directory to extract into, as ``{target_dir}/{zip stem}``. An existing directory of that name is
            REPLACED, except when the directory holds the zip, is a filesystem root or the home directory, or holds
            the current working directory. A refused directory raises ``ProcessingError`` before anything is
            removed. None extracts beside the zip, as ``extract_reprex_bundle`` does for the emit-side facades.
        software_dir, hpc_system_config_yaml, validate, sif_build_config_yaml
            The same parameters as ``from_doi`` takes.
        """
        from hhemt.bundle._reprex import extract_reprex_bundle

        zip_path = Path(zip_path)
        if not zip_path.is_file():
            raise FileNotFoundError(f"bundle zip not found: {zip_path}")
        dest = None
        if target_dir is not None:
            target_dir = Path(target_dir)
            target_dir.mkdir(parents=True, exist_ok=True)
            dest = target_dir / zip_path.with_suffix("").name
        bundle_root = extract_reprex_bundle(zip_path, dest=dest)
        return cls._reconstitute_from_bundle_root(
            bundle_root,
            software_dir=software_dir,
            hpc_system_config_yaml=hpc_system_config_yaml,
            validate=validate,
            sif_build_config_yaml=sif_build_config_yaml,
        )

    @classmethod
    def _reconstitute_from_bundle_root(
        cls,
        bundle_root: Path,
        *,
        software_dir: Path | None,
        hpc_system_config_yaml: Path | None,
        validate: bool,
        sif_build_config_yaml: Path | None,
    ) -> "TRITON_SWMM_experiment":
        """The ONE post-extraction path of ``from_doi`` and ``from_bundle_zip``: validate the extracted bundle,
        reconstitute its configs, check its inputs and images, and return the runnable experiment."""
        from hhemt.bundle import Bundle
        from hhemt.bundle._emit import (
            reconstitute_runnable_analysis_config,
            reconstitute_runnable_config,
        )

        # Schema guard: raises BundleSchemaError on version skew, FileNotFoundError when
        # the directory carries no bundle_manifest.json.
        Bundle.from_directory(bundle_root)

        # Fail closed unless the crate names a runnable workflow (mainEntity).
        cls._assert_bundle_has_workflow(bundle_root)

        # Reconstitute the runnable config pair with bundle-relative paths resolved
        # absolute under bundle_root (system + analysis). software_dir points the
        # toolkit-owned build dirs at a writable target-side location (default
        # {bundle_root}/software) so TRITONSWMM_system constructs and run() can build
        # there — the render-path null-ing would raise at construction.
        system_config_path = reconstitute_runnable_config(
            bundle_root, software_dir=software_dir or (bundle_root / "software")
        )
        analysis_config_path = reconstitute_runnable_analysis_config(bundle_root)

        # Materialize-or-fail: a self-contained bundle carries every declared input, so
        # this passes; it fails closed (naming every absent input) on a malformed/partial
        # bundle. It runs before any config model is constructed over the reconstituted
        # YAML, so it is the first existence check these paths meet, and the only one that
        # fetches by-reference inputs and reports a missing one with its citation.
        cls._assert_declared_inputs_exist(system_config_path, analysis_config_path)

        # The HPC config is the reproducer's own and is never carried by the bundle.
        hpc_cfg_path = cls._resolve_hpc_system_config(hpc_system_config_yaml)

        # Resolve every carried image under the reproducer's container.sif_root (or
        # {software_dir}/sifs when the config names none), rebuilding any that is absent,
        # then point a DERIVED config copy at that root. Container-mode only — a native
        # bundle skips this block entirely, so a native ingest never needs an HPC config or
        # an image; a container-mode ingest given no HPC config is refused just below.
        cfg_analysis_dict = read_yaml(analysis_config_path)
        if cfg_analysis_dict.get("execution_environment") == "container":
            if hpc_cfg_path is None:
                raise ConfigurationError(
                    field="hpc_system_config_yaml",
                    message=(
                        "This bundle is container-mode (execution_environment='container') "
                        "but no hpc_system_config was supplied. The bundle deliberately does "
                        "not carry one, because it describes your own cluster: its partitions, "
                        "account and container-image directory. Pass hpc_system_config_yaml=... "
                        "(or `hhemt ingest --hpc-system-config ...`). "
                        f"Start from the shape sketched at {bundle_root}/hpc_system_config.template.yaml."
                    ),
                    config_path=None,
                )
            resolved_software_dir = software_dir or (bundle_root / "software")
            # The bundle carries the PRODUCER MANIFEST of every image its matrix
            # resolved to (bundle_manifest.json["sif_manifests"]). Place each at its identity path
            # under _sif_root (resolved just below), rebuilding any that is absent through the
            # same transaction on THIS checkout (which must be at the carried hhemt_sha), then write
            # a DERIVED config that carries sif_root. No .def and no source tree are carried.
            from hhemt.config.hpc_system import hpc_system_config as _hpc_model
            from hhemt.config.loaders import yaml_to_model

            _hpc_dict = read_yaml(hpc_cfg_path) or {}
            _sif_root = Path(
                (_hpc_dict.get("container") or {}).get("sif_root") or (resolved_software_dir / "sifs")
            ).resolve()
            _mf = bundle_root / "bundle_manifest.json"
            _carried = (json.loads(_mf.read_text()) or {}).get("sif_manifests") if _mf.is_file() else None
            if not _carried:
                raise ConfigurationError(
                    field="bundle_manifest.json",
                    message=(
                        "this container-mode bundle's bundle_manifest.json carries no sif_manifests "
                        "list, so the container images its simulations ran in cannot be identified. "
                        "Fetch an unmodified copy of the bundle, or ask its producer to re-emit it "
                        "with this toolkit version."
                    ),
                    config_path=None,
                )
            _cfg_hpc = yaml_to_model(hpc_cfg_path, _hpc_model)
            cls._assert_carried_covers_matrix(
                carried=_carried, cfg_hpc_system=_cfg_hpc, analysis_config_path=analysis_config_path
            )
            cls._place_or_rebuild_sifs(
                carried=_carried,
                sif_root=_sif_root,
                cfg_hpc_system=_cfg_hpc,
                sif_build_config_yaml=sif_build_config_yaml,
            )
            hpc_cfg_path = cls._set_sif_root(
                hpc_cfg_path,
                sif_root=_sif_root,
                target_path=resolved_software_dir / "hpc_system_config.resolved.yaml",
            )

        exp = cls(
            system_config_path,
            analysis_config_path,
            case_name=None,
            hpc_system_config_yaml=hpc_cfg_path,
        )
        exp.bundle_root = bundle_root
        # Fail closed on an unrunnable reconstitution — notably a container-mode bundle
        # whose ContainerSpec does not resolve, which would otherwise run NATIVELY and
        # report success, because `SnakemakeWorkflowBuilder.__init__` leaves the
        # container prefix empty in that case. Mirrors the preflight-validation block
        # in `Toolkit.from_configs`; sanctioned by `analysis.validate`, whose docstring
        # states that "CLI/API entry points can call it automatically".
        if validate:
            exp.analysis.validate().raise_if_invalid()
        return exp

    @classmethod
    def _resolve_hpc_system_config(cls, override: Path | None = None) -> Path | None:
        """Resolve the reproducer's hpc_system_config, an external input the bundle never carries.

        ``override`` is the ONLY source: no environment variable is consulted, so the call
        that ran names the config it used. Returns None when ``override`` is None (the
        native path). Raises FileNotFoundError when ``override`` names a path that is not a
        file, so a typo fails loudly rather than silently degrading to native. Otherwise
        prints the path it chose and returns it resolved absolute.
        """
        if override is None:
            return None
        path = Path(override).expanduser()
        source = "hpc_system_config_yaml argument"
        if not path.is_file():
            raise FileNotFoundError(f"hpc_system_config not found at {path} (from {source}).")
        print(f"[Ingest] hpc_system_config: {path} (from {source})", flush=True)
        return path.resolve()

    @classmethod
    def _set_sif_root(cls, hpc_cfg_path: Path, *, sif_root: Path, target_path: Path) -> Path:
        """Write a DERIVED hpc_system_config whose ``container.sif_root`` names the
        directory the carried images were placed under, and return its path. The retired
        pointer keys (``sif_path``, ``sif_paths_by_arch``, ``sif_sha256``) are dropped so a
        config written before they were retired does not trip the hard refusal those keys
        now raise. A derived FILE is required:
        every downstream consumer re-loads the YAML from the path it is handed. The user's
        original config is never modified."""
        cfg = read_yaml(hpc_cfg_path)
        container = dict(cfg.get("container") or {})
        container["sif_root"] = str(Path(sif_root).resolve())
        for _retired in ("sif_path", "sif_paths_by_arch", "sif_sha256"):
            container.pop(_retired, None)
        cfg["container"] = container
        target_path.parent.mkdir(parents=True, exist_ok=True)
        write_yaml(cfg, target_path)
        print(
            f"[Ingest] container.sif_root -> {sif_root}\n"
            f"[Ingest]   derived config: {target_path} (your original is unmodified)",
            flush=True,
        )
        return target_path

    @classmethod
    def _assert_carried_covers_matrix(cls, *, carried: list[dict], cfg_hpc_system, analysis_config_path: Path) -> None:
        """Fail closed BEFORE any build: every partition the reproducer's matrix requires must be
        covered by a carried identity with the same ``(mpi_family, accel, gpu_hardware)`` — the
        exact replacement of the retired cross-family arch guard (no override flag: an image built
        for other hardware is a wrong image, not a warning)."""
        from hhemt.bundle._emit import _matrix_required_partitions
        from hhemt.config.analysis import analysis_config
        from hhemt.config.hpc_system import resolve_gpu_target
        from hhemt.config.loaders import yaml_to_model
        from hhemt.sif.identity import SifIdentity, derive_family

        cfg_analysis = yaml_to_model(analysis_config_path, analysis_config)
        cspec = getattr(cfg_hpc_system, "container", None)
        if cspec is None:
            raise ConfigurationError(
                field="container",
                message="container-mode ingest with no container: block in your hpc_system_config",
                config_path=None,
            )
        mpi, accel = derive_family(cspec)
        have = {(i.mpi_family, i.accel, i.gpu_hardware) for i in (SifIdentity.from_carried(m) for m in carried)}
        missing = []
        for part in sorted(_matrix_required_partitions(cfg_analysis, cfg_hpc_system)):
            hw = resolve_gpu_target(cfg_hpc_system, part)[0] if accel != "cpu" else None
            if (mpi, accel, hw) not in have:
                missing.append(f"partition {part!r} needs ({mpi}, {accel}, {hw or 'cpu'})")
        if missing:
            raise ConfigurationError(
                field="hpc_system_config",
                message=(
                    "the carried images do not cover your matrix: "
                    + "; ".join(missing)
                    + f". Carried: {sorted(have)}. Build for your hardware with hhemt build-sifs (a fresh "
                    "identity), or ingest on a partition whose hardware the bundle covers."
                ),
                config_path=None,
            )

    @classmethod
    def _place_or_rebuild_sifs(
        cls, *, carried: list[dict], sif_root: Path, cfg_hpc_system, sif_build_config_yaml: Path | None
    ) -> None:
        """For every carried manifest: keep an image already at its identity path under
        ``sif_root`` whose manifest records the carried digest; otherwise REBUILD it through the
        standard build DAG (``hhemt.sif.driver.run_build_dag``) on this checkout, refusing when
        the running toolkit is not at the carried ``hhemt_sha``. Runs the DAG in the FOREGROUND
        (an ingest is an operator action and `hhemt ingest` is its login-node driver); no
        experiment is submitted here."""
        from hhemt.config.loaders import yaml_to_model
        from hhemt.config.sif_build import sif_build_config
        from hhemt.sif.driver import run_build_dag
        from hhemt.sif.identity import SifIdentity, manifest_path, resolve_sif
        from hhemt.sif.plan import SifBuildPlan, live_sentinels
        from hhemt.sif.snakefile_generator import reconcile_sif_root, write_sif_snakefile
        from hhemt.validation import running_identity

        plan = SifBuildPlan()
        for m in carried:
            ident = SifIdentity.from_carried(m)
            sif = resolve_sif(sif_root, ident)
            man = manifest_path(sif)
            if sif.is_file() and man.is_file() and json.loads(man.read_text()).get("sha256") == m.get("sha256"):
                continue
            plan.entries[ident.key] = ident
            plan.covers[ident.key] = [("carried", ident.gpu_hardware or "cpu")]
        if not plan.entries:
            print(f"[Ingest] every carried image is present under {sif_root}", flush=True)
            return
        running = running_identity().sha
        wrong = sorted({i.hhemt_sha for i in plan.entries.values() if i.hhemt_sha != running})
        if wrong:
            raise ConfigurationError(
                field="toolkit",
                message=(
                    f"the carried images were built from hhemt {wrong[0][:12]} but the running toolkit is "
                    f"{(running or 'a wheel install (no sha)')[:12]}. Rebuilding an identical image requires a git "
                    f"checkout at that commit: git checkout {wrong[0]} && pip install -e . ; then re-run the ingest."
                ),
                config_path=None,
            )
        if sif_build_config_yaml is None:
            raise ConfigurationError(
                field="sif_build_config_yaml",
                message=(
                    f"{len(plan.entries)} carried image(s) are absent under {sif_root} and must be rebuilt; "
                    "pass sif_build_config_yaml=<your sif_build_config> (build partition/account/resources)."
                ),
                config_path=None,
            )
        cfg = yaml_to_model(Path(sif_build_config_yaml), sif_build_config)
        for key in plan.entries:
            if live_sentinels(sif_root, key):
                raise ConfigurationError(
                    field="sif_root",
                    message=f"identity {key} has a LIVE producer under {sif_root}; wait for it.",
                    config_path=None,
                )
        reconcile_sif_root(sif_root, walltime_min=cfg.walltime_min, planned_keys=set(plan.entries))
        snakefile = write_sif_snakefile(plan, sif_root=sif_root, build_host=cfg_hpc_system, sif_build_cfg=cfg)
        rc = run_build_dag(snakefile, sif_root=sif_root, keys=set(plan.entries))
        if rc != 0:
            raise ProcessingError(
                operation="ingest SIF build",
                filepath=snakefile,
                reason=f"the build DAG exited {rc}; see {sif_root}/_build and the SLURM logs",
            )
        still = [k for k, i in plan.entries.items() if not manifest_path(resolve_sif(sif_root, i)).is_file()]
        if still:
            raise ProcessingError(
                operation="ingest SIF build",
                filepath=sif_root,
                reason=f"the build DAG exited 0 but no manifest landed for {still}",
            )

    @classmethod
    def _fetch_bundle_zip(
        cls,
        host: str,
        *,
        doi: str | None = None,
        pid: str | None = None,
        res_identifier: str | None = None,
        dest: Path,
        expected_sha256: str | None = None,
    ) -> Path:
        """Fetch a deposit and locate the single reprex-bundle ``.zip`` within its
        payload root. Raises ``ProcessingError`` when zero or more than one candidate
        zip is present.

        A HydroShare resource that holds exactly one zip is fetched as that file alone, through
        ``_fetch_single_hydroshare_zip``, so the server builds no BagIt archive. Any other HydroShare resource
        goes through the bounded bag download of ``_fetch_deposit_files``."""
        hs = None
        key = res_identifier or pid
        if host == "hydroshare" and key:
            hs = cls._connect_to_hydroshare(key)
            direct_zip = cls._fetch_single_hydroshare_zip(
                key, dest=Path(dest), hs=hs, pinned=expected_sha256 is not None
            )
            if direct_zip is not None:
                if expected_sha256 is not None:
                    cls._verify_sha256(direct_zip, expected_sha256)
                return direct_zip
        payload_root = cls._fetch_deposit_files(
            host,
            doi=doi,
            pid=pid,
            res_identifier=res_identifier,
            dest=Path(dest),
            download_if_exists=True,
            hs=hs,
        )
        candidates = sorted(payload_root.rglob("*.zip"))
        if len(candidates) != 1:
            rel = [str(c.relative_to(payload_root)) for c in candidates]
            raise ProcessingError(
                operation="doi_ingest_bundle_zip",
                filepath=str(payload_root),
                reason=(f"expected exactly one bundle .zip in the fetched deposit, found {len(candidates)}: {rel}"),
            )
        zip_path = candidates[0]
        if expected_sha256 is not None:
            cls._verify_sha256(zip_path, expected_sha256)
        return zip_path

    @staticmethod
    def _verify_sha256(path: Path, expected_sha256: str) -> None:
        h = hashlib.sha256()
        with Path(path).open("rb") as fh:
            for chunk in iter(lambda: fh.read(1 << 20), b""):
                h.update(chunk)  # streaming read bounds peak RSS on multi-GB assets
        actual = h.hexdigest()
        if actual != expected_sha256:
            raise ProcessingError(
                operation="doi_ingest_sha256",
                filepath=str(path),
                reason=(f"sha256 mismatch on the fetched bundle: expected {expected_sha256}, got {actual}"),
            )

    @staticmethod
    def _assert_bundle_has_workflow(bundle_root: Path) -> None:
        """Fail closed unless the bundle's RO-Crate names a runnable workflow.

        Reads the crate ROOT entity's ``mainEntity`` ``@id`` (the placement
        ``metadata.upgrade_doc_to_workflow_run_crate`` writes) and verifies the
        referenced workflow file exists under ``bundle_root``. Each failure raises
        ``ProcessingError``: an emitted bundle with no crate (emit copies the crate only
        when the analysis directory has one), a crate with no root ``mainEntity`` (a plain RO-Crate
        rather than a Workflow-Run-Crate), or a ``mainEntity`` naming a workflow file the
        bundle does not carry. A data-only deposit never reaches this check: the only
        caller, ``from_doi``, runs ``Bundle.from_directory`` first, which refuses a
        directory with no ``bundle_manifest.json``. A key-presence test alone is a weaker
        gate than "this bundle carries a runnable workflow"."""
        crate_path = bundle_root / "ro-crate-metadata.json"
        if not crate_path.exists():
            raise ProcessingError(
                operation="doi_ingest_crate",
                filepath=str(crate_path),
                reason=(
                    "the fetched bundle carries no ro-crate-metadata.json, so it is not a "
                    "runnable reprex bundle. Ingest the DOI of a bundle deposited with "
                    "`hhemt publish --reprex-bundle`."
                ),
            )
        graph = json.loads(crate_path.read_text()).get("@graph", [])
        root = next((e for e in graph if e.get("@id") == "./"), None)
        main_entity = (root or {}).get("mainEntity")
        workflow_id = main_entity.get("@id") if isinstance(main_entity, dict) else None
        if not workflow_id:
            raise ProcessingError(
                operation="doi_ingest_crate",
                filepath=str(crate_path),
                reason=(
                    "the fetched crate's root entity has no `mainEntity` (it is not a "
                    "Workflow-Run-Crate), so the bundle names no runnable workflow. Ingest the "
                    "DOI of a bundle deposited with `hhemt publish --reprex-bundle`."
                ),
            )
        workflow_path = bundle_root / workflow_id
        if not workflow_path.exists():
            raise ProcessingError(
                operation="doi_ingest_crate",
                filepath=str(workflow_path),
                reason=(
                    f"the crate names a workflow mainEntity ({workflow_id}) but that "
                    f"file is absent from the bundle — the bundle does not carry a "
                    f"runnable workflow."
                ),
            )

    @classmethod
    def _materialize_input_deposits(cls, bundle_root: Path, missing: list[tuple[str, str]]) -> list[tuple[str, str]]:
        """Fetch the excluded inputs a bundle carries BY REFERENCE.

        This is outcome 2 of the three-outcome materialize gate. For each declared-but-absent
        input, look up its ``input_deposit`` block in ``bundle_manifest.json``:

        - block present WITH a ``contentUrl`` -> fetch to ``bundle_root/{relpath}`` and
          sha256-verify. A fetch error or a digest mismatch is a HARD failure — never a
          silent skip, because a silently-wrong input would produce plausible-looking
          garbage results hours later.
        - block present WITHOUT a ``contentUrl`` -> **referenced-but-unfetchable-by-design**
          (outcome 3). Left in the returned still-missing list, to be reported with its
          citation. This is the CORRECT terminal state for licensed/IP data, not a bug.
        - no block at all -> still missing (a genuinely broken bundle).

        The fetch routes through ``_fetch_file_by_url`` — the per-file URL seam — and NOT
        through ``_fetch_deposit_files``, which is a WHOLE-RECORD fetcher (its Zenodo arm
        loops every entry in ``files[]``; its HydroShare arm downloads the entire bag and
        returns a directory). Routing a per-input fetch through it would force a consumer to
        download the ENTIRE deposit to obtain ONE excluded input — defeating the purpose of
        an opt-out that exists precisely because the data is too large to ship.

        Returns:
            The inputs still missing after fetching, as ``(field, path)`` pairs.
        """
        manifest_path = bundle_root / "bundle_manifest.json"
        if not manifest_path.exists():
            return missing
        deposits = json.loads(manifest_path.read_text()).get("input_deposit") or []
        if not deposits:
            return missing

        # Key by the ABSOLUTE on-disk path the reconstituted cfg points at, so the lookup
        # matches what the gate found missing. `relpath` is emitted via the same
        # _rewrite_absolute_to_relative the cfg rewrite uses, so this join is exact.
        by_abspath = {str((bundle_root / d["relpath"]).resolve()): d for d in deposits}

        still_missing: list[tuple[str, str]] = []
        for field_name, path_str in missing:
            block = by_abspath.get(str(Path(path_str).resolve()))
            if block is None:
                still_missing.append((field_name, path_str))
                continue
            url = block.get("contentUrl")
            if not url:
                still_missing.append((field_name, path_str))  # outcome 3 — by design
                continue
            dest = bundle_root / block["relpath"]
            try:
                cls._fetch_file_by_url(url, dest, expected_sha256=block.get("sha256"))
            except Exception as exc:  # noqa: BLE001 — any fetch/digest failure is terminal
                raise ProcessingError(
                    operation="doi_ingest_input_deposit",
                    filepath=dest,
                    reason=(
                        f"the bundle carries '{field_name}' BY REFERENCE, but fetching it "
                        f"failed: {exc}\n"
                        f"  contentUrl: {url}\n"
                        f"  citation:   {block.get('citation', '(none)')}\n"
                        "The reference may have rotted. Obtain the file from the citation "
                        f"above and place it at {dest}, then re-run."
                    ),
                ) from exc
        return still_missing

    @classmethod
    def _assert_declared_inputs_exist(cls, system_config_path: Path, analysis_config_path: Path) -> None:
        """Fail-closed materialize gate: raise ``ProcessingError`` naming EVERY
        reconstituted input Path that does not exist on disk.

        The reconstituted configs carry ABSOLUTE resolved paths under ``bundle_root``.
        ``cfgBaseModel._check_paths_exist`` now runs in ``mode='after'`` and WOULD fire on
        these paths — but nothing constructs a model over them before this gate, for two
        independent reasons, and BOTH must hold for that to stay true. (1) The functions
        that produce them, ``reconstitute_runnable_config`` and
        ``reconstitute_runnable_analysis_config``, read the bundle archive with a bare
        ``yaml.safe_load`` and write it back with ``yaml.safe_dump`` — they construct no
        model, so no validator sees the values. (2) Each file's first model construction
        happens AFTER this gate has run: on the container path ``analysis_config.yaml`` is
        first loaded by ``yaml_to_model`` in ``_assert_carried_covers_matrix``, and
        otherwise by ``TRITONSWMM_analysis(...)``; ``system_config.yaml`` is first loaded
        by ``TRITONSWMM_system(...)``. This gate is therefore the FIRST existence check
        they meet (later model loads re-check existence), and it is the only one that
        fetches via ``contentUrl``, sha256-verifies, and reports citation + place-it-at.
        Do NOT read this as "every bundle-archive read is covered" — it is not, and the
        two bare reads above are the counterexamples. It is an ORDERING
        property of THIS call path.

        Only CARRIED-INPUT fields are checked (the same ``BUNDLE_RELATIVE`` family the
        self-contained harvest carries). The toolkit-owned build dirs
        (``IS_NONE_ACCEPTABLE`` — set by ``reconstitute_runnable_config`` to a
        not-yet-existing, existence-exempt target-side location) and the ``FORCED_DOT``
        bundle-root markers (``analysis_dir`` / ``system_directory``) are NOT inputs and
        are skipped — checking them would false-fail on a runnable bundle."""
        from hhemt.bundle._path_policy import (
            _PATH_FIELD_POLICY,
            PathPolicy,
            enumerate_path_fields,
            get_path_field,
            rebase_bundle_relative_paths,
        )
        from hhemt.config.analysis import analysis_config
        from hhemt.config.system import system_config

        carried = {
            PathPolicy.BUNDLE_RELATIVE,
            PathPolicy.BUNDLE_RELATIVE_OR_NONE,
            PathPolicy.BUNDLE_RELATIVE_LIST,
        }
        missing: list[tuple[str, str]] = []
        unreadable_shapefiles: list[str] = []

        def _check(data: dict, cfg_model: type, suffix: str = "") -> None:
            for name in enumerate_path_fields(cfg_model):
                if _PATH_FIELD_POLICY.get(name) not in carried:
                    continue
                value = get_path_field(data, name)
                if value is None:
                    continue
                for v in value if isinstance(value, list) else [value]:
                    if v is None:
                        continue
                    if not Path(v).exists():
                        missing.append((f"{name}{suffix}", str(v)))
                    else:
                        from hhemt.bundle._emit import shapefile_missing_required_sidecars

                        lacking = shapefile_missing_required_sidecars(Path(v))
                        if lacking:
                            unreadable_shapefiles.append(f"{name}{suffix}: {v} (no {' or '.join(lacking)} beside it)")

        _check(yaml.safe_load(Path(system_config_path).read_text()), system_config)
        _check(yaml.safe_load(Path(analysis_config_path).read_text()), analysis_config)

        # The sweep sheet's Path cells (bundle._sheet). The reconstituted analysis config names the carried sheet by an
        # absolute path under the bundle root, and each cell of it resolves against that root, so a cell whose file the
        # bundle does not carry is reported with its member and column and goes through the same deposit fetch.
        from hhemt.bundle._sheet import (
            SYSTEM_CONFIG_COLUMN,
            iter_path_cells,
            nonempty_cells,
            read_sensitivity_sheet,
        )

        analysis_data = yaml.safe_load(Path(analysis_config_path).read_text())
        sheet = analysis_data.get("sensitivity_analysis")
        if analysis_data.get("toggle_sensitivity_analysis") and sheet is not None and Path(sheet).is_file():
            sheet_bundle_root = Path(system_config_path).parent
            df = read_sensitivity_sheet(sheet, bundle_root=sheet_bundle_root)
            # Each member's own system config, and every input it names, resolved against the same bundle root.
            if SYSTEM_CONFIG_COLUMN in df.columns:
                for member, text in nonempty_cells(df, SYSTEM_CONFIG_COLUMN):
                    if not Path(text).is_file():
                        missing.append((f"{SYSTEM_CONFIG_COLUMN} (member {member})", text))
                        continue
                    raw = rebase_bundle_relative_paths(
                        yaml.safe_load(Path(text).read_text()), system_config, sheet_bundle_root.resolve()
                    )
                    _check(raw, system_config, f" (member {member})")
            for member, column, text in iter_path_cells(df):
                label = f"{column} (member {member})"
                if not Path(text).exists():
                    missing.append((label, text))
                    continue
                from hhemt.bundle._emit import shapefile_missing_required_sidecars

                lacking = shapefile_missing_required_sidecars(Path(text))
                if lacking:
                    unreadable_shapefiles.append(f"{label}: {text} (no {' or '.join(lacking)} beside it)")

        if unreadable_shapefiles:
            raise ProcessingError(
                operation="doi_ingest_inputs",
                filepath=None,
                reason=(
                    "the reconstituted experiment declares a shapefile whose reader sidecars are not in the "
                    "bundle, so it cannot be read. The deposit was made without them; obtain a bundle that carries "
                    "the .shx and .dbf beside each .shp, or place them next to the file.\n  "
                    + "\n  ".join(unreadable_shapefiles)
                ),
            )

        # Outcome 2 (fetchable): an absent input with an input_deposit block carrying a
        # contentUrl is fetched + sha256-verified here, BEFORE the fail-closed enumeration.
        # bundle_root is the configs' parent (both reconstituted configs sit at the root).
        if missing:
            bundle_root = Path(system_config_path).parent
            missing = cls._materialize_input_deposits(bundle_root, missing)

        if missing:
            # Outcome 3 (referenced-but-unfetchable-by-design) + genuinely-broken bundles.
            # Report each with its citation so the operator can actually obtain the file —
            # a bare "missing input" message is useless for licensed data, which is exactly
            # the case the exclude-config exists to serve.
            blocks: dict[str, dict] = {}
            manifest_path = Path(system_config_path).parent / "bundle_manifest.json"
            if manifest_path.exists():
                root = Path(system_config_path).parent
                for d in json.loads(manifest_path.read_text()).get("input_deposit") or []:
                    blocks[str((root / d["relpath"]).resolve())] = d

            lines: list[str] = []
            for name, path_str in sorted(missing):
                block = blocks.get(str(Path(path_str).resolve()))
                if block is None:
                    lines.append(f"{name}: {path_str}\n      (not carried, and no input_deposit record)")
                    continue
                lines.append(
                    f"{name}: {path_str}\n"
                    f"      REFERENCED, not carried (no direct download is available for it).\n"
                    f"      how to obtain: {block.get('citation', '(no citation supplied)')}\n"
                    + (f"      landing page:  {block['url']}\n" if block.get("url") else "")
                    + (f"      identifier:    {block['identifier']}\n" if block.get("identifier") else "")
                    + f"      sha256:        {block.get('sha256', '(none)')}\n"
                    f"      place it at:   {path_str}"
                )

            raise ProcessingError(
                operation="doi_ingest_inputs",
                filepath=None,
                reason=(
                    "the reconstituted experiment declares inputs that do not exist on "
                    "disk. Inputs marked REFERENCED were deliberately excluded from the bundle "
                    "(licensed, restricted, or oversized data the depositor could not "
                    "redistribute) — obtain each from its citation below and place it at "
                    "the stated path, then re-run. This is a fail-closed stop, not a "
                    "corrupt bundle.\n  " + "\n  ".join(lines)
                ),
            )

    @classmethod
    def _load_case_analysis_config(
        cls,
        case_name: str,
        analysis_config_template: str,
        cfg_system_yaml: Path,
        weather_events_to_simulate: str,
        analysis_description: str,
        hhemt_sha: str,
        example_data_dir: Path | None = None,
    ):
        """
        Load analysis config for any case study.

        Args:
            case_name: Case study name
            analysis_config_template: Analysis config template filename
            example_data_dir: Optional data directory override

        Returns:
            Path to generated analysis configuration YAML
        """
        filled_yaml_data = cls._fill_case_analysis_yaml(
            app_name=cnst.APP_NAME,
            case_name=case_name,
            analysis_config_template=analysis_config_template,
            example_data_dir=example_data_dir,
        )
        placeholder_weather_path = Path(filled_yaml_data["weather_events_to_simulate"])
        weatherpath = placeholder_weather_path.parent / weather_events_to_simulate
        filled_yaml_data["weather_events_to_simulate"] = str(weatherpath)
        filled_yaml_data["analysis_description"] = analysis_description
        filled_yaml_data["hhemt_sha"] = hhemt_sha  # over the template's non-40-hex placeholder; never defaulted
        cfg_system = load_system_config(cfg_system_yaml)
        analysis_id = filled_yaml_data["analysis_id"]
        cfg_yaml = Path(cfg_system.system_directory) / f"config_analysis_{analysis_id}.yaml"
        cfg_yaml.parent.mkdir(parents=True, exist_ok=True)
        write_yaml(filled_yaml_data, cfg_yaml)
        return cfg_yaml

    @classmethod
    def _fill_case_analysis_yaml(
        cls,
        app_name: str,
        case_name: str,
        analysis_config_template: str,
        example_data_dir: Path | None = None,
    ):
        """
        Fill analysis YAML template for any case study.

        Args:
            app_name: Application package name
            case_name: Case study name
            analysis_config_template: Analysis config template filename
            example_data_dir: Optional data directory override

        Returns:
            Filled YAML data as dictionary
        """
        mapping = cls._get_case_data_and_package_directory_mapping_dict(
            case_name=case_name,
            example_data_dir=example_data_dir,
        )
        cfg_template = cls._load_config_filepath(case_name, analysis_config_template)
        filled_yaml_data = cls._return_filled_template_yaml_dictionary(cfg_template, mapping)
        return filled_yaml_data

    @classmethod
    def _load_case_system_config(
        cls,
        case_name: str,
        system_config_template: str,
        case_config_filename: str,
        download_if_exists: bool,
        example_data_dir: Path | None = None,
        verbose: bool = True,
    ):
        """
        Load system configuration for any case study.

        Handles template filling, download from the case's host (HydroShare or Zenodo, per
        its case manifest), and config generation.

        Args:
            case_name: Case study name
            system_config_template: System config template filename
            case_config_filename: Case metadata filename
            download_if_exists: If True, re-download the case data from its host
            example_data_dir: Optional data directory override
            verbose: If True, print download messages

        Returns:
            Path to generated system configuration YAML
        """
        case_manifest = cls._load_case_manifest(case_name, case_config_filename)
        res_identifier = case_manifest.res_identifier
        mapping = cls._get_case_data_and_package_directory_mapping_dict(
            case_name=case_name,
            example_data_dir=example_data_dir,
        )
        cfg_template = cls._load_config_filepath(case_name, system_config_template)
        filled_yaml_data = cls._return_filled_template_yaml_dictionary(cfg_template, mapping)
        # PRE-DOWNLOAD: schema/enum/toggle-dependency validity only. The declared inputs
        # legitimately do not exist yet -- this call PRECEDES the download branch below
        # that creates them, so a `runnable` intent here is a deadlock: validating the
        # pre-download config is what would block the download that makes it valid.
        # The post-download `runnable` load two blocks down is the discharge.
        system_config.model_validate(filled_yaml_data, context={"existence": "template"})

        # download data if it doesn't exist
        if Path(mapping["DATA_DIR"]).exists() and not download_if_exists:
            pass
        else:
            if case_manifest.host == "zenodo":
                if verbose:
                    print(f"Download example data to {mapping['DATA_DIR']} using Zenodo")
                cls._download_data_from_zenodo(
                    case_manifest,
                    Path(mapping["HYDROSHARE_ROOT"]),
                    download_if_exists=download_if_exists,
                    expected_manifest=case_manifest.manifest,
                )
            else:
                if verbose:
                    print(f"Download example data to {mapping['DATA_DIR']} using HydroShare")
                hs = cls._connect_to_hydroshare(res_identifier)
                cls._download_data_from_hydroshare(
                    res_identifier,
                    Path(mapping["HYDROSHARE_ROOT"]),
                    hs,
                    download_if_exists=download_if_exists,
                    expected_manifest=case_manifest.manifest,
                )

        # POST-DOWNLOAD: the deferred existence obligation is discharged here. This is
        # the check that the fetch delivered what the config declares -- it has no
        # counterpart in the pre-fix code, where the validator was inert on the str
        # values a YAML load produces.
        load_system_config_from_dict(filled_yaml_data)

        cfg_yaml = Path(filled_yaml_data["system_directory"]) / "config_system.yaml"
        cfg_yaml.parent.mkdir(parents=True, exist_ok=True)
        write_yaml(filled_yaml_data, cfg_yaml)
        return cfg_yaml

    @classmethod
    def _get_case_data_and_package_directory_mapping_dict(
        cls,
        case_name: str,
        example_data_dir: Path | None = None,
    ):
        """
        Get directory mappings for any case study.

        Args:
            case_name: Case study name
            example_data_dir: Optional data directory override

        Returns:
            Dictionary with DATA_DIR, PACKAGE_DIR, HYDROSHARE_ROOT paths
        """
        if example_data_dir:
            root = example_data_dir
        else:
            root = get_package_data_root(cnst.APP_NAME)
        hydroshare_root_dir = root / "examples" / case_name
        data_dir = hydroshare_root_dir / "data" / "contents"
        package_dir = get_package_root(cnst.APP_NAME).parents[1] / "test_data" / case_name

        mapping = dict(
            DATA_DIR=str(data_dir),
            PACKAGE_DIR=str(package_dir),
            HYDROSHARE_ROOT=str(hydroshare_root_dir),
        )
        return mapping

    @classmethod
    def _load_config_filepath(cls, case_study_name: str, filename: str) -> Path:
        return files(cnst.APP_NAME).parents[1].joinpath(f"test_data/{case_study_name}/{filename}")  # type: ignore

    @classmethod
    def _load_case_manifest(cls, case_study_name: str, filename: str) -> CaseManifest:
        path = cls._load_config_filepath(case_study_name, filename)
        return CaseManifest.model_validate(read_yaml(path))

    @classmethod
    def _fetch_deposit_files(
        cls,
        host: str,
        *,
        doi: str | None = None,
        pid: str | None = None,
        res_identifier: str | None = None,
        dest: Path,
        expected_manifest: dict[str, str] | None = None,
        download_if_exists: bool = False,
        hs=None,
        validate: bool = True,
    ) -> Path:
        """Generic host-dispatched deposit fetch — the single implementation the
        case-study data fetch AND the bundle-zip ingestion both route through, so the two
        cannot drift in how they resolve, cache or verify a deposit. Returns the PAYLOAD
        ROOT: ``dest`` for Zenodo (flat files under their record keys), the extracted BAG
        ROOT (renamed to ``dest``) for HydroShare (deposited files under ``data/contents/``).
        The host-agnostic ``_verify_manifest`` checks the returned root against
        ``expected_manifest`` — always for HydroShare, and for Zenodo only when
        ``validate=True`` (the default). It reads each file in 1 MiB chunks so a multi-GB
        asset never sits whole in memory, and produces digests identical to a whole-file
        read.

        Contract points the seam owns: (i) host-key resolution — Zenodo resolves
        ``pid or doi.rsplit('zenodo.', 1)[-1]`` and rejects a non-numeric record id
        (it is interpolated into the records API URL); HydroShare keys on
        ``res_identifier or pid``. (ii) client construction — the seam connects via
        ``_connect_to_hydroshare`` internally unless a pre-connected ``hs`` is passed.
        (iii) caching — ``download_if_exists`` reproduces the early-return-if-present /
        ``fast_rmtree``-and-refetch behavior so ``from_case_study`` stays byte-behavioral.
        """
        dest = Path(dest)
        if host == "zenodo":
            recid = (pid or "").strip()
            if not recid and doi:
                recid = doi.rsplit("zenodo.", 1)[-1].strip()
            if not recid:
                raise ProcessingError(
                    operation="zenodo_resolve",
                    filepath=None,
                    reason=(f"cannot resolve a Zenodo record id from doi={doi!r} pid={pid!r}"),
                )
            if not re.fullmatch(r"[0-9]+", recid):
                raise ProcessingError(
                    operation="zenodo_resolve",
                    filepath=None,
                    reason=(
                        f"resolved Zenodo record id {recid!r} is not numeric; refusing "
                        f"to interpolate it into the records API URL"
                    ),
                )
            if dest.exists() and download_if_exists:
                fast_rmtree(dest)  # EXEMPT-DU: test-example-fixture
            if dest.exists() and not download_if_exists:
                return dest
            dest.mkdir(parents=True, exist_ok=True)
            import os  # host resolution mirrors publishing._ZenodoTarget.publish

            import requests  # explicit dep declared in pyproject

            base = os.environ.get("HHEMT_ZENODO_BASE_URL", "https://zenodo.org").rstrip("/")
            resp = requests.get(f"{base}/api/records/{recid}", timeout=60)
            if resp.status_code != 200:
                raise ProcessingError(
                    operation="zenodo_fetch",
                    filepath=None,
                    reason=f"Zenodo record {recid} returned HTTP {resp.status_code}",
                )
            for entry in resp.json().get("files", []):
                cls._fetch_file_by_url(entry["links"]["self"], dest / entry["key"])
            if validate:
                # host-agnostic sha256 (Zenodo md5 is advisory)
                cls._verify_manifest(dest, expected_manifest)
            return dest

        if host == "hydroshare":
            key = res_identifier or pid
            if not key:
                raise ProcessingError(
                    operation="hydroshare_resolve",
                    filepath=None,
                    reason="HydroShare fetch requires res_identifier or pid",
                )
            if dest.exists() and download_if_exists:
                fast_rmtree(dest)  # EXEMPT-DU: test-example-fixture
            if dest.exists() and not download_if_exists:
                return dest
            dest.parent.mkdir(parents=True, exist_ok=True)
            if hs is None:
                hs = cls._connect_to_hydroshare(key)
            hs_resource = hs.resource(key)
            zip_path = cls._download_hydroshare_bag(hs_resource, key, dest.parent)
            return cls._land_hydroshare_bag(zip_path, dest, expected_manifest=expected_manifest, validate=validate)

        raise ProcessingError(
            operation="deposit_fetch",
            filepath=None,
            reason=f"unknown deposit host {host!r} (expected 'zenodo' or 'hydroshare')",
        )

    @classmethod
    def _land_hydroshare_bag(
        cls, zip_path: Path, dest: Path, *, expected_manifest: dict[str, str] | None, validate: bool
    ) -> Path:
        """Extract the downloaded bag zip beside ``dest``, check the bag, and rename its root to ``dest``.

        The landing half of the HydroShare arm of ``_fetch_deposit_files``, split out so the extraction and the checks
        are run over a staged zip without a download. The zip sits in ``dest.parent``, where the download saves it;
        it is removed once the bag is at ``dest``. Returns ``dest``.
        """
        # Threaded extract (same files and bytes as extractall) because a Bag holds many
        # small files and creating them serially is the cost on a shared file system.
        extract_zip(zip_path, dest.parent)
        with ZipFile(zip_path, "r") as z:
            top_level_dirs = {Path(f).parts[0] for f in z.namelist() if Path(f).parts}
        if len(top_level_dirs) == 1:
            bag_root = dest.parent / next(iter(top_level_dirs))
        else:
            raise ProcessingError(
                operation="hydroshare_bag_extract",
                filepath=str(zip_path),
                reason=("ZIP has multiple top-level folders; cannot determine Bag root."),
            )
        if validate:
            cls._validate_hydroshare_bag(bag_root, pinned=bool(expected_manifest))
        cls._verify_manifest(bag_root, expected_manifest)
        bag_root.rename(dest)
        zip_path.unlink()  # EXEMPT-DU: test-example-fixture
        return dest

    #: The environment variable that sets how many seconds a HydroShare fetch waits for the server to
    #: build the BagIt archive of a resource.
    _HYDROSHARE_BAG_TIMEOUT_ENV = "HHEMT_HYDROSHARE_BAG_TIMEOUT_S"
    _HYDROSHARE_BAG_TIMEOUT_DEFAULT_S = 600.0
    _HYDROSHARE_BAG_POLL_INTERVAL_S = 10.0

    @classmethod
    def _hydroshare_bag_timeout_s(cls) -> float:
        """Return the seconds a HydroShare fetch waits for a bag, read from ``HHEMT_HYDROSHARE_BAG_TIMEOUT_S``.

        An unset or blank variable gives ``_HYDROSHARE_BAG_TIMEOUT_DEFAULT_S``. A value that is not a finite
        number above zero raises ``ConfigurationError``.
        """
        import os

        raw = os.environ.get(cls._HYDROSHARE_BAG_TIMEOUT_ENV, "").strip()
        if not raw:
            return cls._HYDROSHARE_BAG_TIMEOUT_DEFAULT_S
        try:
            value = float(raw)
        except ValueError:
            value = float("nan")
        if not 0 < value < float("inf"):
            raise ConfigurationError(
                field=cls._HYDROSHARE_BAG_TIMEOUT_ENV,
                message=f"must be a finite number of seconds above zero, got {raw!r}.",
                config_path=None,
            )
        return value

    @staticmethod
    def _hydroshare_session_and_bag_path(hs_resource):
        """Return the HTTP session and the bag endpoint path of an ``hsclient`` resource.

        This is the only place that reads the private ``_hs_session`` and ``_hsapi_path`` attributes. They are
        needed because ``Resource.download`` calls itself again until the server has built the archive, with no
        limit, so the wait cannot be bounded from outside it. A test pins that the installed ``hsclient`` still
        exposes both attributes and the session calls that ``_download_hydroshare_bag`` makes.
        """
        return hs_resource._hs_session, hs_resource._hsapi_path

    @classmethod
    def _download_hydroshare_bag(cls, hs_resource, res_identifier: str, save_dir: Path) -> Path:
        """Download the BagIt archive of a HydroShare resource, waiting at most a bounded time for the server.

        HydroShare builds the archive asynchronously. Until the archive exists, a GET of the resource answers
        HTTP 200 with a JSON body that carries ``bag_status``, ``status`` and ``task_id``, and ``hsclient``'s
        own ``Resource.download`` answers by sleeping and calling itself again with no limit. This method polls
        the same endpoint through the same session and stops at the deadline that
        ``HHEMT_HYDROSHARE_BAG_TIMEOUT_S`` sets (``_HYDROSHARE_BAG_TIMEOUT_DEFAULT_S`` when unset), and then raises
        ``ProcessingError`` that names the resource, the last status and task id the server reported, and the
        deadline. Returns the path of the saved zip.
        """
        timeout_s = cls._hydroshare_bag_timeout_s()
        session, path = cls._hydroshare_session_and_bag_path(hs_resource)
        return cls._poll_for_bag(session, path, res_identifier, save_dir, timeout_s)

    @classmethod
    def _poll_for_bag(cls, session, path: str, res_identifier: str, save_dir: Path, timeout_s: float) -> Path:
        """Poll ``path`` through ``session`` until the bag zip is served or ``timeout_s`` has passed.

        The waiting half of ``_download_hydroshare_bag``, split out so the deadline and the message it raises are
        checked over a stand-in session without a network connection. Returns the path of the saved zip.
        """
        started = time.monotonic()
        while True:
            response = session.get(path, status_code=200, allow_redirects=True, timeout=60)
            if response.headers.get("Content-Type") in ("application/zip", "binary/octet-stream"):
                zip_name = path if path.endswith(".zip") else f"{path}.zip"
                return Path(session.write_file(zip_name, response.content, str(save_dir)))
            remaining = timeout_s - (time.monotonic() - started)
            if remaining <= 0:
                try:
                    body = response.json()
                except ValueError:
                    body = {}
                if not isinstance(body, dict):
                    body = {}
                raise ProcessingError(
                    operation="hydroshare_bag_wait",
                    filepath=None,
                    reason=(
                        f"HydroShare resource {res_identifier} was still building its BagIt archive after "
                        f"{timeout_s:g} s (the server last reported bag_status={body.get('bag_status')!r}, "
                        f"status={body.get('status')!r}, task_id={body.get('task_id')!r}). The server builds the "
                        f"archive asynchronously and a large resource takes longer. Fetch again later, or set "
                        f"{cls._HYDROSHARE_BAG_TIMEOUT_ENV} to a larger number of seconds."
                    ),
                )
            time.sleep(min(cls._HYDROSHARE_BAG_POLL_INTERVAL_S, remaining))

    @classmethod
    def _fetch_single_hydroshare_zip(cls, res_identifier: str | None, *, dest: Path, hs, pinned: bool) -> Path | None:
        """Download the one zip of a HydroShare resource directly, with no BagIt archive, or return None.

        A resource that holds exactly one ``.zip`` file serves that file through a single GET, so the server
        builds no archive and the fetch needs no wait. ``None`` means the resource does not have that shape
        (no zip, several zips, no resource id, or a file listing that lacks a checksum), and the caller falls
        back to the bounded bag download.

        The md5 that HydroShare lists for the file is checked against the downloaded bytes. HydroShare lists
        a multipart etag instead of an md5 for a file above 5 MiB, and an etag checks nothing, so such a file
        is refused unless ``pinned`` is true, meaning the caller checks a sha256 of the zip itself. A pinned
        multipart-etag zip is accepted here, where the bag path refuses it, because the sha256 of the whole zip is a
        stronger check than the md5 of the bag manifest.
        """
        if not res_identifier:
            return None
        resource = hs.resource(res_identifier)
        try:
            zips = [f for f in resource.files() if str(f).lower().endswith(".zip")]
        except KeyError:
            return None
        if len(zips) != 1:
            return None
        listed = zips[0]
        checksum = str(listed.checksum)
        plain_md5 = re.fullmatch(r"[0-9a-f]{32}", checksum) is not None
        if not plain_md5 and not pinned:
            raise ProcessingError(
                operation="hydroshare_file_verification",
                filepath=None,
                reason=(
                    f"HydroShare lists {str(listed)!r} of resource {res_identifier} with the checksum {checksum!r}, "
                    "which is not an md5 (HydroShare records a multipart etag for a file above 5 MiB). With no "
                    "sha256 of the zip there is no integrity check for it, so the fetch is refused. Supply the "
                    "sha256 of the bundle zip and fetch again."
                ),
            )
        dest.mkdir(parents=True, exist_ok=True)
        zip_path = Path(resource.file_download(str(listed), save_path=str(dest)))
        if plain_md5:
            digest = hashlib.md5()  # noqa: S324 — HydroShare lists md5 as the checksum of a file
            with zip_path.open("rb") as fh:
                for chunk in iter(lambda: fh.read(1 << 20), b""):
                    digest.update(chunk)
            if digest.hexdigest() != checksum:
                raise ProcessingError(
                    operation="hydroshare_file_verification",
                    filepath=str(zip_path),
                    reason=(
                        f"md5 mismatch on {str(listed)!r} of resource {res_identifier}: HydroShare lists "
                        f"{checksum}, the download has {digest.hexdigest()}."
                    ),
                )
        return zip_path

    # A multipart-upload etag: HydroShare records the S3 etag of a multi-part object (any file
    # above 5 MiB) in the bag's manifest-md5 where bagit expects a plain md5, so no md5 of such a
    # file can be checked against the bag. Hex digest, then ``-{part count}``.
    _MULTIPART_ETAG_RE = re.compile(r"-\d+$")

    @classmethod
    def _validate_hydroshare_bag(cls, bag_root: Path, *, pinned: bool) -> None:
        """Validate a fetched HydroShare bag; ``pinned`` is whether a sha256 manifest was supplied.

        PINNED (non-empty ``expected_manifest``): bagit's STRUCTURAL arm only
        (``completeness_only=True``: payload-oxum, no declared-but-missing and no
        undeclared payload file). The md5 payload arm is skipped, because the caller's
        ``_verify_manifest`` then reads every declared file against its sha256 and
        HydroShare cannot compute a plain md5 for a multi-part object, so the md5 arm fails
        a bag the manifest fully verifies (measured on the Norfolk case: the DEM above
        5 MiB). ``_verify_manifest`` runs unconditionally after this method.

        ABSENT (``None`` or empty): full bagit validation, and a manifest-md5 entry that is
        a multipart etag is refused as UNVERIFIABLE rather than skipped, because with no
        manifest the md5 arm is the only integrity check, and skipping it would turn the
        refusal of a corrupted deposit into acceptance (``_fetch_bundle_zip`` passes no
        manifest).
        """
        bag = bagit.Bag(str(bag_root))
        if pinned:
            try:
                bag.validate(completeness_only=True)
            except bagit.BagError as exc:
                raise ProcessingError(
                    operation="hydroshare_bag_validation",
                    filepath=str(bag_root),
                    reason=f"bagit structural validation failed (bag is incomplete or inconsistent): {exc}",
                ) from exc
            print(
                "Bag structure verified; payload integrity is checked against the case.yaml sha256 manifest.",
                flush=True,
            )
            return
        unverifiable = sorted(
            rel_path for rel_path, hashes in bag.entries.items() if cls._MULTIPART_ETAG_RE.search(hashes.get("md5", ""))
        )
        if unverifiable:
            shown = ", ".join(unverifiable[:5]) + (" ..." if len(unverifiable) > 5 else "")
            raise ProcessingError(
                operation="hydroshare_bag_validation",
                filepath=str(bag_root),
                reason=(
                    f"the deposit has {len(unverifiable)} file(s) with no checkable md5 (HydroShare records a "
                    f"multipart etag, not an md5, for a file above 5 MiB): {shown}. With no sha256 manifest "
                    "there is no integrity check for them, so the fetch is refused. Pin a case.yaml "
                    "manifest (python -m hhemt.generate_case_manifest) and fetch again."
                ),
            )
        if bag.is_valid():
            print("Bag verified! All bagit checksums match.", flush=True)
        else:
            raise ProcessingError(
                operation="hydroshare_bag_validation",
                filepath=str(bag_root),
                reason="bagit manifest validation failed (bag is not self-consistent).",
            )

    @classmethod
    def _fetch_file_by_url(cls, url: str, dest: Path, *, expected_sha256: str | None = None) -> Path:
        """Streaming 1 MiB-chunk download of a single URL to ``dest`` (the digest core).

        Used by the Zenodo per-file branch of ``_fetch_deposit_files`` AND by
        ``_materialize_input_deposits``'s fetch of an input the bundle carries by reference
        (its ``contentUrl``), which is a URL fetch that cannot be expressed through the
        ``(host, doi|pid)`` deposit signature. When ``expected_sha256`` is given, the
        downloaded file is sha256-verified and a mismatch raises ``ProcessingError``."""
        import requests  # explicit dep declared in pyproject

        dest = Path(dest)
        dest.parent.mkdir(parents=True, exist_ok=True)
        with requests.get(url, stream=True, timeout=600) as fr:
            fr.raise_for_status()
            with dest.open("wb") as fh:
                for chunk in fr.iter_content(chunk_size=1 << 20):
                    fh.write(chunk)
        if expected_sha256 is not None:
            cls._verify_sha256(dest, expected_sha256)
        return dest

    @classmethod
    def _download_data_from_hydroshare(
        cls,
        res_identifier: str,
        target: Path,
        hs,
        download_if_exists=False,
        validate=True,
        expected_manifest: dict[str, str] | None = None,
    ):
        """Thin wrapper preserving the case-study call site; delegates to the single
        ``_fetch_deposit_files`` seam (passing the already-connected ``hs`` so the
        seam does not reconnect)."""
        return cls._fetch_deposit_files(
            "hydroshare",
            res_identifier=res_identifier,
            dest=Path(target),
            expected_manifest=expected_manifest,
            download_if_exists=download_if_exists,
            hs=hs,
            validate=validate,
        )

    @classmethod
    def _verify_manifest(cls, bag_root: Path, expected_manifest: dict[str, str] | None) -> None:
        """Raise ProcessingError if any manifest-declared file is absent or sha256-mismatched.

        Keys in ``expected_manifest`` are POSIX paths relative to ``bag_root`` (the
        extracted bag root — the dir containing ``data/`` and the bagit control files, which
        ``_fetch_deposit_files`` then renames to ``dest``; for Zenodo it is ``dest``). This
        is the SAME key base ``generate_case_manifest.compute_manifest`` uses, so a
        manifest computed against the bag root verifies against the bag root. An empty
        or ``None`` manifest is a no-op (the Norfolk pre-population ``manifest: {}`` state).
        """
        if not expected_manifest:
            return
        for rel_name, expected_sha in expected_manifest.items():
            fpath = bag_root / rel_name
            if not fpath.exists():
                raise ProcessingError(
                    operation="case_manifest_verification",
                    filepath=str(fpath),
                    reason=f"file declared in case.yaml manifest is absent from the downloaded bag: {rel_name}",
                )
            h = hashlib.sha256()
            with fpath.open("rb") as fh:
                for chunk in iter(lambda: fh.read(1 << 20), b""):
                    h.update(chunk)
            actual_sha = h.hexdigest()  # streaming read bounds peak RSS on multi-GB assets
            if actual_sha != expected_sha:
                raise ProcessingError(
                    operation="case_manifest_verification",
                    filepath=str(fpath),
                    reason=(
                        f"sha256 mismatch for {rel_name}: expected {expected_sha}, got {actual_sha}. "
                        "The deposit may have been reorganized; "
                        "regenerate case.yaml via generate_case_manifest if intended."
                    ),
                )

    @classmethod
    def _connect_to_hydroshare(cls, res_identifier: str):
        """Return a HydroShare client able to read ``res_identifier``.

        Three tiers, cheapest and least-privileged first:

        1. **Anonymous** — a PUBLIC resource is downloadable with NO credentials
           (verified: GET /hsapi/resource/{id}/ returns 200 for a public resource).
        2. **Env-credentialed (non-interactive)** — when the anonymous read fails
           (a private/unshared resource) AND ``HHEMT_HYDROSHARE_USERNAME`` +
           ``HHEMT_HYDROSHARE_PASSWORD`` are set, authenticate with them. This is the
           symmetric read-side counterpart to ``publishing._HydroShareTarget.publish``
           (which already constructs ``HydroShare(username=…, password=…)`` from the same
           env vars), and it is what makes PRIVATE-resource retrieval work HEADLESSLY — in
           a batch job, on an HPC node, or in an automated test — none of which can answer
           an interactive prompt.
        3. **Interactive sign-in** — the last resort, for a human at a terminal with no env
           credentials configured.
        """
        if HydroShare is None:
            raise ProcessingError(
                operation="hydroshare_connect",
                filepath=None,
                reason=(
                    "hsclient, which hhemt requires, could not be imported, so this install is "
                    "incomplete; reinstall hhemt to restore it. Alternatively, download the data manually: "
                    f"https://www.hydroshare.org/resource/{res_identifier}/"
                ),
            )
        return cls._connect_with(HydroShare, res_identifier)

    @classmethod
    def _connect_with(cls, hydroshare, res_identifier: str):
        """The three-tier connection of ``_connect_to_hydroshare`` over ``hydroshare``, the client class to construct.

        Split out so the tiers (anonymous read, env credentials, interactive sign-in) are checked over a stand-in
        client without a network connection.
        """
        import os

        hs = hydroshare()  # no args -> unauthenticated requests.Session, no userInfo call
        try:
            hs.resource(res_identifier, validate=True)  # public read -> 200, no auth
            return hs
        except Exception as exc:  # noqa: BLE001 - hsclient raises bare Exception on non-200
            # Broad catch is deliberate: hsclient does not raise a typed auth error.
            # Preserve the original cause so a network failure or a misspelled
            # res_identifier is diagnosable rather than silently masked below.
            username = os.environ.get("HHEMT_HYDROSHARE_USERNAME")
            password = os.environ.get("HHEMT_HYDROSHARE_PASSWORD")
            if username and password:
                # Tier 2: non-interactive credentialed auth (private + headless).
                print(
                    f"Anonymous read of {res_identifier} failed ({exc!r}); "
                    "authenticating with HHEMT_HYDROSHARE_* credentials.",
                    flush=True,
                )
                try:
                    hs_auth = hydroshare(username=username, password=password)
                    hs_auth.resource(res_identifier, validate=True)
                except Exception as auth_exc:  # noqa: BLE001
                    raise RuntimeError(
                        f"HydroShare credentialed read of {res_identifier} failed "
                        f"({auth_exc!r}) after the anonymous read failed ({exc!r}). Check "
                        "HHEMT_HYDROSHARE_USERNAME / HHEMT_HYDROSHARE_PASSWORD and that the "
                        "account has access to the resource. (The username may be your bare "
                        "id or your full institutional email — try the other if one fails.)"
                    ) from auth_exc
                print("Authenticated to HydroShare with env credentials.", flush=True)
                return hs_auth
            # Tier 3: interactive sign-in — a human at a terminal, no env creds set.
            print(
                f"Anonymous read of {res_identifier} failed ({exc!r}); no "
                "HHEMT_HYDROSHARE_* credentials set — falling back to interactive sign-in.",
                flush=True,
            )
            try:
                hs.sign_in()
            except Exception as sign_in_exc:  # noqa: BLE001
                raise RuntimeError(
                    f"HydroShare sign-in failed after anonymous read of "
                    f"{res_identifier} failed ({exc!r}). For a headless/automated context, "
                    "set HHEMT_HYDROSHARE_USERNAME / HHEMT_HYDROSHARE_PASSWORD to avoid the "
                    "interactive prompt entirely."
                ) from sign_in_exc
            print("Signed into HydroShare successfully.", flush=True)
            return hs

    @classmethod
    def _download_data_from_zenodo(
        cls,
        case_manifest: "CaseManifest",
        target: Path,
        download_if_exists: bool = False,
        expected_manifest: dict[str, str] | None = None,
    ):
        """Thin wrapper preserving the case-study call site; delegates to the single
        ``_fetch_deposit_files`` seam. Resolves the Zenodo record id from
        ``case_manifest.doi`` (suffix after ``'zenodo.'``) or ``case_manifest.pid``,
        downloads each file, then runs the host-agnostic ``_verify_manifest``. Prefer a
        versioned DOI (pins one version)."""
        return cls._fetch_deposit_files(
            "zenodo",
            doi=case_manifest.doi,
            pid=case_manifest.pid,
            dest=Path(target),
            expected_manifest=expected_manifest,
            download_if_exists=download_if_exists,
        )

    @classmethod
    def _return_filled_template_yaml_dictionary(cls, cfg_template: Path, mapping: dict):
        cfg_filled = fill_template(cfg_template, mapping)
        try:
            cfg_filled_yaml = yaml.safe_load(cfg_filled)
        except Exception:
            print(cfg_filled)
            sys.exit("failed to load yaml")
        return cfg_filled_yaml


class NorfolkIreneExperiment:
    """
    Convenience wrapper for Norfolk coastal flooding case study.

    The class is a thin wrapper around TRITON_SWMM_experiment that provides
    Norfolk-specific defaults. The class makes loading the Norfolk example easy
    without remembering all the constant names.

    Examples
    --------
    ```python
    from hhemt.experiments import NorfolkIreneExperiment
    # hhemt_sha is the commit you run: `git rev-parse HEAD`
    norfolk = NorfolkIreneExperiment.load(hhemt_sha="REPLACE-WITH-THE-FULL-40-HEX-HHEMT-COMMIT")
    system = norfolk.system
    ```
    """

    @classmethod
    def load(
        cls,
        download_if_exists: bool = False,
        example_data_dir: Path | None = None,
        *,
        hhemt_sha: str,
    ) -> TRITON_SWMM_experiment:
        """
        Load Norfolk coastal flooding example.

        Parameters
        ----------
        download_if_exists : bool, default False
            Re-download the HydroShare data even when the data is already present.
        example_data_dir : Path or None
            Override for the data directory, when one is given.
        hhemt_sha : str
            REQUIRED and keyword-only. The FULL 40-hex hhemt commit this experiment runs.

        Returns
        -------
        TRITON_SWMM_experiment
            Instance with the Norfolk system loaded.
        """

        weather_events_to_simulate = "hurricane_irene_event_index.csv"
        analysis_description = "Single Simulation of Hurricane Irene 8-27-2011"

        return TRITON_SWMM_experiment.from_case_study(
            case_name=cnst.NORFOLK_EX,
            system_config_template=cnst.NORFOLK_SYSTEM_CONFIG,
            analysis_config_template=cnst.NORFOLK_ANALYSIS_CONFIG,
            case_config_filename=cnst.NORFOLK_CASE_CONFIG,
            weather_events_to_simulate=weather_events_to_simulate,
            analysis_description=analysis_description,
            hhemt_sha=hhemt_sha,
            download_if_exists=download_if_exists,
            example_data_dir=example_data_dir,
        )


class NorfolkObservedExperiment:
    """
    Convenience wrapper for observed event ensemble simulation.

    The class is a thin wrapper around TRITON_SWMM_experiment that provides
    Norfolk-specific defaults. The class makes loading the Norfolk example easy
    without remembering all the constant names.

    Examples
    --------
    ```python
    from hhemt.experiments import NorfolkObservedExperiment
    # hhemt_sha is the commit you run: `git rev-parse HEAD`
    norfolk = NorfolkObservedExperiment.load(hhemt_sha="REPLACE-WITH-THE-FULL-40-HEX-HHEMT-COMMIT")
    system = norfolk.system
    ```
    """

    @classmethod
    def load(
        cls,
        download_if_exists: bool = False,
        example_data_dir: Path | None = None,
        *,
        hhemt_sha: str,
    ) -> TRITON_SWMM_experiment:
        """
        Load the Norfolk observed-event ensemble of observed events from years with complete coverage.

        Parameters
        ----------
        download_if_exists : bool, default False
            Re-download the HydroShare data even when the data is already present.
        example_data_dir : Path or None
            Override for the data directory, when one is given.
        hhemt_sha : str
            REQUIRED and keyword-only. The FULL 40-hex hhemt commit this experiment runs.

        Returns
        -------
        TRITON_SWMM_experiment
            Instance with the Norfolk system loaded.
        """

        # Differs from NorfolkIreneExperiment.load only in the two analysis-config values
        # below: the weather-event index CSV and the analysis description.

        weather_events_to_simulate = "observed_event_events.csv"
        analysis_description = "Observed event ensemble"
        return TRITON_SWMM_experiment.from_case_study(
            case_name=cnst.NORFOLK_EX,
            system_config_template=cnst.NORFOLK_SYSTEM_CONFIG,
            analysis_config_template=cnst.NORFOLK_ANALYSIS_CONFIG,
            case_config_filename=cnst.NORFOLK_CASE_CONFIG,
            weather_events_to_simulate=weather_events_to_simulate,
            analysis_description=analysis_description,
            hhemt_sha=hhemt_sha,
            download_if_exists=download_if_exists,
            example_data_dir=example_data_dir,
        )
