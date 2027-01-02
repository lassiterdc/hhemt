"""The HEC-RAS family: the shared adapter class, its two-stage chain, the per-stage judge and the license records.

DR-1's family module for the HEC-RAS side of the seam. ``hecras2d`` and ``hecras2dloose`` subclass
:class:`HecrasAdapter`; what differs between keys is the descriptor and the input writer, so each key's module
declares those and this module owns everything else:

* the license declaration: one :class:`ProgramLicense` per program the preparation image installs (DR-9), in the
  recipe's order, and nothing else (``hecras-prepare.def``'s ``org.hhemt.licensed_programs`` label);
* the two-stage chain: ``prepare`` runs the static script under Wine in the preparation image (DR-2), ``solve`` runs
  HEC-RAS 7.0.2's native Linux ``RasUnsteady`` outside Wine (measurement record, ``hecras_7_0_2.native_solve``);
* the shared build (DR-5): terrain and meshed, preprocessed geometry, once per system and mesh setting, run by
  ``provision`` through :func:`hhemt.run_simulation.run_image_stage`;
* the measured branches (DR-12): each step the Rivanna measurement found without a working route is a refusal here,
  with the measurement's own words.

No module under ``hhemt.adapters`` imports ``ras_commander`` (SR-2); it runs only inside the preparation image.
"""

from __future__ import annotations

import hashlib
import json
import shlex
import shutil
import uuid
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from datetime import datetime, timedelta
from pathlib import Path
from typing import TYPE_CHECKING

from hhemt.adapters import _hecras_names as names
from hhemt.adapters import _hecras_project as hp
from hhemt.adapters import _hecras_solve as solve
from hhemt.adapters import base, launch_inputs
from hhemt.adapters.license import PROVISION_ROUTES, LicenseDeclaration, ProgramLicense
from hhemt.exceptions import ConfigurationError

if TYPE_CHECKING:
    import xarray as xr

    from hhemt.config.system import SolverImageEntry

#: The HEC-RAS release the license reading, the plan text and the preparation flags name (G17).
HECRAS_VERSION = "7.0.2"

#: The two launch stages, in order. The names are what ``solver_images`` is keyed by.
PREPARE_STAGE = "prepare"
SOLVE_STAGE = "solve"

#: The preparation image's Wine prefix tarball, as the user files it in the image (``hecras-prepare.def``, the
#: prefix-tarball route); untarred per run onto node-local disk.
PREFIX_TARBALL_IN_IMAGE = "/opt/hhemt/hecras/prefix.tgz"

#: Where the native solver lives inside a solve-stage image; an engine entry names its own directory.
NATIVE_SOLVER_IN_IMAGE = "/opt/hhemt/hecras/Linux/Linux"

#: The Ras.exe flags that make preprocessing also write the files the native Linux solver reads (7.x).
RAS_FLAGS = "-c -Linux"

#: The Ras.exe geometry-preprocess timeout the shared build allows. The preparation script's own default (600 s) is
#: too short for the 1.10 m terrain (1.66 M cells), whose plain-mesh preprocess exceeded it (measured on Rivanna).
SHARED_BUILD_TIMEOUT_S = 6 * 3600

#: The Ras.exe timeout the per-event plan step allows, passed by every HEC-RAS adapter. The preparation script's own
#: default (600 s) is too short at 1.10 m, where the plan step writes the geometry HDF and then runs past it.
EVENT_PREPARE_TIMEOUT_S = 6 * 3600

#: DR-12: the measured branches. Each is the measurement record's own finding (``hecras_7_0_2`` steps), quoted by the
#: refusal that implements it. Preflight reads the descriptor (mesh modes, initial-water sources, runoff sources);
#: these texts are what the adapter's own acts say when something reaches them anyway.
INITIAL_RASTER_REFUSAL = (
    "a supplied initial-water raster is not available: the Rivanna measurement found HEC-RAS 7.0.2 accepts an "
    "initial-condition results file silently and ignores it (the water surface of the run equals the dry start "
    "from the first output step), so only seed_from_open_water, written as one Initial Conditions Point per "
    "open-water polygon, can start the model"
)
RAIN_ON_GRID_REFUSAL = (
    "rain on the grid is not accepted: the Rivanna measurement of HEC-RAS 7.0.2 wrote no precipitation values from "
    "gridded NetCDF rain and the solver aborted in 0.1 s ('unable to open group ... group not found'). Use "
    "runoff_source swmm_hydrographs"
)
INITIAL_POINTS_REFUSAL = (
    "open-water seeding needs one Initial Conditions Point per open-water polygon (the measured fallback), and no "
    "text form for that record is written or measured yet"
)

#: The renderer kind under which every HEC-RAS descriptor declares its native-mesh peak group in
#: ``Descriptor.consolidated_groups`` (DR-3). The group is ``/{key}/mesh/summary``, the form
#: :func:`hhemt.regrid.is_mesh_group` admits, so :func:`hhemt.comparison.surface_fields` reads it.
MESH_SUMMARY_RENDERER = "native_mesh_summary"


def mesh_summary_group(key: str) -> str:
    """The analysis-tree group that holds adapter ``key``'s per-event peak results on its native mesh."""
    return f"/{key}/mesh/summary"


def mesh_summary_path(sim_folder, key: str) -> Path:
    """The per-scenario native-mesh store ``consolidate`` writes for ``key``; the analysis consolidation reads it."""
    return Path(sim_folder) / "processed" / f"{key}_mesh_summary.zarr"


def peak_mesh_fields(ds):
    """``ds`` without every variable and coordinate on the time axis: what an analysis-level mesh group keeps.

    The per-scenario store carries the output-print series beside the peaks; a series has a different length in every
    event, so only the face-valued peaks, the terrain record and the mesh itself reach the analysis tree.
    """
    from hhemt.adapters._hecras_results import TIME_DIM

    return ds.drop_dims(TIME_DIM)


# ----------------------------------------------------------------------------------------------------------------
# License records: exactly the programs hecras-prepare.def installs, in its order (DR-9, OD-29)
# ----------------------------------------------------------------------------------------------------------------

_READ = "2026-12-12"
_CONTAINER = frozenset({"container_image"})
_CONTAINER_OR_ENGINE = frozenset({"container_image", "user_supplied_binary"})


def _record(program, terms_name, terms_version, conditions, *, spdx=None, routes=_CONTAINER, status="conditional"):
    return ProgramLicense(
        program=program,
        terms_name=terms_name,
        terms_version=terms_version,
        date_read=_READ,
        status=status,
        permitted_routes=routes,
        acceptance_required=False,
        conditions=tuple(conditions),
        spdx=spdx,
    )


_BSD3 = (
    "Redistributions of source code must retain the above copyright notice, this list of conditions and the "
    "following disclaimer.",
    "Redistributions in binary form must reproduce the above copyright notice, this list of conditions and the "
    "following disclaimer in the documentation and/or other materials provided with the distribution.",
)
_MIT = (
    "The above copyright notice and this permission notice shall be included in all copies or substantial portions "
    "of the Software.",
)
_LGPL = (
    "Wine is free software; you can redistribute it and/or modify it under the terms of the GNU Lesser General "
    "Public License as published by the Free Software Foundation; either version 2.1 of the License, or (at your "
    "option) any later version.",
)

#: The recipe's ``org.hhemt.licensed_programs`` tokens, mapped to their reading, in the recipe's order.
LICENSED_PROGRAMS: Mapping[str, ProgramLicense] = {
    "wine": _record(
        "Wine (winehq-stable 11.0.0.0~jammy-1)",
        "GNU LGPL 2.1 or later (gitlab.winehq.org/wine/wine wine-11.0:LICENSE)",
        "wine-11.0:LICENSE",
        _LGPL,
        spdx="LGPL-2.1-or-later",
    ),
    "xvfb": _record(
        "Xvfb (X.Org X server)",
        "X.Org standard copyright (MIT variant), xserver COPYING",
        "xorg/xserver@master:COPYING",
        (
            "The above copyright notice and this permission notice (including the next paragraph) shall be included "
            "in all copies or substantial portions of the Software.",
        ),
        spdx="MIT",
    ),
    "python-windows": _record(
        "Python for Windows 3.11.9",
        "Python Software Foundation License Version 2 (cpython v3.11.9:LICENSE)",
        "python/cpython@v3.11.9:LICENSE",
        (
            "PSF's License Agreement and PSF's notice of copyright, i.e., \"Copyright (c) 2001 ... 2023 Python "
            'Software Foundation; All Rights Reserved" are retained in Python alone or in any derivative version '
            "prepared by Licensee.",
            "This License Agreement does not grant permission to use PSF trademarks or trade name in a trademark "
            "sense to endorse or promote products or services of Licensee, or any third party.",
        ),
        spdx="Python-2.0",
    ),
    "pip": _record(
        "pip (get-pip commit 9edf34e)", "MIT (pypa/pip 24.0 LICENSE.txt)", "pypa/pip@24.0:LICENSE.txt", _MIT, spdx="MIT"
    ),
    "ras-commander": _record(
        "ras-commander 0.126.0",
        "MIT (gpt-cmdr/ras-commander LICENSE, read from main; the 0.126.0 tag has no LICENSE file)",
        "gpt-cmdr/ras-commander@main:LICENSE",
        _MIT,
        spdx="MIT",
    ),
    "geopandas": _record(
        "geopandas (ras-commander[full] dependency)",
        "BSD 3-Clause (geopandas LICENSE.txt, main)",
        "geopandas/geopandas@main:LICENSE.txt",
        (
            *_BSD3,
            "Neither the name of GeoPandas nor the names of its contributors may be used to endorse or promote "
            "products derived from this software without specific prior written permission.",
        ),
        spdx="BSD-3-Clause",
    ),
    "rasterio": _record(
        "rasterio (ras-commander[full] dependency)",
        "BSD 3-Clause (rasterio LICENSE.txt, main)",
        "rasterio/rasterio@main:LICENSE.txt",
        (
            *_BSD3,
            "Neither the name of Mapbox nor the names of its contributors may be used to endorse or promote "
            "products derived from this software without specific prior written permission.",
        ),
        spdx="BSD-3-Clause",
    ),
    "scipy": _record(
        "scipy (ras-commander[full] dependency)",
        "BSD 3-Clause (scipy LICENSE.txt, main)",
        "scipy/scipy@main:LICENSE.txt",
        (
            "1. Redistributions of source code must retain the above copyright notice, this list of conditions and "
            "the following disclaimer.",
            "2. Redistributions in binary form must reproduce the above copyright notice, this list of conditions "
            "and the following disclaimer in the documentation and/or other materials provided with the "
            "distribution.",
            "3. Neither the name of the copyright holder nor the names of its contributors may be used to endorse "
            "or promote products derived from this software without specific prior written permission.",
        ),
        spdx="BSD-3-Clause",
    ),
    "psutil": _record(
        "psutil 7.2.2",
        "BSD 3-Clause (psutil release-7.2.2 LICENSE)",
        "giampaolo/psutil@release-7.2.2:LICENSE",
        (
            *_BSD3,
            "Neither the name of the psutil authors nor the names of its contributors may be used to endorse or "
            "promote products derived from this software without specific prior written permission.",
        ),
        spdx="BSD-3-Clause",
    ),
    "pythonnet": _record(
        "pythonnet 3.2.1",
        "MIT (pythonnet LICENSE, v3.0.5 tag; the 3.2.1 tag was not read)",
        "pythonnet/pythonnet@v3.0.5:LICENSE",
        _MIT,
        spdx="MIT",
    ),
    "winetricks": _record(
        "winetricks 20240105",
        "GNU LGPL 2.1 or later (Winetricks/winetricks 20240105, src/winetricks header)",
        "Winetricks/winetricks@20240105:src/winetricks",
        (
            "This program is free software; you can redistribute it and/or modify it under the terms of the GNU "
            "Lesser General Public License as published by the Free Software Foundation; either version 2.1 of the "
            "License, or (at your option) any later version.",
        ),
        spdx="LGPL-2.1-or-later",
    ),
    "dotnet48": _record(
        "Microsoft .NET Framework 4.8 (ndp48-x86-x64-allos-enu.exe, winetricks dotnet48)",
        "Microsoft Software Supplemental License Terms, .NET Framework and associated language packs for Microsoft "
        "Windows operating system (1033/eula.rtf of the installer)",
        "ndp48-x86-x64-allos-enu.exe sha256 95889d6d",
        (
            "If you are licensed to use Microsoft Windows operating system software (the software), you may use "
            "this supplement. You may not use it if you do not have a license for the software.",
            "distribute Distributable Code to run on a platform other than the Windows platform",
            "You may not alter any copyright, trademark or patent notice in the Distributable Code",
        ),
    ),
    "vcrun2019": _record(
        "Microsoft Visual C++ 2019 Runtime (vc_redist.x86.exe, winetricks vcrun2019)",
        "Microsoft Software License Terms, Microsoft Visual C++ 2019 Runtime (installer bundle, aka.ms/vs/16 build "
        "sha256 38c9437e; winetricks pins an earlier build of the same product)",
        "vc_redist.x86.exe sha256 38c9437e",
        (
            "You may install and use any number of copies of the software.",
            "reverse engineer, decompile or disassemble the software, or otherwise attempt to derive the source "
            "code for the software except, and only to the extent required by third party licensing terms "
            "governing the use of certain open source components that may be included in the software",
            "share, publish, rent or lease the software, or provide the software as a stand-alone offering for "
            "others to use, or transfer the software or this agreement to any third party.",
        ),
    ),
    "gdiplus": _record(
        "Microsoft GDI+ (gdiplus.dll of windows6.1-KB976932-X86.exe, winetricks gdiplus)",
        "Windows 7 Service Pack 1 package KB976932: the package carries no client license text of its own "
        '(its descriptor reads clientEULA=""); only its copyright notice was read',
        "windows6.1-KB976932-X86.exe sha256 e5449839",
        ("(c) Microsoft Corporation. All rights reserved.",),
    ),
    "corefonts": _record(
        "Microsoft core fonts (arial32.exe and its siblings, winetricks corefonts)",
        "End-User License Agreement for Microsoft Software (Microsoft TrueType Fonts), shipped in each font installer",
        "corefonts andale32.exe/arial32.exe EULA",
        (
            "Reproduction and Distribution. You may reproduce and distribute an unlimited number of copies of the "
            "SOFTWARE PRODUCT; provided that each copy shall be a true and complete copy, including all copyright "
            "and trademark notices, and shall be accompanied by a copy of this EULA. Copies of the SOFTWARE "
            "PRODUCT may not be distributed for profit either on a standalone basis or included as part of your "
            "own product.",
            "You may not rename, edit or create any derivative works from the SOFTWARE PRODUCT, other than "
            "subsetting when embedding them in documents.",
        ),
    ),
    "hec-ras": ProgramLicense(
        program="HEC-RAS 7.0.2",
        terms_name="Terms and Conditions of Use for HEC Software (hec.usace.army.mil terms_and_conditions.aspx)",
        terms_version="hec.usace.army.mil terms_and_conditions.aspx read 2026-12-12 for HEC-RAS 7.0.2",
        date_read=_READ,
        status="conditional",
        permitted_routes=_CONTAINER_OR_ENGINE,
        acceptance_required=True,
        conditions=(
            "By using HEC software you voluntarily accept the following terms and conditions.",
            "User may reproduce and distribute the HEC Software provided that the recipient agrees to the Terms and "
            "Conditions for Use noted herein.",
            "The HEC Software may not be modified, abridged, decompiled, disassembled, unobfuscated or reverse "
            "engineered.",
            "The name of the HEC Software must not be used to endorse or promote products derived from the HEC "
            "Software. Products derived from the HEC Software may not be called the HEC Software nor may any part "
            "of the HEC Software name appear within the name of derived products.",
            "No part of the HEC Software may be exported or re-exported in contravention of U.S. export laws or "
            "regulations.",
        ),
    ),
}

assert set(LICENSED_PROGRAMS) and all(r.permitted_routes <= PROVISION_ROUTES for r in LICENSED_PROGRAMS.values())

#: Terms acceptance (the user's) is read from ``solver_license_acceptance`` against this version.
HECRAS_TERMS_VERSION = LICENSED_PROGRAMS["hec-ras"].terms_version


def hecras_license_declaration(*extra: ProgramLicense) -> LicenseDeclaration:
    """The declaration of a HEC-RAS key: the recipe's programs in its order, then any ``extra`` of that key."""
    return LicenseDeclaration((*LICENSED_PROGRAMS.values(), *extra))


# ----------------------------------------------------------------------------------------------------------------
# Paths of a run: all under the scenario's sim folder, spelled once
# ----------------------------------------------------------------------------------------------------------------


def run_dir(scenario_or_run, output_dir: str = "out_hecras2d") -> Path:
    """The event's HEC-RAS project directory: ``{sim_folder}/{output_dir}``, the descriptor's ``output_dir`` of the key.

    Each key of the family runs in its own directory, so a plain and a loose member of one scenario never share files.
    """
    scen = getattr(scenario_or_run, "_scenario", scenario_or_run)
    return Path(scen.scen_paths.sim_folder) / output_dir


def shared_build_dir(
    system, mesh: hp.MeshSettings, grid: hp.PreparedGrid, source: str = "hydrology", extra: Sequence[str] = ()
) -> Path:
    """The once-per-system, once-per-mesh-setting build directory (DR-5), per inflow-line ``source`` (DR-7).

    The geometry holds one inflow line for every cell the runoff source can send water to, so two sources that
    name different cells (the hydrology outlets and the flooding nodes) are two builds, and a key never reads a
    geometry built for the other's lines. The stamp is total over the system-config inputs that change the bytes of
    the build (DR-1): the mesh, the prepared grid, the HEC-RAS release, the source and the effective roughness
    (:func:`roughness_identity`), so a changed roughness route or raster is a new build and never a silent reuse. It
    also holds the SHA-256 of the shipped preparation script (DR-9), so a build an earlier script made is never reused.
    ``extra`` is the adapter's :meth:`HecrasAdapter.shared_stamp_extra`: the SHA-256 of the terrain values it reads and,
    for ``hecras2dpipe``, of the SWMM file, each supplementary CSV and its pipe-node tables (DR-3).
    """
    stamped: list[object] = [
        mesh.mode,
        grid.__dict__,
        HECRAS_VERSION,
        source,
        roughness_identity(system.cfg_system),
        hp.preparation_script_sha256(),
    ]
    if mesh.mode == "variable":
        stamped.append(_variable_mesh_stamp(mesh))
    if extra:
        stamped.append(list(extra))
    stamp = hashlib.sha256(json.dumps(stamped, sort_keys=True).encode()).hexdigest()
    return Path(system.cfg_system.system_directory) / "hecras" / stamp[:16]


# ----------------------------------------------------------------------------------------------------------------
# The event's inputs (DR-2): one record, one writer
# ----------------------------------------------------------------------------------------------------------------


def expected_equation_texts(cfg_analysis, *, pipe: bool) -> dict[str, str]:
    """DR-7: per compiled-plan attribute, the text the configured equation set must be recorded as.

    The 2D set always; the pipe set when ``pipe`` (the key has a pipe network). An unset value, or one with no
    measured text, refuses.
    """
    expected = {}
    for field in ("hecras_equation_set", "hecras_pipe_equation_set")[: 2 if pipe else 1]:
        value = getattr(cfg_analysis, field, None)
        text = hp.EQUATION_SET_TEXTS[field].get(value)
        if text is None:
            raise ConfigurationError(
                field=f"analysis.{field}",
                message=f"{field} is {value!r}, which is unset or has no measured HEC-RAS text",
                fix_hint=f"set {field} to one of {sorted(hp.EQUATION_SET_TEXTS[field])}",
            )
        expected[hp.EQUATION_ATTRIBUTES[field]] = text
    return expected


def event_prepare_params(equation_sets: Mapping[str, str]) -> dict:
    """The event-prepare parameters of the preparation script, without the run's paths (the writer adds those)."""
    return {
        "stage": "event_prepare",
        "ras_version": HECRAS_VERSION,
        "plan": names.PLAN_NUMBER,
        "geometry": names.GEOMETRY_NUMBER,
        "ras_flags": RAS_FLAGS,
        "ras_timeout_s": EVENT_PREPARE_TIMEOUT_S,
        "equation_sets": dict(equation_sets),
    }


@dataclass(frozen=True)
class EventInputs:
    """Everything an event's input writer consumes (DR-2): the record :meth:`HecrasAdapter.event_inputs` returns.

    The writer (:meth:`HecrasAdapter.write_event_inputs`) takes this record and nothing else, so two events whose
    records are equal write equal files, and :meth:`stamp` is a function of every value the files depend on: a new
    writer input enters the stamp by entering the record.

    ``shared_build`` is the name of the shared-build directory (DR-1); ``unsteady_settings``, ``start`` and ``end``
    are the plan's numbers (``start`` and ``end`` ISO text, after the hydrograph clip); ``files`` maps the name of
    each per-event input file read to its SHA-256; ``unsteady_text`` and ``plan_text`` are the two rendered project
    files; ``prepare_params`` are the event-prepare parameters without paths; ``script_sha256`` is the staged
    preparation script's SHA-256; ``compute_params`` are a key's further compute-stage parameters, or ``None``.
    """

    shared_build: str
    unsteady_settings: dict
    start: str
    end: str
    files: dict
    unsteady_text: str
    plan_text: str
    prepare_params: dict
    script_sha256: str
    compute_params: dict | None = None

    def stamp(self) -> str:
        """The SHA-256 of this record's canonical JSON: the input stamp a model's log carries."""
        return hashlib.sha256(json.dumps(asdict(self), sort_keys=True).encode()).hexdigest()


def file_sha256(path: Path) -> str:
    """The SHA-256 of the file at ``path``, read in blocks."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


# ----------------------------------------------------------------------------------------------------------------
# Stage vectors
# ----------------------------------------------------------------------------------------------------------------


def prepare_stage_script(folder: Path, params_name: str, *, record_names: Sequence[str] = ()) -> str:
    """The ``bash -c`` body of the preparation stage: node-local prefix, then the static script under Wine (DR-2).

    The measured route (``hecras-prepare.def``): untar the prefix tarball onto node-local disk, ``WINEPREFIX`` at it,
    ``WINEDLLOVERRIDES`` unset (a .NET program such as RasProcess.exe needs mscoree and mshtml), run the script with
    the image's Windows Python under ``xvfb-run``. The measurement bound the prefix at ``/wp``; this vector uses the
    per-job directory itself and is not measured at another path.

    ``record_names`` are the launch inputs the stage records after the script exits 0 (:mod:`launch_inputs`), and an
    earlier record is removed before anything runs; with none named (the shared build) no record is touched.
    """
    z = f"Z:{folder}".replace("/", "\\")
    body = (
        "set -eu; "
        + (launch_inputs.removal_script(folder) if record_names else "")
        + 'WP="$(mktemp -d "${TMPDIR:-/tmp}/hhemt_wp.XXXXXX")"; trap \'rm -rf "$WP"\' EXIT; '
        f'tar xzf {shlex.quote(PREFIX_TARBALL_IN_IMAGE)} -C "$WP"; '
        'export WINEPREFIX="$WP" WINEDEBUG=-all WINEARCH=win64 DISPLAY=; unset WINEDLLOVERRIDES; '
        'PY="$(find "$WP/drive_c" -iname python.exe -path "*Python311*" | grep -v venv | head -n 1)"; '
        # The prefix tarball's Python311/GDAL symlink targets the build-time /wp; re-point it at this job's prefix.
        'ln -sfn "$WP/drive_c/Program Files (x86)/HEC/HEC-RAS/7.0.2/GDAL" "$(dirname "$PY")/GDAL"; '
        f'xvfb-run -a wine "$PY" "{z}\\hecras_prepare.py" "{z}\\{params_name}"'
    )
    return f"{body}; {launch_inputs.write_script(folder, record_names)}" if record_names else body


def solve_threads(cfg_analysis) -> int:
    """Threads a HEC-RAS solve uses: ``hecras_threads``, else ``n_omp_threads``, else 1."""
    return int(getattr(cfg_analysis, "hecras_threads", None) or getattr(cfg_analysis, "n_omp_threads", None) or 1)


#: The stage-0 refusal script: a storm whose preparation stage 0 is not COMPLETE is refused instead of prepared.
LAUNCH_INPUTS_INCOMPLETE_REFUSAL = (
    'echo "REFUSED: launch stage 0 (prepare) is not COMPLETE for this scenario; refusing to prepare or solve" >&2; '
    "exit 1"
)

#: The stage-0 script of a launch that must solve the pinned inputs: the COMPLETE preparation changes no file.
LAUNCH_INPUTS_KEPT_NOTICE = (
    'echo "launch stage 0 (prepare) is COMPLETE; the prepared launch inputs are left as they are"'
)


def stage_entries(cfg_system, key: str) -> Mapping[str, SolverImageEntry]:
    """The ``solver_images`` entries of ``key`` by stage name; a stage with none refuses, naming it."""
    entries = (getattr(cfg_system, "solver_images", None) or {}).get(key) or {}
    missing = [name for name in (PREPARE_STAGE, SOLVE_STAGE) if name not in entries]
    if missing:
        raise ConfigurationError(
            field=f"solver_images.{key}",
            message=f"adapter {key!r} names no image or engine for launch stage(s) {missing}",
            fix_hint=f"File the image with `hhemt import-image`; name it under solver_images.{key}.{missing[0]}",
        )
    return entries


# ----------------------------------------------------------------------------------------------------------------
# The adapter
# ----------------------------------------------------------------------------------------------------------------


class HecrasAdapter:
    """The seam's adapter for HEC-RAS 2D: shared build in provision, event preprocessing, native solve."""

    #: Overridden by each key's module (its key, flag and descriptor).
    KEY = ""
    COMPILE_FLAG = ""

    def declare(self) -> base.Descriptor:  # pragma: no cover - subclasses declare
        raise NotImplementedError

    # --- provision: the shared build (DR-5) ---------------------------------------------------------------------

    def provision(self, system) -> None:
        """Assert the shared build exists, or run it when this invocation was asked to (``COMPILE_FLAG``).

        ``system.requested_builds`` is set only by ``setup_workflow`` from its compile flags, so every other caller
        gets the assertion, which names the flag.
        """
        key = self.declare().key
        mesh = _mesh_settings(system.cfg_system)
        grid = prepared_grid(system)
        source = self.inflow_source()
        folder = shared_build_dir(system, mesh, grid, source, self.shared_stamp_extra(system))
        if key in getattr(system, "requested_builds", frozenset()):
            from hhemt.run_simulation import run_image_stage

            build_shared(
                system,
                key,
                mesh,
                grid,
                folder,
                run_stage=run_image_stage,
                recompile=getattr(system, "recompile_if_already_done", False),
                **self.shared_build_options(system),
            )
        if not shared_build_complete(folder):
            raise ValueError(
                f"the HEC-RAS shared build for {key!r} does not exist at {folder}; "
                f"run setup with {self.COMPILE_FLAG} to build the terrain and the preprocessed geometry"
            )
        record_adapter_terrain(system, key)

    def shared_stamp_extra(self, system, analysis=None) -> list[str]:
        """A key's further inputs to its shared build's directory stamp: the values of the terrain it reads, so a
        changed DEM on the same grid is a new build."""
        return [f"terrain:{terrain_sha256(adapter_terrain(system, self.declare().key, analysis))}"]

    def shared_build_options(self, system) -> dict:
        """A key's keyword arguments to :func:`build_shared`: its geometry writer, its post-preparation check."""
        return {}

    def results_hdf(self, folder: Path) -> Path:
        """The plan HDF a finished solve leaves: the published name (a key on another route overrides)."""
        return names.solved_hdf(folder)

    def inflow_source(self) -> str:
        """The runoff source whose cells the shared geometry gets inflow lines for (DR-7): the descriptor's own."""
        return self.declare().runoff_sources["swmm_hydrographs"]

    # --- build_inputs: the event's plan (DR-2: a record, then a writer that takes only the record) ----------------

    def event_inputs(self, scenario) -> EventInputs | None:  # pragma: no cover - the record is the key's own
        """The record every value of this event's input files comes from, or ``None`` when this key writes none."""
        raise NotImplementedError

    def build_inputs(self, scenario) -> None:
        """Write the event's inputs from its record: the shared build copied, the plan, hydrographs and parameters."""
        record = self.event_inputs(scenario)
        if record is not None:
            self.write_event_inputs(scenario, record)

    def input_stamp(self, scenario) -> str | None:
        """The stamp of the inputs :meth:`build_inputs` consumes (DR-2); ``None`` when this key writes none here."""
        record = self.event_inputs(scenario)
        return None if record is None else record.stamp()

    def write_event_inputs(self, scenario, record: EventInputs) -> None:
        """Copy the shared build into the event's folder and write the plan, unsteady text and parameters of ``record``.

        Nothing is rebuilt per event: the terrain and the preprocessed geometry are copied from the shared build, and
        the preparation stage preprocesses only the plan. This reads no value but the record's.
        """
        cfg_system = scenario._system.cfg_system
        shared = Path(cfg_system.system_directory) / "hecras" / record.shared_build
        folder = run_dir(scenario, self.declare().output_dir)
        if folder.exists():
            shutil.rmtree(folder)
        shutil.copytree(shared, folder, ignore=shutil.ignore_patterns("shared_result.json", "shared_build.log"))
        hp.write_text_file(names.project_file(folder, f"u{names.PLAN_NUMBER}"), record.unsteady_text)
        hp.write_text_file(names.project_file(folder, f"p{names.PLAN_NUMBER}"), record.plan_text)
        params = {
            **record.prepare_params,
            **_run_paths(folder, "prepare_result.json"),
            **landcover_check_params(folder, record.shared_build),
        }
        staged = hp.stage_preparation_script(folder, params)
        (folder / "script.sha256").write_text(staged.sha256 + "\n")
        # A sensitivity member is not provisioned by setup, and a container run's runner provisions nothing.
        record_adapter_terrain(scenario._system, self.declare().key, getattr(scenario, "_analysis", None))

    # --- compose_launch: two stages -------------------------------------------------------------------------------

    def stage_count(self, run) -> int:
        """The chain is ``prepare`` then ``solve``; the core reads this without composing the chain."""
        return 2

    def compose_launch(
        self, run, *, pickup_where_leftoff: bool, debug: bool = False, verbose: bool = True, executable=None
    ):
        """Return the two launch stages. The core wraps each with its image (``apptainer exec``) when it has one."""
        key = self.declare().key
        folder = run_dir(run, self.declare().output_dir)
        entries = stage_entries(run._analysis._system.cfg_system, key)
        threads = solve_threads(run._analysis.cfg_analysis)
        prepare, solve_entry = entries[PREPARE_STAGE], entries[SOLVE_STAGE]
        if prepare.engine_dir is not None:
            raise ConfigurationError(
                field=f"solver_images.{key}.{PREPARE_STAGE}",
                message=f"adapter {key!r}: the preparation stage runs in the Wine image and takes no engine directory",
            )
        solver_dir = NATIVE_SOLVER_IN_IMAGE if solve_entry.engine_dir is None else str(Path(solve_entry.engine_dir))
        require_launch_manifest = (
            getattr(run._analysis.cfg_analysis, "hecras_solve_requires_launch_manifest", False) is True
        )
        prepare_only = getattr(run, "_launch_prepare_only", False) is True
        # Every refusal of this act is raised above: a launch that composes removes the earlier result.
        solve.remove_published(run, folder)
        if not require_launch_manifest or prepare_only:
            prepare_body = prepare_stage_script(folder, "hecras_prepare.json", record_names=self.launch_input_names())
        elif self.judge_completion(run, 0) is base.CompletionVerdict.COMPLETE:
            prepare_body = LAUNCH_INPUTS_KEPT_NOTICE
        else:
            prepare_body = LAUNCH_INPUTS_INCOMPLETE_REFUSAL
        attempt_dir = solve.next_solve_attempt_dir(folder)
        run._hecras_solve_attempt = solve.SolveAttempt(
            attempt_dir, solve.log_end(run._analysis_level_model_logfile(key))
        )
        return (
            base.LaunchStage(
                name=PREPARE_STAGE,
                executable="bash",
                arguments=("-c", shlex.quote(prepare_body)),
                image=prepare.sha256,
            ),
            base.LaunchStage(
                name=SOLVE_STAGE,
                executable="bash",
                arguments=(
                    "-c",
                    shlex.quote(
                        solve.solve_stage_script(
                            folder,
                            solver_dir,
                            threads,
                            require_launch_manifest=require_launch_manifest,
                            attempt_dir=attempt_dir,
                        )
                    ),
                ),
                image=solve_entry.sha256 if solve_entry.engine_dir is None else None,
            ),
        )

    def launch_input_names(self) -> tuple[str, ...]:
        """The files of the run directory a preparation records and a solve reads (``base.launch_input_names_of``)."""
        here = Path()
        return (
            names.tmp_hdf(here).name,
            names.project_file(here, f"b{names.PLAN_NUMBER}").name,
            names.project_file(here, f"x{names.PLAN_NUMBER}").name,
            names.project_file(here, f"u{names.PLAN_NUMBER}").name,
            names.project_file(here, f"g{names.GEOMETRY_NUMBER}.hdf").name,
            "prepare_result.json",
        )

    # --- judge_completion: each stage reads its own files ---------------------------------------------------------

    def judge_completion(self, run, stage: int):
        """Stage 0 is COMPLETE when the launch inputs are recorded, the preparation record says every step ok and the
        solver inputs exist, or when a published result stands with no record; stage 1 when the solve published its
        result. Never an exit code alone."""
        folder = run_dir(run, self.declare().output_dir)
        if stage != 0:
            done = solve.is_published(folder)
        elif solve.is_published(folder) and not (folder / launch_inputs.RECORD_NAME).is_file():
            # A finished result with no preparation record. A launch removes the published file before it prepares,
            # so no launch leaves this state.
            done = True
        else:
            try:
                steps = json.loads((folder / "prepare_result.json").read_text())["steps"]
            except (OSError, ValueError, KeyError):
                return base.CompletionVerdict.INCOMPLETE
            inputs = (
                folder / launch_inputs.RECORD_NAME,
                names.tmp_hdf(folder),
                names.project_file(folder, f"b{names.PLAN_NUMBER}"),
                names.project_file(folder, f"x{names.PLAN_NUMBER}"),
            )
            done = bool(steps) and all(s.get("ok") for s in steps) and all(p.is_file() for p in inputs)
        return base.CompletionVerdict.COMPLETE if done else base.CompletionVerdict.INCOMPLETE

    def incomplete_reason(self, run, stage: int) -> base.IncompleteReason | None:
        """What the solver's own text says about an INCOMPLETE solve stage; ``None`` for the preparation stage."""
        if stage == 0:
            return None
        return solve.incomplete_reason(run, self.declare().key, run_dir(run, self.declare().output_dir))

    def consolidate(self, scenario) -> None:
        """Read the solved plan HDF into the native-mesh store of this scenario (DR-16).

        The store is written beside the other processed outputs of the scenario. The terrain the surface residual is
        checked against is :func:`adapter_terrain` sampled at the real cell centres, the terrain the geometry was built
        from.
        """
        from hhemt.adapters._hecras_results import read_plan_hdf
        from hhemt.exceptions import ProcessingError
        from hhemt.utils import write_zarr

        folder = run_dir(scenario, self.declare().output_dir)
        plan = self.results_hdf(folder)
        if not has_results(plan):
            raise ProcessingError("consolidate a HEC-RAS run", plan, "the plan HDF holds no results to read")
        system, analysis = scenario._system, scenario._analysis
        key = self.declare().key
        dem = adapter_terrain(system, key, analysis)
        ds = read_plan_hdf(
            plan,
            terrain_m=lambda x, y: sample_dem(dem, x, y),
            terrain_source=f"prepared DEM {terrain_file(system, key).name} as {key} reads it, at the cell centre",
            terrain_bounds_m=lambda x, y: sample_dem_bounds(dem, x, y),
            flood_velocity_min_depth_m=analysis.cfg_analysis.flood_velocity_min_depth_m,
        )
        out = mesh_summary_path(scenario.scen_paths.sim_folder, key)
        out.parent.mkdir(parents=True, exist_ok=True)
        write_zarr(ds, out)

    # --- no checkpoints: HEC-RAS has no hotstart, so a resume is a clean start ------------------------------------

    def hotstart_cfg_dir(self, run) -> Path | None:
        """HEC-RAS writes no checkpoint, so it has no hotstart directory."""
        return None

    def complete_hotstart_cfgs(self, run) -> list[tuple[int, Path]]:
        """HEC-RAS writes no checkpoint, so nothing is complete."""
        return []

    def retrieve_hotstart_cfg(self, run) -> Path | None:
        """HEC-RAS always starts clean: it has no checkpoint to resume from."""
        return None

    def prune_hotstart_cfgs_above_step(self, run, *, target_step: int) -> int:
        """HEC-RAS has no checkpoint to prune."""
        return 0

    # --- per-scenario reads the core makes ------------------------------------------------------------------------

    def host_executable(self, run) -> Path | None:
        return None

    def output_dir(self, run) -> Path | None:
        return run_dir(run, self.declare().output_dir)

    def container_output_dir(self, run) -> Path | None:
        return None


def has_results(path: Path) -> bool:
    """Whether ``path`` is a plan HDF holding a results group (the solver wrote into it)."""
    import h5py

    if not Path(path).is_file():
        return False
    try:
        with h5py.File(path, "r") as hdf:
            return "Results" in hdf
    except (OSError, RuntimeError):  # h5py raises RuntimeError on a file that opens with damaged internals
        return False


def terrain_file(system, key: str) -> Path:
    """The prepared DEM file adapter ``key`` starts from: storage-filled when its network model holds the storage."""
    from hhemt.adapters import registry
    from hhemt.surface.locator import SurfaceProducts

    if SurfaceProducts.uses_storage_fill(system.cfg_system, registry.descriptor(key)):
        return SurfaceProducts.for_system(system.cfg_system).dem_storage_filled
    return Path(system.sys_paths.dem_processed)


def adapter_terrain(system, key: str, analysis=None) -> xr.DataArray:
    """The terrain adapter ``key`` reads, north row first, NaN where there is no value.

    :func:`terrain_file` with the analysis's footprint treatment applied. The shared build's terrain, the pipe-node
    elevations, the burial check, the consolidation and the comparisons' terrain record all read this. The treatment
    is ``analysis``'s, or the system's linked analysis's when none is given; a caller holding a scenario passes its
    analysis, which a sensitivity member's may differ in from the one linked to a shared system.
    """
    from hhemt.adapters._triton_family import footprint_treatment_for, treated_dem_values
    from hhemt.surface.aggregate import read_product
    from hhemt.surface.locator import SurfaceProducts

    terrain = read_product(terrain_file(system, key))
    treatment = footprint_treatment_for(analysis or getattr(system, "_analysis", None), key)
    if treatment is None:
        return terrain
    fraction = read_product(SurfaceProducts.for_system(system.cfg_system).footprint_fraction)
    return treated_dem_values(terrain, fraction, treatment)


def terrain_sha256(terrain: xr.DataArray) -> str:
    """The SHA-256 of a terrain's shape and values."""
    digest = hashlib.sha256(repr(terrain.shape).encode())
    digest.update(terrain.values.astype("<f4").tobytes())
    return digest.hexdigest()


def record_adapter_terrain(system, key: str, analysis=None) -> None:
    """Name the terrain ``key`` reads in the analysis's ``terrain.json``, which a comparison takes depth against.

    An untreated terrain is :func:`terrain_file` itself. A treated one is written under
    ``adapter_inputs/{key}/``, named by its values and moved into place, because the scenarios' preparations and
    provisions may write it at the same time. An analysis with no directory has nowhere to record.
    """
    from hhemt.adapters._triton_family import footprint_treatment_for
    from hhemt.comparison import write_terrain_record
    from hhemt.surface.aggregate import write_product

    analysis = analysis or getattr(system, "_analysis", None)
    paths = getattr(analysis, "analysis_paths", None)
    if paths is None:
        return
    if footprint_treatment_for(analysis, key) is None:
        path = terrain_file(system, key)
    else:
        terrain = adapter_terrain(system, key, analysis)
        path = Path(paths.analysis_dir) / "adapter_inputs" / key / f"dem_{terrain_sha256(terrain)[:16]}.tif"
        if not path.is_file():
            partial = path.with_name(f".{uuid.uuid4().hex}.tif")
            write_product(terrain, partial)
            partial.replace(path)
    write_terrain_record(paths.analysis_dir, key, path)


def _dem_cells(dem: Path | xr.DataArray, x, y):
    """The DEM's values and the row and column of each ``(x, y)``; ``dem`` is a raster file or its loaded array."""
    import numpy as np
    import rasterio

    from hhemt.surface.aggregate import read_product

    array = read_product(dem) if isinstance(dem, Path) else dem
    rows, cols = rasterio.transform.rowcol(
        array.rio.transform(), np.asarray(x, dtype="float64"), np.asarray(y, dtype="float64")
    )
    return np.asarray(array.values, dtype="float64"), np.asarray(rows), np.asarray(cols)


def sample_dem(dem: Path | xr.DataArray, x, y):
    """The DEM's value at each ``(x, y)``, NaN where the cell is nodata or outside the grid."""
    import numpy as np

    band, rows, cols = _dem_cells(dem, x, y)
    inside = (rows >= 0) & (rows < band.shape[0]) & (cols >= 0) & (cols < band.shape[1])
    values = np.full(rows.shape, np.nan)
    values[inside] = band[rows[inside], cols[inside]]
    return values


def sample_dem_bounds(dem: Path | xr.DataArray, x, y):
    """Lowest and highest DEM value in the 3 x 3 pixel block about each ``(x, y)`` (nodata ignored).

    HEC-RAS stores each cell's ground height as the minimum of the terrain surface over the whole cell, which can lie
    on a neighbouring pixel or between pixels, so the plan's ground height is checked against this range and not
    against the centre pixel alone. A point outside the grid reads the nearest edge pixel.
    """
    import numpy as np

    band, rows, cols = _dem_cells(dem, x, y)
    low = np.full(rows.shape, np.inf)
    high = np.full(rows.shape, -np.inf)
    for d_row in (-1, 0, 1):
        for d_col in (-1, 0, 1):
            value = band[np.clip(rows + d_row, 0, band.shape[0] - 1), np.clip(cols + d_col, 0, band.shape[1] - 1)]
            low = np.fmin(low, np.where(np.isnan(value), np.inf, value))
            high = np.fmax(high, np.where(np.isnan(value), -np.inf, value))
    return np.where(np.isinf(low), np.nan, low), np.where(np.isinf(high), np.nan, high)


def resource_evidence(analysis, scen, event_iloc: int, key: str) -> dict:
    """Expected resources, and what the solver's own files show of them (G28).

    The solve stage runs the serial form with ``solve_threads`` threads (``OMP_NUM_THREADS``), CPU only. The plan HDF
    records the HEC-RAS release that wrote it; nothing in the measured outputs records how many threads the solver
    used (the plan's own core setting is a request, 40 in the measured file, where the solver printed 4), so the
    observed thread count is ``None`` and not a guess.
    """
    import h5py

    threads = solve_threads(analysis.cfg_analysis)
    build = None
    from hhemt.adapters import registry

    adapter = registry.get(key)
    assert isinstance(adapter, HecrasAdapter), "only a HEC-RAS key declares this resource reader"
    plan = adapter.results_hdf(run_dir(scen, registry.descriptor(key).output_dir))
    if plan.is_file():
        try:
            with h5py.File(plan, "r") as hdf:
                version = hdf.attrs.get("File Version")
            build = version.decode() if isinstance(version, bytes) else version
        except (OSError, RuntimeError):  # h5py raises RuntimeError on a file that opens with damaged internals
            build = None
    return {
        "run_mode": "serial" if threads == 1 else "openmp",
        "n_mpi_procs": 1,
        "n_omp_threads": threads,
        "n_gpus": 0,
        "backend_used": "cpu",
        "n_nodes": 1,
        "actual_nTasks": 1,
        "actual_omp_threads": None,
        "actual_gpus": None,
        "actual_total_gpus": None,
        "actual_gpu_backend": "none",
        "actual_distinct_gpus": None,
        "gpu_binding_verdict": None,
        "actual_build_type": build,
        "actual_cpu": None,
        "actual_gpu": None,
    }


# ----------------------------------------------------------------------------------------------------------------
# The shared build (DR-5)
# ----------------------------------------------------------------------------------------------------------------


def _mesh_settings(cfg_system) -> hp.MeshSettings:
    mesh = getattr(cfg_system, "hecras_mesh", None)
    if mesh is None:
        raise ConfigurationError(
            field="system.hecras_mesh", message="a HEC-RAS adapter reads a mesh setting and system.hecras_mesh is unset"
        )
    if mesh.mode == "variable":
        return hp.MeshSettings(
            mesh.mode,
            mesh.nominal_cell_size_m,
            tuple(hp.BreaklineSpec(f.path, f.cell_size_m) for f in mesh.breaklines),
            tuple(hp.RefinementSpec(f.path, f.cell_size_m) for f in mesh.refinement_regions),
        )
    return hp.MeshSettings(mesh.mode)


def _variable_mesh_stamp(mesh: hp.MeshSettings) -> dict:
    """What a variable mesh's points depend on: its sizes, the bytes of each layer, and the placement rule (DR-7)."""

    def digest(path) -> str:
        return hashlib.sha256(Path(path).read_bytes()).hexdigest()

    return {
        "nominal_cell_size_m": mesh.nominal_cell_size_m,
        "breaklines": [[digest(s.path), s.near_cell_size_m, s.far_cell_size_m] for s in mesh.breaklines],
        "refinement_regions": [[digest(s.path), s.cell_size_m] for s in mesh.refinement_regions],
        "points_version": hp.VARIABLE_POINTS_VERSION,
    }


def prepared_grid(system) -> hp.PreparedGrid:
    """The prepared DEM's grid from its ESRI-ASCII header (the grid TRITON solves on)."""
    from hhemt.adapters._triton_family import read_triton_grid_header

    header = read_triton_grid_header(system.sys_paths.dem_processed)
    cell = header["cellsize"]
    return hp.PreparedGrid(
        header["ncols"], header["nrows"], cell, header["xllcorner"], header["yllcorner"] + header["nrows"] * cell
    )


def shared_build_complete(folder: Path) -> bool:
    """The shared build holds a preprocessed geometry and every step of its record is ok."""
    record = Path(folder) / "shared_result.json"
    try:
        steps = json.loads(record.read_text())["steps"]
    except (OSError, ValueError, KeyError):
        return False
    return (
        bool(steps)
        and all(step.get("ok") for step in steps)
        and (Path(folder) / f"{names.PROJECT_STEM}.g{names.GEOMETRY_NUMBER}.hdf").is_file()
    )


def build_shared(
    system,
    key,
    mesh,
    grid,
    folder: Path,
    *,
    run_stage,
    recompile: bool,
    inflow_lines: bool = True,
    after_text=None,
    after_prepare=None,
) -> None:
    """Write the shared project text and terrain input, then run the preparation script's shared stage in its image.

    ``run_stage`` is :func:`hhemt.run_simulation.run_image_stage`, the core helper that wraps an image stage outside a
    run. The terrain DEM is padded by two cells on every side (measured: a terrain of exactly the grid's extent is
    refused by CompleteGeometry). The inflow lines follow the key's own runoff source (DR-7); a key whose runoff
    enters elsewhere (``hecras2dpipe``, at pipe nodes) passes ``inflow_lines=False`` and the geometry carries none.

    ``after_text(folder)`` runs once the geometry text is written and before the preparation stage compiles it (DR-3:
    the pipe-network groups are written into the geometry HDF there). ``after_prepare(folder)`` runs on a build whose
    preparation succeeded (DR-4: the node-type checks); when it raises, the build is left incomplete, so no event
    prepares, and the refusal is kept beside it in ``shared_build_refusal.txt``.
    """
    import numpy as np
    import rasterio
    from pyproj import CRS
    from rasterio.transform import from_origin

    from hhemt.adapters import registry

    if not recompile and shared_build_complete(folder):
        return
    if folder.exists():
        shutil.rmtree(folder)
    (folder / "Terrain").mkdir(parents=True)
    cfg = system.cfg_system
    epsg = int(cfg.crs.horizontal_epsg)
    pad = 2
    values = adapter_terrain(system, key).values.astype("f4")
    values[np.isnan(values)] = -9999.0
    padded = np.pad(values, pad, mode="edge")
    with rasterio.open(
        folder / "dem.tif",
        "w",
        driver="GTiff",
        height=padded.shape[0],
        width=padded.shape[1],
        count=1,
        dtype="float32",
        crs=f"EPSG:{epsg}",
        transform=from_origin(
            grid.x_min - pad * grid.cell_size_m, grid.y_max + pad * grid.cell_size_m, grid.cell_size_m, grid.cell_size_m
        ),
        nodata=-9999.0,
    ) as dst:
        dst.write(padded, 1)
    (folder / "Terrain" / "Projection.prj").write_text(CRS.from_epsg(epsg).to_wkt(version="WKT1_ESRI") + "\n")
    manning = _constant_mannings(cfg)
    landcover = None
    if land_cover_route(cfg):
        landcover = hp.write_land_cover_layer(folder, _roughness_on_grid(cfg, grid, epsg), grid, epsg=epsg, pad=pad)
        (folder / "land_cover_classes.json").write_text(
            json.dumps(
                {
                    "base_n": manning,
                    "n_step": hp.LAND_COVER_N_STEP,
                    "max_abs_error": landcover.max_abs_error,
                    "classes": [
                        {"id": i, "name": name, "mannings_n": n}
                        for i, name, n in zip(
                            landcover.class_ids, landcover.class_names, landcover.mannings_n, strict=True
                        )
                    ],
                },
                indent=2,
            )
            + "\n"
        )
        print(
            f"[HEC-RAS] land-cover Manning's n: {len(landcover.class_ids)} classes of width {hp.LAND_COVER_N_STEP:g}, "
            f"largest cell error {landcover.max_abs_error:.4f}",
            flush=True,
        )
    if inflow_lines:
        inflow, boundaries = shared_geometry_inputs(system, registry.descriptor(key).runoff_sources["swmm_hydrographs"])
    else:
        inflow, boundaries = shared_geometry_inputs(system, None)
    hp.write_text_file(folder / f"{names.PROJECT_STEM}.prj", hp.write_project_text(names.PROJECT_STEM))
    hp.write_text_file(
        names.project_file(folder, f"g{names.GEOMETRY_NUMBER}"),
        hp.write_geometry_text(
            grid,
            mesh,
            inflow,
            boundaries,
            mannings_n=manning,
            breaklines=hp.read_breaklines(mesh, epsg) if mesh.breaklines else (),
            refinement_regions=hp.read_refinement_regions(mesh, epsg) if mesh.refinement_regions else (),
        ),
    )
    hp.write_text_file(names.project_file(folder, "rasmap"), hp.write_rasmap_text(".\\Terrain\\Projection.prj"))
    placeholder_series = {point.name: [0.0, 0.0] for point in inflow}
    settings = hp.UnsteadySettings(hydrograph_interval_s=3600, computation_interval_s=5, output_interval_s=300)
    start = datetime(2000, 1, 1)
    hp.write_text_file(
        names.project_file(folder, "u01"),
        hp.write_unsteady_text(settings, placeholder_series, inflow, boundaries, _flat_stage(boundaries)),
    )
    hp.write_text_file(
        names.project_file(folder, "p01"),
        hp.write_plan_text(
            start,
            start + timedelta(hours=1),
            settings,
            title=names.PROJECT_STEM,
            equation_set=system._analysis.cfg_analysis.hecras_equation_set,
        ),
    )
    (folder / "inflow_points.json").write_text(json.dumps([[p.name, p.x, p.y] for p in inflow]))
    if after_text is not None:
        after_text(folder)
    entries = stage_entries(cfg, key)
    cspec_dir = str(folder)
    params = {
        "stage": "shared_build",
        "project_dir": f"Z:{cspec_dir}".replace("/", "\\"),
        "ras_version": HECRAS_VERSION,
        "plan": names.PLAN_NUMBER,
        "geometry": names.GEOMETRY_NUMBER,
        "result_path": f"Z:{folder / 'shared_result.json'}".replace("/", "\\"),
        "ras_flags": RAS_FLAGS,
        "dem_raster": f"Z:{folder / 'dem.tif'}".replace("/", "\\"),
        "projection_prj": f"Z:{folder / 'Terrain' / 'Projection.prj'}".replace("/", "\\"),
        "units": "Meters",
        "terrain_hdf": f"Z:{folder / 'Terrain' / 'Terrain.hdf'}".replace("/", "\\"),
        # hhemt writes the computation points of every mesh mode (DR-7), so the script never meshes: it reads the
        # value that means "points already written by hhemt".
        "mesh_mode": "grid_matched",
        "ras_timeout_s": SHARED_BUILD_TIMEOUT_S,
        **landcover_check_params(folder, folder.name),
    }
    staged = hp.stage_preparation_script(folder, params)
    (folder / "script.sha256").write_text(staged.sha256 + "\n")
    code = run_stage(
        system,
        key,
        PREPARE_STAGE,
        image=entries[PREPARE_STAGE].sha256,
        executable="bash",
        arguments=("-c", shlex.quote(prepare_stage_script(folder, staged.parameters.name))),
        logfile=folder / "shared_build.log",
        workdir=folder,
    )
    if code != 0 or not shared_build_complete(folder):
        raise ValueError(f"the HEC-RAS shared build failed (exit {code}); see {folder / 'shared_build.log'}")
    if after_prepare is not None:
        try:
            after_prepare(folder)
        except Exception as refusal:
            (folder / "shared_build_refusal.txt").write_text(f"{refusal}\n")
            # The record's own steps are what completeness reads, so a failed step leaves the build incomplete.
            (folder / "shared_result.json").write_text(
                json.dumps({"steps": [{"step": "pipe_node_types", "ok": False, "detail": str(refusal)}]})
            )
            raise


def _flat_stage(boundaries: Sequence) -> dict[int, list[float]]:
    return {record.index: [0.0, 0.0] for record in boundaries if record.kind == "water_level"}


def land_cover_route(cfg_system) -> bool:
    """Whether the geometry takes its Manning's n from a land-cover layer (``hecras_mannings: land_cover_raster``)."""
    return (not cfg_system.toggle_use_constant_mannings) and (
        getattr(cfg_system, "hecras_mannings", "refuse") == "land_cover_raster"
    )


def _roughness_on_grid(cfg_system, grid: hp.PreparedGrid, epsg: int):
    """The prepared ``roughness.tif`` as an array on ``grid``; refused unless it is the very grid HEC-RAS solves on.

    The land-cover raster is classed from this array cell for cell, so its shape, origin, cell size and CRS must
    be the prepared DEM's (the grid ``dem.tif`` and the computation points use). Non-positive and nodata cells come
    back as NaN, which the layer leaves at class 0 (HEC-RAS then uses the geometry's base n there).
    """
    import numpy as np
    import rasterio

    from hhemt.surface.locator import SurfaceProducts

    products = SurfaceProducts.for_system(cfg_system)
    with rasterio.open(products.roughness) as src:
        tolerance = 1e-3 * grid.cell_size_m
        transform = src.transform
        aligned = (
            (src.height, src.width) == (grid.nrows, grid.ncols)
            and src.crs is not None
            and src.crs.to_epsg() == epsg
            and abs(transform.a - grid.cell_size_m) <= tolerance
            and abs(transform.e + grid.cell_size_m) <= tolerance
            and abs(transform.c - grid.x_min) <= tolerance
            and abs(transform.f - grid.y_max) <= tolerance
        )
        if not aligned:
            raise ConfigurationError(
                field="hecras_mannings",
                message=(
                    f"{products.roughness} is not on the prepared DEM's grid ({grid.ncols} x {grid.nrows} cells of "
                    f"{grid.cell_size_m:g} m from ({grid.x_min:g}, {grid.y_max:g}), EPSG:{epsg}); its grid is "
                    f"{src.width} x {src.height} from ({transform.c:g}, {transform.f:g}), {src.crs}"
                ),
                fix_hint="rebuild the surface products so roughness.tif and dem.tif share one grid",
            )
        values = src.read(1, masked=True).astype("f8").filled(np.nan)
    return values


def _constant_mannings(cfg_system, *, quiet: bool = False) -> float:
    """Manning's n of the geometry text: one value, because the geometry text takes one.

    ``toggle_use_constant_mannings`` gives the system's constant. A Manning's raster is refused unless
    ``hecras_mannings`` is ``raster_mean`` or ``land_cover_raster``. Both reduce the prepared
    ``surface/<res>m/roughness.tif`` to its mean over the cells with ``dem.tif`` below ``dem_outside_watershed_height``
    (every valid cell when that field is unset) for this one value. Under ``raster_mean`` it is the model's n, and the
    reduction is a confound against a model that reads the raster (TRITON, SWMM-coupled): the spatial structure of
    roughness is lost. Under ``land_cover_raster`` it is the base n of the cells the land-cover layer leaves
    unclassed, and the layer (:func:`land_cover_route`) carries the spatial structure. ``quiet`` suppresses the
    progress line, for the stamp's read of the same value.
    """
    if cfg_system.toggle_use_constant_mannings:
        return float(cfg_system.constant_mannings)
    if getattr(cfg_system, "hecras_mannings", "refuse") not in ("raster_mean", "land_cover_raster"):
        raise ConfigurationError(
            field="hecras_mannings",
            message="the HEC-RAS geometry text carries one Manning's n; a Manning's raster is not written",
            fix_hint=(
                "set toggle_use_constant_mannings and constant_mannings, or set hecras_mannings: raster_mean "
                "(one n) or land_cover_raster (the roughness raster, classed)"
            ),
        )
    import numpy as np
    import rasterio

    from hhemt.surface.locator import SurfaceProducts

    products = SurfaceProducts.for_system(cfg_system)
    with rasterio.open(products.roughness) as src:
        roughness = src.read(1).astype("f8")
    mask = np.isfinite(roughness) & (roughness > 0)
    if cfg_system.dem_outside_watershed_height is not None:
        with rasterio.open(products.dem) as src:
            mask &= src.read(1) < float(cfg_system.dem_outside_watershed_height)
    if not mask.any():
        raise ConfigurationError(
            field="hecras_mannings",
            message=f"no wet-domain cell of {products.roughness} has a positive Manning's n; the mean is undefined",
        )
    value = float(roughness[mask].mean())
    if not quiet:
        print(f"[HEC-RAS] single Manning's n = {value:.5f} (mean of {int(mask.sum())} wet-domain cells)", flush=True)
    return value


def roughness_identity(cfg_system) -> dict:
    """What the shared geometry's Manning's n depends on, as the shared-build stamp records it (DR-1).

    (a) The route, ``hecras_mannings`` and ``toggle_use_constant_mannings``. (b) The geometry's single n, as
    :func:`_constant_mannings` returns it: the constant, or the wet-domain mean of ``roughness.tif``, which already
    folds in the raster's bytes and ``dem_outside_watershed_height``, so a changed raster or mask changes the stamp
    under ``raster_mean`` too. (c) Under the land-cover route, the SHA-256 of the prepared ``roughness.tif`` and the
    class step :data:`hp.LAND_COVER_N_STEP`, because the per-cell n values of the layer come from those two.
    """
    identity = {
        "hecras_mannings": getattr(cfg_system, "hecras_mannings", "refuse"),
        "toggle_use_constant_mannings": bool(cfg_system.toggle_use_constant_mannings),
        "n": _constant_mannings(cfg_system, quiet=True),
    }
    if land_cover_route(cfg_system):
        from hhemt.surface.locator import SurfaceProducts

        identity["roughness_sha256"] = file_sha256(SurfaceProducts.for_system(cfg_system).roughness)
        identity["n_step"] = hp.LAND_COVER_N_STEP
    return identity


def landcover_check_params(folder: Path, shared_build: str) -> dict:
    """The preparation parameters that locate a land-cover layer for its association and its n check (DR-9).

    ``folder`` is the shared build or an event's copy of it; the layer's two files, the class table and the geometry
    text's base n are read from it. A folder without a land-cover layer gives ``{}``, so its parameters carry no
    ``landcover_hdf`` and the script skips the association and the check.
    """
    classes = Path(folder) / "land_cover_classes.json"
    if not classes.is_file():
        return {}

    def windows(path: Path) -> str:
        return f"Z:{path}".replace("/", "\\")

    layer = Path(folder) / hp.LAND_COVER_DIR
    return {
        "landcover_hdf": windows(layer / f"{hp.LAND_COVER_STEM}.hdf"),
        "landcover_raster": windows(layer / f"{hp.LAND_COVER_STEM}.tif"),
        "landcover_classes": windows(classes),
        "landcover_base_n": json.loads(classes.read_text())["base_n"],
        "shared_build": shared_build,
    }


def _run_paths(folder: Path, result_name: str) -> dict[str, str]:
    """The two Windows-form paths of a preparation parameter file: the project directory and its result record."""
    return {
        "project_dir": f"Z:{folder}".replace("/", "\\"),
        "result_path": f"Z:{folder / result_name}".replace("/", "\\"),
    }


def hydrology_inflow_nodes(swmm_model: Path) -> list[tuple[float, float]]:
    """The positions of the nodes the base SWMM model's subcatchments drain to, sorted, once each (DR-7, hydrology).

    The shared geometry holds one inflow line for each such position, so it is the same for every event.
    """
    import swmmio

    model = swmmio.Model(str(swmm_model))
    coordinates = model.inp.coordinates
    subcatchments = model.inp.subcatchments
    nodes = sorted({str(name) for name in subcatchments["Outlet"] if str(name) in coordinates.index})
    return [(float(coordinates.loc[name, "X"]), float(coordinates.loc[name, "Y"])) for name in nodes]


def flooding_inflow_nodes(swmm_model: Path, grid: hp.PreparedGrid) -> list[tuple[float, float]]:
    """The centre of every DEM cell that holds a non-outfall node of the base SWMM model, sorted, once each (DR-7).

    The flooding source writes each node's flooding at the DEM cell nearest the node, as the cell's centre
    (``return_df_of_nodes_grouped_by_DEM_gridcell``), so the geometry's line for a node lies in that same cell: ties
    go to the west and the north, as the nearest-cell rule there does, and a node outside the grid takes the nearest
    edge cell. Two nodes in one cell share one line.
    """
    import numpy as np
    import pandas as pd
    import swmmio

    from hhemt.scenario import inp_node_table
    from hhemt.swmm_runnable import DUMMY_NODE_PREFIX

    model = swmmio.Model(str(swmm_model))
    nodes = inp_node_table(model)
    coordinates = model.inp.coordinates
    coordinates = coordinates.copy() if coordinates is not None else pd.DataFrame(columns=pd.Index(["X", "Y"]))
    coordinates.index = coordinates.index.astype(str)
    xs = grid.x_min + (np.arange(grid.ncols) + 0.5) * grid.cell_size_m
    ys = grid.y_max - (np.arange(grid.nrows) + 0.5) * grid.cell_size_m
    cells: dict[tuple[int, int], tuple[float, float]] = {}
    for name, node_type in nodes["NodeType"].items():
        if node_type == "OUTFALL" or str(name).startswith(DUMMY_NODE_PREFIX):
            continue
        if name not in coordinates.index:
            raise ConfigurationError(
                field="SWMM_model",
                message=f"node {name!r} of {swmm_model} has no [COORDINATES] row, so its DEM cell is unknown",
            )
        col = int(np.argmin(np.abs(xs - float(coordinates.loc[name, "X"]))))
        row = int(np.argmin(np.abs(ys - float(coordinates.loc[name, "Y"]))))
        cells.setdefault((row, col), (float(xs[col]), float(ys[row])))
    return [cells[cell] for cell in sorted(cells)]


def shared_geometry_inputs(system, source: str | None = "hydrology"):
    """Every inflow point the shared geometry gets a line for, and the external-boundary records (DR-7, DR-8).

    ``source`` is the runoff source of the key being built: ``hydrology`` takes the nodes the subcatchments drain to,
    ``flooding`` every non-outfall node's cell, and ``None`` no inflow line at all.
    """
    from hhemt import water_level_boundary as wlb

    analysis = system._analysis
    records, _problems = wlb.boundary_records_for(analysis.cfg_analysis, system.cfg_system)
    swmm_model = system.cfg_system.SWMM_model
    if source is None:
        points = []
    elif source == "hydrology":
        points = hydrology_inflow_nodes(swmm_model)
    elif source == "flooding":
        points = flooding_inflow_nodes(swmm_model, prepared_grid(system))
    else:
        raise ValueError(f"no inflow-line rule for the runoff source {source!r}")
    return [hp.InflowPoint(f"n{i}", x, y) for i, (x, y) in enumerate(points, start=1)], list(records)


# ----------------------------------------------------------------------------------------------------------------
# The pipe network's node types after preparation (DR-4)
# ----------------------------------------------------------------------------------------------------------------

#: The node types HEC documents for a top or side inlet ("only valid at the following Node Types").
INLET_NODE_TYPES = frozenset({"Junction", "Start", "Closed"})
#: The node types HEC documents for a runoff flow hydrograph.
RUNOFF_NODE_TYPES = frozenset({"Start", "Closed", "Junction"})
#: An outfall typed External carries its boundary; one typed Culvert Opening discharges to the 2D surface.
EXTERNAL_NODE_TYPE = "External"
CULVERT_OPENING_NODE_TYPE = "Culvert Opening"
JUNCTION_NODE_TYPE = "Junction"


def read_pipe_node_types(geometry_hdf: Path) -> dict[str, str]:
    """The node type of every pipe node in a preprocessed geometry HDF, by node name (DR-4)."""
    import h5py

    with h5py.File(geometry_hdf, "r") as hdf:
        table = hdf["Geometry/Pipe Nodes/Attributes"][:]
    return {
        bytes(name).decode().strip(): bytes(kind).decode().strip()
        for name, kind in zip(table["Name"], table["Node Type"], strict=True)
    }


def pipe_node_type_refusals(
    types: Mapping[str, str],
    *,
    outfall_kinds: Mapping[str, str],
    inlet_nodes: Sequence[str],
    storage_nodes: Sequence[str],
    runoff_nodes: Sequence[str],
) -> list[str]:
    """Every refusal of ADR-24's post-preparation node-type rules, each naming the node and its assigned type (DR-4).

    ``outfall_kinds`` maps each outfall to its boundary kind (``normal_depth``, ``fixed``, ``tidal`` or
    ``timeseries``). An outfall typed External carries its boundary; one typed Culvert Opening accepts only a normal
    depth, because a stage series would be dropped; any other type refuses it. A node carrying an inlet must be
    typed Junction, Start or Closed, a translated storage node Junction, and a runoff-receiving node Start, Closed
    or Junction.
    """
    refusals = []

    def assigned(node: str) -> str:
        return types.get(node, "<not in the compiled geometry>")

    for node, kind in outfall_kinds.items():
        node_type = assigned(node)
        if node_type == EXTERNAL_NODE_TYPE:
            continue
        if node_type == CULVERT_OPENING_NODE_TYPE:
            if kind != "normal_depth":
                refusals.append(
                    f"outfall {node!r} is typed {node_type!r} and carries a {kind} boundary, whose stage series "
                    "HEC-RAS would drop; a Culvert Opening accepts no boundary condition"
                )
            continue
        refusals.append(
            f"outfall {node!r} is typed {node_type!r}; an outfall must be typed {EXTERNAL_NODE_TYPE!r} "
            f"or {CULVERT_OPENING_NODE_TYPE!r}"
        )
    for node in inlet_nodes:
        if assigned(node) not in INLET_NODE_TYPES:
            refusals.append(
                f"node {node!r} carries an inlet and is typed {assigned(node)!r}; HEC-RAS accepts an inlet only at "
                f"{sorted(INLET_NODE_TYPES)}"
            )
    for node in storage_nodes:
        if assigned(node) != JUNCTION_NODE_TYPE:
            refusals.append(
                f"storage node {node!r} is typed {assigned(node)!r}; a translated pond must be a plain "
                f"{JUNCTION_NODE_TYPE!r}"
            )
    for node in runoff_nodes:
        if assigned(node) not in RUNOFF_NODE_TYPES:
            refusals.append(
                f"runoff-receiving node {node!r} is typed {assigned(node)!r}; a flow hydrograph enters only at "
                f"{sorted(RUNOFF_NODE_TYPES)}"
            )
    return refusals


def refuse_pipe_node_types(geometry_hdf: Path, **rules) -> dict[str, str]:
    """Read the compiled geometry's node types, refuse any rule violation naming each node, and return the types."""
    types = read_pipe_node_types(geometry_hdf)
    refusals = pipe_node_type_refusals(types, **rules)
    if refusals:
        raise ConfigurationError(
            field="SWMM_model",
            message="the pipe network failed HEC-RAS's node-type rules after preparation: " + "; ".join(refusals),
            fix_hint="supply a Terrain Elevation Override for the node, or change its role in the SWMM description",
        )
    return types
