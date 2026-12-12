"""The Rivanna measurement driver of chunk 1b.1 (DR-13): builds small projects with the HEC-RAS project writer,
runs the preparation script on them in the preparation image under Wine, and gathers the outcomes.

    python tests/fixtures/hecras/measure_driver.py build            # write the cases under LOCAL
    python tests/fixtures/hecras/measure_driver.py run              # rsync, sbatch, wait, pull the results
    python tests/fixtures/hecras/measure_driver.py record           # fold the pulled results into the record

It is not a test module. Cases (each one project folder on Rivanna scratch):

``A``   grid_matched shared build: terrain, mesh (a no-op, hhemt writes the points), geometry preprocessing, terrain
        association.
``B0``  variable shared build, nominal cell size only.
``B1``  variable shared build with a refinement region and a breakline.
``C``   event 1 on a copy of A: plan preprocessing (boundary data and an inflow hydrograph).
``D``   event 2 on a second copy of A with a different hydrograph (geometry reuse: nothing of A is rebuilt).
``E``   event on a copy of A with gridded NetCDF rain.
``F``   event on a copy of A that starts from an hhemt-written one-step results HDF.

Every stage is the same static script, copied byte for byte into each case folder (DR-2).
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import time
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np

from hhemt.adapters import _hecras_project as hp

HERE = Path(__file__).resolve().parent
LOCAL = Path("/tmp/hecras_1b1" + os.environ.get("HHEMT_MEASURE_LOCAL_SUFFIX", ""))
ROOT = os.environ["HHEMT_MEASURE_ROOT"]  # the measurement directory on cluster scratch: image, prefix, installer
ACCOUNT = os.environ["HHEMT_MEASURE_ACCOUNT"]  # the Slurm account
RAS_VERSION = os.environ.get("HHEMT_MEASURE_RAS_VERSION", "6.6")  # the HEC-RAS release installed in the prefix
PREFIX = os.environ.get("HHEMT_MEASURE_PREFIX", "prefix.tgz")  # the packed Wine prefix under ROOT
REMOTE = f"{ROOT}/run1b1" + ("" if RAS_VERSION == "6.6" else f"_{RAS_VERSION.replace('.', '_')}")
HOST = os.environ.get("HHEMT_MEASURE_HOST", "rivanna")
ZPATH = f"Z:{REMOTE}"  # the path the Windows Python under Wine sees
EPSG = 32618
NCOLS = NROWS = 20
CELL = 10.0
X_MIN, Y_MAX = 500000.0, 4100200.0
START = datetime(2020, 1, 1)
END = START + timedelta(hours=1)
SETTINGS = hp.UnsteadySettings(hydrograph_interval_s=600, computation_interval_s=5, output_interval_s=300)
GRID = hp.PreparedGrid(NCOLS, NROWS, CELL, X_MIN, Y_MAX)
INFLOW = [hp.InflowPoint("n1", X_MIN + 55.0, Y_MAX - 105.0)]


class _Boundary:
    index = 1
    kind = "normal_slope"
    value = 0.001
    vertices = ((X_MIN + NCOLS * CELL, Y_MAX - NROWS * CELL), (X_MIN + NCOLS * CELL, Y_MAX))


BOUNDARIES = [_Boundary()]


def _dem() -> np.ndarray:
    cols = np.arange(NCOLS)[None, :]
    rows = np.arange(NROWS)[:, None]
    return (10.0 + 0.05 * (NCOLS - cols) + 0.02 * rows).astype("f4")


#: Cells of terrain added on every side of the model grid: HEC-RAS 7.0.2's face-table computation refuses a terrain that
#: does not completely cover the 2D flow area ("The terrain associated with this geometry does not completely cover
#: the 2D Flow Area", measured with a terrain of exactly the grid's extent), so the shared build pads the DEM.
DEM_PAD_CELLS = 2


def _write_dem(path: Path) -> None:
    import rasterio
    from rasterio.transform import from_origin

    padded = np.pad(_dem(), DEM_PAD_CELLS, mode="edge")
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        height=padded.shape[0],
        width=padded.shape[1],
        count=1,
        dtype="float32",
        crs=f"EPSG:{EPSG}",
        transform=from_origin(X_MIN - DEM_PAD_CELLS * CELL, Y_MAX + DEM_PAD_CELLS * CELL, CELL, CELL),
        nodata=-9999.0,
    ) as dst:
        dst.write(padded, 1)


def _write_layers(folder: Path) -> None:
    import geopandas as gpd
    from shapely.geometry import LineString, Polygon

    x0, y0 = X_MIN + 60.0, Y_MAX - 140.0
    gpd.GeoDataFrame(
        geometry=[Polygon([(x0, y0), (x0 + 60, y0), (x0 + 60, y0 + 60), (x0, y0 + 60)])], crs=f"EPSG:{EPSG}"
    ).to_file(folder / "refine.gpkg", driver="GPKG")
    gpd.GeoDataFrame(
        geometry=[LineString([(X_MIN + 20, Y_MAX - 100), (X_MIN + 180, Y_MAX - 100)])], crs=f"EPSG:{EPSG}"
    ).to_file(folder / "breakline.gpkg", driver="GPKG")


def _projection(path: Path) -> None:
    from pyproj import CRS

    path.write_text(CRS.from_epsg(EPSG).to_wkt(version="WKT1_ESRI") + "\n")


def _series(peak: float) -> list[float]:
    return [0.0, peak / 2, peak, peak / 2, 0.0, 0.0, 0.0]


def _case_dir(name: str) -> Path:
    return LOCAL / name


def _params(name: str, stage: str, **extra) -> dict:
    folder = f"{ZPATH}/{name}"
    base = {
        "stage": stage,
        "project_dir": folder,
        "ras_version": RAS_VERSION,
        "plan": "01",
        "geometry": "01",
        "result_path": f"{folder}/result.json",
    }
    base.update(extra)
    base["continue_on_failure"] = True
    if RAS_VERSION.startswith("7."):
        base["ras_flags"] = "-c -Linux"  # the event preprocessing also writes the Linux solver's inputs
    base["accept_tcu"] = True  # G15: the developer's ruling, recorded in measurement_record.json terms_acceptance
    return base


def _stage_case(name: str, params: dict, folder: Path | None = None) -> Path:
    folder = folder or _case_dir(name)
    staged = hp.stage_preparation_script(folder, params)
    assert staged.sha256 == hp.preparation_script_sha256()
    return folder


def _write_project(folder: Path, mesh: hp.MeshSettings, breaklines=()) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    _write_dem(folder / "dem.tif")
    (folder / "Terrain").mkdir(exist_ok=True)
    _projection(folder / "Terrain" / "Projection.prj")
    hp.write_text_file(folder / "proj.prj", hp.write_project_text("proj"))
    hp.write_text_file(
        folder / "proj.g01",
        hp.write_geometry_text(GRID, mesh, INFLOW, BOUNDARIES, mannings_n=0.035, breaklines=list(breaklines)),
    )
    hp.write_text_file(folder / "proj.rasmap", hp.write_rasmap_text(".\\Terrain\\Projection.prj"))
    hp.write_text_file(
        folder / "proj.u01", hp.write_unsteady_text(SETTINGS, {"n1": _series(1.0)}, INFLOW, BOUNDARIES, {})
    )
    hp.write_text_file(folder / "proj.p01", hp.write_plan_text(START, END, SETTINGS, title="proj"))


def _perimeter_variant(text: str, *, closed: bool, per_row: int, clockwise: bool = False) -> str:
    """``text`` with its ``Storage Area Surface Line`` block rewritten (closure, vertices per row, orientation)."""
    import re

    vertices = list(GRID.perimeter())
    if clockwise:
        vertices = vertices[::-1]
    if closed:
        vertices.append(vertices[0])
    rows = [
        "".join(f"{x:.8f}".rjust(16) + f"{y:.8f}".rjust(16) for x, y in vertices[i : i + per_row])
        for i in range(0, len(vertices), per_row)
    ]
    block = f"Storage Area Surface Line= {len(vertices)} \n" + "\n".join(rows) + "\n"
    return re.sub(r"Storage Area Surface Line=.*?(?=Storage Area Type=)", block, text, flags=re.S)


#: Geometry-text variants of case A, each a full shared build, to find what HEC-RAS accepts as a 2D flow area (OI-2).
GEOMETRY_VARIANTS = {
    "V1": lambda t: _perimeter_variant(t, closed=False, per_row=2),
    "V2": lambda t: _perimeter_variant(t, closed=True, per_row=1),
    "V3": lambda t: _perimeter_variant(t, closed=True, per_row=1, clockwise=True),
}


def build() -> None:
    if LOCAL.exists():
        shutil.rmtree(LOCAL)
    for name, mesh in (
        ("A", hp.MeshSettings("grid_matched")),
        ("B0", hp.MeshSettings("variable", nominal_cell_size_m=20.0)),
    ):
        _write_project(_case_dir(name), mesh)
    refine = hp.RefinementSpec(Path("refine.gpkg"), 10.0)
    b1_mesh = hp.MeshSettings(
        "variable",
        nominal_cell_size_m=20.0,
        breaklines=(hp.BreaklineSpec(_case_dir("B1") / "breakline.gpkg", 10.0, 20.0),),
        refinement_regions=(refine,),
    )
    _case_dir("B1").mkdir(parents=True)
    _write_layers(_case_dir("B1"))
    _write_project(_case_dir("B1"), b1_mesh, hp.read_breaklines(b1_mesh, EPSG))
    shared = dict(
        dem_raster=f"{ZPATH}/{{n}}/dem.tif",
        projection_prj=f"{ZPATH}/{{n}}/Terrain/Projection.prj",
        units="Meters",
        terrain_hdf=f"{ZPATH}/{{n}}/Terrain/Terrain.hdf",
    )

    def shared_for(n: str, **more) -> dict:
        return {k: v.format(n=n) for k, v in shared.items()} | more

    _stage_case("A", _params("A", "shared_build", mesh_mode="grid_matched", **shared_for("A")))
    _stage_case(
        "B0",
        _params(
            "B0",
            "shared_build",
            mesh_mode="variable",
            nominal_cell_size_m=20.0,
            horizontal_epsg=EPSG,
            **shared_for("B0"),
        ),
    )
    _stage_case(
        "B1",
        _params(
            "B1",
            "shared_build",
            mesh_mode="variable",
            nominal_cell_size_m=20.0,
            horizontal_epsg=EPSG,
            refinement_regions=[{"path": f"{ZPATH}/B1/refine.gpkg", "cell_size_m": 10.0}],
            **shared_for("B1"),
        ),
    )
    for name, change in GEOMETRY_VARIANTS.items():
        _write_project(_case_dir(name), hp.MeshSettings("grid_matched"))
        text = (_case_dir(name) / "proj.g01").read_bytes().decode().replace("\r\n", "\n")
        hp.write_text_file(_case_dir(name) / "proj.g01", change(text))
        _stage_case(name, _params(name, "shared_build", mesh_mode="grid_matched", **shared_for(name)))
    events = LOCAL / "events"
    for name, peak in (("C", 1.0), ("D", 2.5), ("E", 1.0), ("F", 1.0)):
        folder = events / name
        folder.mkdir(parents=True)
        kwargs = {}
        if name == "E":
            zones = np.ones((NROWS, NCOLS), dtype="i4")
            xs = [X_MIN + (c + 0.5) * CELL for c in range(NCOLS)]
            ys = [Y_MAX - (r + 0.5) * CELL for r in range(NROWS)]
            times = [START + timedelta(minutes=30 * k) for k in range(3)]
            hp.write_gridded_precipitation_netcdf(folder / "rain.nc", zones, {1: [10.0, 10.0, 10.0]}, times, xs, ys)
            kwargs["precipitation_file"] = "rain.nc"
        if name == "F":
            centres = hp.grid_matched_points(GRID)
            dem = _dem().ravel()
            wse = np.maximum(dem, 11.0)
            hp.write_initial_condition_hdf(folder / "ic.hdf", wse, centres, START)
            kwargs["initial_results_file"] = "ic.hdf"
        hp.write_text_file(
            folder / "proj.u01",
            hp.write_unsteady_text(SETTINGS, {"n1": _series(peak)}, INFLOW, BOUNDARIES, {}, **kwargs),
        )
        hp.write_text_file(folder / "proj.p01", hp.write_plan_text(START, END, SETTINGS, title="proj"))
        _stage_case(name, _params(name, "event_prepare"), folder)
    print(f"built {sorted(p.name for p in LOCAL.iterdir())} under {LOCAL}")


_ACCEPT = """\
# One-time acceptance of HEC-RAS 6.6's Terms and Conditions in this job's throwaway prefix, with the developer's
# explicit assent (gate G15, recorded in measurement_record.json). Run only by the measurement driver.
# RasTcu.accept_gui_terms cannot run under Wine (psutil's process-exe query fails there with WinError 6), so the
# release's own sentinel, the value the dialog's "I Agree" writes, is recorded through RasTcu's writer.
import json
import sys
import winreg

from ras_commander import RasTcu

before = RasTcu.status(ras_version="__RAS__")
wrote = RasTcu._write_target_sentinel(winreg.HKEY_CURRENT_USER, before.registry_key, "__RAS__")
after = RasTcu.status(ras_version="__RAS__")
receipt = {"registry_key": before.registry_key, "accepted_before": before.accepted, "sentinel_written": wrote,
           "accepted_after": after.accepted, "reason_after": after.reason}
json.dump(receipt, open(sys.argv[1], "w"), indent=2)
print("accepted", after.accepted)
sys.exit(0 if after.accepted else 1)
"""

_WINLIST = """\
# Lists the top-level windows of the Wine prefix and their child texts, to see which dialog a stalled Ras.exe shows.
import ctypes
from ctypes import wintypes

user32 = ctypes.windll.user32
proc = ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)


def text(hwnd):
    buf = ctypes.create_unicode_buffer(512)
    user32.GetWindowTextW(hwnd, buf, 512)
    return buf.value


def cls(hwnd):
    buf = ctypes.create_unicode_buffer(256)
    user32.GetClassNameW(hwnd, buf, 256)
    return buf.value


def child(hwnd, _):
    print("    child", cls(hwnd), repr(text(hwnd)), bool(user32.IsWindowVisible(hwnd)))
    return True


def top(hwnd, _):
    print("window", cls(hwnd), repr(text(hwnd)), "visible" if user32.IsWindowVisible(hwnd) else "hidden")
    user32.EnumChildWindows(hwnd, proc(child), 0)
    return True


user32.EnumWindows(proc(top), 0)

# HEC-RAS's own message form carries a "Copy Text to Clipboard" button; clicking it puts the message text on the
# clipboard, which is the only way to read a VB6 label from outside the process.
import time

found = []


def find_button(hwnd, _):
    if text(hwnd) == "Copy Text to Clipboard":
        found.append(hwnd)
    return True


def find_form(hwnd, _):
    user32.EnumChildWindows(hwnd, proc(find_button), 0)
    return True


user32.EnumWindows(proc(find_form), 0)
for button in found:
    user32.SendMessageW(button, 0x00F5, 0, 0)  # BM_CLICK
    time.sleep(1.0)
    if user32.OpenClipboard(0):
        user32.GetClipboardData.restype = ctypes.c_void_p
        handle = user32.GetClipboardData(13)  # CF_UNICODETEXT
        if handle:
            ctypes.windll.kernel32.GlobalLock.restype = ctypes.c_void_p
            print("MESSAGE:", ctypes.wstring_at(ctypes.windll.kernel32.GlobalLock(ctypes.c_void_p(handle))))
        user32.CloseClipboard()
"""

_RAS_DIRECT = """\
# Launches Ras.exe the way ras-commander does, one raw quoted command line, so HEC-RAS's own parser accepts it.
import pathlib
import subprocess
import sys
import time

project = pathlib.PureWindowsPath(sys.argv[1])
exe = r"C:\\Program Files (x86)\\HEC\\HEC-RAS\\__RAS__\\Ras.exe"
command = f'"{exe}" -c "{project / "proj.prj"}" "{project / "proj.p01"}"'
print("command:", command, flush=True)
start = time.time()
process = subprocess.Popen(command)
try:
    code = process.wait(timeout=240)
except subprocess.TimeoutExpired:
    process.kill()
    code = "timeout"
print("return code:", code, "seconds:", round(time.time() - start, 1), flush=True)
for path in sorted(pathlib.Path(sys.argv[1]).iterdir()):
    print(path.name, path.stat().st_size if path.is_file() else "dir")
"""

_INNER = r"""#!/bin/bash
set -u
export WINEPREFIX=/wp WINEDEBUG=-all WINEARCH=win64 DISPLAY= WINEDLLOVERRIDES=mscoree,mshtml=
export RUN=__REMOTE__
cd /wp
t0=$(date +%s.%N)
tar xzf __ROOT__/__PREFIX__
echo "untar $(awk "BEGIN{print $(date +%s.%N) - $t0}")" >> $RUN/stages.txt
PY=$(find /wp/drive_c -iname python.exe -path "*Python311*" | grep -v venv | head -n 1)
echo "PY=$PY" >> $RUN/stages.txt
env -u WINEDLLOVERRIDES xvfb-run -a wine "$PY" -m pip install "ras-commander[full]==0.126.0" \
psutil==7.2.2 pythonnet==3.2.1 > $RUN/pip_psutil.log 2>&1
echo "pip psutil rc=$?" >> $RUN/stages.txt
acc=$(date +%s.%N)
env -u WINEDLLOVERRIDES timeout 300 xvfb-run -a wine "$PY" "Z:$RUN/tcu_accept.py" \
  "Z:$RUN/tcu_receipt.json" > $RUN/tcu_accept.log 2>&1
echo "tcu_accept rc=$? seconds=$(awk "BEGIN{print $(date +%s.%N) - $acc}")" >> $RUN/stages.txt
# ras-commander's Wine setup also wants GDI+ and the core fonts (System.Drawing in RasMapper).
env -u WINEDLLOVERRIDES xvfb-run -a bash __ROOT__/dl/winetricks -q gdiplus corefonts > $RUN/winetricks2.log 2>&1
echo "winetricks gdiplus corefonts rc=$?" >> $RUN/stages.txt
# The HEC-RAS installer's COM registration of RasMapper did not survive in the prefix (Ras.exe then shows "ActiveX
# component can't create object"), so register the 32-bit and 64-bit RasMapperLib the way the installer would.
for FW in Framework Framework64; do
  env -u WINEDLLOVERRIDES xvfb-run -a wine "C:\\windows\\Microsoft.NET\\$FW\\v4.0.30319\\RegAsm.exe" \
    "C:\\Program Files (x86)\\HEC\\HEC-RAS\\__RAS__\\RasMapperLib.dll" /codebase >> $RUN/regasm.log 2>&1
  echo "regasm $FW rc=$?" >> $RUN/stages.txt
done
# Direct Ras.exe launch on a copy of case A, the command ras-commander builds (-c project plan), without ras-commander's
# psutil-based monitoring (which fails under Wine): shows whether Ras.exe itself preprocesses and solves under Wine.
cp -a $RUN/A $RUN/R && rm -f $RUN/R/result.json
d0=$(date +%s.%N)
env -u WINEDLLOVERRIDES timeout 300 xvfb-run -a bash -c '
  wine "$0" "Z:$RUN/ras_direct.py" "Z:$RUN/R" > $RUN/R.log 2>&1 &
  W=$!
  ( sleep 90; echo "== windows at 90 s"; wine "$0" "Z:$RUN/winlist.py" ) > $RUN/R.diag 2>&1 &
  wait $W' "$PY"
echo "direct Ras.exe rc=$? seconds=$(awk "BEGIN{print $(date +%s.%N) - $d0}")" >> $RUN/stages.txt
ls -la $RUN/R > $RUN/R.listing 2>&1
# RasMapperLib wants the HEC-RAS GDAL folder beside the Python that drives it (ras-commander makes a junction on
# Windows; under Wine a symlink does the same job).
HECGDAL="/wp/drive_c/Program Files (x86)/HEC/HEC-RAS/__RAS__/GDAL"
if [ -d "$HECGDAL" ]; then ln -sfn "$HECGDAL" "$(dirname "$PY")/GDAL"; echo "gdal link ok" >> $RUN/stages.txt
else echo "no GDAL folder at $HECGDAL" >> $RUN/stages.txt; fi
stage() {  # name
  local n=$1 s e rc
  s=$(date +%s.%N)
  env -u WINEDLLOVERRIDES timeout 240 xvfb-run -a bash -c '
    wine "$0" "$1" "$2" > "$3" 2>&1 &
    W=$!
    ( sleep 60; echo "== processes at 100 s"
      ps -eo pid,etime,pcpu,args | grep -i -E "ras|wine" | grep -v grep | cut -c1-200
      wine "$0" "Z:$RUN/winlist.py" ) > "$4" 2>&1 &
    wait $W' "$PY" "Z:$RUN/$n/hecras_prepare.py" "Z:$RUN/$n/hecras_prepare.json" $RUN/$n.log $RUN/$n.diag
  rc=$?
  e=$(date +%s.%N)
  echo "$n rc=$rc seconds=$(awk "BEGIN{print $e - $s}")" >> $RUN/stages.txt
}
event() {  # name
  cp -a $RUN/A $RUN/$1 && rm -f $RUN/$1/result.json && cp -f $RUN/events/$1/* $RUN/$1/
  stage $1
}
stage A
stage B0
stage B1
for v in V1 V2 V3; do stage $v; done
for n in C D E F; do event $n; done
ls -laR $RUN/A $RUN/C > $RUN/listing.txt 2>&1
echo done >> $RUN/stages.txt
"""

_NATIVE = r"""#!/bin/bash
# The native Linux solve stage, outside Wine and outside the container, on what the Wine preprocessing wrote.
# HEC-RAS 7.x ships the solver beside its Windows install (Linux/Linux/RasUnsteady with libs/); the driver unpacks
# only that folder from the prefix tarball. Each case is solved in its own folder and timed.
set -u
RUN=__REMOTE__
mkdir -p $RUN/linux
t0=$(date +%s.%N)
tar xzf __ROOT__/__PREFIX__ -C $RUN/linux "./drive_c/Program Files (x86)/HEC/HEC-RAS/__RAS__/Linux" 2>> $RUN/native.log
echo "linux_unpack seconds=$(awk "BEGIN{print $(date +%s.%N) - $t0}")" >> $RUN/native_stages.txt
SOLVER="$RUN/linux/drive_c/Program Files (x86)/HEC/HEC-RAS/__RAS__/Linux/Linux"
chmod +x "$SOLVER/RasUnsteady" "$SOLVER/run_helper.sh" "$SOLVER/RasGeomPreprocess" 2>> $RUN/native.log
export LD_LIBRARY_PATH="$SOLVER/libs:$SOLVER/libs/mkl:$SOLVER/libs/rhel_8:${LD_LIBRARY_PATH:-}"
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
for n in C D E F; do
  cd $RUN/$n || continue
  echo "== $n files" >> $RUN/native.log; ls -la >> $RUN/native.log 2>&1
  if [ ! -f proj.p01.tmp.hdf ]; then echo "$n skipped: no proj.p01.tmp.hdf" >> $RUN/native_stages.txt; continue; fi
  s=$(date +%s.%N)
  timeout 900 "$SOLVER/RasUnsteady" proj.p01.tmp.hdf x01 > $RUN/$n.solve.log 2>&1
  rc=$?
  echo "$n solve rc=$rc seconds=$(awk "BEGIN{print $(date +%s.%N) - $s}")" >> $RUN/native_stages.txt
  ls -la > $RUN/$n.after.listing 2>&1
done
echo done >> $RUN/native_stages.txt
"""

_SBATCH = """#!/bin/bash
#SBATCH -A __ACCOUNT__ -p standard -N 1 --ntasks=1 --cpus-per-task=8 --mem=32G -t 03:00:00 -o __REMOTE__/job_%j.out
module load apptainer
cd __ROOT__
mkdir -p /tmp/hr_$SLURM_JOB_ID/wp
apptainer exec --writable-tmpfs --bind __ROOT__ \\
  --bind /tmp/hr_$SLURM_JOB_ID/wp:/wp base22hq.sif bash __REMOTE__/inner.sh
echo exit $? >> __REMOTE__/stages.txt
rm -rf /tmp/hr_$SLURM_JOB_ID
if [ "__NATIVE__" = "yes" ]; then bash __REMOTE__/native.sh; fi
"""


def _ssh(*args: str, timeout: int = 120) -> str:
    done = subprocess.run(["ssh", "-o", "BatchMode=yes", HOST, *args], capture_output=True, text=True, timeout=timeout)
    if done.returncode:
        raise RuntimeError(f"ssh {args}: {done.stderr}")
    return done.stdout


def _fill(text: str) -> str:
    """Substitute the cluster paths, the prefix and the HEC-RAS release into a script template."""
    for key, value in (
        ("__REMOTE__", REMOTE),
        ("__ROOT__", ROOT),
        ("__PREFIX__", PREFIX),
        ("__RAS__", RAS_VERSION),
        ("__ACCOUNT__", ACCOUNT),
        ("__NATIVE__", "yes" if RAS_VERSION.startswith("7.") else "no"),
    ):
        text = text.replace(key, value)
    return text


def run() -> None:
    (LOCAL / "winlist.py").write_text(_WINLIST)
    (LOCAL / "ras_direct.py").write_text(_fill(_RAS_DIRECT))
    (LOCAL / "tcu_accept.py").write_text(_fill(_ACCEPT))
    (LOCAL / "inner.sh").write_text(_fill(_INNER))
    (LOCAL / "native.sh").write_text(_fill(_NATIVE))
    (LOCAL / "job.sbatch").write_text(_fill(_SBATCH))
    _ssh(f"rm -rf {REMOTE} && mkdir -p {REMOTE}")
    subprocess.run(["rsync", "-a", "-e", "ssh -o BatchMode=yes", f"{LOCAL}/", f"{HOST}:{REMOTE}/"], check=True)
    job = _ssh(f"cd {REMOTE} && sbatch --parsable job.sbatch").strip().split(";")[0]
    print("submitted", job, flush=True)
    (LOCAL / "job_id").write_text(job)


def wait(limit_s: int = 270) -> bool:
    job = (LOCAL / "job_id").read_text().strip()
    end = time.time() + limit_s
    while time.time() < end:
        state = _ssh(f"squeue -h -j {job} -o %T").strip()
        stages = _ssh(f"cat {REMOTE}/stages.txt 2>/dev/null || true")
        if not state or "done" in stages:
            print(stages)
            return True
        time.sleep(20)
    print(_ssh(f"cat {REMOTE}/stages.txt 2>/dev/null || true"), "(still running)")
    return False


def pull() -> None:
    out = LOCAL / "pulled"
    out.mkdir(exist_ok=True)
    subprocess.run(
        [
            "rsync",
            "-a",
            "-e",
            "ssh -o BatchMode=yes",
            "--include=*/",
            "--include=*.json",
            "--include=*.log",
            "--include=*.diag",
            "--include=*.hdf",
            "--include=*.listing",
            "--include=*.tmp.hdf",
            "--include=*.b01",
            "--include=*.x01",
            "--include=*.O01",
            "--include=*.bco01",
            "--include=*.txt",
            "--include=*.out",
            "--exclude=*",
            f"{HOST}:{REMOTE}/",
            f"{out}/",
        ],
        check=True,
    )
    print("pulled to", out)


if __name__ == "__main__":
    {"build": build, "run": run, "wait": wait, "pull": pull}[sys.argv[1]]()
