"""The Rivanna measurement driver of chunk A1 (DR-1): solves HEC's Davis pipe example twice from one set of
pre-solve files and evaluates DR-1's route over the two results.

    HHEMT_MEASURE_ACCEPT_TCU=yes python tests/fixtures/hecras/pipe_measure_driver.py run   # stage, sbatch
    python tests/fixtures/hecras/pipe_measure_driver.py wait                                # until the job ends
    python tests/fixtures/hecras/pipe_measure_driver.py pull                                # results to LOCAL
    python tests/fixtures/hecras/pipe_measure_driver.py evaluate                            # pipe result datasets

``HHEMT_MEASURE_MODE=equations`` measures the text HEC-RAS records for each value of the two equation-set keys (chunk
K1): ``run``, ``wait``, ``pull``, ``evaluate``. It prepares the Davis example once per value in the production
preparation image (``HHEMT_MEASURE_IMAGE``), whose Wine prefix already holds the user's Terms and Conditions
acceptance; the mode reads that state and writes no sentinel. ``evaluate`` stores the texts in the record's
``equation_sets`` section.

It is not a test module. One job, three cases, each a copy of the archive's ``Pipes/Davis`` folder:

``P``  pre-solve: ``Ras.exe -c -Linux`` under Wine preprocesses the plan and writes ``*.p02.tmp.hdf`` and ``x02``.
``N``  native: a copy of P's files; ``RasUnsteady <tmp.hdf> x02`` outside Wine and outside the container.
``W``  Wine: a copy of the original files; ``Ras.exe -c`` full compute.

The native solver cannot run without the files P's preprocessing writes, and nothing outside Ras.exe writes them
(RasGeomPreprocess and RasUnsteady need ``io.x`` and ``*.p02.tmp.hdf``), so the native arm depends on the same
HEC-RAS Terms and Conditions sentinel as the Wine arm. The driver writes that sentinel in the throwaway Wine prefix
only when ``HHEMT_MEASURE_ACCEPT_TCU=yes`` is set, which records that the developer assented for this measurement.
"""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import h5py
import numpy as np

# "main": cases P, W, N; "probe": the HDF-writer probe, PA to PD; "equations": the equation-set texts
MODE = os.environ.get("HHEMT_MEASURE_MODE", "main")
LOCAL = Path(tempfile.gettempdir()) / ("hecras_pipe_1a1" + ("" if MODE == "main" else f"_{MODE}"))
ROOT = os.environ["HHEMT_MEASURE_ROOT"]  # the measurement directory on cluster scratch: image, prefix, installer
ACCOUNT = os.environ["HHEMT_MEASURE_ACCOUNT"]  # the Slurm account
HOST = os.environ.get("HHEMT_MEASURE_HOST", "rivanna")
RAS = "7.0.2"
PREFIX = "prefix702.tgz"
WORK = os.environ.get("HHEMT_MEASURE_WORK", f"{ROOT}/pipe_1a1")  # holds ex702.zip (the HEC archive) and the run folder
REMOTE = f"{WORK}/run" + ("" if MODE == "main" else f"_{MODE}")
ARCHIVE_URL = (
    "https://github.com/HydrologicEngineeringCenter/hec-downloads/releases/download/1.0.48/Example_Projects_7_0_2.zip"
)
ARCHIVE_SHA256 = "5f6da1e2b718cb86cca35a18bc7ddd9f77be775ad6f706d4456fdf9db22411d0"
MEMBER = "7.0.2 Examples/Pipes/Davis"
PROJECT = "DavisStormSystem"
PLAN = "p02"

# DR-1: written before any solve. Depth is in feet and flow in cubic feet per second (the project is US customary).
# Two arrays are compared: per pipe node the maximum over the plan's output times of (water surface - invert
# elevation), and per conduit the maximum over those times of the flow. Two arrays agree when, for every element,
# |a - b| <= ATOL + RTOL * |reference|.
TOLERANCE = {"depth_atol_ft": 0.05, "flow_atol_cfs": 0.5, "rtol": 0.02}

_ACCEPT = """\
import json, sys, winreg
from ras_commander import RasTcu
before = RasTcu.status(ras_version="__RAS__")
wrote = RasTcu._write_target_sentinel(winreg.HKEY_CURRENT_USER, before.registry_key, "__RAS__")
after = RasTcu.status(ras_version="__RAS__")
json.dump({"registry_key": before.registry_key, "accepted_before": before.accepted, "sentinel_written": wrote,
           "accepted_after": after.accepted, "reason_after": after.reason}, open(sys.argv[1], "w"), indent=2)
sys.exit(0 if after.accepted else 1)
"""

_RAS_DIRECT = """\
import pathlib, subprocess, sys, time
folder = pathlib.PureWindowsPath(sys.argv[1])
exe = r"C:\\\\Program Files (x86)\\\\HEC\\\\HEC-RAS\\\\__RAS__\\\\Ras.exe"
command = f'"{exe}" {sys.argv[2]} "{folder / "__PROJECT__.prj"}" "{folder / "__PROJECT__.__PLAN__"}"'
print("command:", command, flush=True)
start = time.time()
process = subprocess.Popen(command)
try:
    code = process.wait(timeout=int(sys.argv[3]))
except subprocess.TimeoutExpired:
    process.kill()
    code = "timeout"
print("return code:", code, "seconds:", round(time.time() - start, 1), flush=True)
"""

_INNER = r"""#!/bin/bash
set -u
export WINEPREFIX=/wp WINEDEBUG=-all WINEARCH=win64 DISPLAY= WINEDLLOVERRIDES=mscoree,mshtml=
export RUN=__REMOTE__
cd /wp
tar xzf __ROOT__/__PREFIX__
PY=$(find /wp/drive_c -iname python.exe -path "*Python311*" | grep -v venv | head -n 1)
env -u WINEDLLOVERRIDES xvfb-run -a wine "$PY" -m pip install "ras-commander[full]==0.126.0" psutil==7.2.2 \
  pythonnet==3.2.1 > $RUN/pip.log 2>&1
echo "pip rc=$?" >> $RUN/stages.txt
if [ "__ACCEPT__" != "yes" ]; then echo "tcu not accepted: stop" >> $RUN/stages.txt; exit 3; fi
env -u WINEDLLOVERRIDES timeout 300 xvfb-run -a wine "$PY" "Z:$RUN/tcu_accept.py" "Z:$RUN/tcu_receipt.json" \
  > $RUN/tcu_accept.log 2>&1
echo "tcu_accept rc=$?" >> $RUN/stages.txt
env -u WINEDLLOVERRIDES xvfb-run -a bash __ROOT__/dl/winetricks -q gdiplus corefonts > $RUN/winetricks2.log 2>&1
for FW in Framework Framework64; do
  env -u WINEDLLOVERRIDES xvfb-run -a wine "C:\\windows\\Microsoft.NET\\$FW\\v4.0.30319\\RegAsm.exe" \
    "C:\\Program Files (x86)\\HEC\\HEC-RAS\\__RAS__\\RasMapperLib.dll" /codebase >> $RUN/regasm.log 2>&1
done
ras() {  # case flags timeout_s
  local s=$(date +%s.%N)
  env -u WINEDLLOVERRIDES timeout $(($3 + 60)) xvfb-run -a wine "$PY" "Z:$RUN/ras_direct.py" "Z:$RUN/$1" "$2" "$3" \
    > $RUN/$1.ras.log 2>&1
  echo "$1 ras '$2' rc=$? seconds=$(awk "BEGIN{print $(date +%s.%N) - $s}")" >> $RUN/stages.txt
}
__WINE_STEPS__
"""

_WINE_STEPS = {
    "main": 'ras P "-c -Linux" 900\nKMP_AFFINITY=disabled OMP_PROC_BIND=false ras W "-c" 5400',
    "probe": "\n".join(f'ras {c} "-c -Linux" 900' for c in ("PA", "PB", "PC", "PD")),
}

_NATIVE = r"""#!/bin/bash
set -u
RUN=__REMOTE__
mkdir -p $RUN/linux
tar xzf __ROOT__/__PREFIX__ -C $RUN/linux "./drive_c/Program Files (x86)/HEC/HEC-RAS/__RAS__/Linux" 2> $RUN/native.log
SOLVER="$RUN/linux/drive_c/Program Files (x86)/HEC/HEC-RAS/__RAS__/Linux/Linux"
chmod +x "$SOLVER/RasUnsteady"
export LD_LIBRARY_PATH="$SOLVER/libs:$SOLVER/libs/mkl:$SOLVER/libs/rhel_8:${LD_LIBRARY_PATH:-}"
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
for pair in __NATIVE_PAIRS__; do
dst=${pair%%:*}; src=${pair##*:}
rm -rf $RUN/$dst && cp -a $RUN/$src $RUN/$dst
cd $RUN/$dst
rm -f __PROJECT__.__PLAN__.hdf
s=$(date +%s.%N)
timeout 3600 "$SOLVER/RasUnsteady" __PROJECT__.__PLAN__.tmp.hdf x02 > $RUN/$dst.solve.log 2>&1
echo "$dst solve rc=$? seconds=$(awk "BEGIN{print $(date +%s.%N) - $s}")" >> $RUN/stages.txt
ls -la > $RUN/$dst.after.listing 2>&1
done
"""

_SBATCH = """#!/bin/bash
#SBATCH -A __ACCOUNT__ -p standard -N 1 --ntasks=1 --cpus-per-task=8 --mem=32G -t 04:00:00 -o __REMOTE__/job_%j.out
module load apptainer
cd __ROOT__
mkdir -p /tmp/hr_$SLURM_JOB_ID/wp
SRC="__WORK__/ex/__MEMBER__"
for c in __CASES__; do
  rm -rf __REMOTE__/$c; mkdir -p __REMOTE__/$c; cp -a "$SRC/." __REMOTE__/$c/; rm -rf __REMOTE__/$c/Backup
  [ -f __WORK__/probe_geom/$c.g02.hdf ] && cp __WORK__/probe_geom/$c.g02.hdf __REMOTE__/$c/__PROJECT__.g02.hdf
done
apptainer exec --writable-tmpfs --bind __ROOT__ --bind __WORK__ \\
  --bind /tmp/hr_$SLURM_JOB_ID/wp:/wp base22hq.sif bash __REMOTE__/inner.sh
echo exit $? >> __REMOTE__/stages.txt
rm -rf /tmp/hr_$SLURM_JOB_ID
bash __REMOTE__/native.sh
echo done >> __REMOTE__/stages.txt
"""


# The equation-set cases: (case, 'UNET D2 Equation' code, 'PS Equation' code). Each value of each key appears once.
_EQUATION_CASES = (("E0", 0, 0), ("E1", 1, 0), ("E2", 2, 0), ("S1", 0, 1))
_EQUATION_VALUES = {
    "hecras_equation_set": ("2D Equation Set", {"diffusion_wave": "E0", "swe_elm": "E1", "swe_em": "E2"}),
    "hecras_pipe_equation_set": ("PS Equation Set", {"diffusion_wave": "E0", "shallow_water": "S1"}),
}

_TCU_STATUS = """\
import json, sys
from ras_commander import RasTcu
status = RasTcu.status(ras_version="__RAS__")
json.dump({"registry_key": status.registry_key, "accepted": status.accepted}, open(sys.argv[1], "w"), indent=2)
sys.exit(0 if status.accepted else 1)
"""

_EQUATION_INNER = r"""#!/bin/bash
set -u
RUN=__REMOTE__
WP="$(mktemp -d "${TMPDIR:-/tmp}/hhemt_wp.XXXXXX")"; trap 'rm -rf "$WP"' EXIT
tar xzf /opt/hhemt/hecras/prefix.tgz -C "$WP"
export WINEPREFIX="$WP" WINEDEBUG=-all WINEARCH=win64 DISPLAY=; unset WINEDLLOVERRIDES
PY="$(find "$WP/drive_c" -iname python.exe -path "*Python311*" | grep -v venv | head -n 1)"
ln -sfn "$WP/drive_c/Program Files (x86)/HEC/HEC-RAS/__RAS__/GDAL" "$(dirname "$PY")/GDAL"
if ! xvfb-run -a wine "$PY" "Z:$RUN/tcu_status.py" "Z:$RUN/tcu_status.json" > $RUN/tcu_status.log 2>&1; then
  echo "terms not accepted in the image: stop" >> $RUN/stages.txt
  exit 3
fi
for c in __EQUATION_CASE_NAMES__; do
  timeout 960 xvfb-run -a wine "$PY" "Z:$RUN/ras_direct.py" "Z:$RUN/$c" "-c -Linux" 900 > $RUN/$c.ras.log 2>&1
  echo "$c ras rc=$?" >> $RUN/stages.txt
done
"""

_EQUATION_SBATCH = r"""#!/bin/bash
#SBATCH -A __ACCOUNT__ -p standard -N 1 --ntasks=1 --cpus-per-task=8 --mem=32G -t 01:30:00 -o __REMOTE__/job_%j.out
module load apptainer
SRC="__WORK__/ex/__MEMBER__"
for spec in __EQUATION_SPECS__; do
  IFS=: read -r c d2 ps <<< "$spec"
  rm -rf __REMOTE__/$c; mkdir -p __REMOTE__/$c; cp -a "$SRC/." __REMOTE__/$c/; rm -rf __REMOTE__/$c/Backup
  P=__REMOTE__/$c/__PROJECT__.__PLAN__
  sed -i "s/^\(UNET D2 Equation=\)[^\r]*/\1 $d2 /; s/^\(PS Equation=\)[^\r]*/\1 $ps /" $P
  grep -E "^(UNET D2 Name|UNET D2 Equation|PS Name|PS Equation)=" $P > __REMOTE__/$c.plan_keys.txt
done
sha256sum __IMAGE__ > __REMOTE__/image.txt
apptainer exec --writable-tmpfs --bind __WORK__ __IMAGE__ bash __REMOTE__/inner.sh
echo exit $? >> __REMOTE__/stages.txt
echo done >> __REMOTE__/stages.txt
"""


def _fill(text: str) -> str:
    for key, value in (
        ("__REMOTE__", REMOTE),
        ("__ROOT__", ROOT),
        ("__WORK__", WORK),
        ("__PREFIX__", PREFIX),
        ("__RAS__", RAS),
        ("__ACCOUNT__", ACCOUNT),
        ("__MEMBER__", MEMBER),
        ("__PROJECT__", PROJECT),
        ("__PLAN__", PLAN),
        ("__CASES__", "P W" if MODE == "main" else "PA PB PC PD"),
        ("__WINE_STEPS__", _WINE_STEPS.get(MODE, "")),
        ("__EQUATION_SPECS__", " ".join(f"{c}:{d2}:{ps}" for c, d2, ps in _EQUATION_CASES)),
        ("__EQUATION_CASE_NAMES__", " ".join(c for c, _, _ in _EQUATION_CASES)),
        ("__IMAGE__", os.environ.get("HHEMT_MEASURE_IMAGE", "")),
        ("__NATIVE_PAIRS__", "N:P" if MODE == "main" else "NA:PA NC:PC ND:PD"),
        ("__ACCEPT__", os.environ.get("HHEMT_MEASURE_ACCEPT_TCU", "no")),
    ):
        text = text.replace(key, value)
    return text


def _ssh(*args: str, timeout: int = 120) -> str:
    done = subprocess.run(["ssh", "-o", "BatchMode=yes", HOST, *args], capture_output=True, text=True, timeout=timeout)
    if done.returncode:
        raise RuntimeError(f"ssh {args}: {done.stderr}")
    return done.stdout


def run() -> None:
    LOCAL.mkdir(exist_ok=True)
    files = (
        ("ras_direct.py", _RAS_DIRECT),
        ("tcu_accept.py", _ACCEPT),
        ("inner.sh", _INNER),
        ("native.sh", _NATIVE),
        ("job.sbatch", _SBATCH),
    )
    if MODE == "equations":
        if not os.environ.get("HHEMT_MEASURE_IMAGE"):
            raise SystemExit("set HHEMT_MEASURE_IMAGE to the HEC-RAS preparation image on the cluster")
        files = (
            ("ras_direct.py", _RAS_DIRECT),
            ("tcu_status.py", _TCU_STATUS),
            ("inner.sh", _EQUATION_INNER),
            ("job.sbatch", _EQUATION_SBATCH),
        )
    for name, text in files:
        (LOCAL / name).write_text(_fill(text))
    _ssh(
        f"mkdir -p {WORK} && cd {WORK} && ( [ -f ex702.zip ] || curl -sL -o ex702.zip {ARCHIVE_URL} ) "
        f"&& echo '{ARCHIVE_SHA256}  ex702.zip' | sha256sum -c - "
        f"&& ( [ -d ex ] || unzip -q ex702.zip '{MEMBER}/*' -d ex ) && rm -rf {REMOTE} && mkdir -p {REMOTE}",
        timeout=600,
    )
    subprocess.run(["rsync", "-a", "-e", "ssh -o BatchMode=yes", f"{LOCAL}/", f"{HOST}:{REMOTE}/"], check=True)
    job = _ssh(f"cd {REMOTE} && sbatch --parsable job.sbatch").strip().split(";")[0]
    (LOCAL / "job_id").write_text(job)
    print("submitted", job, flush=True)


def wait(limit_s: int = 270) -> bool:
    job = (LOCAL / "job_id").read_text().strip()
    end = time.time() + limit_s
    while time.time() < end:
        stages = _ssh(f"cat {REMOTE}/stages.txt 2>/dev/null || true")
        if not _ssh(f"squeue -h -j {job} -o %T").strip() or "done" in stages:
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
            "rsync", "-a", "-e", "ssh -o BatchMode=yes", "--include=*/", "--include=*.hdf", "--include=*.log",
            "--include=*.txt", "--include=*.json", "--include=*.listing", "--include=*.out", "--exclude=*",
            f"{HOST}:{REMOTE}/", f"{out}/",
        ],
        check=True,
    )  # fmt: skip


def _pipe_datasets(plan_hdf: Path) -> dict[str, str]:
    """The pipe result datasets of a solved plan HDF with their shapes (empty when it holds none)."""
    hits: dict[str, str] = {}

    def visit(name: str, obj: object) -> None:
        if isinstance(obj, h5py.Dataset) and "Pipe" in name and name.startswith("Results/"):
            hits[name] = f"{obj.shape} {obj.dtype}"

    with h5py.File(plan_hdf) as f:
        f.visititems(visit)
    return hits


def _read_arrays(plan_hdf: Path) -> dict[str, list[float]]:
    """Per pipe node the maximum over output times of Depth; per conduit the maximum over those times of the flows."""
    base = "Results/Unsteady/Output/Output Blocks/Base Output/Unsteady Time Series/Pipe Networks/Davis"
    with h5py.File(plan_hdf) as f:
        depth = f[f"{base}/Nodes/Depth"][:].max(axis=0)
        flow = np.maximum(
            f[f"{base}/Pipes/Pipe Flow US"][:].max(axis=0), f[f"{base}/Pipes/Pipe Flow DS"][:].max(axis=0)
        )
    return {"node_max_depth_ft": depth.astype(float).tolist(), "conduit_max_flow_cfs": flow.astype(float).tolist()}


def _usable(arrays: dict[str, list[float]] | None, nodes: int = 133, conduits: int = 132) -> bool:
    return (
        arrays is not None
        and len(arrays["node_max_depth_ft"]) == nodes
        and len(arrays["conduit_max_flow_cfs"]) == conduits
        and bool(np.isfinite(arrays["node_max_depth_ft"]).all() and np.isfinite(arrays["conduit_max_flow_cfs"]).all())
    )


def _equal(a: dict[str, list[float]], b: dict[str, list[float]]) -> dict[str, object]:
    """Elementwise |a - b| <= atol + rtol * |reference b| for both arrays, with the worst excess of each."""
    out: dict[str, object] = {}
    for key, atol in (
        ("node_max_depth_ft", TOLERANCE["depth_atol_ft"]),
        ("conduit_max_flow_cfs", TOLERANCE["flow_atol_cfs"]),
    ):
        x, y = np.array(a[key]), np.array(b[key])
        excess = np.abs(x - y) - (atol + TOLERANCE["rtol"] * np.abs(y))
        out[key] = {
            "max_abs_difference": float(np.abs(x - y).max()),
            "worst_excess": float(excess.max()),
            "within": bool((excess <= 0).all()),
        }
    return out


def _results_hdf(case: str, root: Path) -> Path:
    """Where each arm's results land: the native solver writes into the tmp HDF, Ras.exe into the plan HDF."""
    suffix = ".tmp.hdf" if case.startswith("N") else ".hdf"
    return root / case / f"{PROJECT}.{PLAN}{suffix}"


def _equation_text(tmp_hdf: Path, attribute: str) -> dict[str, str]:
    """The one text the compiled plan records under ``attribute``, or the refusal that stands in for it."""
    if not tmp_hdf.exists():
        return {"refusal": f"HEC-RAS wrote no {tmp_hdf.name}"}
    with h5py.File(tmp_hdf) as f:
        attrs = f["Plan Data/Plan Parameters"].attrs
        if attribute not in attrs:
            return {"refusal": f"the compiled plan holds no {attribute!r}"}
        texts = sorted({t.decode().strip() for t in np.atleast_1d(attrs[attribute])})
    if len(texts) != 1:
        return {"refusal": f"the compiled plan holds differing texts {texts}"}
    return {"text": texts[0]}


def evaluate_equations() -> None:
    """Store the recorded text or the refusal of every value of both keys in the record's ``equation_sets``."""
    root = LOCAL / "pulled"
    values = {
        key: {
            value: _equation_text(root / case / f"{PROJECT}.{PLAN}.tmp.hdf", attribute) for value, case in cases.items()
        }
        for key, (attribute, cases) in _EQUATION_VALUES.items()
    }
    record_path = Path(__file__).with_name("pipe_measurement_record.json")
    record = json.loads(record_path.read_text())
    driver = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    record["tolerance"]["driver_sha256_at_final_commit"] = driver
    record["equation_sets"] = {
        "driver_sha256": driver,
        "job": int((LOCAL / "job_id").read_text()),
        "image_sha256": (root / "image.txt").read_text().split()[0],
        "terms": json.loads((root / "tcu_status.json").read_text()),
        "values": values,
    }
    record_path.write_text(json.dumps(record, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps(record["equation_sets"], indent=2))


def evaluate() -> None:
    """Print each arm's pipe datasets and arrays, and the equality of the native arm with the Wine arm."""
    root = LOCAL / "pulled"
    arrays: dict[str, dict[str, list[float]] | None] = {}
    for case in ("N", "W") if MODE == "main" else ("NA",):
        hdf = _results_hdf(case, root)
        has = hdf.exists() and bool(_pipe_datasets(hdf))
        arrays[case] = _read_arrays(hdf) if has else None
        print(case, "usable" if _usable(arrays[case]) else "not usable", hdf)
    if arrays.get("N") and arrays.get("W"):
        print("native vs wine", json.dumps(_equal(arrays["N"], arrays["W"]), indent=1))
    (LOCAL / "arrays.json").write_text(json.dumps(arrays))
    print("tolerance", TOLERANCE, "driver sha256", hashlib.sha256(Path(__file__).read_bytes()).hexdigest())


# The probe (DR-1, DR-12): a copy of the Davis geometry HDF whose pipe groups are deleted and re-created through h5py
# from the values read out of the shipped file. PA writes every value as read; PB blanks the fields HEC-RAS may
# derive (and sets every Node Type to Junction) to see which ones preparation fills in again.
_PIPE_GROUPS = ("Geometry/Pipe Networks", "Geometry/Pipe Nodes", "Geometry/Pipe Conduits")
_DERIVED_NODE_FIELDS = (
    "Node Status",
    "Condtui Connections (US:DS)",
    "Terrain Elevation",
    "Depth",
    "Total Connection Count",
)
_DERIVED_CONDUIT_FIELDS = ("Conduit Length", "US Elevation", "DS Elevation", "Slope")


def _copy_group(src: h5py.Group, dst: h5py.Group, blank: bool) -> None:
    for key, attr in src.attrs.items():
        dst.attrs[key] = attr
    for name, item in src.items():
        if isinstance(item, h5py.Group):
            _copy_group(item, dst.create_group(name), blank)
            continue
        data = item[()]
        path = item.name
        if blank and path.endswith("/Geometry/Pipe Nodes/Attributes"):
            for field in _DERIVED_NODE_FIELDS:
                data[field] = np.zeros(1, data.dtype[field])[0]
            data["Node Type"] = np.array(b"Junction", data.dtype["Node Type"])
        if blank and path.endswith("/Geometry/Pipe Conduits/Attributes"):
            for field in _DERIVED_CONDUIT_FIELDS:
                data[field] = 0
        made = dst.create_dataset(
            name,
            data=data,
            dtype=item.dtype,
            chunks=item.chunks,
            maxshape=item.maxshape,
            compression=item.compression,
            compression_opts=item.compression_opts,
            shuffle=item.shuffle,
            fillvalue=item.fillvalue if item.dtype.names is None else None,
        )
        for key, attr in item.attrs.items():
            made.attrs[key] = attr


def build_probe() -> None:
    """Write PA.g02.hdf and PB.g02.hdf locally from the shipped geometry HDF and upload them beside the archive."""
    out = Path(tempfile.gettempdir()) / "hecras_pipe_1a1_probe_geom"
    out.mkdir(exist_ok=True)
    shipped = out / "shipped.g02.hdf"
    subprocess.run(
        ["scp", "-q", "-o", "BatchMode=yes", f"{HOST}:{WORK}/ex/{MEMBER}/{PROJECT}.g02.hdf", str(shipped)], check=True
    )
    # PA: every value as read, no network grid group; PB: derived-candidate fields blanked; PC: as PA with an empty
    # group Davis (the shipped group's attributes only); PD: the shipped file unchanged (control, no file written).
    for case, blank, stub in (("PA", False, False), ("PB", True, False), ("PC", False, True)):
        target = out / f"{case}.g02.hdf"
        target.write_bytes(shipped.read_bytes())
        with h5py.File(target, "r+") as dst, h5py.File(shipped) as src:
            held = {g: src[g] for g in _PIPE_GROUPS}
            for group in _PIPE_GROUPS:
                tmp = dst.create_group(f"_probe/{group}")
                _copy_group(held[group], tmp, blank)
                if group == "Geometry/Pipe Networks":
                    network = tmp["Davis"]
                    if stub:
                        for name in list(network):
                            del network[name]  # the group and its attributes stay, its tables are HEC-RAS's to build
                    else:
                        del tmp["Davis"]
            for group in _PIPE_GROUPS:
                del dst[group]
                dst.move(f"_probe/{group}", group)
            del dst["_probe"]
    _ssh(f"mkdir -p {WORK}/probe_geom")
    subprocess.run(
        [
            "rsync",
            "-a",
            "-e",
            "ssh -o BatchMode=yes",
            *map(str, out.glob("P[ABC].g02.hdf")),
            f"{HOST}:{WORK}/probe_geom/",
        ],
        check=True,
    )


if __name__ == "__main__":
    step = evaluate_equations if MODE == "equations" else evaluate
    {"run": run, "wait": wait, "pull": pull, "evaluate": step, "build_probe": build_probe}[sys.argv[1]]()
