import json
import os
import shutil
import subprocess
from pathlib import Path

B = Path(os.environ.get("KM_SCRATCH", os.environ["SCRATCH"])) / "4b1"
nodes = [line.strip() for line in (B / "collected.txt").read_text().splitlines() if "::" in line]
out = B / "reshards"
out.mkdir(exist_ok=True)
jobs = []  # (name, mutants file, cache src, selectors file or None)
for src in (0, 1):
    ms = json.loads((B / f"shards/mutants_{src}.json").read_text())
    for k in range(0, len(ms), 2):
        name = f"{src}g{k // 2}"
        (out / f"mutants_{name}.json").write_text(json.dumps(ms[k : k + 2]))
        jobs.append((name, out / f"mutants_{name}.json", B / f"pairs_{src}.sqlite", None))
n3 = 10
for c in range(n3):
    name = f"3n{c}"
    sub = nodes[c::n3]
    (out / f"nodes_{name}.txt").write_text("\n".join(sub) + "\n")
    jobs.append((name, B / "shards/mutants_3.json", B / "pairs_3.sqlite", out / f"nodes_{name}.txt"))
for name, mfile, cache_src, sel in jobs:
    cache = out / f"pairs_{name}.sqlite"
    shutil.copy(cache_src, cache)
    args = ["sbatch", "--parsable", str(B / "km/shard2.sbatch"), name, str(mfile), str(cache), str(sel or "")]
    print(name, subprocess.check_output(args, text=True).strip())
