"""Split mutants.json into shards: memory-bound mutants in two groups, every migration mutant alone."""

import json
import sys
from pathlib import Path

src, outdir = Path(sys.argv[1]), Path(sys.argv[2])
outdir.mkdir(exist_ok=True)
mutants = json.loads(src.read_text())
memory = [m for m in mutants if "version_migration" not in m["path"]]
migration = [m for m in mutants if "version_migration" in m["path"]]
shards = [memory[0::2], memory[1::2]] + [[m] for m in migration]
for i, shard in enumerate(shards):
    if shard:
        (outdir / f"mutants_{i}.json").write_text(json.dumps(shard))
print(len([s for s in shards if s]))
