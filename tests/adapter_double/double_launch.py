"""The seam's launch target: a solver-free program started from a launch stage.

``DoubleAdapter.compose_launch`` returns two stages whose executable is the session's
Python and whose first argument is this file, which is what ASR-6 requires the seam to
support -- an adapter that wraps no compiled executable. Stage ``prepare`` writes the
prepared marker; stage ``solve`` reads the inputs ``build_inputs`` wrote, writes four depth
values and a completion marker. Each exits 0.

Deliberately stdlib only: it is a launched program, so it must not need hhemt importable.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

SEED_ENV = "HHEMT_DOUBLE_SEED"
INPUTS_FILENAME = "double_inputs.json"
DEPTH_FILENAME = "depth.csv"
DONE_FILENAME = ".done"
PREPARED_FILENAME = "prepared.txt"
RECORD_NAME = "launch_inputs.sha256"
STAGE_NAMES = ("prepare", "solve")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="The double scenario's root directory")
    parser.add_argument("stage", choices=STAGE_NAMES, help="The launch stage to run")
    args = parser.parse_args(argv)

    if args.stage == "prepare":
        args.root.mkdir(parents=True, exist_ok=True)
        (args.root / PREPARED_FILENAME).write_text("prepared\n")
        record = "".join(
            f"{hashlib.sha256((args.root / name).read_bytes()).hexdigest()}  {name}\n"
            for name in (INPUTS_FILENAME, PREPARED_FILENAME)
        )
        (args.root / RECORD_NAME).write_text(record)
        return 0

    inputs = json.loads((args.root / INPUTS_FILENAME).read_text())
    seed = int(os.environ[SEED_ENV])
    cells = int(inputs["cells"])
    inflow = float(inputs["inflow"])

    output_dir = args.root / "sim" / "out"
    output_dir.mkdir(parents=True, exist_ok=True)
    depths = [f"{inflow * (seed + cell) / 10:.6f}" for cell in range(cells)]
    (output_dir / DEPTH_FILENAME).write_text("\n".join(depths) + "\n")
    # The marker is written LAST, after every output, exactly as a solver's own completion
    # marker is: a marker with no outputs is the failure the double's judge must catch.
    (output_dir / DONE_FILENAME).write_text("complete\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
