"""Type gate for the kill matrix: exit 1 only when a mutated file has more type diagnostics than the original.

Usage (cwd = the mutated copy): python typegate.py ORIGINAL_ROOT PYTHON FILE...
Diagnostics are compared as a multiset of messages with line and column removed, so pre-existing diagnostics of an
unmutated file never refuse a mutant.
"""

import re
import subprocess
import sys
from collections import Counter
from pathlib import Path

orig_root, python, *files = sys.argv[1:]
ty = str(Path(python).parent / "ty")


def diagnostics(root: Path, rel: str) -> Counter:
    proc = subprocess.run(
        [ty, "check", "--python", python, "--output-format", "concise", rel],
        cwd=root,
        capture_output=True,
        text=True,
    )
    if proc.returncode not in (0, 1):
        print(f"ty exited {proc.returncode}: {proc.stderr}", file=sys.stderr)
        raise SystemExit(2)
    pattern = r"^[^:]+:\d+:\d+: "
    return Counter(re.sub(pattern, "", line) for line in proc.stdout.splitlines() if re.match(pattern, line))


refused = False
for rel in files:
    new = Path(rel)
    if new.read_bytes() == (Path(orig_root) / rel).read_bytes():
        continue
    if diagnostics(Path.cwd(), rel) - diagnostics(Path(orig_root), rel):
        refused = True
raise SystemExit(1 if refused else 0)
