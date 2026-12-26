"""Attributed seconds per node id from the baseline junit file; nodes the junit file misses get 0.0."""

import json
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

junit, collected, out = map(Path, sys.argv[1:4])
seconds = {}
for case in ET.parse(junit).getroot().iter("testcase"):
    parts = case.get("classname", "").split(".")
    # tests.test_file[.Class] -> tests/test_file.py::[Class::]name
    file_parts = [p for p in parts if p]
    module_end = next((i for i, p in enumerate(file_parts) if p.startswith("test_")), None)
    if module_end is None:
        continue
    path = "/".join(file_parts[: module_end + 1]) + ".py"
    classes = file_parts[module_end + 1 :]
    node = "::".join([path, *classes, case.get("name", "")])
    seconds[node] = seconds.get(node, 0.0) + float(case.get("time", 0.0))
for line in collected.read_text().splitlines():
    if "::" in line:
        seconds.setdefault(line.strip(), 0.0)
out.write_text(json.dumps(seconds, sort_keys=True))
print(len(seconds), "nodes,", round(sum(seconds.values()), 1), "s")
