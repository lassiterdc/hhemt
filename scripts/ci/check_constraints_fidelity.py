#!/usr/bin/env python3
"""Check every exact package-set pin against uv pip freeze; extra installed packages are allowed."""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path


def pins(text: str) -> dict[str, str]:
    result = {}
    for line in text.splitlines():
        line = line.split(" #", 1)[0].strip()
        if not line or line.startswith(("#", "-e ")) or " @ " in line:
            continue
        match = re.fullmatch(r"([A-Za-z0-9_.-]+)==([^\s;]+)", line)
        if not match:
            raise ValueError(f"not an exact package-set pin: {line}")
        result[re.sub(r"[-_.]+", "-", match[1]).lower()] = match[2]
    return result


def mismatches(constraints: str, freeze: str) -> list[str]:
    expected, installed = pins(constraints), pins(freeze)
    return [
        f"{name}: expected {version}, installed {installed.get(name, 'missing')}"
        for name, version in sorted(expected.items())
        if installed.get(name) != version
    ]


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("constraints", type=Path)
    parser.add_argument("freeze", type=Path)
    args = parser.parse_args(argv)
    differences = mismatches(args.constraints.read_text(), args.freeze.read_text())
    print("\n".join(differences) if differences else "constraints fidelity: no mismatch")
    return int(bool(differences))


if __name__ == "__main__":
    sys.exit(main())
