"""The record of a scenario's prepared launch inputs, written once, by the preparation.

``launch_inputs.sha256`` holds ``sha256sum`` lines naming the files an adapter's ``launch_input_names`` lists, relative
to the folder that holds the record. The preparation removes any earlier record first and writes the new one, through
a partial file and a rename, only after every step before it succeeded.
"""

from __future__ import annotations

import re
import shlex
from collections.abc import Sequence
from pathlib import Path

from hhemt.exceptions import ProcessingError

RECORD_NAME = "launch_inputs.sha256"
_PARTIAL_NAME = f"{RECORD_NAME}.partial"

#: One ``sha256sum`` line: the digest, a space, the mode mark, the name.
_LINE = re.compile(r"([0-9a-f]{64}) [ *](.+)")


def removal_script(folder: Path) -> str:
    """The shell statement that removes an earlier record of ``folder``."""
    return f"rm -f {shlex.quote(str(Path(folder) / RECORD_NAME))} {shlex.quote(str(Path(folder) / _PARTIAL_NAME))}; "


def write_script(folder: Path, names: Sequence[str]) -> str:
    """The shell statements that record ``names`` of ``folder``; run under ``set -e``.

    A named file that is missing makes ``sha256sum`` fail, so no record is written.
    """
    listed = " ".join(shlex.quote(name) for name in names)
    return (
        f"cd {shlex.quote(str(folder))}; sha256sum -- {listed} > {_PARTIAL_NAME}; mv -f {_PARTIAL_NAME} {RECORD_NAME}"
    )


def read_record(folder: Path) -> dict[str, str] | None:
    """The recorded SHA-256 of each launch input of ``folder`` by name; ``None`` when there is no record."""
    path = Path(folder) / RECORD_NAME
    try:
        text = path.read_text()
    except FileNotFoundError:
        return None
    record: dict[str, str] = {}
    for number, line in enumerate(text.splitlines(), start=1):
        match = _LINE.fullmatch(line)
        if match is None:
            raise ProcessingError(
                "read the launch-input record", path, f"line {number} is not a sha256sum line: {line!r}"
            )
        record[match[2]] = match[1]
    return record
