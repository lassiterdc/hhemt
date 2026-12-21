"""The files a SWMM model names by path, as a reprex bundle carries them.

The bundle's copy of the configured ``SWMM_model`` holds the model text with every ``FILE`` row
rewritten to a toolkit-minted name. The referenced-file set is read from the model itself, never
from a configuration list.

One table closes the domain of ``FILE`` rows: the SWMM 5.2.4 sections whose data rows carry a
``FILE`` path, each classified by what the engine does with the path.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from hhemt.exceptions import ConfigurationError

_TIMESERIES = "TIMESERIES"
_TEMPERATURE = "TEMPERATURE"
_FILES = "FILES"
_RAINGAGES = "RAINGAGES"
_BACKDROP = "BACKDROP"
#: The sections whose data rows may carry a FILE path, in the order the table lists them.
_FILE_SECTIONS: tuple[str, ...] = (_TIMESERIES, _TEMPERATURE, _FILES, _RAINGAGES, _BACKDROP)


@dataclass(frozen=True)
class CarriedFile:
    """One referenced file the carried model opens for reading."""

    minted_name: str
    section: str
    row_index: int
    source: Path
    sha256: str


@dataclass(frozen=True)
class SwmmModelPlan:
    """The carried copy of SWMM_model and every referenced file the bundle carries with it."""

    source: Path
    carried_model: bytes
    sha256_before: str
    sha256_after: str
    carried: tuple[CarriedFile, ...]
    row_count: int

    def manifest_record(self) -> dict[str, Any] | None:
        """The ``bundle_manifest.json`` block for the carried model, or None when the model has no FILE row."""
        if self.row_count == 0:
            return None
        return {
            "model_sha256_before": self.sha256_before,
            "model_sha256_after": self.sha256_after,
            "carried_files": [
                {
                    "name": ref.minted_name,
                    "section": ref.section,
                    "row_index": ref.row_index,
                    "sha256": ref.sha256,
                }
                for ref in self.carried
            ],
        }


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _token_spans(line: str) -> list[tuple[int, int, str]]:
    """``(start, end, token)`` for each token of one line, spans inside the row's quotes.

    Mirrors SWMM's ``getTokens`` (``swmm_runnable._tokens``): text from the first ``;`` is dropped
    even inside quotes; a token that begins with ``"`` runs to the next ``"`` or the line end.
    ``start:end`` is the part a rewritten path replaces, so the row keeps its own quoting and
    spacing.
    """
    text = line.split(";", 1)[0]
    spans: list[tuple[int, int, str]] = []
    i, n = 0, len(text)
    while i < n:
        if text[i] in " \t\r\n":
            i += 1
        elif text[i] == '"':
            close = text.find('"', i + 1)
            stop = n if close == -1 else close
            spans.append((i + 1, stop, text[i + 1 : stop]))
            i = stop + 1
        else:
            j = i
            while j < n and text[j] not in " \t\r\n":
                j += 1
            spans.append((i, j, text[i:j]))
            i = j
    return spans


def _resolve(path_text: str, model_dir: Path) -> Path:
    """The path SWMM resolves from the model's directory (``swmm5.c`` ``addAbsolutePath``)."""
    path = Path(path_text)
    return path if path.is_absolute() else model_dir / path


def _classify_row(section_name: str, tokens: list[str], series_catalog, model_dir: Path):
    """``(path_token_index, source, carried)`` for one FILE row of ``section_name``, or None.

    SWMM matches its row keywords by case-insensitive prefix (``input.c`` ``findmatch``/``match``).
    The [TIMESERIES] path is the one ``water_level_boundary.model_series`` resolved, joined to the
    model's directory when the row names it relative.
    """
    from hhemt.swmm_runnable import _fold, _prefix_match

    if section_name == _TIMESERIES:
        if len(tokens) >= 3 and _fold(tokens[1]) == "FILE":
            series = series_catalog.get(_fold(tokens[0]))
            source = series.file if series is not None and series.file is not None else _resolve(tokens[2], model_dir)
            return 2, source, True
        return None
    if section_name == _TEMPERATURE:
        if len(tokens) >= 2 and _prefix_match(tokens[0], "FILE"):
            return 1, _resolve(tokens[1], model_dir), True
        return None
    if section_name == _FILES:
        if len(tokens) < 3:
            return None
        if _prefix_match(tokens[0], "USE"):
            return 2, _resolve(tokens[2], model_dir), True
        if _prefix_match(tokens[0], "SAVE"):
            return 2, None, False
        return None
    if section_name == _RAINGAGES:
        if len(tokens) >= 6 and _prefix_match(tokens[4], "FILE"):
            return 5, None, False
        return None
    if section_name == _BACKDROP:
        if len(tokens) >= 2 and _prefix_match(tokens[0], "FILE"):
            return 1, None, False
        return None
    return None


def plan_model(model_path: Path) -> SwmmModelPlan:
    """Rewrite every FILE row of ``model_path`` to a minted name and list the carried files.

    Engine-opened inputs ([TIMESERIES] FILE, [TEMPERATURE] FILE, [FILES] USE) are carried; an
    absent one raises ``ConfigurationError`` naming its section and row index. Engine-written
    ([FILES] SAVE), per-event replaced ([RAINGAGES] FILE) and engine-ignored ([BACKDROP] FILE)
    rows are rewritten and not carried.

    Every other byte of the model is preserved, including line endings: the text is decoded with
    ``surrogateescape`` and re-encoded the same way, so any byte sequence round-trips unchanged.
    """
    from hhemt.swmm_runnable import _all, _is_data_row, _parse, _render, _tokens
    from hhemt.water_level_boundary import model_series

    model_path = Path(model_path)
    raw = model_path.read_bytes()
    before = hashlib.sha256(raw).hexdigest()
    text = raw.decode("utf-8", errors="surrogateescape")
    sections = _parse(text)
    model_dir = model_path.parent
    series_catalog = model_series(sections, model_dir)

    carried: list[CarriedFile] = []
    row_count = 0
    changed = False
    counters: dict[str, int] = {name: 0 for name in _FILE_SECTIONS}
    for section_name in _FILE_SECTIONS:
        for section in _all(sections, section_name):
            for i, line in enumerate(section.lines):
                if not _is_data_row(line):
                    continue
                row_index = counters[section_name]
                counters[section_name] += 1
                tokens = _tokens(line)
                classified = _classify_row(section_name, tokens, series_catalog, model_dir)
                if classified is None:
                    continue
                path_index, source, is_carried = classified
                spans = _token_spans(line)
                if path_index >= len(spans):
                    continue
                minted = f"hhemt_ref_{section_name.lower()}_{row_index:03d}"
                if is_carried:
                    if not source.is_file():
                        raise ConfigurationError(
                            field="declared_input",
                            message=(
                                f"{model_path} names an absent input in section [{section_name}] row "
                                f"{row_index}: {source}. The bundle would carry a model that cannot open "
                                "its referenced file."
                            ),
                            fix_hint=(
                                "Restore the referenced file or correct that row of SWMM_model, then emit again."
                            ),
                        )
                    carried.append(
                        CarriedFile(
                            minted_name=minted,
                            section=section_name,
                            row_index=row_index,
                            source=source,
                            sha256=_sha256_file(source),
                        )
                    )
                start, end, _token = spans[path_index]
                section.lines[i] = line[:start] + minted + line[end:]
                changed = True
                row_count += 1
    carried_model = _render(sections).encode("utf-8", errors="surrogateescape") if changed else raw
    return SwmmModelPlan(
        source=model_path,
        carried_model=carried_model,
        sha256_before=before,
        sha256_after=hashlib.sha256(carried_model).hexdigest(),
        carried=tuple(carried),
        row_count=row_count,
    )
