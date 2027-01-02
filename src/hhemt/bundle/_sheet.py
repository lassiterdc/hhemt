"""The Path cells of a sensitivity (sweep) sheet: which columns carry files, how a bundle names the files, the ONE
rule that resolves a relative cell, and the text-preserving rewrite of the carried copy of the sheet.

A sweep sheet names input files in ``system.{field}`` and ``analysis.{field}`` columns (``system.SWMM_model``,
``analysis.weather_timeseries``, ...). The bundle emit carries those files under ``sheet_inputs/`` and rewrites the
cells of the carried sheet (and of the ``sensitivity_analysis_definition.csv`` copy) to those bundle-relative names, so
the archive holds no producer path and a consumer resolves every cell against the unpacked bundle.

This module is a LEAF of the ``bundle`` package: it imports ``hhemt.bundle._path_policy`` and ``hhemt.bundle._archive``
at module scope and the config models, ``pandas`` and the exceptions only inside functions, as the package invariant
(no module reachable from ``hhemt.bundle.__init__`` imports ``hhemt.config.*`` at module scope) requires.
"""

from __future__ import annotations

import hashlib
import html
import io
import re
import tempfile
import zipfile
from collections.abc import Iterator, Mapping
from pathlib import Path, PurePosixPath
from typing import TYPE_CHECKING

from hhemt.bundle._archive import write_zip
from hhemt.bundle._path_policy import (
    _PATH_FIELD_POLICY,
    PathPolicy,
    enumerate_path_fields,
    rebase_bundle_relative_paths,
)
from hhemt.version_migration.constants import BUNDLE_MANIFEST_FILENAME

if TYPE_CHECKING:
    import pandas as pd

#: Bundle-root folder the emit carries a sweep sheet's input files under.
SHEET_INPUTS_DIR = "sheet_inputs"

#: The sheet column that names a member's own system config file.
SYSTEM_CONFIG_COLUMN = "system_config_yaml"

#: Bundle-root folder the emit writes each member's rewritten system config under.
MEMBER_CONFIGS_DIR = "member_configs"

#: A cell keyed by ``(column, cell text)``: the pair the planner maps to a bundle name and the rewrite looks up.
CellKey = tuple[str, str]

#: Path policies of the fields a sweep sheet column can carry: one file per cell (a list policy has no scalar cell).
_SHEET_POLICIES = frozenset({PathPolicy.BUNDLE_RELATIVE, PathPolicy.BUNDLE_RELATIVE_OR_NONE})

_NORMALIZED_STAMP = "1980-01-01T00:00:00Z"
_NORMALIZED_PERSON = "hhemt"


def sheet_path_columns() -> dict[str, tuple[str, str]]:
    """Every sweep-sheet column that carries a file: column -> ``(root, field)``.

    DERIVED from ``enumerate_path_fields`` and ``_PATH_FIELD_POLICY`` of the two config models, never hand-kept: a
    top-level Path field whose policy carries an input into the bundle (``bundle_relative`` or
    ``bundle_relative_or_None``). The nested names ``enumerate_path_fields`` also yields, and the list-valued fields,
    are not sheet columns (a cell holds one scalar).
    """
    from hhemt.config.analysis import analysis_config
    from hhemt.config.system import system_config

    columns: dict[str, tuple[str, str]] = {}
    for root, model in (("system", system_config), ("analysis", analysis_config)):
        for name in enumerate_path_fields(model):
            if "." in name or "[" in name or _PATH_FIELD_POLICY.get(name) not in _SHEET_POLICIES:
                continue
            columns[f"{root}.{name}"] = (root, name)
    return columns


def member_config_key(member: str, text: str) -> CellKey:
    """The cell-map key of one member's ``system_config_yaml`` cell.

    Keyed by member as well as text, because two members that name one file get one carried config each.
    """
    return (f"{SYSTEM_CONFIG_COLUMN}[{member}]", text)


def read_sheet(path: Path | str, **read_kwargs):
    """Read a sweep sheet by its lower-cased extension: ``.csv`` and ``.xlsx`` (sheet 0), as production does."""
    import pandas as pd

    path = Path(path)
    extension = path.name.lower().split(".")[-1]
    if extension == "csv":
        return pd.read_csv(path, **read_kwargs)
    if extension == "xlsx":
        return pd.read_excel(path, **read_kwargs)
    raise ValueError("File extension not recognized for file defining sensitivity analysis.")


def find_bundle_root(path: Path | str) -> Path | None:
    """The first ancestor of the resolved ``path`` that holds a bundle manifest, else ``None``."""
    for parent in Path(path).resolve().parents:
        if (parent / BUNDLE_MANIFEST_FILENAME).is_file():
            return parent
    return None


def sheet_base_dir(
    sheet: Path | str, *, analysis_dir: Path | str | None = None, bundle_root: Path | str | None = None
) -> Path | None:
    """The directory a relative cell of ``sheet`` is relative to: THE ONE RELATIVE-CELL RULE.

    The bundle root when the sheet is in a bundle (an explicit ``bundle_root``, else the bundle ``sheet`` sits in),
    and the analysis directory otherwise. The process working directory is never used: the Snakemake rules run with
    ``cwd=analysis_dir`` and the planning process (the CLI) has an arbitrary one. ``None`` when neither is known.
    """
    if bundle_root is not None:
        return Path(bundle_root)
    found = find_bundle_root(sheet)
    if found is not None:
        return found
    return None if analysis_dir is None else Path(analysis_dir)


def resolve_cell(text: str, base: Path | None) -> str:
    """``text`` resolved against ``base`` when relative; an absolute cell, or an unknown ``base``, passes unchanged."""
    if base is None or Path(text).is_absolute():
        return text
    return str((Path(base) / text).resolve())


def is_empty_cell(value) -> bool:
    import pandas as pd

    return bool(pd.isna(value)) or str(value).strip() == ""


def read_sensitivity_sheet(
    path: Path | str, *, analysis_dir: Path | str | None = None, bundle_root: Path | str | None = None
):
    """``read_sheet`` with every relative Path cell, ``system_config_yaml`` included, resolved by ``resolve_cell``:
    the one reader of a sweep sheet."""
    df = read_sheet(path)
    base = sheet_base_dir(path, analysis_dir=analysis_dir, bundle_root=bundle_root)
    if base is None:
        return df
    for column in (*sheet_path_columns(), SYSTEM_CONFIG_COLUMN):
        if column not in df.columns:
            continue
        df[column] = df[column].map(lambda v: v if is_empty_cell(v) else resolve_cell(str(v), base))
    return df


def load_member_system_config(yaml_path: Path | str, *, primary=None):
    """The system config a ``system_config_yaml`` cell names: the one loader of a member's own config.

    Inside a bundle the file's relative paths resolve against the bundle root, and a software folder the emit nulled
    takes ``primary``'s (the master system config). Outside a bundle it is ``load_system_config`` unchanged.
    """
    import pydantic
    import yaml

    from hhemt.config.loaders import load_system_config
    from hhemt.config.system import system_config
    from hhemt.exceptions import ConfigurationError

    yaml_path = Path(yaml_path)
    root = find_bundle_root(yaml_path)
    if root is None:
        return load_system_config(yaml_path)
    raw = rebase_bundle_relative_paths(yaml.safe_load(yaml_path.read_text()), system_config, root)
    if primary is not None:
        for field in ("SWMM_software_directory", "TRITONSWMM_software_directory"):
            if raw.get(field) is None:
                raw[field] = getattr(primary, field)
    try:
        return system_config.model_validate(raw)
    except pydantic.ValidationError as exc:
        raise ConfigurationError(
            field=yaml_path.name, message=f"schema violation: {exc}", config_path=yaml_path
        ) from exc


def nonempty_cells(df: pd.DataFrame, column: str) -> Iterator[tuple[str, str]]:
    """Every non-empty cell of ``column``: ``(member, cell text)``; the member is its ``member_id`` cell."""
    members = df["member_id"].tolist() if "member_id" in df.columns else list(df.index)
    for member, value in zip(members, df[column].tolist(), strict=True):
        if not is_empty_cell(value):
            yield str(member), str(value)


def iter_path_cells(df: pd.DataFrame) -> Iterator[tuple[str, str, str]]:
    """Every non-empty cell of a path column: ``(member, column, cell text)``."""
    for column in (c for c in sheet_path_columns() if c in df.columns):
        for member, text in nonempty_cells(df, column):
            yield member, column, text


def sha256_of(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def carried_sheet_name(field: str, source: Path) -> str:
    """Where the emit carries the file ``source`` of a sheet cell of ``field``: content-addressed.

    ``sheet_inputs/{field}/{sha256(file)[:16]}/{basename}``. Members naming one file share one entry, two different
    files never share a name even with one basename, and the name is the same on every emit.
    """
    return f"{SHEET_INPUTS_DIR}/{field}/{sha256_of(source)[:16]}/{Path(source).name}"


# ----------------------------------------------------------------------------------------------------------------
# Text-preserving rewrite of a carried sheet
# ----------------------------------------------------------------------------------------------------------------


def _refuse(message: str, fix_hint: str):
    from hhemt.exceptions import ConfigurationError

    return ConfigurationError(field="sensitivity_analysis.path_cell", message=message, fix_hint=fix_hint)


class _Field:
    __slots__ = ("end", "quoted", "start", "value")

    def __init__(self, start: int, end: int, quoted: bool, value: str) -> None:
        self.start, self.end, self.quoted, self.value = start, end, quoted, value


def _parse_csv(text: str) -> list[list[_Field]]:
    """Split CSV ``text`` into records of fields with their character spans (comma delimiter, ``"`` quoting).

    The same grammar ``pandas.read_csv`` reads with its defaults: a quote opens quoting only at the start of a field,
    ``""`` inside a quoted field is one quote, and a line ending outside quotes ends the record. A span covers the
    field as written (quotes included) and excludes the delimiter and the line ending.
    """
    records: list[list[_Field]] = []
    n, i = len(text), 0
    while i < n:
        record: list[_Field] = []
        while True:
            start = i
            quoted = i < n and text[i] == '"'
            if quoted:
                j = i + 1
                while j < n:
                    if text[j] == '"':
                        if j + 1 < n and text[j + 1] == '"':
                            j += 2
                            continue
                        j += 1
                        break
                    j += 1
                value = text[i + 1 : j - 1].replace('""', '"')
                k = j
            else:
                k = i
                value = ""
            while k < n and text[k] not in ",\r\n":
                k += 1
            if not quoted:
                value = text[i:k]
            record.append(_Field(start, k, quoted, value))
            i = k
            if i < n and text[i] == ",":
                i += 1
                continue
            break
        records.append(record)
        if i < n and text[i] == "\r":
            i += 1
        if i < n and text[i] == "\n":
            i += 1
    return records


def _serialize_csv_field(text: str, was_quoted: bool) -> str:
    if was_quoted or any(c in text for c in ',"\r\n'):
        return '"' + text.replace('"', '""') + '"'
    return text


def _mapped(mapping: Mapping[CellKey, str], column: str, text: str, member: str) -> str | None:
    key = member_config_key(member, text) if column == SYSTEM_CONFIG_COLUMN else (column, text)
    return mapping.get(key)


def rewrite_csv_text(text: str, mapping: Mapping[CellKey, str]) -> str:
    """``text`` with every mapped path cell replaced; every other byte is untouched.

    NO DataFrame round trip: the header, the line endings, the other records' quoting and string-typed cells such as
    ``007`` keep their bytes. A record holding a mapped cell has only that cell's span re-serialized, quoted when it
    was quoted or when the new text needs it. A mapped cell that spans a line ending is refused.
    """
    columns = {*sheet_path_columns(), SYSTEM_CONFIG_COLUMN}
    body = text[1:] if text.startswith("\ufeff") else text
    offset = len(text) - len(body)
    records = _parse_csv(body)
    if not records:
        return text
    header = [f.value for f in records[0]]
    path_idx = {i: name for i, name in enumerate(header) if name in columns}
    member_idx = header.index("member_id") if "member_id" in header else None
    edits: list[tuple[int, int, str]] = []
    for row_no, record in enumerate(records[1:], start=1):
        for i, column in path_idx.items():
            if i >= len(record):
                continue
            field = record[i]
            member = record[member_idx].value if member_idx is not None and member_idx < len(record) else str(row_no)
            new = _mapped(mapping, column, field.value, member)
            if new is None:
                continue
            if any(c in body[field.start : field.end] for c in "\r\n"):
                raise _refuse(
                    f"member {member}, column {column}: the cell {field.value!r} spans a line ending, so the carried "
                    "sheet cannot be rewritten without changing the record structure.",
                    "put the path on one line",
                )
            edits.append((field.start, field.end, _serialize_csv_field(new, field.quoted)))
    for start, end, replacement in sorted(edits, reverse=True):
        body = body[:start] + replacement + body[end:]
    return text[:offset] + body


# --- xlsx --------------------------------------------------------------------------------------------------------

_ROW_RE = re.compile(r"<row\b([^>]*?)(?:/>|>(.*?)</row>)", re.DOTALL)
_CELL_RE = re.compile(r"<c\b([^>]*?)(?:/>|>(.*?)</c>)", re.DOTALL)
_ATTR_RE = re.compile(r'([\w:.-]+)="([^"]*)"')
_T_RE = re.compile(r"<t(?:\s[^>]*)?>(.*?)</t>", re.DOTALL)
_V_RE = re.compile(r"<v(?:\s[^>]*)?>(.*?)</v>", re.DOTALL)
_SI_RE = re.compile(r"<si\b[^>]*?(?:/>|>(.*?)</si>)", re.DOTALL)
_REF_RE = re.compile(r"^([A-Z]+)(\d+)$")


def _attrs(raw: str) -> dict[str, str]:
    return dict(_ATTR_RE.findall(raw))


def _xml_text(fragment: str) -> str:
    return "".join(html.unescape(t) for t in _T_RE.findall(re.sub(r"<rPh\b.*?</rPh>", "", fragment, flags=re.DOTALL)))


def _xml_escape(text: str) -> str:
    return text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def _column_letters(ref: str | None, fallback: int) -> str:
    match = _REF_RE.match(ref or "")
    if match:
        return match.group(1)
    n, letters = fallback + 1, ""
    while n:
        n, rem = divmod(n - 1, 26)
        letters = chr(65 + rem) + letters
    return letters


def _first_sheet_member(zf: zipfile.ZipFile) -> str:
    """The package member of the workbook's FIRST sheet: the one ``pandas.read_excel`` reads."""
    import xml.etree.ElementTree as ET

    workbook = ET.fromstring(zf.read("xl/workbook.xml"))
    sheet = next(el for el in workbook.iter() if el.tag.rpartition("}")[2] == "sheet")
    rid = next(v for k, v in sheet.attrib.items() if k.rpartition("}")[2] == "id")
    rels = ET.fromstring(zf.read("xl/_rels/workbook.xml.rels"))
    target = next(el.attrib["Target"] for el in rels if el.attrib.get("Id") == rid)
    if target.startswith("/"):
        return target.lstrip("/")
    return str(PurePosixPath("xl") / target)


def _shared_strings(zf: zipfile.ZipFile) -> tuple[list[str], str | None]:
    if "xl/sharedStrings.xml" not in zf.namelist():
        return [], None
    raw = zf.read("xl/sharedStrings.xml").decode("utf-8")
    return [_xml_text(m.group(1) or "") for m in _SI_RE.finditer(raw)], raw


def _normalize_properties(name: str, raw: str) -> str:
    """Drop the producer's name and the wall-clock stamps from a ``docProps`` part, so the bytes are deterministic."""
    if name == "docProps/core.xml":
        raw = re.sub(
            r"<dc:creator>.*?</dc:creator>|<dc:creator\s*/>",
            f"<dc:creator>{_NORMALIZED_PERSON}</dc:creator>",
            raw,
            flags=re.DOTALL,
        )
        raw = re.sub(
            r"<cp:lastModifiedBy>.*?</cp:lastModifiedBy>|<cp:lastModifiedBy\s*/>",
            f"<cp:lastModifiedBy>{_NORMALIZED_PERSON}</cp:lastModifiedBy>",
            raw,
            flags=re.DOTALL,
        )
        for tag in ("created", "modified"):
            raw = re.sub(
                rf"(<dcterms:{tag}\b[^>]*>).*?(</dcterms:{tag}>)",
                rf"\g<1>{_NORMALIZED_STAMP}\g<2>",
                raw,
                flags=re.DOTALL,
            )
    elif name == "docProps/app.xml":
        for tag in ("Company", "Manager"):
            raw = re.sub(rf"<{tag}>.*?</{tag}>|<{tag}\s*/>", f"<{tag}></{tag}>", raw, flags=re.DOTALL)
    return raw


def rewrite_xlsx_bytes(data: bytes, mapping: Mapping[CellKey, str]) -> bytes:
    """``data`` (an ``.xlsx`` package) with every mapped path cell of sheet 0 replaced, or ``data`` itself when none is.

    NO ``openpyxl`` re-save: it drops the cached values of formula cells (which pandas reads) and re-orders parts.
    The package XML is edited in place: an inline string cell has its ``<is><t>`` text replaced, and a shared-string
    cell gets a NEW shared string appended and its ``<v>`` index repointed (another cell sharing the old string is not
    changed). A mapped cell that holds a formula is refused: its cached value would go stale. Other sheets, styles and
    every other part are copied byte for byte. ``docProps/core.xml`` and ``docProps/app.xml`` are normalized (the
    producer's name and the wall-clock stamps), and the container is rewritten by ``bundle._archive.write_zip``.
    """
    columns = {*sheet_path_columns(), SYSTEM_CONFIG_COLUMN}
    with zipfile.ZipFile(io.BytesIO(data)) as zf:
        sheet_name = _first_sheet_member(zf)
        sheet_xml = zf.read(sheet_name).decode("utf-8")
        shared, shared_xml = _shared_strings(zf)

        def cell_text(attrs: dict[str, str], inner: str) -> str:
            kind = attrs.get("t")
            if kind == "inlineStr":
                return _xml_text(inner)
            v = _V_RE.search(inner)
            if v is None:
                return ""
            if kind == "s":
                return shared[int(v.group(1))]
            return html.unescape(v.group(1))

        # The header row (the first row holding any text) decides which columns are path columns.
        header: dict[str, str] = {}
        header_row_start = -1
        for row in _ROW_RE.finditer(sheet_xml):
            texts = {
                _column_letters(_attrs(m.group(1)).get("r"), i): cell_text(_attrs(m.group(1)), m.group(2) or "")
                for i, m in enumerate(_CELL_RE.finditer(row.group(2) or ""))
            }
            if any(texts.values()):
                header, header_row_start = texts, row.start()
                break
        path_letters = {letter: name for letter, name in header.items() if name in columns}
        member_letter = next((letter for letter, name in header.items() if name == "member_id"), None)
        if not path_letters:
            return data

        new_shared: list[str] = []
        changed = False
        repointed: set[int] = set()

        def shared_index(text: str) -> int:
            if text not in new_shared:
                new_shared.append(text)
            return len(shared) + new_shared.index(text)

        def edit_cell(match: re.Match, position: int, member: str) -> str:
            nonlocal changed
            attrs, inner = match.group(1), match.group(2)
            letter = _column_letters(_attrs(attrs).get("r"), position)
            if inner is None or letter not in path_letters:
                return match.group(0)
            column = path_letters[letter]
            text = cell_text(_attrs(attrs), inner)
            new = _mapped(mapping, column, text, member)
            if new is None:
                return match.group(0)
            if "<f" in inner:
                raise _refuse(
                    f"member {member}, column {column}: the cell {text!r} is a formula, so the carried sheet "
                    "cannot be rewritten without leaving its cached value stale.",
                    "replace the formula with its value",
                )
            changed = True
            if _attrs(attrs).get("t") == "inlineStr":
                inline = f"<is><t>{_xml_escape(new)}</t></is>"
                return f"<c{attrs}>{re.sub(r'<is>.*?</is>', lambda _m: inline, inner, flags=re.DOTALL)}</c>"
            value_element = _V_RE.search(inner)
            assert value_element is not None  # a cell without inlineStr that matched a path holds a <v> index
            old_index = int(value_element.group(1))
            repointed.add(old_index)
            return f"<c{attrs}>{_V_RE.sub(lambda _m: f'<v>{shared_index(new)}</v>', inner, count=1)}</c>"

        def edit_row(match: re.Match) -> str:
            if match.start() == header_row_start or match.group(2) is None:
                return match.group(0)
            inner = match.group(2)
            cells = list(_CELL_RE.finditer(inner))
            member = "?"
            for i, cell in enumerate(cells):
                if _column_letters(_attrs(cell.group(1)).get("r"), i) == member_letter:
                    member = cell_text(_attrs(cell.group(1)), cell.group(2) or "")
            out, pos = [], 0
            for i, cell in enumerate(cells):
                out += [inner[pos : cell.start()], edit_cell(cell, i, member)]
                pos = cell.end()
            out.append(inner[pos:])
            return f"<row{match.group(1)}>{''.join(out)}</row>"

        new_sheet = _ROW_RE.sub(edit_row, sheet_xml)
        if not changed:
            return data

        replacements: dict[str, bytes] = {sheet_name: new_sheet.encode("utf-8")}
        if new_shared:
            assert shared_xml is not None, "a shared-string cell was edited, so the package has a sharedStrings part"
            # A shared string no cell references any more still holds the producer's text in the package, so it is
            # blanked in place (indices stay valid); one another cell still uses is left as it is.
            referenced: set[int] = set()
            for name in zf.namelist():
                if name.startswith("xl/worksheets/") and name.endswith(".xml"):
                    part = new_sheet if name == sheet_name else zf.read(name).decode("utf-8")
                    for cell in _CELL_RE.finditer(part):
                        v = _V_RE.search(cell.group(2) or "")
                        if v is not None and _attrs(cell.group(1)).get("t") == "s":
                            referenced.add(int(v.group(1)))
            updated = shared_xml
            spans = [m.span() for m in _SI_RE.finditer(shared_xml)]
            for index in sorted(repointed - referenced, reverse=True):
                start, end = spans[index]
                updated = updated[:start] + "<si><t></t></si>" + updated[end:]
            appended = "".join(f"<si><t>{_xml_escape(s)}</t></si>" for s in new_shared)
            updated = updated.replace("</sst>", appended + "</sst>", 1)
            updated = re.sub(
                r'uniqueCount="(\d+)"', lambda m: f'uniqueCount="{int(m.group(1)) + len(new_shared)}"', updated, count=1
            )
            replacements["xl/sharedStrings.xml"] = updated.encode("utf-8")
        entries: list[tuple[str, bytes]] = []
        for info in zf.infolist():
            if info.is_dir():
                continue
            body = replacements.get(info.filename)
            if body is None:
                body = zf.read(info.filename)
                if info.filename in ("docProps/core.xml", "docProps/app.xml"):
                    body = _normalize_properties(info.filename, body.decode("utf-8")).encode("utf-8")
            entries.append((info.filename, body))
    with tempfile.TemporaryDirectory() as tmp:
        dest = Path(tmp) / "sheet.xlsx"
        write_zip(entries, dest)
        return dest.read_bytes()


def rewrite_sheet_file(path: Path, mapping: Mapping[CellKey, str]) -> None:
    """Rewrite the carried sheet at ``path`` in place by its extension; a file with no mapped cell is left as it is."""
    path = Path(path)
    suffix = path.suffix.lower()
    if suffix == ".csv":
        original = path.read_bytes().decode("utf-8")
        updated = rewrite_csv_text(original, mapping)
        if updated != original:
            path.write_bytes(updated.encode("utf-8"))
    elif suffix == ".xlsx":
        original_bytes = path.read_bytes()
        updated_bytes = rewrite_xlsx_bytes(original_bytes, mapping)
        if updated_bytes is not original_bytes:
            path.write_bytes(updated_bytes)
    else:
        raise ValueError("File extension not recognized for file defining sensitivity analysis.")
