"""A sweep sheet's Path cells are carried and rewritten by the reprex emit (change 1205-0042, item 3, emit side).

The emit used to carry the sheet byte for byte and no file its ``system.*`` / ``analysis.*`` Path cells name, so an
absolute producer path in a cell either leaked or, once the zero-user-info scan caught it, refused the emit. The emit
now carries each named file under ``sheet_inputs/{field}/{sha256[:16]}/{basename}`` and rewrites the cells of the
carried sheet (and of ``sensitivity_analysis_definition.csv``) to those names, preserving the text of the sheet.

SOLVER-FREE: the REAL ``emit_bundle`` over real config models and a temporary tree (the helpers of
``tests/test_publish_deposit_paths.py``).

POPULATION, DERIVED: the sheet columns are derived here from the Path-field policy of the two config models (and
cross-checked against ``bundle._sheet.sheet_path_columns``), never hand-picked.
"""

from __future__ import annotations

import io
import json
import re
import time
import zipfile
from pathlib import Path

import pandas as pd
import pytest

from hhemt.bundle import _emit
from hhemt.bundle._path_policy import _PATH_FIELD_POLICY, PathPolicy, enumerate_path_fields
from hhemt.config.analysis import analysis_config
from hhemt.config.bundle_exclude import BundleExcludeConfig
from hhemt.config.system import system_config
from hhemt.exceptions import ConfigurationError, ProcessingError
from tests.test_publish_deposit_paths import _put, _run_emit, _world, _write_crate, _zip_bytes, _zip_names

FORMS = ("csv", "xlsx_inline", "xlsx_shared")
_SUFFIX = {"csv": ".csv", "xlsx_inline": ".xlsx", "xlsx_shared": ".xlsx"}
CASES = ("inside", "outside", "shared", "twin", "rel", "blank")


def derived_columns() -> dict[str, tuple[str, str]]:
    """Sheet column -> (root, field): the top-level Path fields whose policy carries one file per cell."""
    carried = {PathPolicy.BUNDLE_RELATIVE, PathPolicy.BUNDLE_RELATIVE_OR_NONE}
    columns: dict[str, tuple[str, str]] = {}
    for root, model in (("system", system_config), ("analysis", analysis_config)):
        for name in enumerate_path_fields(model):
            if "." not in name and "[" not in name and _PATH_FIELD_POLICY.get(name) in carried:
                columns[f"{root}.{name}"] = (root, name)
    return columns


# --- sheet writers -----------------------------------------------------------------------------------------------


def _esc(text: str) -> str:
    return text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def build_xlsx(
    path: Path,
    columns: list[str],
    rows: list[list],
    *,
    shared: bool,
    creator: str = "A Producer Person",
    formula_row: bool = False,
    other_sheet_text: str | None = None,
) -> None:
    """Write an ``.xlsx`` package by hand, the way Excel does when ``shared`` (shared strings) and the way the pandas
    writer does when not (inline strings), with core properties naming ``creator``.

    ``formula_row`` adds a column ``calc`` holding ``=2+3`` with the cached value 5; ``other_sheet_text`` adds a second
    sheet whose only cell holds that text.
    """
    cols = [*columns, "calc"] if formula_row else list(columns)
    strings: list[str] = []

    def string_cell(ref: str, text: str) -> str:
        if shared:
            if text not in strings:
                strings.append(text)
            return f'<c r="{ref}" t="s"><v>{strings.index(text)}</v></c>'
        return f'<c r="{ref}" t="inlineStr"><is><t>{_esc(text)}</t></is></c>'

    def letter(i: int) -> str:
        return chr(65 + i)

    sheet_rows = ['<row r="1">' + "".join(string_cell(f"{letter(i)}1", c) for i, c in enumerate(cols)) + "</row>"]
    for r, row in enumerate(rows, start=2):
        cells = []
        for i, value in enumerate(row):
            if value is None or (isinstance(value, float) and pd.isna(value)):
                continue
            cells.append(string_cell(f"{letter(i)}{r}", str(value)))
        if formula_row:
            cells.append(f'<c r="{letter(len(columns))}{r}"><f>2+3</f><v>5</v></c>')
        sheet_rows.append(f'<row r="{r}">' + "".join(cells) + "</row>")
    ns = 'xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main"'
    sheet1 = (
        f'<?xml version="1.0" encoding="UTF-8"?><worksheet {ns}><sheetData>'
        f"{''.join(sheet_rows)}</sheetData></worksheet>"
    )
    parts: dict[str, str] = {
        "[Content_Types].xml": (
            '<?xml version="1.0" encoding="UTF-8"?><Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
            '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
            '<Default Extension="xml" ContentType="application/xml"/>'
            '<Override PartName="/xl/workbook.xml" '
            'ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet.main+xml"/>'
            '<Override PartName="/xl/worksheets/sheet1.xml" '
            'ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.worksheet+xml"/>'
            '<Override PartName="/xl/worksheets/sheet2.xml" '
            'ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.worksheet+xml"/>'
            '<Override PartName="/xl/sharedStrings.xml" '
            'ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.sharedStrings+xml"/>'
            '<Override PartName="/docProps/core.xml" '
            'ContentType="application/vnd.openxmlformats-package.core-properties+xml"/>'
            "</Types>"
        ),
        "_rels/.rels": (
            '<?xml version="1.0" encoding="UTF-8"?><Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
            '<Relationship Id="rId1" '
            'Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" '
            'Target="xl/workbook.xml"/>'
            '<Relationship Id="rId2" '
            'Type="http://schemas.openxmlformats.org/package/2006/relationships/metadata/core-properties" '
            'Target="docProps/core.xml"/>'
            "</Relationships>"
        ),
        "docProps/core.xml": (
            '<?xml version="1.0" encoding="UTF-8"?><cp:coreProperties '
            'xmlns:cp="http://schemas.openxmlformats.org/package/2006/metadata/core-properties" '
            'xmlns:dc="http://purl.org/dc/elements/1.1/" xmlns:dcterms="http://purl.org/dc/terms/" '
            'xmlns:xsi="http://www.w3.org/2001/XMLSchema-instance">'
            f"<dc:creator>{creator}</dc:creator><cp:lastModifiedBy>{creator}</cp:lastModifiedBy>"
            '<dcterms:created xsi:type="dcterms:W3CDTF">2026-05-04T10:11:12Z</dcterms:created>'
            '<dcterms:modified xsi:type="dcterms:W3CDTF">2026-05-04T10:11:13Z</dcterms:modified></cp:coreProperties>'
        ),
        "xl/workbook.xml": (
            f'<?xml version="1.0" encoding="UTF-8"?><workbook {ns} xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships">'
            '<sheets><sheet name="Sheet1" sheetId="1" r:id="rId1"/><sheet name="Other" sheetId="2" '
            'r:id="rId2"/></sheets></workbook>'
        ),
        "xl/_rels/workbook.xml.rels": (
            '<?xml version="1.0" encoding="UTF-8"?><Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
            '<Relationship Id="rId1" '
            'Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/worksheet" '
            'Target="worksheets/sheet1.xml"/>'
            '<Relationship Id="rId2" '
            'Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/worksheet" '
            'Target="worksheets/sheet2.xml"/>'
            '<Relationship Id="rId3" '
            'Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/sharedStrings" '
            'Target="sharedStrings.xml"/>'
            "</Relationships>"
        ),
        "xl/worksheets/sheet1.xml": sheet1,
    }
    other = (
        f'<c r="A1" t="inlineStr"><is><t>{_esc(other_sheet_text)}</t></is></c>' if other_sheet_text is not None else ""
    )
    parts["xl/worksheets/sheet2.xml"] = (
        f'<?xml version="1.0" encoding="UTF-8"?><worksheet {ns}><sheetData>'
        f'<row r="1">{other}</row></sheetData></worksheet>'
    )
    parts["xl/sharedStrings.xml"] = (
        f'<?xml version="1.0" encoding="UTF-8"?><sst {ns} count="{len(strings)}" uniqueCount="{len(strings)}">'
        + "".join(f"<si><t>{_esc(s)}</t></si>" for s in strings)
        + "</sst>"
    )
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as zf:
        for name, body in parts.items():
            zf.writestr(name, body)


def write_sheet(path: Path, form: str, columns: list[str], rows: list[list], **kwargs) -> None:
    if form == "csv":
        pd.DataFrame(rows, columns=columns).to_csv(path, index=False)
    elif form == "xlsx_inline":
        pd.DataFrame(rows, columns=columns).to_excel(path, index=False)
    else:
        build_xlsx(path, columns, rows, shared=True, **kwargs)


def read_sheet_bytes(data: bytes, form: str) -> pd.DataFrame:
    return pd.read_csv(io.BytesIO(data)) if form == "csv" else pd.read_excel(io.BytesIO(data))


# --- the world ---------------------------------------------------------------------------------------------------


class Sweep:
    """One emit world: a producer tree, a sheet over every derived column, and the file every cell names."""

    def __init__(self, tmp_path: Path, form: str, *, base_name: str = "w") -> None:
        self.form = form
        self.columns = sorted(derived_columns())
        self.sheet_name = f"sweep{_SUFFIX[form]}"
        self.world = _world(
            tmp_path,
            base_name=base_name,
            analysis_over={
                "toggle_sensitivity_analysis": True,
                "sensitivity_analysis": str(tmp_path / base_name / "analysis" / self.sheet_name),
            },
        )
        w = self.world
        self.sheet = w.ad / self.sheet_name
        #: (member, column) -> producer file the cell names (None for a blank cell)
        self.files: dict[tuple[str, str], Path | None] = {}
        self.cells: dict[tuple[str, str], str | None] = {}
        for column in self.columns:
            stem = column.replace(".", "_")
            inside = _put(w.ad / "in" / stem / "inside.bin", f"inside {column}")
            outside = _put(w.out / stem / "outside.bin", f"outside {column}")
            twin = _put(w.out / "twin" / stem / "outside.bin", f"twin of {column}")
            rel = _put(w.ad / "rel" / f"{stem}.bin", f"relative {column}")
            self.files |= {
                ("inside", column): inside,
                ("outside", column): outside,
                ("shared", column): outside,
                ("twin", column): twin,
                ("rel", column): rel,
                ("blank", column): None,
            }
            self.cells |= {
                ("inside", column): str(inside),
                ("outside", column): str(outside),
                ("shared", column): str(outside),
                ("twin", column): str(twin),
                ("rel", column): f"rel/{stem}.bin",
                ("blank", column): None,
            }
        self.rows = [[member] + [self.cells[(member, c)] for c in self.columns] for member in CASES]
        write_sheet(self.sheet, form, ["member_id", *self.columns], self.rows)
        # The definition CSV: the analysis-only projection with the cells the reader resolved (absolute).
        analysis_columns = [c for c in self.columns if c.startswith("analysis.")]
        definition = pd.DataFrame(
            [[m] + [self.files[(m, c)] and str(self.files[(m, c)]) for c in analysis_columns] for m in CASES],
            columns=["member_id", *analysis_columns],
        )
        definition.to_csv(w.ad / "sensitivity_analysis_definition.csv", index=False)

    def emit(self, **kwargs) -> Path:
        return _run_emit(self.world, **kwargs)

    def producer_bytes(self, member: str, column: str) -> bytes | None:
        src = self.files[(member, column)]
        return None if src is None else src.read_bytes()


def archived_sheet(sweep: Sweep, archive: Path) -> pd.DataFrame:
    """The carried sheet as the archive holds it."""
    rel = _emit._rewrite_absolute_to_relative(
        str(sweep.sheet), analysis_root=sweep.world.ad.resolve(), system_root=sweep.world.sd.resolve()
    )
    data = _zip_bytes(archive, rel)
    assert data is not None, f"the carried sheet {rel!r} is not in the archive: {_zip_names(archive)[:20]}"
    return read_sheet_bytes(data, sweep.form)


def archived_definition(archive: Path) -> pd.DataFrame:
    data = _zip_bytes(archive, "sensitivity_analysis_definition.csv")
    assert data is not None
    return pd.read_csv(io.BytesIO(data))


def cell_defects(sweep: Sweep, archive: Path, frame: pd.DataFrame, columns: list[str]) -> list[str]:
    """The defect predicate over EVERY path cell of ``frame`` (the archived sheet or definition CSV).

    A cell is defective when it is absolute, names a member absent from the archive, names a file whose bytes are not
    the file the producer's cell named, or when two DIFFERENT producer files share one bundle name.
    """
    names = set(_zip_names(archive))
    claimed: dict[str, set[bytes]] = {}
    defects: list[str] = []
    for member, row in zip(frame["member_id"].astype(str), frame.to_dict("records"), strict=True):
        for column in columns:
            value = row[column]
            if pd.isna(value):
                continue
            text = str(value)
            if Path(text).is_absolute():
                defects.append(f"{member}/{column}: absolute cell {text}")
                continue
            if text not in names:
                defects.append(f"{member}/{column}: names {text}, which is not in the archive")
                continue
            produced = sweep.producer_bytes(member, column)
            held = _zip_bytes(archive, text)
            if produced != held:
                defects.append(f"{member}/{column}: {text} holds other bytes than the producer's file")
            claimed.setdefault(text, set()).add(produced or b"")
    defects += [f"{name}: two different producer files share it" for name, held in claimed.items() if len(held) > 1]
    return defects


# --- tests -------------------------------------------------------------------------------------------------------


def test_the_population_is_derived_and_matches_the_sheet_module() -> None:
    from hhemt.bundle._sheet import sheet_path_columns

    columns = derived_columns()
    assert columns == sheet_path_columns()
    assert {"system.SWMM_model", "system.watershed_gis_polygon", "analysis.weather_timeseries"} <= set(columns)
    # Not sheet columns: the directory markers, the nulled software directories and the list or nested fields.
    for absent in (
        "system.system_directory",
        "analysis.analysis_dir",
        "system.SWMM_software_directory",
        "analysis.static_plot_configs",
        "system.surface_preparation",
    ):
        assert absent not in columns


@pytest.mark.parametrize("form", FORMS)
def test_no_cell_of_the_archived_sheet_or_definition_csv_is_absolute_dangling_or_colliding(
    tmp_path: Path, form: str
) -> None:
    """Defect predicate over every cell of the archived sheet and of the archived definition CSV."""
    sweep = Sweep(tmp_path, form)
    archive = sweep.emit()
    sheet = archived_sheet(sweep, archive)
    assert cell_defects(sweep, archive, sheet, sweep.columns) == []
    analysis_columns = [c for c in sweep.columns if c.startswith("analysis.")]
    assert cell_defects(sweep, archive, archived_definition(archive), analysis_columns) == []
    # Every non-blank producer cell is a populated archived cell, and a blank one stays blank.
    for member in CASES:
        for column in sweep.columns:
            assert pd.isna(sheet.set_index("member_id").loc[member, column]) == (member == "blank")


@pytest.mark.parametrize("form", FORMS)
def test_control_the_same_predicate_flags_the_producer_sheet(tmp_path: Path, form: str) -> None:
    """Control that must be flagged: the predicate over the PRODUCER sheet (absolute cells, names not archived)."""
    sweep = Sweep(tmp_path, form)
    archive = sweep.emit()
    producer = read_sheet_bytes(sweep.sheet.read_bytes(), form)
    defects = cell_defects(sweep, archive, producer, sweep.columns)
    assert any("absolute cell" in d for d in defects)
    assert any("not in the archive" in d for d in defects)


@pytest.mark.parametrize("form", FORMS)
def test_control_an_identity_rewrite_makes_the_emit_refuse_in_the_scan(
    tmp_path: Path, form: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Control: with the rewrite a no-op the producer's absolute cells reach the zero-user-info scan, which refuses."""
    sweep = Sweep(tmp_path, form)
    monkeypatch.setattr(_emit, "rewrite_sheet_file", lambda path, mapping: None)
    with pytest.raises(ProcessingError):
        sweep.emit()


def test_one_file_named_by_two_members_is_carried_once_and_two_files_of_one_basename_twice(tmp_path: Path) -> None:
    sweep = Sweep(tmp_path, "csv")
    archive = sweep.emit()
    sheet = archived_sheet(sweep, archive).set_index("member_id")
    column = "system.SWMM_model"
    assert sheet.loc["outside", column] == sheet.loc["shared", column]
    assert sheet.loc["outside", column] != sheet.loc["twin", column]
    assert Path(sheet.loc["outside", column]).name == Path(sheet.loc["twin", column]).name == "outside.bin"
    carried = [n for n in _zip_names(archive) if n.startswith("sheet_inputs/SWMM_model/")]
    assert len(carried) == 4  # inside, outside (= shared), twin, rel: one entry per distinct file


# --- text preservation -------------------------------------------------------------------------------------------


def test_a_csv_keeps_every_byte_but_the_mapped_cells(tmp_path: Path) -> None:
    """Leading-zero ids, CRLF endings, quoting, an empty cell and a quoted mapped cell survive the rewrite."""
    sweep = Sweep(tmp_path, "csv")
    w = sweep.world
    a = _put(w.out / "a.bin", "a")
    b = _put(w.out / "b.bin", "b")
    original = (
        "member_id,note,system.SWMM_model,analysis.weather_timeseries\r\n"
        f'007,"has, a comma",{a},\r\n'
        f'008,plain,"{b}",{a}\r\n'
        "\r\n"
        '009,"say ""hi""",,\r\n'
    )
    sweep.sheet.write_bytes(original.encode())
    archive = sweep.emit()
    rewritten = _zip_bytes(archive, "sweep.csv").decode()
    sheet_inputs = re.findall(r"sheet_inputs/[\w.]+/[0-9a-f]{16}/[\w.]+", rewritten)
    assert len(sheet_inputs) == 3  # three mapped cells: a, b and a again under another column
    restored = rewritten
    for original_path in (a, b):
        for name in set(sheet_inputs):
            if name.endswith(original_path.name):
                restored = restored.replace(name, str(original_path))
    assert restored == original, "a byte outside the mapped cells changed"
    assert '"has, a comma"' in rewritten and "007," in rewritten and rewritten.endswith("\r\n")
    assert f'"{sheet_inputs[1]}"' in rewritten  # the cell that was quoted stays quoted


def test_control_a_dataframe_round_trip_loses_the_leading_zero(tmp_path: Path) -> None:
    """Control: the design this replaces. A pandas round trip turns ``007`` into ``7``."""
    source = tmp_path / "s.csv"
    source.write_text("member_id,x\n007,a\n")
    pd.read_csv(source).to_csv(tmp_path / "t.csv", index=False)
    assert (tmp_path / "t.csv").read_text().splitlines()[1].startswith("7,")


def _parts(data: bytes) -> dict[str, bytes]:
    with zipfile.ZipFile(io.BytesIO(data)) as zf:
        return {n: zf.read(n) for n in zf.namelist()}


@pytest.mark.parametrize("shared", [True, False])
def test_an_xlsx_keeps_formulas_cached_values_other_sheets_and_every_untouched_part(
    tmp_path: Path, shared: bool
) -> None:
    sweep = Sweep(tmp_path, "csv")
    w = sweep.world
    sheet = w.ad / "weird.xlsx"
    w.analysis.cfg_analysis = w.analysis.cfg_analysis.model_copy(update={"sensitivity_analysis": sheet})
    model = _put(w.out / "m.bin", "model")
    columns = ["member_id", "system.SWMM_model", "note"]
    rows = [["007", str(model), "x"], ["008", None, "y"]]
    build_xlsx(
        sheet,
        columns,
        rows,
        shared=shared,
        formula_row=True,
        other_sheet_text="a second sheet no reader opens",
        creator="Dana Producer",
    )
    original = _parts(sheet.read_bytes())
    archive = sweep.emit()
    rewritten = _parts(_zip_bytes(archive, "weird.xlsx"))
    changed = {n for n in original if original[n] != rewritten.get(n)}
    assert changed <= {"xl/worksheets/sheet1.xml", "xl/sharedStrings.xml", "docProps/core.xml"}
    assert "xl/worksheets/sheet1.xml" in changed
    assert rewritten["xl/worksheets/sheet2.xml"] == original["xl/worksheets/sheet2.xml"]  # the second sheet, untouched
    assert b"a second sheet no reader opens" in rewritten["xl/worksheets/sheet2.xml"]
    sheet1 = rewritten["xl/worksheets/sheet1.xml"].decode()
    assert "<f>2+3</f><v>5</v>" in sheet1  # the formula and its cached value
    core = rewritten["docProps/core.xml"].decode()
    assert "<dc:creator>hhemt</dc:creator>" in core and "<cp:lastModifiedBy>hhemt</cp:lastModifiedBy>" in core
    assert "1980-01-01T00:00:00Z" in core and "Dana" not in core
    frame = pd.read_excel(io.BytesIO(_zip_bytes(archive, "weird.xlsx")), dtype=str)
    assert frame["member_id"].tolist() == ["007", "008"]
    assert frame.loc[0, "system.SWMM_model"].startswith("sheet_inputs/SWMM_model/")
    assert frame["calc"].tolist() == ["5", "5"]


def test_control_a_dataframe_round_trip_loses_the_formula(tmp_path: Path) -> None:
    """Control: the pandas read then write drops the formula and keeps only its cached value."""
    import openpyxl

    source = tmp_path / "s.xlsx"
    build_xlsx(source, ["member_id", "x"], [["a", "b"]], shared=True, formula_row=True)
    pd.read_excel(source).to_excel(tmp_path / "t.xlsx", index=False)
    cell = openpyxl.load_workbook(tmp_path / "t.xlsx")["Sheet1"]["C2"]
    assert cell.value == 5 and not str(cell.value).startswith("=")
    assert openpyxl.load_workbook(source)["Sheet1"]["C2"].value == "=2+3"


# --- refusals ----------------------------------------------------------------------------------------------------


def _clean_sweep(tmp_path: Path, form: str = "csv") -> tuple[Sweep, Path]:
    sweep = Sweep(tmp_path, form)
    model = _put(sweep.world.out / "ok.bin", "ok")
    return sweep, model


def _rewrite_sheet(sweep: Sweep, columns: list[str], rows: list[list], **kwargs) -> None:
    write_sheet(sweep.sheet, sweep.form, columns, rows, **kwargs)


def test_a_system_config_yaml_cell_naming_no_file_is_refused_naming_the_member(tmp_path: Path) -> None:
    sweep, model = _clean_sweep(tmp_path)
    cols = ["member_id", "system.SWMM_model", "system_config_yaml"]
    _rewrite_sheet(sweep, cols, [["m1", str(model), None]])
    sweep.emit()  # control: the same sheet without a system_config_yaml cell emits
    _rewrite_sheet(sweep, cols, [["m1", str(model), None], ["m2", str(model), "other_system.yaml"]])
    with pytest.raises(ConfigurationError) as raised:
        sweep.emit()
    assert raised.value.field == "sensitivity_analysis.system_config_yaml"
    assert "m2" in str(raised.value)


def test_a_cell_naming_a_missing_file_is_refused_naming_member_and_column(tmp_path: Path) -> None:
    sweep, model = _clean_sweep(tmp_path)
    cols = ["member_id", "system.SWMM_model", "analysis.weather_timeseries"]
    _rewrite_sheet(sweep, cols, [["m1", str(model), str(model)]])
    sweep.emit()  # control
    _rewrite_sheet(sweep, cols, [["m1", str(model), str(model)], ["m2", str(model), str(model) + ".gone"]])
    with pytest.raises(ConfigurationError) as raised:
        sweep.emit()
    assert raised.value.field == "sensitivity_analysis.path_cell"
    assert "m2" in str(raised.value) and "analysis.weather_timeseries" in str(raised.value)


def test_a_path_cell_with_a_formula_is_refused_naming_member_and_column(tmp_path: Path) -> None:
    sweep = Sweep(tmp_path, "csv")
    w = sweep.world
    sheet = w.ad / "formula.xlsx"
    w.analysis.cfg_analysis = w.analysis.cfg_analysis.model_copy(update={"sensitivity_analysis": sheet})
    model = _put(w.out / "f.bin", "f")
    cols = ["member_id", "system.SWMM_model"]
    build_xlsx(sheet, cols, [["m1", str(model)]], shared=False)
    sweep.emit()  # control: no formula, emits
    text = sheet_text = sheet.read_bytes()
    parts = _parts(text)
    parts["xl/worksheets/sheet1.xml"] = parts["xl/worksheets/sheet1.xml"].replace(
        b'<c r="B2" t="inlineStr"><is><t>' + str(model).encode() + b"</t></is></c>",
        b'<c r="B2" t="str"><f>"x"</f><v>' + str(model).encode() + b"</v></c>",
    )
    assert parts["xl/worksheets/sheet1.xml"] != _parts(sheet_text)["xl/worksheets/sheet1.xml"]
    with zipfile.ZipFile(sheet, "w") as zf:
        for name, body in parts.items():
            zf.writestr(name, body)
    with pytest.raises(ConfigurationError) as raised:
        sweep.emit()
    assert "m1" in str(raised.value) and "system.SWMM_model" in str(raised.value) and "formula" in str(raised.value)


def test_a_multi_line_mapped_csv_cell_is_refused(tmp_path: Path) -> None:
    sweep, model = _clean_sweep(tmp_path)
    cols = ["member_id", "system.SWMM_model"]
    _rewrite_sheet(sweep, cols, [["m1", str(model)]])
    sweep.emit()  # control
    broken = _put(sweep.world.out / "two\nlines.bin", "x")
    sweep.sheet.write_bytes(f'member_id,system.SWMM_model\r\nm1,"{broken}"\r\n'.encode())
    with pytest.raises(ConfigurationError) as raised:
        sweep.emit()
    assert "m1" in str(raised.value) and "system.SWMM_model" in str(raised.value)


def test_an_excluded_field_with_two_cells_of_one_basename_and_different_bytes_is_refused(tmp_path: Path) -> None:
    sweep, _model = _clean_sweep(tmp_path)
    one = _put(sweep.world.out / "x" / "net.inp", "one")
    two = _put(sweep.world.out / "y" / "net.inp", "two")
    exclude = BundleExcludeConfig.model_validate({"exclusions": {"SWMM_model": {"citation": "a licensed network"}}})
    cols = ["member_id", "system.SWMM_model"]
    _rewrite_sheet(sweep, cols, [["m1", str(one)], ["m2", str(one)]])
    sweep.emit(exclude=exclude)  # control: two cells naming ONE file share one block
    _rewrite_sheet(sweep, cols, [["m1", str(one)], ["m2", str(two)]])
    with pytest.raises(ConfigurationError) as raised:
        sweep.emit(exclude=exclude)
    assert str(one) in str(raised.value) and str(two) in str(raised.value) and "SWMM_model" in str(raised.value)


# --- determinism, crate parity, namespace, scan -------------------------------------------------------------------


@pytest.mark.parametrize("form", ["xlsx_inline", "xlsx_shared"])
def test_two_emits_give_byte_identical_carried_sheets_and_inputs(tmp_path: Path, form: str) -> None:
    """Everything the sheet carriage writes is deterministic. (The manifest's ``created_at_utc`` is not, by design.)"""
    sweep = Sweep(tmp_path, form)
    first_archive = sweep.emit()
    names = ["sensitivity_analysis_definition.csv", sweep.sheet_name]
    first = {
        n: _zip_bytes(first_archive, n)
        for n in [*names, *(x for x in _zip_names(first_archive) if "sheet_inputs/" in x)]
    }
    assert first[sweep.sheet_name] is not None and len(first) > 2
    time.sleep(1.1)
    first_archive.unlink()
    second_archive = sweep.emit()
    assert {n: _zip_bytes(second_archive, n) for n in first} == first


def test_control_an_openpyxl_save_with_default_properties_differs_after_a_pause(tmp_path: Path) -> None:
    pd.DataFrame({"a": [1]}).to_excel(tmp_path / "1.xlsx", index=False)
    time.sleep(1.1)
    pd.DataFrame({"a": [1]}).to_excel(tmp_path / "2.xlsx", index=False)
    assert (tmp_path / "1.xlsx").read_bytes() != (tmp_path / "2.xlsx").read_bytes()


def _crate_ids(archive: Path) -> set[str]:
    return {e["@id"] for e in json.loads(_zip_bytes(archive, "ro-crate-metadata.json"))["@graph"]}


def test_a_sheet_input_is_listed_in_the_crate_exactly_when_a_config_input_is(tmp_path: Path) -> None:
    """Crate parity: with no case manifest naming them, a carried config input and a carried sheet input are both
    unlisted; an excluded one of each gets its by-reference ``File``."""
    sweep, model = _clean_sweep(tmp_path)
    _write_crate(sweep.world.ad)
    _rewrite_sheet(sweep, ["member_id", "system.SWMM_model"], [["m1", str(model)]])
    carried = _crate_ids(sweep.emit())
    assert not [i for i in carried if i.startswith("sheet_inputs/")]
    assert not [i for i in carried if i.endswith("ok.bin")]
    config_input = sweep.world.analysis.cfg_analysis.weather_timeseries.name
    assert (
        config_input not in carried and f"external/{config_input}" not in carried
    )  # a carried config input: unlisted too
    exclude = BundleExcludeConfig.model_validate(
        {"exclusions": {"SWMM_model": {"citation": "sheet net", "contentUrl": "https://example.org/net.inp"}}}
    )
    sweep.world.base.joinpath("bundles", "b.zip").unlink()
    excluded = _crate_ids(sweep.emit(exclude=exclude))
    assert [i for i in excluded if i.startswith("sheet_inputs/SWMM_model/") and i.endswith("ok.bin")]


def test_a_config_input_and_a_sheet_cell_of_one_basename_land_at_distinct_names(tmp_path: Path) -> None:
    sweep = Sweep(tmp_path, "csv")
    w = sweep.world
    base_model = w.analysis._system.cfg_system.SWMM_model
    different = _put(w.out / "d" / base_model.name, "different bytes")
    _rewrite_sheet(sweep, ["member_id", "system.SWMM_model"], [["m1", str(different)]])
    archive = sweep.emit()
    cell = archived_sheet(sweep, archive).loc[0, "system.SWMM_model"]
    assert cell.startswith("sheet_inputs/SWMM_model/")
    assert _zip_bytes(archive, cell) == b"different bytes"
    assert (
        _zip_bytes(
            archive,
            str(
                _emit._rewrite_absolute_to_relative(
                    str(base_model), analysis_root=w.ad.resolve(), system_root=w.sd.resolve()
                )
            ),
        )
        == base_model.read_bytes()
    )


def test_a_config_input_literally_at_a_sheet_inputs_name_refuses(tmp_path: Path) -> None:
    sweep = Sweep(tmp_path, "csv")
    w = sweep.world
    sibling = _put(w.out / "s" / "net.bin", "sheet side")
    _rewrite_sheet(sweep, ["member_id", "system.SWMM_model"], [["m1", str(sibling)]])
    from hhemt.bundle._sheet import carried_sheet_name

    clashing = w.ad / carried_sheet_name("SWMM_model", sibling)
    _put(clashing, "config side, different bytes")
    system = w.analysis._system.cfg_system.model_copy(update={"watershed_gis_polygon": clashing})
    w.analysis._system.cfg_system = system
    with pytest.raises(ConfigurationError):
        sweep.emit()


@pytest.mark.parametrize("form", FORMS)
def test_an_absolute_cell_refuses_the_emit_before_the_change_and_passes_after(tmp_path: Path, form: str) -> None:
    """T3-9: the scan refuses an absolute /srv/example/... cell in the PRODUCER sheet; the rewrite removes it."""
    sweep = Sweep(tmp_path, form)
    archive = sweep.emit()
    sheet = archived_sheet(sweep, archive)
    assert not sheet.drop(columns="member_id").map(lambda v: isinstance(v, str) and v.startswith("/")).any().any()
    # Control that must be flagged: the unrewritten producer sheet holds absolute cells (what the scan refuses).
    producer = read_sheet_bytes(sweep.sheet.read_bytes(), form).drop(columns="member_id")
    assert producer.map(lambda v: isinstance(v, str) and v.startswith("/")).any().any()
