"""Reviewer edge probes of the sweep-sheet text-preserving rewrite (change 1205-0042, item 3).

Solver-free, pure functions.
"""

from __future__ import annotations

import io
import zipfile

import pandas as pd

from hhemt.bundle._sheet import rewrite_csv_text, rewrite_xlsx_bytes

COL = "system.SWMM_model"


def _xlsx(shared_cells: list[tuple[str, int]], strings: list[str]) -> bytes:
    """Hand-built workbook: sheet 1 with one shared-string cell per (ref, index)."""
    rows: dict[int, list[str]] = {}
    for ref, idx in shared_cells:
        rows.setdefault(int("".join(c for c in ref if c.isdigit())), []).append(f'<c r="{ref}" t="s"><v>{idx}</v></c>')
    sheet = (
        '<?xml version="1.0" encoding="UTF-8"?><worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main"><sheetData>'
        + "".join(f'<row r="{r}">{"".join(c)}</row>' for r, c in sorted(rows.items()))
        + "</sheetData></worksheet>"
    )
    sst = (
        '<?xml version="1.0" encoding="UTF-8"?><sst xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main" '
        f'count="{len(shared_cells)}" uniqueCount="{len(strings)}">'
        + "".join(f"<si><t>{s}</t></si>" for s in strings)
        + "</sst>"
    )
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        z.writestr(
            "[Content_Types].xml",
            '<?xml version="1.0"?><Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
            '<Override PartName="/xl/workbook.xml" '
            'ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet.main+xml"/>'
            '<Override PartName="/xl/worksheets/sheet1.xml" '
            'ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.worksheet+xml"/>'
            '<Override PartName="/xl/sharedStrings.xml" '
            'ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.sharedStrings+xml"/>'
            "</Types>",
        )
        z.writestr(
            "xl/workbook.xml",
            '<?xml version="1.0"?><workbook xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main" '
            'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships"><sheets>'
            '<sheet name="S" sheetId="1" r:id="rId1"/></sheets></workbook>',
        )
        z.writestr(
            "xl/_rels/workbook.xml.rels",
            '<?xml version="1.0"?><Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
            '<Relationship Id="rId1" '
            'Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/worksheet" '
            'Target="worksheets/sheet1.xml"/></Relationships>',
        )
        z.writestr(
            "_rels/.rels",
            '<?xml version="1.0"?><Relationships '
            'xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
            '<Relationship Id="rId1" '
            'Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" '
            'Target="xl/workbook.xml"/></Relationships>',
        )
        z.writestr("xl/worksheets/sheet1.xml", sheet)
        z.writestr("xl/sharedStrings.xml", sst)
    return buf.getvalue()


def test_a_shared_string_used_by_a_path_cell_and_a_note_cell_changes_only_the_path_cell() -> None:
    # strings: 0 member_id, 1 system.SWMM_model, 2 note, 3 /abs/m&n.inp (path cell AND note cell), 4 a
    data = _xlsx(
        [("A1", 0), ("B1", 1), ("C1", 2), ("A2", 4), ("B2", 3), ("C2", 3)],
        ["member_id", COL, "note", "/abs/m&amp;n.inp", "a"],
    )
    out = rewrite_xlsx_bytes(data, {(COL, "/abs/m&n.inp"): "sheet_inputs/x/m&n.inp"})
    frame = pd.read_excel(io.BytesIO(out), dtype=str)
    assert frame.loc[0, COL] == "sheet_inputs/x/m&n.inp"
    assert frame.loc[0, "note"] == "/abs/m&n.inp"  # the other cell sharing the old string is unchanged


def test_a_csv_quoted_cell_with_a_comma_and_crlf_endings_keeps_every_other_byte() -> None:
    text = f'member_id,{COL},note\r\n007,"/a,b/m.inp","/a,b/m.inp"\r\n008,,"x"\r\n'
    out = rewrite_csv_text(text, {(COL, "/a,b/m.inp"): "sheet_inputs/x/m.inp"})
    assert out == f'member_id,{COL},note\r\n007,"sheet_inputs/x/m.inp","/a,b/m.inp"\r\n008,,"x"\r\n'
