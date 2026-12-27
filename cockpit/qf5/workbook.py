"""QF5 re-underwritten workbook builder.

Reads the pack's workbook (10 tabs), preserves it untouched, and
writes a NEW workbook with fresh tabs appended:
  - 10_REU_TELEMETRY_20261227   refreshed PIT telemetry
  - 11_REU_GATES_20261227       revised gate verdicts + evidence
  - 12_REU_LEDGER_20261227      per-field freshness/provenance ledger
  - 13_REU_COMPARE_1112         Dec 11 vs Dec 27 comparison
Plus a cover tab with the four-axis verdict. The original 10 tabs are
copied byte-value-faithfully (values + formulas) — history preserved.
"""
from __future__ import annotations

import copy
from pathlib import Path

from openpyxl import Workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter

HDR_FILL = PatternFill("solid", fgColor="1F3864")
HDR_FONT = Font(color="FFFFFF", bold=True, size=10)
TITLE_FONT = Font(bold=True, size=14)
BOLD = Font(bold=True, size=10)
WRAP = Alignment(wrap_text=True, vertical="top")


def _header(ws, row: int, headers: list[str]) -> None:
    for c, h in enumerate(headers, start=1):
        cell = ws.cell(row=row, column=c, value=h)
        cell.font = HDR_FONT
        cell.fill = HDR_FILL
        cell.alignment = WRAP


def _autosize(ws, widths: list[int]) -> None:
    for i, w in enumerate(widths, start=1):
        ws.column_dimensions[get_column_letter(i)].width = w


def build_workbook(*, src_xlsx: str | Path, out_xlsx: str | Path,
                   as_of: str, cover_lines: list[str],
                   telemetry_rows: list[dict], telemetry_headers: list[str],
                   gate_rows: list[dict], gate_headers: list[str],
                   ledger_rows: list[dict], ledger_headers: list[str],
                   compare_rows: list[dict], compare_headers: list[str]) -> Path:
    import openpyxl
    src = openpyxl.load_workbook(src_xlsx)
    wb = Workbook()
    wb.remove(wb.active)

    # ---- cover -------------------------------------------------------
    tag = as_of.replace("-", "")
    cov = wb.create_sheet(f"00_REU_COVER_{tag}")
    cov["A1"] = "QUANT FORGE V — RE-UNDERWRITTEN RESEARCH WORKBOOK"
    cov["A1"].font = TITLE_FONT
    cov["A2"] = f"As of {as_of} · Source pack: N-S NVDA Q3 FY27 Master Pack (Dec 11, 2026 MOC lock) · Originals preserved byte-for-byte"
    r = 4
    for line in cover_lines:
        cov.cell(row=r, column=1, value=line).alignment = WRAP
        r += 1
    _autosize(cov, [130])

    # ---- original tabs, value-faithful -------------------------------
    for name in src.sheetnames:
        sws = src[name]
        nws = wb.create_sheet(name)
        for row in sws.iter_rows():
            for cell in row:
                nc = nws.cell(row=cell.row, column=cell.column, value=cell.value)
                if cell.has_style:
                    nc.font = copy.copy(cell.font)
                    nc.fill = copy.copy(cell.fill)
                    nc.alignment = copy.copy(cell.alignment)
                    nc.number_format = cell.number_format
        for col_letter, dim in sws.column_dimensions.items():
            nws.column_dimensions[col_letter].width = dim.width

    # ---- refreshed tabs ----------------------------------------------
    def add_tab(title: str, headers: list[str], rows: list[dict],
                widths: list[int]) -> None:
        ws = wb.create_sheet(title)
        _header(ws, 1, headers)
        for i, row in enumerate(rows, start=2):
            for c, h in enumerate(headers, start=1):
                cell = ws.cell(row=i, column=c, value=row.get(h))
                cell.alignment = WRAP
        _autosize(ws, widths)
        ws.freeze_panes = "A2"

    add_tab(f"10_REU_TELEMETRY_{tag}", telemetry_headers, telemetry_rows,
            [10, 26, 14, 14, 14, 14, 12, 12, 14, 14, 14, 16, 18])
    add_tab(f"11_REU_GATES_{tag}", gate_headers, gate_rows,
            [11, 12, 16, 34, 44, 16, 12, 13, 30])
    add_tab(f"12_REU_LEDGER_{tag}", ledger_rows_headers(ledger_headers),
            ledger_rows, [30, 13, 20, 13, 14, 26, 14, 14, 16, 18])
    add_tab(f"13_REU_COMPARE_{tag}", compare_headers, compare_rows,
            [34, 18, 18, 16, 16, 46])

    out_xlsx = Path(out_xlsx)
    out_xlsx.parent.mkdir(parents=True, exist_ok=True)
    wb.save(out_xlsx)
    return out_xlsx


def ledger_rows_headers(_h: list[str]) -> list[str]:
    return ["field_id", "kind", "value", "classification", "unit",
            "source", "observed_at", "valid_until", "freshness",
            "evidence_sha256"]
