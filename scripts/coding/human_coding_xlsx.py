"""python scripts/coding/human_coding_xlsx.py results/coding/human/package/sheet.csv: the Excel version of the annotation
sheet next to the CSV (one block per message, message merged over its fact rows, a 1/0 drop-down, alternating shading).
Needs only openpyxl."""
import csv
import sys
from pathlib import Path

src = Path(sys.argv[1])
PKG = src.parent
with src.open(encoding="utf-8-sig") as fh:
    r = csv.reader(fh); next(r)
    sheet = [(int(i), m, int(j), f) for i, m, j, f, _ in r]
from openpyxl import Workbook
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.worksheet.datavalidation import DataValidation

wb = Workbook()
ws = wb.active
ws.title = "coding"
ws.append(["条目 item", "消息 message", "事实编号 fact no.", "事实 fact", "是否传达 conveyed (1/0)"])
for c in ws[1]:
    c.font = Font(bold=True, color="FFFFFF")
    c.fill = PatternFill("solid", fgColor="44546A")
    c.alignment = Alignment(vertical="center", wrap_text=True)
dv = DataValidation(type="list", formula1='"1,0"', allow_blank=True, showErrorMessage=True,
                    errorTitle="1 或 0", error="请填 1（传达）或 0（未传达）")
ws.add_data_validation(dv)
shade = [PatternFill("solid", fgColor="FFFFFF"), PatternFill("solid", fgColor="EEF2F7")]
thin = Side(style="thin", color="B8C2D0")
start = 2
for item in sorted({x[0] for x in sheet}):
    block = [x for x in sheet if x[0] == item]
    for k, (i, m, j, f) in enumerate(block):
        ws.append([i if k == 0 else None, m if k == 0 else None, j, f, None])
        rr = ws.max_row
        for c in ws[rr]:
            c.fill = shade[item % 2]
            c.alignment = Alignment(vertical="top", wrap_text=True)
        ws.cell(rr, 5).alignment = Alignment(horizontal="center", vertical="top")
        dv.add(ws.cell(rr, 5))
    end = ws.max_row
    if end > start:
        ws.merge_cells(start_row=start, start_column=1, end_row=end, end_column=1)
        ws.merge_cells(start_row=start, start_column=2, end_row=end, end_column=2)
    for c in ws[end]:
        c.border = Border(bottom=thin)
    start = end + 1
for col, wdt in zip("ABCDE", (8, 70, 9, 70, 14)):
    ws.column_dimensions[col].width = wdt
ws.freeze_panes = "A2"
wb.save(PKG / "sheet.xlsx")
