# -*- coding: utf-8 -*-
import json, os
from openpyxl import Workbook
from openpyxl.styles import Font, PatternFill, Alignment
from openpyxl.utils import get_column_letter

OUT = os.path.dirname(os.path.abspath(__file__))
d = json.load(open(os.path.join(OUT, "fanqie_600_raw.json"), encoding="utf-8"))
cols = ["book_id", "book_name", "author", "gender", "category", "abstract",
        "read_count", "heat_quartile", "is_hot_top25", "word_number",
        "creation_status", "status", "last_publish_time", "author_desc",
        "rank_mold", "rank_pos", "url"]
cn = {"book_id":"书籍ID","book_name":"书名","author":"作者","gender":"频道",
      "category":"分类标签","abstract":"剧情简介","read_count":"阅读量",
      "heat_quartile":"热度分档(1低-4高)","is_hot_top25":"火爆标签(1火/0不火/空中间)",
      "word_number":"字数","creation_status":"连载状态","status":"状态",
      "last_publish_time":"末次更新(时间戳)","author_desc":"作者简介",
      "rank_mold":"榜单类型(1阅读/2新书)","rank_pos":"榜单位次","url":"详情页链接"}
widths = {"book_id":20,"book_name":26,"author":14,"gender":8,"category":30,
          "abstract":70,"read_count":12,"heat_quartile":14,"is_hot_top25":22,
          "word_number":12,"creation_status":10,"status":8,"last_publish_time":16,
          "author_desc":28,"rank_mold":16,"rank_pos":10,"url":38}

wb = Workbook()
ws = wb.active
ws.title = "番茄小说600条"
ws.append([cn[c] for c in cols])
head_fill = PatternFill("solid", fgColor="1F4E78")
for cell in ws[1]:
    cell.font = Font(bold=True, color="FFFFFF", size=10)
    cell.fill = head_fill
    cell.alignment = Alignment(vertical="center", horizontal="center")
ws.row_dimensions[1].height = 30

hot_fill = PatternFill("solid", fgColor="FCE4D6")
cold_fill = PatternFill("solid", fgColor="E2EFDA")
for r in d:
    ws.append([r.get(c, "") for c in cols])
    row = ws.max_row
    lab = r.get("is_hot_top25")
    if lab == 1:
        for c in range(1, len(cols)+1):
            ws.cell(row, c).fill = hot_fill
    elif lab == 0:
        for c in range(1, len(cols)+1):
            ws.cell(row, c).fill = cold_fill
    ws.cell(row, cols.index("abstract")+1).alignment = Alignment(wrap_text=True, vertical="top")
    ws.cell(row, cols.index("read_count")+1).number_format = "#,##0"
    ws.cell(row, cols.index("word_number")+1).number_format = "#,##0"

for i, c in enumerate(cols, 1):
    ws.column_dimensions[get_column_letter(i)].width = widths.get(c, 16)
ws.freeze_panes = "A2"
ws.auto_filter.ref = f"A1:{get_column_letter(len(cols))}{ws.max_row}"
wb.save(os.path.join(OUT, "番茄小说600条真实数据.xlsx"))
print("已生成 xlsx, 行数:", ws.max_row)
