"""Alexandria contact sheets: visual catalogs for Art Director selection.

Generates a labeled grid (thumbnail or silhouette placeholder per entry)
from catalog search results, so twenty alternatives can be compared at
a glance. Thumbnails resolve through the VSN when a visual_ref points
at an archived image; entries without imagery get a generated glyph
panel (category initial + class band) — never a fabricated picture.
"""
from __future__ import annotations

import shutil
import tarfile
from pathlib import Path

from . import alexandria as ax
from .sharpedge_paths import data_dir
from .virtual_storage import fetch

COLS = 5
CELL_W, CELL_H = 300, 240


def _thumb(entry: dict, dest: Path) -> Path | None:
    ref = entry.get("visual_ref") or ""
    if ref.startswith("se://"):
        try:
            name = ref.split("/")[-1].split("@")[0]
            return fetch(ref, name) if "/" in ref else None
        except Exception:
            return None
    return None


def _glyph(entry: dict, dest: Path):
    from PIL import Image, ImageDraw, ImageFont
    import glob as _g
    im = Image.new("RGB", (CELL_W, CELL_H - 44), (28, 33, 42))
    d = ImageDraw.Draw(im)
    cls_color = {"reference": "#5b7fa6", "usable": "#5fb877",
                 "recipe": "#d8a03c", "concept": "#b06ab0"}.get(entry["cls"], "#888888")
    d.rectangle([0, 0, CELL_W, 26], fill=cls_color)
    fp = next(iter(sorted(_g.glob("/data/data/com.termux/files/usr/share/fonts/**/DejaVuSans-Bold.ttf", recursive=True))), None)
    try:
        big = ImageFont.truetype(fp, 72) if fp else ImageFont.load_default()
        small = ImageFont.truetype(fp, 15) if fp else ImageFont.load_default()
    except Exception:
        big = small = ImageFont.load_default()
    d.text((18, 44), (entry["category"][:1].upper() or "?"), font=big, fill="#cfe0ef")
    d.text((100, 96), entry["cls"].upper(), font=small, fill=cls_color)
    d.text((100, 120), entry["license"], font=small, fill="#8fa3b8")
    im.save(dest)
    return dest


def contact_sheet(query: str = "", *, category: str | None = None, cls: str | None = None,
                  out_name: str = "contact-sheet", limit: int = 20) -> Path:
    """Render a labeled contact sheet PNG for a search result set."""
    from PIL import Image, ImageDraw, ImageFont
    import glob as _g

    entries = ax.search(query, category=category, cls=cls, limit=limit)
    if not entries:
        raise ValueError("no entries match — catalog empty for this query")
    rows = (len(entries) + COLS - 1) // COLS
    sheet = Image.new("RGB", (COLS * CELL_W, rows * CELL_H), (12, 14, 18))
    d = ImageDraw.Draw(sheet)
    fp = next(iter(sorted(_g.glob("/data/data/com.termux/files/usr/share/fonts/**/DejaVuSans-Bold.ttf", recursive=True))), None)
    try:
        lab_b = ImageFont.truetype(fp, 17) if fp else ImageFont.load_default()
        lab_s = ImageFont.truetype(fp, 13) if fp else ImageFont.load_default()
    except Exception:
        lab_b = lab_s = ImageFont.load_default()
    tmpdir = data_dir() / "alexandria" / "thumbs"
    tmpdir.mkdir(parents=True, exist_ok=True)
    for i, e in enumerate(entries):
        x0, y0 = (i % COLS) * CELL_W, (i // COLS) * CELL_H
        cell = tmpdir / f"{e['id']}.png"
        got = _thumb(e, cell)
        if got and got.is_file():
            try:
                thumb = Image.open(got).convert("RGB")
                thumb.thumbnail((CELL_W, CELL_H - 44))
                sheet.paste(thumb, (x0, y0))
            except Exception:
                sheet.paste(_glyph(e, cell).open() if False else Image.open(_glyph(e, cell)), (x0, y0))
        else:
            sheet.paste(Image.open(_glyph(e, cell)), (x0, y0))
        d.rectangle([x0, y0 + CELL_H - 44, x0 + CELL_W, y0 + CELL_H], fill=(18, 21, 27))
        d.text((x0 + 8, y0 + CELL_H - 40), e["title"][:34], font=lab_b, fill="#e8f1fa")
        d.text((x0 + 8, y0 + CELL_H - 18),
               f"{e['cls']} · {e['license']} · {e['category']}", font=lab_s, fill="#8fa3b8")
    out = data_dir() / "alexandria" / f"{out_name}.png"
    sheet.save(out)
    return out
