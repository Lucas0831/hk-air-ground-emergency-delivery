"""Export editable, non-image native Visio (.vsdx) diagrams from existing
draw.io (.drawio) and PowerPoint (.pptx) sources.

Produces genuine OOXML Visio 2013+ (.vsdx) files where every box, container,
connector arrow, geometric primitive, and text label is a native editable Visio
Shape (SimSun + Times New Roman), rather than a pasted raster image.

Outputs (saved to both results/figures/ and results/submission_figures/):
  - fig1_research_framework.vsdx
  - fig2_collaborative_mechanism.vsdx
  - fig4_experiment_design.vsdx
  - fig8_vo_avoidance_mechanism.vsdx
"""

from __future__ import annotations

import base64
import html
import math
import re
import shutil
import xml.etree.ElementTree as ET
import zipfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

BASE_DIR = Path(r"D:\workspace\GIS_HONGKONG")
FIG_DIR = BASE_DIR / "results" / "figures"
SUB_DIR = BASE_DIR / "results" / "submission_figures"

PX_PER_IN = 96.0
EMU_PER_IN = 914400.0
PT_PER_IN = 72.0

NS_VSDX = "http://schemas.microsoft.com/office/visio/2012/main"
NS_REL = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"


# ---------------------------------------------------------------------------
# Data structures for Visio shapes
# ---------------------------------------------------------------------------

@dataclass
class TextRun:
    text: str
    font_name: str = "SimSun"
    size_pt: float = 10.0
    color: str = "#111111"
    bold: bool = False
    italic: bool = False


@dataclass
class VsdxShape:
    shape_id: int
    kind: str  # rect, roundrect, ellipse, triangle, cylinder, single_arrow, arc, line, polyline, image, text
    x: float  # top-left x in inches (screen coords: origin top-left, converted at emit)
    y: float  # top-left y in inches
    w: float
    h: float
    fill_color: Optional[str] = "#FFFFFF"
    fill_none: bool = False
    stroke_color: Optional[str] = "#222222"
    stroke_none: bool = False
    stroke_width_pt: float = 1.0
    dashed: bool = False
    dash_pattern: int = 2  # Visio LinePattern: 1=solid, 2=dash, 3=dot, 4=dash-dot
    rounding_in: float = 0.0
    angle_deg: float = 0.0  # clockwise in screen coords
    flip_h: bool = False
    flip_v: bool = False
    # For lines / polylines (screen coords in inches)
    points: List[Tuple[float, float]] = field(default_factory=list)
    start_arrow: int = 0  # Visio arrow code: 0=none, 4=filled triangle, 13=filled triangle
    end_arrow: int = 0
    arrow_size: int = 2
    # For single_arrow
    arrow_direction: str = "right"  # right, left, up, down
    # For arc
    arc_start_deg: float = 0.0
    arc_sweep_deg: float = 90.0
    # Text
    runs: List[TextRun] = field(default_factory=list)
    h_align: int = 1  # Visio HorzAlign: 0=left, 1=center, 2=right
    v_align: int = 1  # Visio VerticalAlign: 0=top, 1=middle, 2=bottom
    # Image (only when source embeds an icon/inset)
    image_bytes: Optional[bytes] = None
    image_ext: str = "png"


# ---------------------------------------------------------------------------
# Color & HTML text helpers
# ---------------------------------------------------------------------------

def normalize_hex_color(c: Optional[str], default: str = "#111111") -> str:
    if not c:
        return default
    c = c.strip()
    if c.lower() in ("none", "transparent", "default"):
        return default
    if not c.startswith("#"):
        if re.fullmatch(r"[0-9A-Fa-f]{6}", c):
            return "#" + c.upper()
        named = {
            "white": "#FFFFFF",
            "black": "#000000",
            "red": "#FF0000",
            "blue": "#0000FF",
            "green": "#008000",
            "gray": "#808080",
            "grey": "#808080",
        }
        return named.get(c.lower(), default)
    if len(c) == 4:
        return "#" + "".join(ch * 2 for ch in c[1:]).upper()
    return c[:7].upper()


def is_cjk(ch: str) -> bool:
    code = ord(ch)
    return (
        0x4E00 <= code <= 0x9FFF
        or 0x3400 <= code <= 0x4DBF
        or 0x3000 <= code <= 0x303F
        or 0xFF00 <= code <= 0xFFEF
    )


def split_cjk_latin_runs(
    text: str,
    size_pt: float,
    color: str,
    bold: bool = False,
    italic: bool = False,
) -> List[TextRun]:
    """Split text into SimSun (CJK) and Times New Roman (ASCII/Latin) runs."""
    if not text:
        return []
    runs: List[TextRun] = []
    cur_buf: List[str] = []
    cur_font: Optional[str] = None
    for ch in text:
        if ch == "\n":
            cur_buf.append(ch)
            continue
        f = "SimSun" if is_cjk(ch) else "Times New Roman"
        if cur_font is None:
            cur_font = f
            cur_buf.append(ch)
        elif f == cur_font:
            cur_buf.append(ch)
        else:
            runs.append(TextRun("".join(cur_buf), cur_font, size_pt, color, bold, italic))
            cur_font = f
            cur_buf = [ch]
    if cur_buf:
        runs.append(TextRun("".join(cur_buf), cur_font or "SimSun", size_pt, color, bold, italic))
    return runs


def parse_drawio_html_runs(
    raw_value: str,
    default_size_pt: float,
    default_color: str,
    default_bold: bool = False,
    default_italic: bool = False,
) -> List[TextRun]:
    """Parse simple HTML labels from draw.io (<b>, <i>, <br>, <div>, <font>, <span>, <sub>, <sup>)."""
    if not raw_value:
        return []
    # Normalize block breaks to \n
    s = raw_value.replace("\r\n", "\n")
    s = re.sub(r"<\s*br\s*/?\s*>", "\n", s, flags=re.I)
    s = re.sub(r"</\s*(div|p)\s*>\s*<\s*(div|p)[^>]*>", "\n", s, flags=re.I)
    s = re.sub(r"<\s*(div|p)[^>]*>", "\n", s, flags=re.I)
    s = re.sub(r"</\s*(div|p)\s*>", "", s, flags=re.I)
    s = s.lstrip("\n")

    # Tokenize tags vs text
    tokens = re.split(r"(<[^>]+>)", s)
    bold_stack = [default_bold]
    italic_stack = [default_italic]
    color_stack = [default_color]
    size_stack = [default_size_pt]

    runs: List[TextRun] = []
    for tok in tokens:
        if not tok:
            continue
        if tok.startswith("<") and tok.endswith(">"):
            tag_inner = tok[1:-1].strip()
            low = tag_inner.lower()
            if low in ("b", "strong") or low.startswith("b ") or low.startswith("strong "):
                bold_stack.append(True)
            elif low in ("/b", "/strong"):
                if len(bold_stack) > 1:
                    bold_stack.pop()
            elif low in ("i", "em") or low.startswith("i ") or low.startswith("em "):
                italic_stack.append(True)
            elif low in ("/i", "/em"):
                if len(italic_stack) > 1:
                    italic_stack.pop()
            elif low.startswith("font") or low.startswith("span"):
                c = color_stack[-1]
                sz = size_stack[-1]
                m_col = re.search(r'color\s*[:=]\s*["\']?(#[0-9a-fA-F]{3,6}|[a-zA-Z]+)', tag_inner, re.I)
                if m_col:
                    c = normalize_hex_color(m_col.group(1), c)
                m_sz = re.search(r'font-size\s*:\s*([0-9.]+)\s*(px|pt)?', tag_inner, re.I)
                if m_sz:
                    val = float(m_sz.group(1))
                    unit = (m_sz.group(2) or "px").lower()
                    sz = val * 0.75 if unit == "px" else val
                color_stack.append(c)
                size_stack.append(sz)
            elif low.startswith("/font") or low.startswith("/span"):
                if len(color_stack) > 1:
                    color_stack.pop()
                if len(size_stack) > 1:
                    size_stack.pop()
            elif low in ("sub", "sup"):
                size_stack.append(max(6.0, size_stack[-1] * 0.78))
            elif low in ("/sub", "/sup"):
                if len(size_stack) > 1:
                    size_stack.pop()
        else:
            txt = html.unescape(tok)
            if txt:
                runs.extend(
                    split_cjk_latin_runs(
                        txt,
                        size_pt=size_stack[-1],
                        color=color_stack[-1],
                        bold=bold_stack[-1],
                        italic=italic_stack[-1],
                    )
                )
    return runs


# ---------------------------------------------------------------------------
# Draw.io (.drawio) -> VsdxShape list
# ---------------------------------------------------------------------------

def parse_style_dict(style_str: str) -> Dict[str, str]:
    d: Dict[str, str] = {}
    if not style_str:
        return d
    for part in style_str.split(";"):
        part = part.strip()
        if not part:
            continue
        if "=" in part:
            k, v = part.split("=", 1)
            d[k.strip()] = v.strip()
        else:
            d[part] = "1"
    return d


def parse_drawio(path: Path) -> Tuple[float, float, List[VsdxShape]]:
    tree = ET.parse(path)
    mg = tree.find(".//mxGraphModel")
    page_w_px = float(mg.get("pageWidth", "1200"))
    page_h_px = float(mg.get("pageHeight", "900"))

    cells = tree.findall(".//mxCell")
    cell_by_id: Dict[str, ET.Element] = {}
    for c in cells:
        cid = c.get("id")
        if cid is not None:
            cell_by_id[cid] = c

    # Compute absolute geometry (x, y, w, h) in px for every vertex
    abs_geom: Dict[str, Tuple[float, float, float, float]] = {}

    def get_abs_rect(cid: str) -> Tuple[float, float, float, float]:
        if cid in abs_geom:
            return abs_geom[cid]
        c = cell_by_id.get(cid)
        if c is None:
            return (0.0, 0.0, 0.0, 0.0)
        g = c.find("mxGeometry")
        x = float(g.get("x", "0")) if g is not None else 0.0
        y = float(g.get("y", "0")) if g is not None else 0.0
        w = float(g.get("width", "0")) if g is not None else 0.0
        h = float(g.get("height", "0")) if g is not None else 0.0
        parent = c.get("parent")
        if parent and parent not in ("0", "1") and parent in cell_by_id:
            px, py, _, _ = get_abs_rect(parent)
            x += px
            y += py
        abs_geom[cid] = (x, y, w, h)
        return (x, y, w, h)

    for c in cells:
        if c.get("vertex") == "1":
            get_abs_rect(c.get("id", ""))

    shapes: List[VsdxShape] = []
    next_id = 1

    # First pass: vertices (preserving document z-order)
    for c in cells:
        if c.get("vertex") != "1":
            continue
        cid = c.get("id", "")
        st = parse_style_dict(c.get("style", ""))
        x_px, y_px, w_px, h_px = abs_geom.get(cid, (0.0, 0.0, 0.0, 0.0))
        if w_px <= 0 and h_px <= 0:
            continue

        x = x_px / PX_PER_IN
        y = y_px / PX_PER_IN
        w = max(w_px / PX_PER_IN, 0.05)
        h = max(h_px / PX_PER_IN, 0.05)

        shape_type = st.get("shape", "")
        is_text = "text" in st
        is_ellipse = "ellipse" in st
        is_rounded = st.get("rounded") == "1"

        fill_raw = st.get("fillColor", "")
        fill_none = fill_raw.lower() == "none" or (is_text and not fill_raw)
        fill_color = None if fill_none else normalize_hex_color(fill_raw, "#FFFFFF")

        stroke_raw = st.get("strokeColor", "")
        stroke_none = stroke_raw.lower() == "none" or (is_text and not stroke_raw)
        stroke_color = None if stroke_none else normalize_hex_color(stroke_raw, "#222222")
        stroke_w_pt = float(st.get("strokeWidth", "1.0")) * 0.75

        dashed = st.get("dashed") == "1"
        font_size_px = float(st.get("fontSize", "12"))
        font_size_pt = font_size_px * 0.75
        font_color = normalize_hex_color(st.get("fontColor"), "#111111")

        align_map = {"left": 0, "center": 1, "right": 2}
        valign_map = {"top": 0, "middle": 1, "bottom": 2}
        h_align = align_map.get(st.get("align", "center").lower(), 1)
        v_align = valign_map.get(st.get("verticalAlign", "middle").lower(), 1)

        font_style = int(st.get("fontStyle", "0"))
        runs = parse_drawio_html_runs(
            c.get("value", ""),
            font_size_pt,
            font_color,
            default_bold=bool(font_style & 1),
            default_italic=bool(font_style & 2),
        )

        if shape_type == "image" and "image" in st:
            img_uri = st["image"]
            img_bytes = None
            m = re.match(r"data:image/(png|jpeg|jpg)(?:;base64)?,(.+)", img_uri, re.I)
            if m:
                img_bytes = base64.b64decode(m.group(2))
            if img_bytes:
                shapes.append(
                    VsdxShape(
                        shape_id=next_id,
                        kind="image",
                        x=x,
                        y=y,
                        w=w,
                        h=h,
                        fill_none=True,
                        stroke_none=True,
                        image_bytes=img_bytes,
                        image_ext="png",
                    )
                )
                next_id += 1
            continue

        if shape_type == "cylinder3":
            kind = "cylinder"
        elif shape_type == "singleArrow":
            kind = "single_arrow"
        elif is_ellipse:
            kind = "ellipse"
        elif is_text and fill_none and stroke_none:
            kind = "text"
        elif is_rounded:
            kind = "roundrect"
        else:
            kind = "rect"

        arc_size = float(st.get("arcSize", "12"))
        rounding_in = min(w, h) * (arc_size / 100.0) * 0.5 if kind == "roundrect" else 0.0
        direction = st.get("direction", "east").lower()
        dir_map = {"east": "right", "west": "left", "north": "up", "south": "down"}

        shapes.append(
            VsdxShape(
                shape_id=next_id,
                kind=kind,
                x=x,
                y=y,
                w=w,
                h=h,
                fill_color=fill_color,
                fill_none=fill_none,
                stroke_color=stroke_color,
                stroke_none=stroke_none,
                stroke_width_pt=stroke_w_pt,
                dashed=dashed,
                dash_pattern=2 if dashed else 1,
                rounding_in=rounding_in,
                arrow_direction=dir_map.get(direction, "right"),
                runs=runs,
                h_align=h_align,
                v_align=v_align,
            )
        )
        next_id += 1

    # Second pass: edges (connectors)
    for c in cells:
        if c.get("edge") != "1":
            continue
        st = parse_style_dict(c.get("style", ""))
        g = c.find("mxGeometry")
        if g is None:
            continue

        # Edge coordinates (sourcePoint, targetPoint, Array waypoints) are relative to edge's parent
        edge_parent = c.get("parent")
        if edge_parent and edge_parent not in ("0", "1") and edge_parent in cell_by_id:
            epx, epy, _, _ = get_abs_rect(edge_parent)
        else:
            epx, epy = 0.0, 0.0

        pts_px: List[Tuple[float, float]] = []

        # Source point
        src_id = c.get("source")
        if src_id and src_id in abs_geom:
            sx, sy, sw, sh = abs_geom[src_id]
            ex = float(st.get("exitX", "0.5"))
            ey = float(st.get("exitY", "0.5"))
            edx = float(st.get("exitDx", "0"))
            edy = float(st.get("exitDy", "0"))
            p_start = (sx + sw * ex + edx, sy + sh * ey + edy)
        else:
            sp = g.find("mxPoint[@as='sourcePoint']")
            if sp is not None:
                p_start = (epx + float(sp.get("x", "0")), epy + float(sp.get("y", "0")))
            else:
                continue

        # Target point
        tgt_id = c.get("target")
        if tgt_id and tgt_id in abs_geom:
            tx, ty, tw, th = abs_geom[tgt_id]
            nx = float(st.get("entryX", "0.5"))
            ny = float(st.get("entryY", "0.5"))
            ndx = float(st.get("entryDx", "0"))
            ndy = float(st.get("entryDy", "0"))
            p_end = (tx + tw * nx + ndx, ty + th * ny + ndy)
        else:
            tp = g.find("mxPoint[@as='targetPoint']")
            if tp is not None:
                p_end = (epx + float(tp.get("x", "0")), epy + float(tp.get("y", "0")))
            else:
                continue

        pts_px.append(p_start)
        arr = g.find("Array[@as='points']")
        if arr is not None:
            for mp in arr.findall("mxPoint"):
                pts_px.append((epx + float(mp.get("x", "0")), epy + float(mp.get("y", "0"))))
        elif st.get("edgeStyle") == "orthogonalEdgeStyle":
            dx = abs(p_end[0] - p_start[0])
            dy = abs(p_end[1] - p_start[1])
            if dx > 4 and dy > 4:
                ex = float(st.get("exitX", "0.5"))
                ey = float(st.get("exitY", "0.5"))
                if ex in (0.0, 1.0):
                    mid_x = (p_start[0] + p_end[0]) / 2.0
                    pts_px.append((mid_x, p_start[1]))
                    pts_px.append((mid_x, p_end[1]))
                else:
                    mid_y = (p_start[1] + p_end[1]) / 2.0
                    pts_px.append((p_start[0], mid_y))
                    pts_px.append((p_end[0], mid_y))
        pts_px.append(p_end)

        pts_in = [(px / PX_PER_IN, py / PX_PER_IN) for px, py in pts_px]
        stroke_color = normalize_hex_color(st.get("strokeColor"), "#333333")
        stroke_w_pt = float(st.get("strokeWidth", "1.3")) * 0.75
        dashed = st.get("dashed") == "1"

        end_arrow_style = st.get("endArrow", "classic").lower()
        start_arrow_style = st.get("startArrow", "none").lower()
        end_arrow = 0 if end_arrow_style == "none" else 4
        start_arrow = 0 if start_arrow_style == "none" else 4

        shapes.append(
            VsdxShape(
                shape_id=next_id,
                kind="polyline",
                x=0,
                y=0,
                w=0,
                h=0,
                fill_none=True,
                stroke_color=stroke_color,
                stroke_width_pt=stroke_w_pt,
                dashed=dashed,
                dash_pattern=2 if dashed else 1,
                points=pts_in,
                start_arrow=start_arrow,
                end_arrow=end_arrow,
                arrow_size=2,
            )
        )
        next_id += 1

        # Optional edge label as standalone editable text box at midpoint
        val = (c.get("value") or "").strip()
        if val:
            mid_idx = len(pts_in) // 2
            p1 = pts_in[max(0, mid_idx - 1)]
            p2 = pts_in[mid_idx]
            mx = (p1[0] + p2[0]) / 2.0
            my = (p1[1] + p2[1]) / 2.0
            fs_pt = float(st.get("fontSize", "10")) * 0.75
            fc = normalize_hex_color(st.get("fontColor"), "#222222")
            edge_fs = int(st.get("fontStyle", "0"))
            runs = parse_drawio_html_runs(
                val,
                fs_pt,
                fc,
                default_bold=bool(edge_fs & 1),
                default_italic=bool(edge_fs & 2),
            )
            plain_len = sum(len(r.text) for r in runs)
            bw = max(0.7, min(2.4, plain_len * 0.11))
            bh = 0.24
            shapes.append(
                VsdxShape(
                    shape_id=next_id,
                    kind="rect",
                    x=mx - bw / 2.0,
                    y=my - bh / 2.0,
                    w=bw,
                    h=bh,
                    fill_color="#FFFFFF",
                    fill_none=False,
                    stroke_none=True,
                    runs=runs,
                    h_align=1,
                    v_align=1,
                )
            )
            next_id += 1

    return page_w_px / PX_PER_IN, page_h_px / PX_PER_IN, shapes


# ---------------------------------------------------------------------------
# PowerPoint (.pptx) -> VsdxShape list
# ---------------------------------------------------------------------------

def parse_pptx(path: Path) -> Tuple[float, float, List[VsdxShape]]:
    ns = {
        "p": "http://schemas.openxmlformats.org/presentationml/2006/main",
        "a": "http://schemas.openxmlformats.org/drawingml/2006/main",
        "r": "http://schemas.openxmlformats.org/officeDocument/2006/relationships",
    }

    with zipfile.ZipFile(path, "r") as z:
        pres = ET.fromstring(z.read("ppt/presentation.xml"))
        sldSz = pres.find(".//p:sldSz", ns)
        page_w = float(sldSz.get("cx")) / EMU_PER_IN
        page_h = float(sldSz.get("cy")) / EMU_PER_IN

        # Slide rels for images
        rel_map: Dict[str, str] = {}
        rels_path = "ppt/slides/_rels/slide1.xml.rels"
        if rels_path in z.namelist():
            rels_xml = ET.fromstring(z.read(rels_path))
            for rel in rels_xml:
                rid = rel.get("Id")
                tgt = rel.get("Target", "")
                if rid and tgt:
                    # Resolve ../media/imageX.png -> ppt/media/imageX.png
                    clean = tgt.replace("../", "ppt/")
                    rel_map[rid] = clean

        slide = ET.fromstring(z.read("ppt/slides/slide1.xml"))
        spTree = slide.find(".//p:cSld/p:spTree", ns)

        shapes: List[VsdxShape] = []
        next_id = 1

        def extract_srgb(elem: Optional[ET.Element], default: str = "#111111") -> Optional[str]:
            if elem is None:
                return None
            srgb = elem.find(".//a:srgbClr", ns)
            if srgb is not None and srgb.get("val"):
                return "#" + srgb.get("val").upper()
            return default

        def extract_runs(txBody: Optional[ET.Element]) -> Tuple[List[TextRun], int, int]:
            if txBody is None:
                return [], 1, 1
            bodyPr = txBody.find("a:bodyPr", ns)
            v_align = 1
            if bodyPr is not None:
                anc = bodyPr.get("anchor", "ctr")
                v_align = {"t": 0, "ctr": 1, "b": 2}.get(anc, 1)

            h_align = 1
            all_runs: List[TextRun] = []
            paras = txBody.findall("a:p", ns)
            for p_idx, p in enumerate(paras):
                pPr = p.find("a:pPr", ns)
                if p_idx == 0 and pPr is not None and pPr.get("algn"):
                    h_align = {"l": 0, "ctr": 1, "r": 2}.get(pPr.get("algn"), 1)
                if p_idx > 0 and all_runs:
                    last = all_runs[-1]
                    all_runs.append(TextRun("\n", last.font_name, last.size_pt, last.color, last.bold, last.italic))
                for child in p:
                    tag = child.tag.split("}")[-1]
                    if tag == "r":
                        rPr = child.find("a:rPr", ns)
                        t_el = child.find("a:t", ns)
                        txt = t_el.text if (t_el is not None and t_el.text) else ""
                        if not txt:
                            continue
                        sz_pt = 10.0
                        bold = False
                        italic = False
                        color = "#111111"
                        if rPr is not None:
                            if rPr.get("sz"):
                                sz_pt = float(rPr.get("sz")) / 100.0
                            bold = rPr.get("b") == "1"
                            italic = rPr.get("i") == "1"
                            sf = rPr.find("a:solidFill", ns)
                            if sf is not None:
                                color = extract_srgb(sf, "#111111") or "#111111"
                        all_runs.extend(split_cjk_latin_runs(txt, sz_pt, color, bold, italic))
                    elif tag == "br":
                        if all_runs:
                            last = all_runs[-1]
                            all_runs.append(TextRun("\n", last.font_name, last.size_pt, last.color, last.bold, last.italic))
            return all_runs, h_align, v_align

        for elem in spTree:
            tag = elem.tag.split("}")[-1]
            if tag == "pic":
                blip = elem.find(".//a:blip", ns)
                xfrm = elem.find(".//p:spPr/a:xfrm", ns)
                if blip is None or xfrm is None:
                    continue
                rid = blip.get(f"{{{ns['r']}}}embed")
                media_path = rel_map.get(rid or "")
                if not media_path or media_path not in z.namelist():
                    continue
                off = xfrm.find("a:off", ns)
                ext = xfrm.find("a:ext", ns)
                x = float(off.get("x", "0")) / EMU_PER_IN
                y = float(off.get("y", "0")) / EMU_PER_IN
                w = float(ext.get("cx", "0")) / EMU_PER_IN
                h = float(ext.get("cy", "0")) / EMU_PER_IN
                rot = float(xfrm.get("rot", "0")) / 60000.0
                shapes.append(
                    VsdxShape(
                        shape_id=next_id,
                        kind="image",
                        x=x,
                        y=y,
                        w=w,
                        h=h,
                        fill_none=True,
                        stroke_none=True,
                        angle_deg=rot,
                        image_bytes=z.read(media_path),
                        image_ext="png",
                    )
                )
                next_id += 1
                continue

            if tag not in ("sp", "cxnSp"):
                continue

            spPr = elem.find("p:spPr", ns)
            if spPr is None:
                continue
            xfrm = spPr.find("a:xfrm", ns)
            if xfrm is None:
                continue
            off = xfrm.find("a:off", ns)
            ext = xfrm.find("a:ext", ns)
            if off is None or ext is None:
                continue

            x = float(off.get("x", "0")) / EMU_PER_IN
            y = float(off.get("y", "0")) / EMU_PER_IN
            w = float(ext.get("cx", "0")) / EMU_PER_IN
            h = float(ext.get("cy", "0")) / EMU_PER_IN
            rot = float(xfrm.get("rot", "0")) / 60000.0
            flip_h = xfrm.get("flipH") == "1"
            flip_v = xfrm.get("flipV") == "1"

            prstGeom = spPr.find("a:prstGeom", ns)
            prst = prstGeom.get("prst", "rect") if prstGeom is not None else "rect"

            # Fill
            noFill = spPr.find("a:noFill", ns)
            solidFill = spPr.find("a:solidFill", ns)
            if noFill is not None or (solidFill is None and prst in ("line", "arc")):
                fill_none = True
                fill_color = None
            elif solidFill is not None:
                fill_none = False
                fill_color = extract_srgb(solidFill, "#FFFFFF")
            else:
                fill_none = True
                fill_color = None

            # Line / Stroke
            ln = spPr.find("a:ln", ns)
            stroke_none = True
            stroke_color = None
            stroke_w_pt = 1.0
            dashed = False
            dash_pattern = 1
            start_arrow = 0
            end_arrow = 0
            if ln is not None:
                if ln.find("a:noFill", ns) is None:
                    ln_sf = ln.find("a:solidFill", ns)
                    if ln_sf is not None:
                        stroke_none = False
                        stroke_color = extract_srgb(ln_sf, "#222222")
                    elif prst in ("line", "arc"):
                        stroke_none = False
                        stroke_color = "#222222"
                    if ln.get("w"):
                        stroke_w_pt = float(ln.get("w")) / 12700.0
                    pd = ln.find("a:prstDash", ns)
                    if pd is not None and pd.get("val", "solid") != "solid":
                        dashed = True
                        dash_pattern = 3 if "dot" in pd.get("val", "").lower() else 2
                    he = ln.find("a:headEnd", ns)
                    te = ln.find("a:tailEnd", ns)
                    if he is not None and he.get("type", "none") != "none":
                        start_arrow = 4
                    if te is not None and te.get("type", "none") != "none":
                        end_arrow = 4

            if tag == "cxnSp" or prst == "line":
                x1, y1 = (x + w, y) if flip_h else (x, y)
                x2, y2 = (x, y + h) if flip_h else (x + w, y + h)
                if flip_v:
                    y1, y2 = y2, y1
                shapes.append(
                    VsdxShape(
                        shape_id=next_id,
                        kind="polyline",
                        x=0,
                        y=0,
                        w=0,
                        h=0,
                        fill_none=True,
                        stroke_none=stroke_none,
                        stroke_color=stroke_color or "#222222",
                        stroke_width_pt=stroke_w_pt,
                        dashed=dashed,
                        dash_pattern=dash_pattern,
                        points=[(x1, y1), (x2, y2)],
                        start_arrow=start_arrow,
                        end_arrow=end_arrow,
                        arrow_size=2,
                    )
                )
                next_id += 1
                continue

            txBody = elem.find("p:txBody", ns)
            runs, h_align, v_align = extract_runs(txBody)

            if prst == "arc":
                # OOXML preset 'arc' defaults: adj1=270 deg (12 o'clock), adj2=360 deg (3 o'clock)
                adj1, adj2 = 270.0, 360.0
                avLst = prstGeom.find("a:avLst", ns) if prstGeom is not None else None
                if avLst is not None:
                    for gd in avLst.findall("a:gd", ns):
                        nm = gd.get("name")
                        fmla = gd.get("fmla", "")
                        if fmla.startswith("val "):
                            deg = float(fmla.split()[1]) / 60000.0
                            if nm == "adj1":
                                adj1 = deg
                            elif nm == "adj2":
                                adj2 = deg
                sweep = (adj2 - adj1) % 360.0
                if sweep <= 0:
                    sweep = 90.0
                cx, cy = x + w / 2.0, y + h / 2.0
                rx, ry = w / 2.0, h / 2.0
                rot_rad = math.radians(rot)
                cos_r, sin_r = math.cos(rot_rad), math.sin(rot_rad)
                n_seg = max(16, int(sweep / 5.0))
                arc_pts = []
                for i in range(n_seg + 1):
                    ang = math.radians(adj1 + sweep * i / n_seg)
                    lx = rx * math.cos(ang)
                    ly = ry * math.sin(ang)
                    if flip_h:
                        lx = -lx
                    if flip_v:
                        ly = -ly
                    gx = cx + lx * cos_r - ly * sin_r
                    gy = cy + lx * sin_r + ly * cos_r
                    arc_pts.append((gx, gy))
                shapes.append(
                    VsdxShape(
                        shape_id=next_id,
                        kind="polyline",
                        x=0,
                        y=0,
                        w=0,
                        h=0,
                        fill_none=True,
                        stroke_none=stroke_none,
                        stroke_color=stroke_color or "#222222",
                        stroke_width_pt=stroke_w_pt,
                        dashed=dashed,
                        dash_pattern=dash_pattern,
                        points=arc_pts,
                    )
                )
                next_id += 1
                continue

            kind = "rect"
            if prst == "ellipse":
                kind = "ellipse"
            elif prst == "triangle":
                kind = "triangle"
            elif fill_none and stroke_none:
                kind = "text"

            shapes.append(
                VsdxShape(
                    shape_id=next_id,
                    kind=kind,
                    x=x,
                    y=y,
                    w=max(w, 0.05),
                    h=max(h, 0.05),
                    fill_color=fill_color,
                    fill_none=fill_none,
                    stroke_color=stroke_color,
                    stroke_none=stroke_none,
                    stroke_width_pt=stroke_w_pt,
                    dashed=dashed,
                    dash_pattern=dash_pattern,
                    angle_deg=rot,
                    flip_h=flip_h,
                    flip_v=flip_v,
                    runs=runs,
                    h_align=h_align,
                    v_align=v_align,
                )
            )
            next_id += 1

    return page_w, page_h, shapes


# ---------------------------------------------------------------------------
# Visio (.vsdx) OOXML Writer
# ---------------------------------------------------------------------------

def xml_esc(s: str) -> str:
    return (
        s.replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
        .replace('"', "&quot;")
    )


def fmt_f(v: float) -> str:
    return f"{v:.6f}"


def build_text_and_char_sections(s: VsdxShape) -> str:
    if not s.runs:
        return ""

    # Visio Font IDs (matching FaceNames in document.xml):
    # 1 = SimSun, 2 = Times New Roman, 3 = Arial
    font_id_map = {"SimSun": 1, "Times New Roman": 2, "Arial": 3}

    char_rows = []
    text_parts = []
    for idx, r in enumerate(s.runs):
        fid = font_id_map.get(r.font_name, 1)
        style_bits = (1 if r.bold else 0) | (2 if r.italic else 0)
        sz_in = r.size_pt / PT_PER_IN
        char_rows.append(
            f'      <Row IX="{idx}">'
            f'<Cell N="Font" V="{fid}"/>'
            f'<Cell N="Color" V="{r.color}"/>'
            f'<Cell N="Style" V="{style_bits}"/>'
            f'<Cell N="Size" V="{fmt_f(sz_in)}" U="PT"/>'
            f'<Cell N="AsianFont" V="1"/>'
            f'</Row>'
        )
        text_parts.append(f'<cp IX="{idx}"/>{xml_esc(r.text)}')

    para_xml = (
        f'    <Section N="Paragraph">\n'
        f'      <Row IX="0"><Cell N="HorzAlign" V="{s.h_align}"/>'
        f'<Cell N="SpLine" V="-1.15"/></Row>\n'
        f'    </Section>\n'
    )
    char_xml = (
        f'    <Section N="Character">\n'
        + "\n".join(char_rows)
        + "\n    </Section>\n"
    )
    text_xml = f'    <Text>{"".join(text_parts)}</Text>\n'
    return char_xml + para_xml + text_xml


def emit_shape_xml(
    s: VsdxShape,
    page_h: float,
    media_rels: List[Tuple[str, str, bytes]],
) -> str:
    sid = s.shape_id

    # --- 1D Polyline / Connector ---
    if s.kind == "polyline":
        if len(s.points) < 2:
            return ""
        # Convert screen (top-left) -> Visio (bottom-left)
        vpts = [(px, page_h - py) for px, py in s.points]
        bx, by = vpts[0]
        ex, ey = vpts[-1]
        dx = ex - bx
        dy = ey - by
        length = math.hypot(dx, dy)
        if length < 1e-6:
            length = 1e-4
        angle = math.atan2(dy, dx)
        cos_a = math.cos(-angle)
        sin_a = math.sin(-angle)

        # Transform all points into 1D local coords (origin at begin point, +X along Begin->End)
        local_pts = []
        for vx, vy in vpts:
            rx = vx - bx
            ry = vy - by
            lx = rx * cos_a - ry * sin_a
            ly = rx * sin_a + ry * cos_a
            local_pts.append((lx, ly))

        geom_rows = [
            f'      <Row T="MoveTo" IX="1"><Cell N="X" V="{fmt_f(local_pts[0][0])}"/><Cell N="Y" V="{fmt_f(local_pts[0][1])}"/></Row>'
        ]
        for idx, (lx, ly) in enumerate(local_pts[1:], start=2):
            geom_rows.append(
                f'      <Row T="LineTo" IX="{idx}"><Cell N="X" V="{fmt_f(lx)}"/><Cell N="Y" V="{fmt_f(ly)}"/></Row>'
            )

        lw_in = max(s.stroke_width_pt, 0.4) / PT_PER_IN
        lpat = 0 if s.stroke_none else s.dash_pattern
        lcol = s.stroke_color or "#222222"

        return (
            f'  <Shape ID="{sid}" Type="Shape" LineStyle="1" FillStyle="1" TextStyle="1">\n'
            f'    <Cell N="PinX" V="{fmt_f((bx + ex) / 2.0)}"/>\n'
            f'    <Cell N="PinY" V="{fmt_f((by + ey) / 2.0)}"/>\n'
            f'    <Cell N="Width" V="{fmt_f(length)}"/>\n'
            f'    <Cell N="Height" V="0"/>\n'
            f'    <Cell N="LocPinX" V="{fmt_f(length / 2.0)}"/>\n'
            f'    <Cell N="LocPinY" V="0"/>\n'
            f'    <Cell N="Angle" V="{fmt_f(angle)}"/>\n'
            f'    <Cell N="BeginX" V="{fmt_f(bx)}"/>\n'
            f'    <Cell N="BeginY" V="{fmt_f(by)}"/>\n'
            f'    <Cell N="EndX" V="{fmt_f(ex)}"/>\n'
            f'    <Cell N="EndY" V="{fmt_f(ey)}"/>\n'
            f'    <Cell N="LineWeight" V="{fmt_f(lw_in)}" U="PT"/>\n'
            f'    <Cell N="LineColor" V="{lcol}"/>\n'
            f'    <Cell N="LinePattern" V="{lpat}"/>\n'
            f'    <Cell N="BeginArrow" V="{s.start_arrow}"/>\n'
            f'    <Cell N="EndArrow" V="{s.end_arrow}"/>\n'
            f'    <Cell N="BeginArrowSize" V="{s.arrow_size}"/>\n'
            f'    <Cell N="EndArrowSize" V="{s.arrow_size}"/>\n'
            f'    <Cell N="FillPattern" V="0"/>\n'
            f'    <Section N="Geometry" IX="0">\n'
            f'      <Cell N="NoFill" V="1"/>\n'
            f'      <Cell N="NoLine" V="0"/>\n'
            + "\n".join(geom_rows)
            + "\n    </Section>\n"
            f'  </Shape>\n'
        )

    # --- 2D Shapes (including Foreign image) ---
    pin_x = s.x + s.w / 2.0
    pin_y = page_h - (s.y + s.h / 2.0)
    # Visio Angle is CCW in radians; screen rotation is CW in degrees
    angle_rad = -math.radians(s.angle_deg)

    if s.kind == "image" and s.image_bytes is not None:
        # Deduplicate identical media payloads
        existing_rid = None
        for rid_i, _, b_i in media_rels:
            if b_i == s.image_bytes:
                existing_rid = rid_i
                break
        if existing_rid is not None:
            rid = existing_rid
        else:
            img_idx = len(media_rels) + 1
            rid = f"rId{img_idx}"
            fname = f"image{img_idx}.{s.image_ext}"
            media_rels.append((rid, fname, s.image_bytes))
        return (
            f'  <Shape ID="{sid}" Type="Foreign" LineStyle="1" FillStyle="1" TextStyle="1">\n'
            f'    <Cell N="PinX" V="{fmt_f(pin_x)}"/>\n'
            f'    <Cell N="PinY" V="{fmt_f(pin_y)}"/>\n'
            f'    <Cell N="Width" V="{fmt_f(s.w)}"/>\n'
            f'    <Cell N="Height" V="{fmt_f(s.h)}"/>\n'
            f'    <Cell N="LocPinX" V="{fmt_f(s.w / 2.0)}"/>\n'
            f'    <Cell N="LocPinY" V="{fmt_f(s.h / 2.0)}"/>\n'
            f'    <Cell N="Angle" V="{fmt_f(angle_rad)}"/>\n'
            f'    <Cell N="ImgOffsetX" V="0"/>\n'
            f'    <Cell N="ImgOffsetY" V="0"/>\n'
            f'    <Cell N="ImgWidth" V="{fmt_f(s.w)}"/>\n'
            f'    <Cell N="ImgHeight" V="{fmt_f(s.h)}"/>\n'
            f'    <Cell N="LinePattern" V="0"/>\n'
            f'    <Cell N="FillPattern" V="0"/>\n'
            f'    <ForeignData ForeignType="Bitmap" CompressionType="PNG">'
            f'<Rel r:id="{rid}"/></ForeignData>\n'
            f'  </Shape>\n'
        )

    fpat = 0 if s.fill_none else 1
    fcol = s.fill_color or "#FFFFFF"
    lpat = 0 if s.stroke_none else s.dash_pattern
    lcol = s.stroke_color or "#222222"
    lw_in = max(s.stroke_width_pt, 0.4) / PT_PER_IN

    geom_sections = []
    if s.kind == "ellipse":
        geom_sections.append(
            f'    <Section N="Geometry" IX="0">\n'
            f'      <Cell N="NoFill" V="{1 if s.fill_none else 0}"/>\n'
            f'      <Cell N="NoLine" V="{1 if s.stroke_none else 0}"/>\n'
            f'      <Row T="Ellipse" IX="1">'
            f'<Cell N="X" V="{fmt_f(s.w * 0.5)}"/><Cell N="Y" V="{fmt_f(s.h * 0.5)}"/>'
            f'<Cell N="A" V="{fmt_f(s.w)}"/><Cell N="B" V="{fmt_f(s.h * 0.5)}"/>'
            f'<Cell N="C" V="{fmt_f(s.w * 0.5)}"/><Cell N="D" V="{fmt_f(s.h)}"/></Row>\n'
            f'    </Section>\n'
        )
    elif s.kind == "triangle":
        geom_sections.append(
            f'    <Section N="Geometry" IX="0">\n'
            f'      <Cell N="NoFill" V="{1 if s.fill_none else 0}"/>\n'
            f'      <Cell N="NoLine" V="{1 if s.stroke_none else 0}"/>\n'
            f'      <Row T="MoveTo" IX="1"><Cell N="X" V="{fmt_f(s.w * 0.5)}"/><Cell N="Y" V="{fmt_f(s.h)}"/></Row>\n'
            f'      <Row T="LineTo" IX="2"><Cell N="X" V="0"/><Cell N="Y" V="0"/></Row>\n'
            f'      <Row T="LineTo" IX="3"><Cell N="X" V="{fmt_f(s.w)}"/><Cell N="Y" V="0"/></Row>\n'
            f'      <Row T="LineTo" IX="4"><Cell N="X" V="{fmt_f(s.w * 0.5)}"/><Cell N="Y" V="{fmt_f(s.h)}"/></Row>\n'
            f'    </Section>\n'
        )
    elif s.kind == "single_arrow":
        # 7-point block arrow polygon
        w, h = s.w, s.h
        if s.arrow_direction == "right":
            poly = [(0, h * 0.25), (w * 0.65, h * 0.25), (w * 0.65, 0), (w, h * 0.5), (w * 0.65, h), (w * 0.65, h * 0.75), (0, h * 0.75)]
        elif s.arrow_direction == "left":
            poly = [(w, h * 0.25), (w * 0.35, h * 0.25), (w * 0.35, 0), (0, h * 0.5), (w * 0.35, h), (w * 0.35, h * 0.75), (w, h * 0.75)]
        elif s.arrow_direction == "down":
            poly = [(w * 0.25, h), (w * 0.25, h * 0.35), (0, h * 0.35), (w * 0.5, 0), (w, h * 0.35), (w * 0.75, h * 0.35), (w * 0.75, h)]
        else:  # up
            poly = [(w * 0.25, 0), (w * 0.25, h * 0.65), (0, h * 0.65), (w * 0.5, h), (w, h * 0.65), (w * 0.75, h * 0.65), (w * 0.75, 0)]
        rows = [f'      <Row T="MoveTo" IX="1"><Cell N="X" V="{fmt_f(poly[0][0])}"/><Cell N="Y" V="{fmt_f(poly[0][1])}"/></Row>']
        for i, (px, py) in enumerate(poly[1:] + [poly[0]], start=2):
            rows.append(f'      <Row T="LineTo" IX="{i}"><Cell N="X" V="{fmt_f(px)}"/><Cell N="Y" V="{fmt_f(py)}"/></Row>')
        geom_sections.append(
            f'    <Section N="Geometry" IX="0">\n'
            f'      <Cell N="NoFill" V="{1 if s.fill_none else 0}"/>\n'
            f'      <Cell N="NoLine" V="{1 if s.stroke_none else 0}"/>\n'
            + "\n".join(rows)
            + "\n    </Section>\n"
        )
    elif s.kind == "cylinder":
        # Classic database cylinder: body + top ellipse
        w, h = s.w, s.h
        ry = min(h * 0.16, 0.12)
        geom_sections.append(
            f'    <Section N="Geometry" IX="0">\n'
            f'      <Cell N="NoFill" V="{1 if s.fill_none else 0}"/>\n'
            f'      <Cell N="NoLine" V="{1 if s.stroke_none else 0}"/>\n'
            f'      <Row T="MoveTo" IX="1"><Cell N="X" V="0"/><Cell N="Y" V="{fmt_f(h - ry)}"/></Row>\n'
            f'      <Row T="LineTo" IX="2"><Cell N="X" V="0"/><Cell N="Y" V="{fmt_f(ry)}"/></Row>\n'
            f'      <Row T="EllipticalArcTo" IX="3"><Cell N="X" V="{fmt_f(w)}"/><Cell N="Y" V="{fmt_f(ry)}"/>'
            f'<Cell N="A" V="{fmt_f(w * 0.5)}"/><Cell N="B" V="0"/><Cell N="C" V="0"/><Cell N="D" V="{fmt_f(w / max(ry * 2.0, 1e-4))}"/></Row>\n'
            f'      <Row T="LineTo" IX="4"><Cell N="X" V="{fmt_f(w)}"/><Cell N="Y" V="{fmt_f(h - ry)}"/></Row>\n'
            f'      <Row T="EllipticalArcTo" IX="5"><Cell N="X" V="0"/><Cell N="Y" V="{fmt_f(h - ry)}"/>'
            f'<Cell N="A" V="{fmt_f(w * 0.5)}"/><Cell N="B" V="{fmt_f(h)}"/><Cell N="C" V="0"/><Cell N="D" V="{fmt_f(w / max(ry * 2.0, 1e-4))}"/></Row>\n'
            f'    </Section>\n'
            f'    <Section N="Geometry" IX="1">\n'
            f'      <Cell N="NoFill" V="1"/>\n'
            f'      <Cell N="NoLine" V="{1 if s.stroke_none else 0}"/>\n'
            f'      <Row T="MoveTo" IX="1"><Cell N="X" V="0"/><Cell N="Y" V="{fmt_f(h - ry)}"/></Row>\n'
            f'      <Row T="EllipticalArcTo" IX="2"><Cell N="X" V="{fmt_f(w)}"/><Cell N="Y" V="{fmt_f(h - ry)}"/>'
            f'<Cell N="A" V="{fmt_f(w * 0.5)}"/><Cell N="B" V="{fmt_f(h - 2 * ry)}"/><Cell N="C" V="0"/><Cell N="D" V="{fmt_f(w / max(ry * 2.0, 1e-4))}"/></Row>\n'
            f'    </Section>\n'
        )
    else:
        # Rectangle / Rounded rectangle / Text box
        geom_sections.append(
            f'    <Section N="Geometry" IX="0">\n'
            f'      <Cell N="NoFill" V="{1 if s.fill_none else 0}"/>\n'
            f'      <Cell N="NoLine" V="{1 if s.stroke_none else 0}"/>\n'
            f'      <Row T="MoveTo" IX="1"><Cell N="X" V="0"/><Cell N="Y" V="0"/></Row>\n'
            f'      <Row T="LineTo" IX="2"><Cell N="X" V="{fmt_f(s.w)}"/><Cell N="Y" V="0"/></Row>\n'
            f'      <Row T="LineTo" IX="3"><Cell N="X" V="{fmt_f(s.w)}"/><Cell N="Y" V="{fmt_f(s.h)}"/></Row>\n'
            f'      <Row T="LineTo" IX="4"><Cell N="X" V="0"/><Cell N="Y" V="{fmt_f(s.h)}"/></Row>\n'
            f'      <Row T="LineTo" IX="5"><Cell N="X" V="0"/><Cell N="Y" V="0"/></Row>\n'
            f'    </Section>\n'
        )

    text_xml = build_text_and_char_sections(s)

    return (
        f'  <Shape ID="{sid}" Type="Shape" LineStyle="1" FillStyle="1" TextStyle="1">\n'
        f'    <Cell N="PinX" V="{fmt_f(pin_x)}"/>\n'
        f'    <Cell N="PinY" V="{fmt_f(pin_y)}"/>\n'
        f'    <Cell N="Width" V="{fmt_f(s.w)}"/>\n'
        f'    <Cell N="Height" V="{fmt_f(s.h)}"/>\n'
        f'    <Cell N="LocPinX" V="{fmt_f(s.w / 2.0)}"/>\n'
        f'    <Cell N="LocPinY" V="{fmt_f(s.h / 2.0)}"/>\n'
        f'    <Cell N="Angle" V="{fmt_f(angle_rad)}"/>\n'
        f'    <Cell N="FlipX" V="{1 if s.flip_h else 0}"/>\n'
        f'    <Cell N="FlipY" V="{1 if s.flip_v else 0}"/>\n'
        f'    <Cell N="FillForegnd" V="{fcol}"/>\n'
        f'    <Cell N="FillBkgnd" V="#FFFFFF"/>\n'
        f'    <Cell N="FillPattern" V="{fpat}"/>\n'
        f'    <Cell N="LineWeight" V="{fmt_f(lw_in)}" U="PT"/>\n'
        f'    <Cell N="LineColor" V="{lcol}"/>\n'
        f'    <Cell N="LinePattern" V="{lpat}"/>\n'
        f'    <Cell N="Rounding" V="{fmt_f(s.rounding_in)}"/>\n'
        f'    <Cell N="VerticalAlign" V="{s.v_align}"/>\n'
        f'    <Cell N="TopMargin" V="0.03"/>\n'
        f'    <Cell N="BottomMargin" V="0.03"/>\n'
        f'    <Cell N="LeftMargin" V="0.04"/>\n'
        f'    <Cell N="RightMargin" V="0.04"/>\n'
        + "".join(geom_sections)
        + text_xml
        + '  </Shape>\n'
    )


def write_vsdx(
    out_path: Path,
    page_w: float,
    page_h: float,
    shapes: List[VsdxShape],
    title: str,
) -> None:
    media_rels: List[Tuple[str, str, bytes]] = []
    shapes_xml = "".join(emit_shape_xml(s, page_h, media_rels) for s in shapes)

    page1_xml = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>\n'
        f'<PageContents xmlns="{NS_VSDX}" xmlns:r="{NS_REL}" xml:space="preserve">\n'
        '<Shapes>\n'
        + shapes_xml
        + '</Shapes>\n'
        '</PageContents>\n'
    )

    pages_xml = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>\n'
        f'<Pages xmlns="{NS_VSDX}" xmlns:r="{NS_REL}" xml:space="preserve">\n'
        f'  <Page ID="0" NameU="Page-1" Name="{xml_esc(title)}">\n'
        '    <PageSheet LineStyle="0" FillStyle="0" TextStyle="0">\n'
        f'      <Cell N="PageWidth" V="{fmt_f(page_w)}"/>\n'
        f'      <Cell N="PageHeight" V="{fmt_f(page_h)}"/>\n'
        '      <Cell N="ShdwOffsetX" V="0.11811"/>\n'
        '      <Cell N="ShdwOffsetY" V="-0.11811"/>\n'
        '      <Cell N="PageScale" V="1" U="IN_F"/>\n'
        '      <Cell N="DrawingScale" V="1" U="IN_F"/>\n'
        '      <Cell N="DrawingSizeType" V="0"/>\n'
        '      <Cell N="DrawingScaleType" V="0"/>\n'
        '      <Cell N="InhibitSnap" V="0"/>\n'
        '    </PageSheet>\n'
        '    <Rel r:id="rId1"/>\n'
        '  </Page>\n'
        '</Pages>\n'
    )

    document_xml = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>\n'
        f'<VisioDocument xmlns="{NS_VSDX}" xmlns:r="{NS_REL}" xml:space="preserve">\n'
        '  <DocumentProperties>\n'
        f'    <Title>{xml_esc(title)}</Title>\n'
        '    <Creator>GIS_HONGKONG Editable VSDX Exporter</Creator>\n'
        '  </DocumentProperties>\n'
        '  <DocumentSettings TopPage="0" DefaultTextStyle="1" DefaultLineStyle="1" DefaultFillStyle="1" DefaultGuideStyle="1">\n'
        '    <GlueSettings>9</GlueSettings>\n'
        '    <SnapSettings>65847</SnapSettings>\n'
        '    <SnapExtensions>34</SnapExtensions>\n'
        '    <DynamicGridEnabled>1</DynamicGridEnabled>\n'
        '    <ProtectStyles>0</ProtectStyles>\n'
        '    <ProtectShapes>0</ProtectShapes>\n'
        '    <ProtectMasters>0</ProtectMasters>\n'
        '    <ProtectBkgnds>0</ProtectBkgnds>\n'
        '  </DocumentSettings>\n'
        '  <Colors>\n'
        '    <ColorEntry IX="0" RGB="#000000"/>\n'
        '    <ColorEntry IX="1" RGB="#FFFFFF"/>\n'
        '  </Colors>\n'
        '  <FaceNames>\n'
        '    <FaceName ID="1" NameU="SimSun" UnicodeRanges="-1056927485 1778384896 16 0" CharSets="134 0" Panos="2 1 6 0 3 1 1 1 1 1" Flags="325"/>\n'
        '    <FaceName ID="2" NameU="Times New Roman" UnicodeRanges="-536859905 -1073711039 9 0" CharSets="1073742335 -65536" Panos="2 2 6 3 5 4 5 2 3 4" Flags="325"/>\n'
        '    <FaceName ID="3" NameU="Arial" UnicodeRanges="-536859905 -1073711037 9 0" CharSets="1073742335 -65536" Panos="2 11 6 4 2 2 2 2 2 4" Flags="325"/>\n'
        '  </FaceNames>\n'
        '  <StyleSheets>\n'
        '    <StyleSheet ID="0" NameU="No Style" Name="No Style">\n'
        '      <Cell N="EnableLineProps" V="1"/>\n'
        '      <Cell N="EnableFillProps" V="1"/>\n'
        '      <Cell N="EnableTextProps" V="1"/>\n'
        '      <Cell N="HideForApply" V="0"/>\n'
        '      <Cell N="LineWeight" V="0.01041666666666667" U="PT"/>\n'
        '      <Cell N="LineColor" V="#222222"/>\n'
        '      <Cell N="LinePattern" V="1"/>\n'
        '      <Cell N="FillForegnd" V="#FFFFFF"/>\n'
        '      <Cell N="FillBkgnd" V="#FFFFFF"/>\n'
        '      <Cell N="FillPattern" V="1"/>\n'
        '    </StyleSheet>\n'
        '    <StyleSheet ID="1" NameU="Normal" Name="Normal" LineStyle="0" FillStyle="0" TextStyle="0">\n'
        '      <Cell N="EnableLineProps" V="1"/>\n'
        '      <Cell N="EnableFillProps" V="1"/>\n'
        '      <Cell N="EnableTextProps" V="1"/>\n'
        '      <Cell N="HideForApply" V="0"/>\n'
        '    </StyleSheet>\n'
        '  </StyleSheets>\n'
        '</VisioDocument>\n'
    )

    windows_xml = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>\n'
        f'<Windows ClientWidth="1400" ClientHeight="900" xmlns="{NS_VSDX}" xmlns:r="{NS_REL}" xml:space="preserve">\n'
        f'  <Window ID="0" WindowType="Drawing" WindowState="1073741824" Document="" Page="0" ViewScale="-1" ViewCenterX="{fmt_f(page_w / 2.0)}" ViewCenterY="{fmt_f(page_h / 2.0)}"/>\n'
        '</Windows>\n'
    )

    content_types = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>\n'
        '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">\n'
        '  <Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>\n'
        '  <Default Extension="xml" ContentType="application/xml"/>\n'
        '  <Default Extension="png" ContentType="image/png"/>\n'
        '  <Override PartName="/visio/document.xml" ContentType="application/vnd.ms-visio.drawing.main+xml"/>\n'
        '  <Override PartName="/visio/pages/pages.xml" ContentType="application/vnd.ms-visio.pages+xml"/>\n'
        '  <Override PartName="/visio/pages/page1.xml" ContentType="application/vnd.ms-visio.page+xml"/>\n'
        '  <Override PartName="/visio/windows.xml" ContentType="application/vnd.ms-visio.windows+xml"/>\n'
        '  <Override PartName="/docProps/core.xml" ContentType="application/vnd.openxmlformats-package.core-properties+xml"/>\n'
        '  <Override PartName="/docProps/app.xml" ContentType="application/vnd.openxmlformats-officedocument.extended-properties+xml"/>\n'
        '</Types>\n'
    )

    root_rels = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>\n'
        '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">\n'
        '  <Relationship Id="rId1" Type="http://schemas.microsoft.com/visio/2010/relationships/document" Target="visio/document.xml"/>\n'
        '  <Relationship Id="rId2" Type="http://schemas.openxmlformats.org/package/2006/relationships/metadata/core-properties" Target="docProps/core.xml"/>\n'
        '  <Relationship Id="rId3" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/extended-properties" Target="docProps/app.xml"/>\n'
        '</Relationships>\n'
    )

    doc_rels = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>\n'
        '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">\n'
        '  <Relationship Id="rId1" Type="http://schemas.microsoft.com/visio/2010/relationships/pages" Target="pages/pages.xml"/>\n'
        '  <Relationship Id="rId2" Type="http://schemas.microsoft.com/visio/2010/relationships/windows" Target="windows.xml"/>\n'
        '</Relationships>\n'
    )

    pages_rels = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>\n'
        '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">\n'
        '  <Relationship Id="rId1" Type="http://schemas.microsoft.com/visio/2010/relationships/page" Target="page1.xml"/>\n'
        '</Relationships>\n'
    )

    core_xml = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>\n'
        '<cp:coreProperties xmlns:cp="http://schemas.openxmlformats.org/package/2006/metadata/core-properties" '
        'xmlns:dc="http://purl.org/dc/elements/1.1/">\n'
        f'  <dc:title>{xml_esc(title)}</dc:title>\n'
        '  <dc:creator>GIS_HONGKONG</dc:creator>\n'
        '</cp:coreProperties>\n'
    )

    app_xml = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>\n'
        '<Properties xmlns="http://schemas.openxmlformats.org/officeDocument/2006/extended-properties">\n'
        '  <Application>Microsoft Visio</Application>\n'
        '</Properties>\n'
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(out_path, "w", compression=zipfile.ZIP_DEFLATED) as z:
        z.writestr("[Content_Types].xml", content_types)
        z.writestr("_rels/.rels", root_rels)
        z.writestr("docProps/core.xml", core_xml)
        z.writestr("docProps/app.xml", app_xml)
        z.writestr("visio/document.xml", document_xml)
        z.writestr("visio/_rels/document.xml.rels", doc_rels)
        z.writestr("visio/windows.xml", windows_xml)
        z.writestr("visio/pages/pages.xml", pages_xml)
        z.writestr("visio/pages/_rels/pages.xml.rels", pages_rels)
        z.writestr("visio/pages/page1.xml", page1_xml)

        if media_rels:
            page1_rels_lines = [
                '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>',
                '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">',
            ]
            for rid, fname, img_bytes in media_rels:
                page1_rels_lines.append(
                    f'  <Relationship Id="{rid}" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/image" Target="../media/{fname}"/>'
                )
                z.writestr(f"visio/media/{fname}", img_bytes)
            page1_rels_lines.append("</Relationships>")
            z.writestr("visio/pages/_rels/page1.xml.rels", "\n".join(page1_rels_lines) + "\n")


def main() -> None:
    jobs = [
        ("fig1_research_framework", FIG_DIR / "fig1_research_framework.drawio", "drawio", "图1 总体研究框架"),
        ("fig2_collaborative_mechanism", FIG_DIR / "fig2_collaborative_mechanism.pptx", "pptx", "图2 空-地协同配送机制"),
        ("fig4_experiment_design", FIG_DIR / "fig4_experiment_design.drawio", "drawio", "图4 实验设计方案"),
        ("fig8_vo_avoidance_mechanism", FIG_DIR / "fig8_vo_avoidance_mechanism.pptx", "pptx", "图8 VO动态避障机制"),
    ]

    SUB_DIR.mkdir(parents=True, exist_ok=True)
    for stem, src, kind, title in jobs:
        if kind == "drawio":
            pw, ph, shapes = parse_drawio(src)
        else:
            pw, ph, shapes = parse_pptx(src)

        out_fig = FIG_DIR / f"{stem}.vsdx"
        out_sub = SUB_DIR / f"{stem}.vsdx"
        write_vsdx(out_fig, pw, ph, shapes, title)
        shutil.copy2(out_fig, out_sub)
        n_vec = sum(1 for s in shapes if s.kind != "image")
        n_img = sum(1 for s in shapes if s.kind == "image")
        print(f"[OK] {stem}.vsdx | page={pw:.2f}x{ph:.2f} in | vector_shapes={n_vec}, embedded_icons={n_img} | size={out_fig.stat().st_size:,} B")


if __name__ == "__main__":
    main()
