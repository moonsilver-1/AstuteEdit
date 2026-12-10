"""Build a clean, flagship NeurIPS / IEEE-TPAMI mathematical-object architecture diagram
for AstuteEdit-Mamba (V7 Refined Craft Edition) in 100% natively editable PowerPoint (.pptx):
- Canvas: 16.0 x 9.2 in on pure solid #FFFFFF background
- ZERO dense formula clutter: crisp short English labels + high-contrast visual objects
- Print-legible Times New Roman typography (21.5-24 pt headers, 16-19 pt labels)
- Restrained 2-accent palette: Steel Blue monochrome scale (#1F4E79 .. #F3F8FC)
  + Dusty Rose strictly for attack/mask/poison (#C44D78 / #E79BB7 / #FBEBF1)
  + Charcoal Slate (#1E293B / #64748B / #CBD5E1)
- Refined visual craft: seamless native gradient fills (colorbar, block arrows, score bar),
  clean tensor grids with crisp light dividers + outer frames, soft card elevation,
  centered feedback pills, and zero overlapping glyphs.
- Exports via Windows PowerPoint COM to vector PDF, crops tightly with PyMuPDF,
  copies to manuscript/fig1_architecture.pdf, and renders 300-DPI preview PNG.
"""

import math
import os
import shutil
import numpy as np
from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE, MSO_CONNECTOR
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.oxml import parse_xml
from pptx.oxml.ns import nsdecls

# ---------------------------------------------------------------------------
# Restrained 2-Accent Palette (Steel Blue Scale + Dusty Rose + Charcoal Slate)
# ---------------------------------------------------------------------------
C_WHITE = RGBColor(0xFF, 0xFF, 0xFF)
C_SURFACE = RGBColor(0xF8, 0xFA, 0xFC)
C_SURFACE_2 = RGBColor(0xF1, 0xF5, 0xF9)

C_BLUE_DEEP = RGBColor(0x1F, 0x4E, 0x79)
C_BLUE_PRI = RGBColor(0x35, 0x69, 0x96)
C_BLUE_MID = RGBColor(0x4A, 0x83, 0xAE)
C_BLUE_LIGHT = RGBColor(0x8B, 0xB5, 0xD6)
C_BLUE_PALE = RGBColor(0xD9, 0xE8, 0xF4)
C_BLUE_WHISPER = RGBColor(0xF3, 0xF8, 0xFC)

C_ROSE_PRI = RGBColor(0xC4, 0x4D, 0x78)
C_ROSE_SOFT = RGBColor(0xE7, 0x9B, 0xB7)
C_ROSE_PALE = RGBColor(0xFB, 0xEB, 0xF1)

C_SLATE = RGBColor(0x1E, 0x29, 0x3B)
C_MUTED = RGBColor(0x64, 0x74, 0x8B)
C_BORDER = RGBColor(0xCB, 0xD5, 0xE1)
C_BORDER_BLUE = RGBColor(0xB6, 0xCC, 0xDF)

OUT_DIR = r"D:\tu\paper\iotj_submission\figures"
MAN_DIR = r"D:\tu\paper\iotj_submission\manuscript"
PPTX_PATH = os.path.join(OUT_DIR, "fig1_architecture_editable.pptx")
PDF_RAW = os.path.join(OUT_DIR, "fig1_architecture_raw.pdf")
PDF_OUT = os.path.join(OUT_DIR, "fig1_architecture.pdf")
PNG_OUT = os.path.join(OUT_DIR, "fig1_architecture_pptx_preview.png")


def rgb_hex(c):
    return f"{c[0]:02X}{c[1]:02X}{c[2]:02X}"


# ---------------------------------------------------------------------------
# Native Vector, Gradient, Soft Shadow & Typography Helpers
# ---------------------------------------------------------------------------
def apply_soft_shadow(shape, blur_pt=10.0, dist_pt=2.5, alpha_pct=12):
    shape.shadow.inherit = False
    spPr = shape._element.spPr
    for child in list(spPr):
        if child.tag.endswith("effectLst"):
            spPr.remove(child)
    blur_emu = int(blur_pt * 12700)
    dist_emu = int(dist_pt * 12700)
    alpha_val = int(alpha_pct * 1000)
    xml = (
        f'<a:effectLst {nsdecls("a")}>'
        f'  <a:outerShdw blurRad="{blur_emu}" dist="{dist_emu}" dir="5400000" algn="ctr" rotWithShape="0">'
        f'    <a:srgbClr val="0F172A"><a:alpha val="{alpha_val}"/></a:srgbClr>'
        f'  </a:outerShdw>'
        f'</a:effectLst>'
    )
    spPr.append(parse_xml(xml))


def apply_linear_gradient(shape, stops, angle_deg=90):
    """Apply a crisp native DrawingML gradient fill: stops=[(pos_0_100, RGBColor), ...]."""
    spPr = shape._element.spPr
    for tag in ("noFill", "solidFill", "gradFill", "pattFill"):
        for child in list(spPr):
            if child.tag.endswith(tag):
                spPr.remove(child)
    ang_emu = int(angle_deg * 60000)
    gs_xml = "".join(
        f'<a:gs pos="{int(pos * 1000)}"><a:srgbClr val="{rgb_hex(col)}"/></a:gs>'
        for pos, col in stops
    )
    xml = (
        f'<a:gradFill {nsdecls("a")} rotWithShape="1">'
        f'  <a:gsLst>{gs_xml}</a:gsLst>'
        f'  <a:lin ang="{ang_emu}" scaled="1"/>'
        f'</a:gradFill>'
    )
    # Insert fill before ln if ln exists
    ln = None
    for child in list(spPr):
        if child.tag.endswith("ln"):
            ln = child
            break
    el = parse_xml(xml)
    if ln is not None:
        spPr.insert(list(spPr).index(ln), el)
    else:
        spPr.append(el)


def set_dash(line, val="dash"):
    ln = line._get_or_add_ln()
    for child in list(ln):
        if child.tag.endswith("prstDash"):
            ln.remove(child)
    ln.append(parse_xml(f'<a:prstDash {nsdecls("a")} val="{val}"/>'))


def set_round_cap_join(line):
    ln = line._get_or_add_ln()
    ln.set("cap", "rnd")
    for child in list(ln):
        if child.tag.endswith("round") or child.tag.endswith("miter") or child.tag.endswith("bevel"):
            ln.remove(child)
    ln.append(parse_xml(f'<a:round {nsdecls("a")}/>'))


def set_arrow_end(line, tail=True, head=False, w="med", length="med"):
    ln = line._get_or_add_ln()
    for child in list(ln):
        if child.tag.endswith("tailEnd") or child.tag.endswith("headEnd"):
            ln.remove(child)
    if tail:
        ln.append(parse_xml(f'<a:tailEnd {nsdecls("a")} type="triangle" w="{w}" len="{length}"/>'))
    if head:
        ln.append(parse_xml(f'<a:headEnd {nsdecls("a")} type="triangle" w="{w}" len="{length}"/>'))


def add_rect(slide, x, y, w, h, fill_rgb=C_WHITE, line_rgb=C_BORDER, lw=0.85, shadow=False):
    sh = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h))
    if fill_rgb is None:
        sh.fill.background()
    else:
        sh.fill.solid()
        sh.fill.fore_color.rgb = fill_rgb
    if line_rgb is None:
        sh.line.fill.background()
    else:
        sh.line.color.rgb = line_rgb
        sh.line.width = Pt(lw)
    if shadow:
        apply_soft_shadow(sh, blur_pt=6.0, dist_pt=1.8, alpha_pct=10)
    else:
        sh.shadow.inherit = False
    return sh


def add_round_rect(slide, x, y, w, h, fill_rgb=C_WHITE, line_rgb=C_BORDER, lw=0.95,
                   radius=0.06, dash=None, shadow=False, blur_pt=10.0, dist_pt=2.5, alpha_pct=12):
    sh = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h))
    sh.adjustments[0] = radius
    if fill_rgb is None:
        sh.fill.background()
    else:
        sh.fill.solid()
        sh.fill.fore_color.rgb = fill_rgb
    if line_rgb is None:
        sh.line.fill.background()
    else:
        sh.line.color.rgb = line_rgb
        sh.line.width = Pt(lw)
        if dash:
            set_dash(sh.line, dash)
    if shadow:
        apply_soft_shadow(sh, blur_pt=blur_pt, dist_pt=dist_pt, alpha_pct=alpha_pct)
    else:
        sh.shadow.inherit = False
    return sh


def add_oval(slide, cx, cy, rx, ry=None, fill_rgb=C_BLUE_PRI, line_rgb=C_SLATE, lw=0.95,
             dash=None, shadow=False):
    if ry is None:
        ry = rx
    sh = slide.shapes.add_shape(MSO_SHAPE.OVAL, Inches(cx - rx), Inches(cy - ry), Inches(2 * rx), Inches(2 * ry))
    if fill_rgb is None:
        sh.fill.background()
    else:
        sh.fill.solid()
        sh.fill.fore_color.rgb = fill_rgb
    if line_rgb is None:
        sh.line.fill.background()
    else:
        sh.line.color.rgb = line_rgb
        sh.line.width = Pt(lw)
        if dash:
            set_dash(sh.line, dash)
    if shadow:
        apply_soft_shadow(sh, blur_pt=5.0, dist_pt=1.5, alpha_pct=10)
    else:
        sh.shadow.inherit = False
    return sh


def add_line(slide, x1, y1, x2, y2, color=C_SLATE, lw=1.6, arrow=False, dash=None, arrow_sz="med"):
    c = slide.shapes.add_connector(MSO_CONNECTOR.STRAIGHT, Inches(x1), Inches(y1), Inches(x2), Inches(y2))
    c.line.color.rgb = color
    c.line.width = Pt(lw)
    if dash:
        set_dash(c.line, dash)
    else:
        set_round_cap_join(c.line)
    if arrow:
        set_arrow_end(c.line, tail=True, w=arrow_sz, length=arrow_sz)
    return c


def add_polyline(slide, pts, color=C_SLATE, lw=1.6, dash=None, arrow_end=False,
                 fill_rgb=None, close=False, arrow_sz="med"):
    fb = slide.shapes.build_freeform(Inches(pts[0][0]), Inches(pts[0][1]))
    fb.add_line_segments([(Inches(px), Inches(py)) for px, py in pts[1:]], close=close)
    sh = fb.convert_to_shape()
    if fill_rgb is None:
        sh.fill.background()
    else:
        sh.fill.solid()
        sh.fill.fore_color.rgb = fill_rgb
    if color is None:
        sh.line.fill.background()
    else:
        sh.line.color.rgb = color
        sh.line.width = Pt(lw)
        if dash:
            set_dash(sh.line, dash)
        else:
            set_round_cap_join(sh.line)
        if arrow_end:
            set_arrow_end(sh.line, tail=True, w=arrow_sz, length=arrow_sz)
    sh.shadow.inherit = False
    return sh


def add_bezier_curve(slide, p0, p1, p2, p3, color=C_BLUE_MID, lw=1.55, arrow=True, dash=None, arrow_sz="sm"):
    ts = np.linspace(0, 1, 24)
    pts = []
    for t in ts:
        mt = 1.0 - t
        px = (mt**3)*p0[0] + 3*(mt**2)*t*p1[0] + 3*mt*(t**2)*p2[0] + (t**3)*p3[0]
        py = (mt**3)*p0[1] + 3*(mt**2)*t*p1[1] + 3*mt*(t**2)*p2[1] + (t**3)*p3[1]
        pts.append((px, py))
    return add_polyline(slide, pts, color=color, lw=lw, dash=dash, arrow_end=arrow, arrow_sz=arrow_sz)


def add_block_arrow(slide, x, y, w, h, direction="right"):
    shape_map = {
        "right": MSO_SHAPE.RIGHT_ARROW,
        "left": MSO_SHAPE.LEFT_ARROW,
        "down": MSO_SHAPE.DOWN_ARROW,
        "up": MSO_SHAPE.UP_ARROW,
    }
    sh = slide.shapes.add_shape(shape_map[direction], Inches(x), Inches(y), Inches(w), Inches(h))
    sh.adjustments[0] = 0.44
    sh.adjustments[1] = 0.42
    ang = 0 if direction in ("right", "left") else 90
    if direction == "left":
        stops = [(0, C_BLUE_PRI), (55, C_BLUE_MID), (100, C_BLUE_LIGHT)]
    elif direction == "down":
        stops = [(0, C_BLUE_LIGHT), (50, C_BLUE_MID), (100, C_BLUE_PRI)]
    else:
        stops = [(0, C_BLUE_LIGHT), (45, C_BLUE_MID), (100, C_BLUE_PRI)]
    apply_linear_gradient(sh, stops, angle_deg=ang)
    sh.line.color.rgb = C_BLUE_DEEP
    sh.line.width = Pt(0.95)
    apply_soft_shadow(sh, blur_pt=6.0, dist_pt=1.8, alpha_pct=14)
    return sh


def add_rich_paragraphs(slide, x, y, w, h, paragraphs_runs, align=PP_ALIGN.CENTER,
                        v_anchor=MSO_ANCHOR.MIDDLE, word_wrap=True, line_spacing=1.05):
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = tb.text_frame
    tf.word_wrap = word_wrap
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
    tf.vertical_anchor = v_anchor
    for p_idx, runs in enumerate(paragraphs_runs):
        p = tf.paragraphs[0] if p_idx == 0 else tf.add_paragraph()
        p.alignment = align
        p.line_spacing = line_spacing
        for spec in runs:
            r = p.add_run()
            r.text = spec["text"]
            r.font.name = spec.get("font", "Times New Roman")
            sz = spec.get("size", 17.0)
            r.font.size = Pt(sz)
            r.font.bold = spec.get("bold", False)
            r.font.italic = spec.get("italic", False)
            r.font.color.rgb = spec.get("color", C_SLATE)
            if spec.get("sub"):
                r._r.get_or_add_rPr().set("baseline", "-25000")
                r.font.size = Pt(max(12.0, sz * 0.74))
            elif spec.get("sup"):
                r._r.get_or_add_rPr().set("baseline", "30000")
                r.font.size = Pt(max(12.0, sz * 0.74))
    return tb


def add_label(slide, x, y, w, h, text, size=17.5, bold=False, italic=False, color=C_SLATE,
              align=PP_ALIGN.CENTER, v_anchor=MSO_ANCHOR.MIDDLE, word_wrap=True):
    lines = text.split("\n")
    paras = [[{"text": ln, "size": size, "bold": bold, "italic": italic, "color": color}] for ln in lines]
    return add_rich_paragraphs(slide, x, y, w, h, paras, align=align, v_anchor=v_anchor, word_wrap=word_wrap)


def draw_checkmark(slide, cx, cy, size=0.17, color=C_BLUE_PRI, lw=2.4):
    pts = [
        (cx - 0.45 * size, cy + 0.05 * size),
        (cx - 0.12 * size, cy + 0.38 * size),
        (cx + 0.52 * size, cy - 0.34 * size),
    ]
    add_polyline(slide, pts, color=color, lw=lw, close=False)


def draw_mini_matrix(slide, x, y, rows, cols, cell, gap, grid_colors,
                     border_rgb=C_WHITE, lw=0.6, frame_rgb=C_BORDER_BLUE, frame_lw=0.9, shadow=False):
    mat_w = cols * cell + (cols - 1) * gap
    mat_h = rows * cell + (rows - 1) * gap
    if frame_rgb is not None:
        pad = 0.024
        add_round_rect(slide, x - pad, y - pad, mat_w + 2 * pad, mat_h + 2 * pad,
                       fill_rgb=C_WHITE, line_rgb=frame_rgb, lw=frame_lw, radius=0.05,
                       shadow=shadow, blur_pt=5.0, dist_pt=1.5, alpha_pct=10)
    for r in range(rows):
        for c in range(cols):
            cx = x + c * (cell + gap)
            cy = y + r * (cell + gap)
            add_rect(slide, cx, cy, cell, cell, fill_rgb=grid_colors[r][c], line_rgb=border_rgb, lw=lw)


def draw_padlock(slide, cx, cy, s=0.22, color=C_ROSE_PRI):
    # Clean U-shackle seamlessly anchored into lock body
    ang = np.linspace(0, math.pi, 20)
    sh_pts = [(cx - 0.32 * s, cy + 0.02 * s)]
    for a in reversed(ang):
        sh_pts.append((cx + 0.32 * s * math.cos(a), cy - 0.36 * s - 0.32 * s * math.sin(a)))
    sh_pts.append((cx + 0.32 * s, cy + 0.02 * s))
    add_polyline(slide, sh_pts, color=color, lw=2.5, close=False)
    body = add_round_rect(slide, cx - 0.52 * s, cy - 0.04 * s, 1.04 * s, 0.80 * s,
                          fill_rgb=color, line_rgb=C_ROSE_PRI, lw=0.75, radius=0.22)
    apply_linear_gradient(body, [(0, C_ROSE_PRI), (100, RGBColor(0xA6, 0x39, 0x62))], angle_deg=90)
    add_oval(slide, cx, cy + 0.28 * s, 0.11 * s, fill_rgb=C_WHITE, line_rgb=None)
    add_rect(slide, cx - 0.045 * s, cy + 0.32 * s, 0.09 * s, 0.22 * s, fill_rgb=C_WHITE, line_rgb=None)


# ---------------------------------------------------------------------------
# TOP ROW COMPONENTS
# ---------------------------------------------------------------------------
def draw_top_left_telemetry(slide):
    for idx, (dx, dy) in enumerate(((0.20, -0.18), (0.10, -0.09))):
        tint = C_SURFACE_2 if idx == 0 else C_SURFACE
        add_round_rect(slide, 0.16 + dx, 0.52 + dy, 2.80, 2.72,
                       fill_rgb=tint, line_rgb=C_BORDER, lw=0.85, radius=0.07,
                       shadow=True, blur_pt=7.0, dist_pt=2.0, alpha_pct=9)

    fx, fy, fw, fh = 0.16, 0.52, 2.80, 2.72
    card = add_round_rect(slide, fx, fy, fw, fh, fill_rgb=C_WHITE, line_rgb=C_BORDER_BLUE, lw=1.0,
                          radius=0.07, shadow=True, blur_pt=10.0, dist_pt=2.5, alpha_pct=13)
    apply_linear_gradient(card, [(0, C_WHITE), (82, C_WHITE), (100, C_BLUE_WHISPER)], angle_deg=90)

    add_label(slide, fx + 0.06, fy + 0.08, fw - 0.12, 0.42, "Causal Telemetry",
              size=21.5, bold=True, color=C_SLATE)

    mx, my, cell, gap = fx + 0.36, fy + 0.58, 0.30, 0.026
    blue_shades = [
        [C_BLUE_PRI, C_BLUE_MID, C_BLUE_LIGHT, C_BLUE_MID, C_BLUE_DEEP],
        [C_BLUE_MID, C_BLUE_LIGHT, C_BLUE_PRI, C_BLUE_PALE, C_BLUE_MID],
        [C_ROSE_SOFT, C_ROSE_PRI, C_ROSE_PRI, C_ROSE_SOFT, C_ROSE_PRI],
        [C_BLUE_LIGHT, C_BLUE_PALE, C_BLUE_MID, C_BLUE_PRI, C_BLUE_LIGHT],
        [C_BLUE_DEEP, C_BLUE_MID, C_BLUE_LIGHT, C_BLUE_MID, C_BLUE_PRI],
    ]
    mat_w = 5 * cell + 4 * gap
    draw_mini_matrix(slide, mx, my, 5, 5, cell, gap, blue_shades,
                     border_rgb=C_WHITE, lw=0.65, frame_rgb=C_BORDER_BLUE, frame_lw=0.9, shadow=False)

    # Crisp dashed highlight around compromised row on top of clean tensor grid
    r2_y = my + 2 * (cell + gap) - 0.026
    add_round_rect(slide, mx - 0.032, r2_y, mat_w + 0.064, cell + 0.052,
                   fill_rgb=None, line_rgb=C_ROSE_PRI, lw=1.35, radius=0.14, dash="dash")

    # Single clean delta on compromised row
    add_label(slide, mx + mat_w + 0.10, r2_y - 0.04, 0.44, 0.40, "δ",
              size=21.0, bold=True, italic=True, color=C_ROSE_PRI, align=PP_ALIGN.LEFT)

    # Clean short English label under grid
    add_label(slide, fx + 0.08, fy + fh - 0.46, fw - 0.16, 0.38, "Masked Input",
              size=18.5, bold=True, color=C_SLATE)

    # --- Top-Left -> Top-Center Transition: Mini SSM glyph + Block Arrow ---
    gx, gy, gw, gh = 3.22, 0.50, 1.16, 1.16
    g_card = add_round_rect(slide, gx, gy, gw, gh, fill_rgb=C_WHITE, line_rgb=C_BORDER_BLUE, lw=0.95,
                            radius=0.10, shadow=True, blur_pt=7.0, dist_pt=2.0, alpha_pct=11)
    apply_linear_gradient(g_card, [(0, C_WHITE), (100, C_BLUE_WHISPER)], angle_deg=90)
    bar_cols = [C_BLUE_DEEP, C_BLUE_PRI, C_BLUE_MID, C_BLUE_LIGHT]
    for idx, col in enumerate(bar_cols):
        bh = 0.22 + 0.08 * idx
        add_round_rect(slide, gx + 0.21 + idx * 0.18, gy + 0.54 - bh, 0.125, bh,
                       fill_rgb=col, line_rgb=C_WHITE, lw=0.5, radius=0.15)
    add_bezier_curve(slide, (gx + 0.24, gy + 0.65), (gx + 0.46, gy + 0.77), (gx + 0.72, gy + 0.77),
                     (gx + 0.92, gy + 0.63), color=C_BLUE_PRI, lw=1.55, arrow=True, arrow_sz="sm")
    add_label(slide, gx + 0.02, gy + 0.80, gw - 0.04, 0.32, "4-Tap Conv", size=15.0, bold=True, color=C_SLATE)

    add_block_arrow(slide, 3.31, 1.80, 0.98, 0.38, direction="right")
    add_rich_paragraphs(
        slide, 2.98, 2.26, 1.64, 0.76,
        [
            [{"text": "Selective SSM", "size": 19.0, "bold": True, "color": C_BLUE_DEEP}],
            [{"text": "O(1) Step", "size": 16.5, "bold": True, "color": C_MUTED}],
        ],
        align=PP_ALIGN.CENTER, word_wrap=False, line_spacing=1.08
    )


def draw_top_center_bipartite(slide):
    px, py, pw, ph = 4.64, 0.64, 4.74, 2.82
    add_label(slide, px - 0.10, 0.12, pw + 0.20, 0.48, "Zero-Diagonal Peer Coupling",
              size=24.0, bold=True, color=C_BLUE_DEEP)
    card = add_round_rect(slide, px, py, pw, ph, fill_rgb=C_WHITE, line_rgb=C_BORDER_BLUE, lw=1.0,
                          radius=0.06, shadow=True, blur_pt=10.0, dist_pt=2.5, alpha_pct=13)
    apply_linear_gradient(card, [(0, C_WHITE), (85, C_WHITE), (100, C_BLUE_WHISPER)], angle_deg=90)

    node_ys = [py + 0.35 + i * 0.53 for i in range(5)]
    node_cols = [C_BLUE_DEEP, C_BLUE_PRI, C_ROSE_PRI, C_BLUE_MID, C_BLUE_LIGHT]
    lx = px + 0.50
    rx = px + pw - 0.50
    r_node = 0.145

    sub_ys = [py + 0.60, py + 1.41, py + 2.22]
    sub_x = px + pw * 0.50
    sub_rx, sub_ry = 0.48, 0.29
    sub_styles = [
        (C_BLUE_WHISPER, C_BLUE_MID, "𝒮₁"),
        (C_ROSE_PALE, C_ROSE_PRI, "𝒮₂"),
        (C_BLUE_WHISPER, C_BLUE_MID, "𝒮₃"),
    ]

    faint_pairs = [(0, 1), (1, 0), (1, 2), (3, 1), (4, 1)]
    for ni, si in faint_pairs:
        add_line(slide, lx + r_node, node_ys[ni], sub_x - sub_rx, sub_ys[si],
                 color=C_BORDER, lw=0.9, dash="dash")
        add_line(slide, sub_x + sub_rx, sub_ys[si], rx - r_node, node_ys[ni],
                 color=C_BORDER, lw=0.9, dash="dash")

    active_left = [
        (0, 0, C_BLUE_PRI, None),
        (1, 0, C_BLUE_PRI, None),
        (2, 1, C_ROSE_PRI, "dash"),
        (3, 2, C_BLUE_MID, None),
        (4, 2, C_BLUE_MID, None),
    ]
    for ni, si, col, dsh in active_left:
        add_line(slide, lx + r_node + 0.01, node_ys[ni], sub_x - sub_rx - 0.03, sub_ys[si],
                 color=col, lw=1.7, arrow=True, dash=dsh, arrow_sz="sm")

    active_right = [
        (0, 0, C_BLUE_PRI, None),
        (0, 1, C_BLUE_PRI, None),
        (1, 2, C_ROSE_PRI, "dash"),
        (2, 3, C_BLUE_MID, None),
        (2, 4, C_BLUE_MID, None),
    ]
    for si, ni, col, dsh in active_right:
        add_line(slide, sub_x + sub_rx + 0.01, sub_ys[si], rx - r_node - 0.03, node_ys[ni],
                 color=col, lw=1.7, arrow=True, dash=dsh, arrow_sz="sm")

    for idx, (fill_c, edge_c, lbl) in enumerate(sub_styles):
        sy = sub_ys[idx]
        add_oval(slide, sub_x, sy, sub_rx, sub_ry, fill_rgb=fill_c, line_rgb=edge_c,
                 lw=1.35, dash="dash", shadow=True)
        add_label(slide, sub_x - 0.30, sy - 0.20, 0.60, 0.40, lbl, size=18.5, bold=True, color=C_SLATE)

    for idx in range(5):
        col = node_cols[idx]
        add_oval(slide, lx, node_ys[idx], r_node, fill_rgb=col, line_rgb=C_WHITE, lw=1.2, shadow=True)
        add_oval(slide, lx, node_ys[idx], r_node + 0.02, fill_rgb=None, line_rgb=col, lw=0.75)
        add_oval(slide, rx, node_ys[idx], r_node, fill_rgb=col, line_rgb=C_WHITE, lw=1.2, shadow=True)
        add_oval(slide, rx, node_ys[idx], r_node + 0.02, fill_rgb=None, line_rgb=col, lw=0.75)

    add_label(slide, lx - 0.42, node_ys[2] - 0.18, 0.28, 0.36, "c", size=18.5, bold=True, italic=True, color=C_ROSE_PRI)
    return [((rx + r_node + 0.02), y) for y in node_ys]


def draw_top_right_matrix(slide, right_node_pts):
    div_x = 10.16
    add_line(slide, div_x, 0.34, div_x, 3.66, color=C_BORDER, lw=1.25, dash="dash")

    mx, my, cell, gap = 10.92, 0.64, 0.44, 0.028
    mat_w = 5 * cell + 4 * gap

    for idx, (nx, ny) in enumerate(right_node_pts):
        row_y = my + idx * (cell + gap) + cell * 0.5
        col = C_ROSE_PRI if idx == 2 else C_BLUE_MID
        dsh = "dash" if idx == 2 else None
        add_bezier_curve(slide, (nx, ny), (nx + 0.68, ny), (mx - 0.68, row_y), (mx - 0.05, row_y),
                         color=col, lw=1.55, arrow=True, dash=dsh, arrow_sz="sm")

    col_cols = [C_BLUE_DEEP, C_BLUE_PRI, C_ROSE_PRI, C_BLUE_MID, C_BLUE_LIGHT]
    for c in range(5):
        cx = mx + c * (cell + gap) + cell * 0.5
        add_oval(slide, cx, my - 0.24, 0.115, fill_rgb=col_cols[c], line_rgb=C_WHITE, lw=1.0, shadow=True)
        add_oval(slide, cx, my - 0.24, 0.132, fill_rgb=None, line_rgb=col_cols[c], lw=0.7)

    atk_col = 2
    heat_grid = [
        [None, C_BLUE_MID, C_ROSE_PALE, C_BLUE_PALE, C_BLUE_PRI],
        [C_BLUE_PRI, None, C_ROSE_SOFT, C_BLUE_DEEP, C_BLUE_LIGHT],
        [C_BLUE_LIGHT, C_BLUE_DEEP, None, C_BLUE_PRI, C_BLUE_MID],
        [C_BLUE_MID, C_BLUE_PRI, C_ROSE_PALE, None, C_BLUE_DEEP],
        [C_BLUE_PALE, C_BLUE_LIGHT, C_ROSE_SOFT, C_BLUE_PRI, None],
    ]
    # Soft outer frame under matrix
    add_round_rect(slide, mx - 0.04, my - 0.04, mat_w + 0.08, mat_w + 0.08,
                   fill_rgb=C_WHITE, line_rgb=C_BORDER_BLUE, lw=0.95, radius=0.04,
                   shadow=True, blur_pt=8.0, dist_pt=2.0, alpha_pct=11)

    for r in range(5):
        for c in range(5):
            cx = mx + c * (cell + gap)
            cy = my + r * (cell + gap)
            if r == c:
                add_rect(slide, cx, cy, cell, cell, fill_rgb=C_SURFACE, line_rgb=C_BORDER, lw=0.8)
                pad_x = 0.095
                add_line(slide, cx + pad_x, cy + pad_x, cx + cell - pad_x, cy + cell - pad_x, color=C_MUTED, lw=1.25)
                add_line(slide, cx + pad_x, cy + cell - pad_x, cx + cell - pad_x, cy + pad_x, color=C_MUTED, lw=1.25)
            elif c == atk_col:
                add_rect(slide, cx, cy, cell, cell, fill_rgb=heat_grid[r][c], line_rgb=C_WHITE, lw=0.75)
            else:
                add_rect(slide, cx, cy, cell, cell, fill_rgb=heat_grid[r][c], line_rgb=C_WHITE, lw=0.75)

    # Dashed rose column frame cleanly layered around masked column
    c2_x = mx + atk_col * (cell + gap) - 0.030
    add_round_rect(slide, c2_x, my - 0.030, cell + 0.060, mat_w + 0.060,
                   fill_rgb=None, line_rgb=C_ROSE_PRI, lw=1.45, radius=0.08, dash="dash")

    # Seamless single-shape gradient Colorbar + Big High / Low labels
    cb_x, cb_y, cb_w, cb_h = mx + mat_w + 0.24, my, 0.26, mat_w
    cb = add_round_rect(slide, cb_x, cb_y, cb_w, cb_h, fill_rgb=C_BLUE_MID, line_rgb=C_BORDER_BLUE,
                        lw=0.95, radius=0.18, shadow=True, blur_pt=5.0, dist_pt=1.5, alpha_pct=10)
    apply_linear_gradient(cb, [(0, C_BLUE_DEEP), (50, C_BLUE_MID), (100, C_BLUE_WHISPER)], angle_deg=90)

    add_label(slide, cb_x + cb_w + 0.10, cb_y - 0.06, 0.90, 0.36, "High", size=18.0, bold=True, color=C_BLUE_DEEP, align=PP_ALIGN.LEFT)
    add_label(slide, cb_x + cb_w + 0.10, cb_y + cb_h - 0.30, 0.90, 0.36, "Low", size=18.0, bold=True, color=C_MUTED, align=PP_ALIGN.LEFT)

    # ONE clean caption pill underneath Peer Matrix
    pill_x, pill_y, pill_w, pill_h = 10.42, 3.30, 4.94, 0.46
    pill = add_round_rect(slide, pill_x, pill_y, pill_w, pill_h, fill_rgb=C_WHITE, line_rgb=C_BORDER_BLUE, lw=0.95,
                          radius=0.35, shadow=True, blur_pt=7.0, dist_pt=1.8, alpha_pct=12)
    apply_linear_gradient(pill, [(0, C_WHITE), (100, C_BLUE_WHISPER)], angle_deg=90)
    add_label(slide, pill_x + 0.06, pill_y, pill_w - 0.12, pill_h,
              "Zero-Diagonal Peer Matrix (Masked Column)", size=17.0, bold=True, color=C_SLATE, word_wrap=False)

    # Clean curved pointer from masked column to caption pill with breathing room
    col_mid_x = mx + atk_col * (cell + gap) + cell * 0.5
    add_bezier_curve(
        slide,
        (col_mid_x, my + mat_w + 0.05),
        (col_mid_x, pill_y - 0.14),
        (pill_x + 2.15, pill_y - 0.15),
        (pill_x + 2.30, pill_y - 0.04),
        color=C_ROSE_PRI, lw=1.45, arrow=True, dash="dash", arrow_sz="sm"
    )


# ---------------------------------------------------------------------------
# BOTTOM ROW COMPONENTS
# ---------------------------------------------------------------------------
def draw_bottom_right_dashed_container(slide):
    cx, cy, cw, ch = 7.20, 4.74, 8.64, 3.92
    box = add_round_rect(slide, cx, cy, cw, ch, fill_rgb=C_WHITE, line_rgb=C_BORDER_BLUE, lw=1.35,
                         radius=0.055, dash="dash", shadow=True, blur_pt=9.0, dist_pt=2.0, alpha_pct=10)
    apply_linear_gradient(box, [(0, C_WHITE), (86, C_WHITE), (100, C_SURFACE)], angle_deg=90)

    # Dual-accent headers (single-line, 21.5 pt Bold)
    add_label(slide, cx + 0.10, cy + 0.12, 4.92, 0.44, "Byzantine-Robust Episodic Memory",
              size=21.5, bold=True, color=C_BLUE_DEEP, align=PP_ALIGN.CENTER, word_wrap=False)
    add_label(slide, cx + 5.06, cy + 0.12, 3.48, 0.44, "Redescending Consensus",
              size=21.5, bold=True, color=C_ROSE_PRI, align=PP_ALIGN.CENTER, word_wrap=False)

    # --- Left: Query + Smooth Connector + Past-Only Bank (M=256) + Poisoned ---
    qx, qy, qcell, qgap = cx + 0.22, cy + 1.24, 0.22, 0.022
    q_grid = [
        [C_BLUE_DEEP, C_BLUE_MID, C_BLUE_PRI, C_BLUE_LIGHT],
        [C_BLUE_MID, C_BLUE_PALE, C_BLUE_DEEP, C_BLUE_MID],
        [C_BLUE_PRI, C_BLUE_LIGHT, C_BLUE_MID, C_BLUE_DEEP],
        [C_BLUE_LIGHT, C_BLUE_PRI, C_BLUE_PALE, C_BLUE_MID],
    ]
    draw_mini_matrix(slide, qx, qy, 4, 4, qcell, qgap, q_grid,
                     border_rgb=C_WHITE, lw=0.6, frame_rgb=C_BORDER_BLUE, frame_lw=0.9, shadow=True)
    add_label(slide, qx - 0.12, cy + 3.24, 1.20, 0.40, "Query", size=18.0, bold=True, color=C_SLATE)

    # Clean vertical fork connector (replaces clunky built-in LEFT_BRACE)
    fx_l, fx_m, fx_r = cx + 1.22, cx + 1.32, cx + 1.44
    fy_top, fy_mid, fy_bot = cy + 1.06, cy + 1.72, cy + 2.66
    add_polyline(slide, [(fx_r, fy_top), (fx_m, fy_top), (fx_m, fy_bot), (fx_r, fy_bot)],
                 color=C_MUTED, lw=1.35, close=False)
    add_line(slide, fx_l, fy_mid, fx_m, fy_mid, color=C_MUTED, lw=1.35)

    bx, by_top = cx + 1.54, cy + 0.66
    bcell, bgap = 0.160, 0.018
    for idx_b, off in enumerate(((0.16, 0.14), (0.08, 0.07), (0.00, 0.00))):
        is_front = (idx_b == 2)
        draw_mini_matrix(slide, bx + off[0], by_top + off[1], 4, 4, bcell, bgap, q_grid,
                         border_rgb=C_WHITE, lw=0.5,
                         frame_rgb=C_BLUE_MID if is_front else C_BORDER, frame_lw=0.85, shadow=is_front)
    add_label(slide, bx - 0.24, by_top + 0.86, 1.48, 0.48, "Past-Only Bank\n(M = 256)",
              size=14.5, bold=True, color=C_BLUE_DEEP, word_wrap=False)

    py_pois = cy + 2.34
    pois_grid = [
        [C_ROSE_PRI, C_ROSE_SOFT, C_ROSE_PRI, C_ROSE_PALE],
        [C_ROSE_SOFT, C_ROSE_PRI, C_ROSE_PALE, C_ROSE_PRI],
        [C_ROSE_PRI, C_ROSE_PALE, C_ROSE_PRI, C_ROSE_SOFT],
        [C_ROSE_PALE, C_ROSE_PRI, C_ROSE_SOFT, C_ROSE_PRI],
    ]
    draw_mini_matrix(slide, bx + 0.08, py_pois, 4, 4, bcell, bgap, pois_grid,
                     border_rgb=C_WHITE, lw=0.5, frame_rgb=C_ROSE_PRI, frame_lw=0.95, shadow=True)
    add_label(slide, bx - 0.12, cy + 3.24, 1.24, 0.40, "Poisoned", size=17.5, bold=True, color=C_ROSE_PRI)

    add_line(slide, bx + 1.22, cy + 1.90, bx + 1.60, cy + 1.90, color=C_SLATE, lw=1.65, arrow=True, arrow_sz="sm")

    # 4 vertical donor vectors
    dx0 = cx + 3.20
    dy0 = cy + 0.88
    vw, vh, vgap = 0.185, 0.20, 0.018
    donor_cols = [
        [C_BLUE_DEEP, C_BLUE_PRI, C_BLUE_MID, C_BLUE_LIGHT, C_BLUE_PALE, C_BLUE_PRI, C_BLUE_MID, C_BLUE_DEEP],
        [C_BLUE_PRI, C_BLUE_MID, C_BLUE_DEEP, C_BLUE_LIGHT, C_BLUE_PRI, C_BLUE_PALE, C_BLUE_DEEP, C_BLUE_MID],
        [C_BLUE_MID, C_BLUE_LIGHT, C_BLUE_PRI, C_BLUE_DEEP, C_BLUE_MID, C_BLUE_PRI, C_BLUE_PALE, C_BLUE_LIGHT],
        [C_ROSE_PRI, C_ROSE_SOFT, C_ROSE_PRI, C_ROSE_PALE, C_ROSE_PRI, C_ROSE_SOFT, C_ROSE_PRI, C_ROSE_PALE],
    ]
    vec_h = 8 * vh + 7 * vgap
    for d_idx, col_segs in enumerate(donor_cols):
        vx = dx0 + d_idx * 0.26
        is_pois = (d_idx == 3)
        add_round_rect(slide, vx - 0.018, dy0 - 0.018, vw + 0.036, vec_h + 0.036,
                       fill_rgb=C_WHITE, line_rgb=C_ROSE_PRI if is_pois else C_BORDER_BLUE,
                       lw=0.85, radius=0.06, shadow=True, blur_pt=4.0, dist_pt=1.2, alpha_pct=8)
        for r_idx, seg_c in enumerate(col_segs):
            add_rect(slide, vx, dy0 + r_idx * (vh + vgap), vw, vh, fill_rgb=seg_c,
                     line_rgb=C_WHITE, lw=0.55)
        if is_pois:
            col_mid_x = vx + vw * 0.5
            col_mid_y = dy0 + 4 * (vh + vgap) - vgap * 0.5
            add_oval(slide, col_mid_x, col_mid_y, 0.135, fill_rgb=C_WHITE, line_rgb=C_ROSE_PRI, lw=1.4, shadow=True)
            add_polyline(slide, [(col_mid_x - 0.052, col_mid_y - 0.052), (col_mid_x + 0.052, col_mid_y + 0.052)],
                         color=C_ROSE_PRI, lw=2.0)
            add_polyline(slide, [(col_mid_x - 0.052, col_mid_y + 0.052), (col_mid_x + 0.052, col_mid_y - 0.052)],
                         color=C_ROSE_PRI, lw=2.0)

    add_label(slide, dx0 - 0.24, cy + 3.24, 1.46, 0.40, "β-Trimmed", size=17.5, bold=True, color=C_SLATE)

    # --- Middle-Right: Weight Vector -> Huber-Hampel -> Consensus Output ---
    add_line(slide, dx0 + 1.08, cy + 1.90, dx0 + 1.96, cy + 1.90, color=C_SLATE, lw=1.65, arrow=True, arrow_sz="sm")

    wx = cx + 5.26
    wy = cy + 0.88
    add_round_rect(slide, wx - 0.018, wy - 0.018, 0.25 + 0.036, vec_h + 0.036,
                   fill_rgb=C_WHITE, line_rgb=C_BORDER_BLUE, lw=0.85, radius=0.06,
                   shadow=True, blur_pt=4.0, dist_pt=1.2, alpha_pct=8)
    w_segs = [C_BLUE_DEEP, C_BLUE_PRI, C_BLUE_MID, C_BLUE_PRI, C_ROSE_PALE, C_BLUE_MID, C_BLUE_LIGHT, C_BLUE_DEEP]
    for r_idx, seg_c in enumerate(w_segs):
        is_zero = (r_idx == 4)
        add_rect(slide, wx, wy + r_idx * (vh + vgap), 0.25, vh, fill_rgb=seg_c,
                 line_rgb=C_ROSE_PRI if is_zero else C_WHITE, lw=0.9 if is_zero else 0.55)
        if is_zero:
            add_label(slide, wx, wy + r_idx * (vh + vgap), 0.25, vh, "0", size=14.5, bold=True, color=C_ROSE_PRI)

    # Subtle framing card behind Huber-Hampel + 3 filter grids
    hh_card = add_round_rect(slide, cx + 5.44, cy + 0.66, 1.72, 1.14, fill_rgb=C_SURFACE, line_rgb=C_BORDER_BLUE,
                             lw=0.85, radius=0.10, shadow=True, blur_pt=5.0, dist_pt=1.5, alpha_pct=9)
    apply_linear_gradient(hh_card, [(0, C_WHITE), (100, C_BLUE_WHISPER)], angle_deg=90)

    bub_x, bub_y, bub_w, bub_h = cx + 5.50, cy + 0.74, 1.60, 0.42
    bub = add_round_rect(slide, bub_x, bub_y, bub_w, bub_h, fill_rgb=C_WHITE, line_rgb=C_BLUE_MID,
                         lw=0.95, radius=0.32, shadow=True, blur_pt=5.0, dist_pt=1.2, alpha_pct=10)
    apply_linear_gradient(bub, [(0, C_WHITE), (100, C_BLUE_WHISPER)], angle_deg=90)
    add_label(slide, bub_x + 0.02, bub_y, bub_w - 0.04, bub_h, "Huber–Hampel",
              size=15.5, bold=True, color=C_BLUE_DEEP, word_wrap=False)

    for f_idx in range(3):
        fx_m = cx + 5.63 + f_idx * 0.46
        fy_m = cy + 1.29
        f_grid = [
            [C_BLUE_PRI, C_BLUE_LIGHT, C_BLUE_MID],
            [C_BLUE_MID, C_BLUE_DEEP, C_BLUE_PALE],
            [C_BLUE_PALE, C_BLUE_MID, C_BLUE_PRI],
        ]
        draw_mini_matrix(slide, fx_m, fy_m, 3, 3, 0.11, 0.014, f_grid,
                         border_rgb=C_WHITE, lw=0.45, frame_rgb=C_BORDER_BLUE, frame_lw=0.6)

    add_line(slide, wx + 0.30, cy + 1.94, cx + 7.18, cy + 1.94, color=C_SLATE, lw=1.65, arrow=True, arrow_sz="sm")

    ox, oy, ocell, ogap = cx + 7.26, cy + 1.24, 0.275, 0.024
    draw_mini_matrix(slide, ox, oy, 4, 4, ocell, ogap, q_grid,
                     border_rgb=C_WHITE, lw=0.65, frame_rgb=C_BLUE_DEEP, frame_lw=1.0, shadow=True)
    add_label(slide, ox - 0.18, cy + 3.24, 1.54, 0.40, "Consensus", size=18.0, bold=True, color=C_BLUE_DEEP)

    return {"bank_top_x": bx + 0.45, "bank_top_y": cy}


def draw_bottom_center_gate(slide):
    gx, gy, gw, gh = 3.16, 4.74, 3.52, 3.92
    card = add_round_rect(slide, gx, gy, gw, gh, fill_rgb=C_WHITE, line_rgb=C_BORDER_BLUE, lw=1.0,
                          radius=0.06, shadow=True, blur_pt=10.0, dist_pt=2.5, alpha_pct=13)
    apply_linear_gradient(card, [(0, C_WHITE), (86, C_WHITE), (100, C_BLUE_WHISPER)], angle_deg=90)
    add_label(slide, gx + 0.08, gy + 0.08, gw - 0.16, 0.44, "Online Conformal Gate",
              size=22.5, bold=True, color=C_BLUE_DEEP)

    # 1. Dual-Evidence Scorer (clean Score vs Threshold bar, balanced vertical breathing room)
    sx, sy, sw, sh = gx + 0.14, gy + 0.54, gw - 0.28, 1.00
    sc = add_round_rect(slide, sx, sy, sw, sh, fill_rgb=C_BLUE_WHISPER, line_rgb=C_BLUE_LIGHT, lw=0.95,
                        radius=0.09, shadow=True, blur_pt=5.0, dist_pt=1.5, alpha_pct=8)
    apply_linear_gradient(sc, [(0, C_WHITE), (100, C_BLUE_WHISPER)], angle_deg=90)
    add_label(slide, sx + 0.06, sy + 0.05, sw - 0.12, 0.30, "Dual-Evidence Scorer",
              size=17.5, bold=True, color=C_SLATE)

    bar_x, bar_y, bar_w, bar_h = sx + 0.18, sy + 0.38, sw - 0.36, 0.25
    add_round_rect(slide, bar_x, bar_y, bar_w, bar_h, fill_rgb=C_WHITE, line_rgb=C_BORDER, lw=0.8, radius=0.40)
    sfill = add_round_rect(slide, bar_x + 0.02, bar_y + 0.02, bar_w * 0.56, bar_h - 0.04,
                           fill_rgb=C_BLUE_PRI, line_rgb=None, radius=0.40)
    apply_linear_gradient(sfill, [(0, C_BLUE_MID), (100, C_BLUE_DEEP)], angle_deg=0)
    add_label(slide, bar_x + 0.02, bar_y, bar_w * 0.56, bar_h, "Score", size=15.0, bold=True, color=C_WHITE)

    lam_x = bar_x + bar_w * 0.70
    add_line(slide, lam_x, bar_y - 0.03, lam_x, bar_y + bar_h + 0.03, color=C_ROSE_PRI, lw=2.2)
    add_label(slide, lam_x - 0.62, bar_y + bar_h + 0.03, 1.24, 0.26, "Threshold",
              size=14.5, bold=True, color=C_ROSE_PRI)

    # 2. Anchor Freeze badge (clean padlock + text)
    fx, fy, fw, fh = gx + 0.14, sy + sh + 0.10, gw - 0.28, 0.52
    af = add_round_rect(slide, fx, fy, fw, fh, fill_rgb=C_ROSE_PALE, line_rgb=C_ROSE_PRI, lw=1.05,
                        radius=0.16, shadow=True, blur_pt=5.0, dist_pt=1.5, alpha_pct=8)
    apply_linear_gradient(af, [(0, C_WHITE), (100, C_ROSE_PALE)], angle_deg=90)
    draw_padlock(slide, fx + 0.52, fy + 0.28, s=0.21, color=C_ROSE_PRI)
    add_label(slide, fx + 0.84, fy + 0.04, fw - 0.96, fh - 0.08, "Anchor Freeze",
              size=18.5, bold=True, color=C_ROSE_PRI, align=PP_ALIGN.LEFT)

    # 3. ONE clean 3-Gate Safe Admission panel
    g3x, g3y, g3w, g3h = gx + 0.14, fy + fh + 0.10, gw - 0.28, gy + gh - (fy + fh + 0.22)
    g3 = add_round_rect(slide, g3x, g3y, g3w, g3h, fill_rgb=C_WHITE, line_rgb=C_BLUE_MID, lw=1.0,
                        radius=0.09, shadow=True, blur_pt=5.0, dist_pt=1.5, alpha_pct=8)
    apply_linear_gradient(g3, [(0, C_WHITE), (100, C_SURFACE)], angle_deg=90)
    add_label(slide, g3x + 0.06, g3y + 0.06, g3w - 0.12, 0.34, "3-Gate Safe Admission",
              size=18.0, bold=True, color=C_BLUE_DEEP)

    gate_items = ["Nominal Gate", "Physical Consistency", "Low Drift"]
    for idx, item in enumerate(gate_items):
        ry = g3y + 0.44 + idx * 0.35
        draw_checkmark(slide, g3x + 0.32, ry + 0.15, size=0.17, color=C_BLUE_PRI, lw=2.4)
        add_label(slide, g3x + 0.54, ry, g3w - 0.62, 0.32, item,
                  size=17.0, bold=True, color=C_SLATE, align=PP_ALIGN.LEFT)

    return {"top_x": gx + gw * 0.72, "top_y": gy}


def draw_bottom_left_sanitized(slide):
    sx, sy, sw, sh = 0.22, 4.74, 2.26, 3.28
    card = add_round_rect(slide, sx, sy, sw, sh, fill_rgb=C_WHITE, line_rgb=C_BORDER_BLUE, lw=1.0,
                          radius=0.07, shadow=True, blur_pt=10.0, dist_pt=2.5, alpha_pct=13)
    apply_linear_gradient(card, [(0, C_WHITE), (86, C_WHITE), (100, C_BLUE_WHISPER)], angle_deg=90)

    entries = [
        ("Ch. 1", C_BLUE_DEEP, False, "KEEP"),
        ("Ch. 2", C_BLUE_PRI, False, "KEEP"),
        ("Ch. c", C_ROSE_PRI, True, "EDIT"),
        ("dots", None, False, None),
        ("Ch. C", C_BLUE_LIGHT, False, "KEEP"),
    ]
    ys = [sy + 0.44 + i * 0.59 for i in range(5)]
    for idx, (ch_lbl, col, is_edit, tag) in enumerate(entries):
        cy = ys[idx]
        if ch_lbl == "dots":
            add_label(slide, sx + 0.16, cy - 0.20, 0.44, 0.40, "⋮", size=22.0, bold=True, color=C_MUTED)
            continue
        nx = sx + 0.34
        if is_edit:
            add_oval(slide, nx, cy, 0.175, fill_rgb=C_ROSE_PRI, line_rgb=C_WHITE, lw=1.0, shadow=True)
            add_oval(slide, nx, cy, 0.095, fill_rgb=C_BLUE_PRI, line_rgb=C_WHITE, lw=0.8)
        else:
            add_oval(slide, nx, cy, 0.150, fill_rgb=col, line_rgb=C_WHITE, lw=1.0, shadow=True)
            add_oval(slide, nx, cy, 0.168, fill_rgb=None, line_rgb=col, lw=0.7)

        add_label(slide, nx + 0.24, cy - 0.18, 0.70, 0.36, ch_lbl,
                  size=17.5, bold=True, color=C_SLATE, align=PP_ALIGN.LEFT)
        badge_bg = C_ROSE_PALE if is_edit else C_BLUE_WHISPER
        badge_fg = C_ROSE_PRI if is_edit else C_BLUE_PRI
        add_round_rect(slide, sx + 1.32, cy - 0.18, 0.80, 0.36, fill_rgb=badge_bg, line_rgb=badge_fg,
                       lw=0.85, radius=0.35, shadow=True, blur_pt=3.5, dist_pt=1.0, alpha_pct=8)
        add_label(slide, sx + 1.32, cy - 0.18, 0.80, 0.36, tag, size=15.5, bold=True, color=badge_fg)

    add_label(slide, sx - 0.12, sy + sh + 0.10, sw + 0.24, 0.44, "Sanitized Stream",
              size=22.5, bold=True, color=C_SLATE)
    return {"top_x": sx + sw * 0.56, "top_y": sy}


# ---------------------------------------------------------------------------
# Main Build & Export
# ---------------------------------------------------------------------------
def build_pptx():
    prs = Presentation()
    prs.slide_width = Inches(16.0)
    prs.slide_height = Inches(9.2)
    slide = prs.slides.add_slide(prs.slide_layouts[6])

    bg = slide.background
    bg.fill.solid()
    bg.fill.fore_color.rgb = C_WHITE

    # --- TOP ROW (L -> R) ---
    draw_top_left_telemetry(slide)
    right_node_pts = draw_top_center_bipartite(slide)
    draw_top_right_matrix(slide, right_node_pts)

    # --- VERTICAL TRANSITION (Past-Only Retrieval downward block arrow) ---
    add_block_arrow(slide, 9.96, 3.82, 0.40, 0.76, direction="down")
    add_label(slide, 10.46, 3.98, 2.70, 0.44, "Past-Only Retrieval",
              size=19.0, bold=True, color=C_BLUE_DEEP, align=PP_ALIGN.LEFT)

    # --- BOTTOM ROW (R -> L) ---
    mem_pts = draw_bottom_right_dashed_container(slide)
    gate_pts = draw_bottom_center_gate(slide)
    san_pts = draw_bottom_left_sanitized(slide)

    add_block_arrow(slide, 6.72, 6.54, 0.44, 0.36, direction="left")
    add_block_arrow(slide, 2.52, 6.54, 0.58, 0.36, direction="left")
    add_label(slide, 2.40, 5.86, 0.82, 0.58, "KEEP\n/ EDIT", size=15.5, bold=True, color=C_BLUE_DEEP)

    # --- ZERO-CROSSING DASHED FEEDBACK LOOPS ---
    # 1. Safe Admission: centered cleanly on horizontal bridge between Gate and Bank
    fb_y = 4.24
    add_polyline(
        slide,
        [(gate_pts["top_x"], gate_pts["top_y"]),
         (gate_pts["top_x"], fb_y),
         (mem_pts["bank_top_x"], fb_y),
         (mem_pts["bank_top_x"], mem_pts["bank_top_y"])],
        color=C_BLUE_PRI, lw=1.80, dash="dash", arrow_end=True, arrow_sz="med"
    )
    sa_w, sa_h = 2.48, 0.44
    sa_x = 0.5 * (gate_pts["top_x"] + mem_pts["bank_top_x"]) - 0.5 * sa_w
    sa_pill = add_round_rect(slide, sa_x, fb_y - 0.5 * sa_h, sa_w, sa_h,
                             fill_rgb=C_WHITE, line_rgb=C_BLUE_MID, lw=1.0, radius=0.40,
                             shadow=True, blur_pt=7.0, dist_pt=1.8, alpha_pct=12)
    apply_linear_gradient(sa_pill, [(0, C_WHITE), (100, C_BLUE_WHISPER)], angle_deg=90)
    add_label(slide, sa_x, fb_y - 0.5 * sa_h, sa_w, sa_h, "Safe Admission",
              size=18.5, bold=True, color=C_BLUE_DEEP)

    # 2. Anchor Mask: centered cleanly on vertical bridge between Sanitized Stream and Telemetry
    am_x = san_pts["top_x"]
    am_y = 0.5 * (3.24 + san_pts["top_y"])
    add_line(slide, am_x, san_pts["top_y"], am_x, 3.28, color=C_ROSE_PRI, lw=1.80, arrow=True, dash="dash", arrow_sz="med")
    am_w, am_h = 2.24, 0.44
    am_pill = add_round_rect(slide, am_x - 0.5 * am_w, am_y - 0.5 * am_h, am_w, am_h,
                             fill_rgb=C_WHITE, line_rgb=C_ROSE_PRI, lw=1.0, radius=0.40,
                             shadow=True, blur_pt=7.0, dist_pt=1.8, alpha_pct=12)
    apply_linear_gradient(am_pill, [(0, C_WHITE), (100, C_ROSE_PALE)], angle_deg=90)
    add_label(slide, am_x - 0.5 * am_w, am_y - 0.5 * am_h, am_w, am_h, "Anchor Mask",
              size=18.5, bold=True, color=C_ROSE_PRI)

    prs.save(PPTX_PATH)
    print(f"Saved editable PPTX: {PPTX_PATH}")

    # Export via Windows PowerPoint COM to vector PDF, crop tightly with PyMuPDF
    import win32com.client
    import fitz

    ppt = win32com.client.Dispatch("PowerPoint.Application")
    deck = ppt.Presentations.Open(PPTX_PATH, WithWindow=False)
    deck.SaveAs(PDF_RAW, 32)
    deck.Close()
    ppt.Quit()

    doc = fitz.open(PDF_RAW)
    page = doc[0]
    bbox = fitz.Rect()
    for b in page.get_text("blocks"):
        bbox |= fitz.Rect(b[:4])
    for d in page.get_drawings():
        bbox |= d["rect"]
    pad = 8.0
    crop_rect = fitz.Rect(
        max(0, bbox.x0 - pad),
        max(0, bbox.y0 - pad),
        min(page.rect.width, bbox.x1 + pad),
        min(page.rect.height, bbox.y1 + pad),
    )
    page.set_cropbox(crop_rect)
    doc.save(PDF_OUT)
    doc.close()

    doc_out = fitz.open(PDF_OUT)
    doc_out[0].get_pixmap(dpi=300).save(PNG_OUT)
    doc_out.close()

    shutil.copy2(PDF_OUT, os.path.join(MAN_DIR, "fig1_architecture.pdf"))
    if os.path.exists(PDF_RAW):
        os.remove(PDF_RAW)
    print(f"Exported cropped vector PDF: {PDF_OUT}")
    print(f"Rendered 300-DPI PNG preview: {PNG_OUT}")


if __name__ == "__main__":
    build_pptx()
