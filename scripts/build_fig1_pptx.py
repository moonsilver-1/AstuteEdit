"""Build an ultra-clean, minimalist flat-pastel academic architecture diagram for AstuteEdit
in natively editable PowerPoint (.pptx) using Times New Roman typography.

Design principles (classic NeurIPS/IEEE flat-pastel vector schematic):
- Pure solid #FFFFFF background with generous whitespace
- Pure flat pastel fills + crisp 1.5 pt charcoal outlines (ZERO shadows, ZERO gradients, ZERO decorative icons)
- Minimal text, zero formula clutter (only a single clean "+" merge circle)
- Clean OOXML line ordering for razor-sharp dashed lines and clean circuit-style bridge gaps
- Exports via Windows PowerPoint COM to tightly cropped vector PDF + 300-DPI PNG preview
"""

import os
import shutil
from pathlib import Path

import numpy as np
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_CONNECTOR, MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.oxml import parse_xml
from pptx.oxml.ns import nsdecls
from pptx.util import Inches, Pt

REPO_ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = str(REPO_ROOT / "figures")
MAN_DIR = str(REPO_ROOT / "manuscript")
PPTX_PATH = os.path.join(OUT_DIR, "fig1_architecture_editable.pptx")
PDF_RAW = os.path.join(OUT_DIR, "fig1_architecture_raw.pdf")
PDF_OUT = os.path.join(OUT_DIR, "fig1_architecture.pdf")
PNG_OUT = os.path.join(OUT_DIR, "fig1_architecture.png")

# Restrained flat-pastel academic palette (zero shadows, zero gradients)
C_WHITE = RGBColor(0xFF, 0xFF, 0xFF)
C_INK = RGBColor(0x1A, 0x1A, 0x1A)
C_MUTED = RGBColor(0x47, 0x55, 0x69)
C_GROUP = RGBColor(0xF5, 0xF6, 0xF8)

C_BLUE = RGBColor(0xD8, 0xEC, 0xFA)      # Zero-Diagonal Peer Estimator
C_PEACH = RGBColor(0xFC, 0xE5, 0xCD)     # Masked Selective SSM
C_LAVENDER = RGBColor(0xE8, 0xE2, 0xF5)  # Read-Only Bank
C_ROSE = RGBColor(0xFA, 0xDC, 0xE0)      # Trimmed Consensus
C_YELLOW = RGBColor(0xF7, 0xF6, 0xD4)    # Three-View Scorer
C_GREEN = RGBColor(0xD8, 0xEE, 0xD9)     # Conformal Gate & Selective Repair
C_FEEDBACK = RGBColor(0xB8, 0x3B, 0x5E)  # Dashed Causal Rollback accent


def _force_flat_no_shadow(shape):
    """Strip ALL theme/default shadows in DrawingML so shapes render 100% pure flat."""
    shape.shadow.inherit = False
    el = shape._element
    # Zero out theme effectRef (default PowerPoint shapes use idx="2" which adds a drop shadow!)
    for style in el:
        if style.tag.endswith("style"):
            for ref in style:
                if ref.tag.endswith("effectRef"):
                    ref.set("idx", "0")
    spPr = el.spPr
    for child in list(spPr):
        if child.tag.endswith("effectLst"):
            spPr.remove(child)
    spPr.append(parse_xml(f'<a:effectLst {nsdecls("a")}/>'))


def _style_line(line, color=C_INK, lw=1.65, dash=None, arrow_tail=False, arrow_head=False):
    """Apply OOXML <a:ln> children in strict schema order so dashes and arrowheads always render."""
    line.color.rgb = color
    line.width = Pt(lw)
    ln = line._get_or_add_ln()
    ln.set("cap", "rnd")
    # Remove any previous dash / join / arrow tags to re-insert in canonical OOXML order
    for child in list(ln):
        if child.tag.endswith(("prstDash", "custDash", "round", "miter", "bevel", "headEnd", "tailEnd")):
            ln.remove(child)
    if dash:
        ln.append(parse_xml(f'<a:prstDash {nsdecls("a")} val="{dash}"/>'))
    ln.append(parse_xml(f'<a:round {nsdecls("a")}/>'))
    if arrow_head:
        ln.append(parse_xml(f'<a:headEnd {nsdecls("a")} type="triangle" w="med" len="med"/>'))
    if arrow_tail:
        ln.append(parse_xml(f'<a:tailEnd {nsdecls("a")} type="triangle" w="med" len="med"/>'))


def add_box(slide, x, y, w, h, fill, text=None, size=18.0, bold=False,
            line_rgb=C_INK, lw=1.55, radius=0.14, text_rgb=C_INK):
    sh = slide.shapes.add_shape(
        MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h)
    )
    sh.adjustments[0] = radius
    sh.fill.solid()
    sh.fill.fore_color.rgb = fill
    sh.line.color.rgb = line_rgb
    sh.line.width = Pt(lw)
    _force_flat_no_shadow(sh)

    if text:
        tf = sh.text_frame
        tf.word_wrap = True
        tf.margin_left = Inches(0.08)
        tf.margin_right = Inches(0.08)
        tf.margin_top = Inches(0.04)
        tf.margin_bottom = Inches(0.04)
        tf.vertical_anchor = MSO_ANCHOR.MIDDLE
        for idx, line_str in enumerate(text.split("\n")):
            p = tf.paragraphs[0] if idx == 0 else tf.add_paragraph()
            p.alignment = PP_ALIGN.CENTER
            p.line_spacing = 1.08
            r = p.add_run()
            r.text = line_str
            r.font.name = "Times New Roman"
            r.font.size = Pt(size)
            r.font.bold = bold
            r.font.color.rgb = text_rgb
    return sh


def add_text(slide, x, y, w, h, text, size=17.0, bold=False, italic=False,
             color=C_INK, align=PP_ALIGN.CENTER, v_anchor=MSO_ANCHOR.MIDDLE):
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
    tf.vertical_anchor = v_anchor
    for idx, line_str in enumerate(text.split("\n")):
        p = tf.paragraphs[0] if idx == 0 else tf.add_paragraph()
        p.alignment = align
        p.line_spacing = 1.05
        r = p.add_run()
        r.text = line_str
        r.font.name = "Times New Roman"
        r.font.size = Pt(size)
        r.font.bold = bold
        r.font.italic = italic
        r.font.color.rgb = color
    return tb


def add_circle_node(slide, cx, cy, r, symbol="+", size=22.0, fill=C_WHITE,
                    line_rgb=C_INK, lw=1.6):
    sh = slide.shapes.add_shape(
        MSO_SHAPE.OVAL, Inches(cx - r), Inches(cy - r), Inches(2 * r), Inches(2 * r)
    )
    sh.fill.solid()
    sh.fill.fore_color.rgb = fill
    sh.line.color.rgb = line_rgb
    sh.line.width = Pt(lw)
    _force_flat_no_shadow(sh)
    if symbol:
        tf = sh.text_frame
        tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
        tf.vertical_anchor = MSO_ANCHOR.MIDDLE
        p = tf.paragraphs[0]
        p.alignment = PP_ALIGN.CENTER
        run = p.add_run()
        run.text = symbol
        run.font.name = "Times New Roman"
        run.font.size = Pt(size)
        run.font.bold = True
        run.font.color.rgb = C_INK
    return sh


def add_dot(slide, cx, cy, r=0.045, color=C_INK):
    sh = slide.shapes.add_shape(
        MSO_SHAPE.OVAL, Inches(cx - r), Inches(cy - r), Inches(2 * r), Inches(2 * r)
    )
    sh.fill.solid()
    sh.fill.fore_color.rgb = color
    sh.line.fill.background()
    _force_flat_no_shadow(sh)
    return sh


def add_bridge_gap(slide, cx, cy, w=0.14, h=0.14, fill=C_WHITE):
    """Tiny clean white break behind an overpass wire (classic IEEE schematic bridge)."""
    sh = slide.shapes.add_shape(
        MSO_SHAPE.RECTANGLE, Inches(cx - w / 2), Inches(cy - h / 2), Inches(w), Inches(h)
    )
    sh.fill.solid()
    sh.fill.fore_color.rgb = fill
    sh.line.fill.background()
    _force_flat_no_shadow(sh)
    return sh


def add_arrow(slide, x1, y1, x2, y2, color=C_INK, lw=1.65, arrow=True, dash=None):
    c = slide.shapes.add_connector(
        MSO_CONNECTOR.STRAIGHT, Inches(x1), Inches(y1), Inches(x2), Inches(y2)
    )
    _style_line(c.line, color=color, lw=lw, dash=dash, arrow_tail=arrow)
    _force_flat_no_shadow(c)
    return c


def add_rounded_path(slide, pts, corner_r=0.14, color=C_INK, lw=1.65,
                     arrow_end=True, dash=None):
    """Build a crisp orthogonal polyline with quarter-circle rounded corners."""
    dense = [pts[0]]
    for i in range(1, len(pts) - 1):
        p_prev = np.array(pts[i - 1], dtype=float)
        p_curr = np.array(pts[i], dtype=float)
        p_next = np.array(pts[i + 1], dtype=float)
        v1 = p_prev - p_curr
        v2 = p_next - p_curr
        l1 = np.linalg.norm(v1)
        l2 = np.linalg.norm(v2)
        r = min(corner_r, 0.45 * l1, 0.45 * l2)
        if r < 1e-4:
            dense.append(tuple(p_curr))
            continue
        a = p_curr + (v1 / l1) * r
        b = p_curr + (v2 / l2) * r
        for t in np.linspace(0.0, 1.0, 9):
            q = ((1 - t) ** 2) * a + 2 * (1 - t) * t * p_curr + (t ** 2) * b
            dense.append((float(q[0]), float(q[1])))
    dense.append(pts[-1])

    fb = slide.shapes.build_freeform(Inches(dense[0][0]), Inches(dense[0][1]))
    fb.add_line_segments([(Inches(px), Inches(py)) for px, py in dense[1:]], close=False)
    sh = fb.convert_to_shape()
    sh.fill.background()
    _style_line(sh.line, color=color, lw=lw, dash=dash, arrow_tail=arrow_end)
    _force_flat_no_shadow(sh)
    return sh


def build_pptx():
    prs = Presentation()
    prs.slide_width = Inches(14.4)
    prs.slide_height = Inches(6.3)
    slide = prs.slides.add_slide(prs.slide_layouts[6])

    bg = slide.background
    bg.fill.solid()
    bg.fill.fore_color.rgb = C_WHITE

    # -----------------------------------------------------------------------
    # 1. GROUPING CONTAINERS (Pure flat pale gray, crisp 1.5 pt charcoal border)
    # -----------------------------------------------------------------------
    # Group 1: Spatial-Temporal Core (Left-Top)
    add_box(slide, 2.35, 1.06, 3.75, 2.74, fill=C_GROUP, lw=1.45, radius=0.09)
    # Group 2: Episodic Memory Consensus (Left-Bottom)
    add_box(slide, 2.35, 4.34, 4.30, 1.18, fill=C_GROUP, lw=1.45, radius=0.14)
    # Group 3: Conformal Gating (Center-Right Top)
    add_box(slide, 7.25, 1.20, 2.55, 2.40, fill=C_GROUP, lw=1.45, radius=0.10)

    # -----------------------------------------------------------------------
    # 2. CORE COMPUTATIONAL BLOCKS (Pure flat pastels, Times New Roman)
    # -----------------------------------------------------------------------
    # Group 1 blocks
    add_box(slide, 2.58, 1.28, 2.36, 0.88, fill=C_PEACH,
            text="Masked Selective\nSSM", size=18.0, radius=0.16)
    add_box(slide, 2.58, 2.66, 2.36, 0.88, fill=C_BLUE,
            text="Zero-Diagonal\nPeer Estimator", size=18.0, radius=0.16)

    # Group 2 blocks
    add_box(slide, 2.55, 4.54, 1.75, 0.78, fill=C_LAVENDER,
            text="Read-Only\nBank", size=17.5, radius=0.16)
    add_box(slide, 4.65, 4.54, 1.80, 0.78, fill=C_ROSE,
            text="Trimmed\nConsensus", size=17.5, radius=0.16)

    # Group 3 blocks
    add_box(slide, 7.45, 2.64, 2.15, 0.76, fill=C_YELLOW,
            text="Three-View\nScorer", size=17.5, radius=0.16)
    add_box(slide, 7.45, 1.44, 2.15, 0.76, fill=C_GREEN,
            text="Damped\nConformal Gate", size=17.5, radius=0.16)

    # Merge circle (Average)
    mx, my, mr = 8.52, 4.93, 0.23
    add_circle_node(slide, mx, my, mr, symbol="+", size=22.0, fill=C_WHITE, lw=1.6)
    add_text(slide, mx - 0.52, my + 0.28, 1.04, 0.30, "Average", size=15.0, color=C_MUTED)

    # Final Selective Repair block
    add_box(slide, 10.55, 2.60, 1.95, 0.96, fill=C_GREEN,
            text="Selective\nRepair", size=18.5, radius=0.16)

    # Plain endpoint labels (no boxes)
    add_text(slide, 0.12, 2.64, 1.38, 0.90, "Observed\nPacket", size=19.0)
    add_text(slide, 12.88, 2.64, 1.38, 0.90, "Repaired\nPacket", size=19.0)

    # -----------------------------------------------------------------------
    # 3. CLEAN ORTHOGONAL DATAFLOW ARROWS (only 2 clean bridged crossings total)
    # -----------------------------------------------------------------------
    # Input split at (1.76, 3.10) -- ZERO downward path from Observed Packet
    in_x, in_y = 1.76, 3.10
    add_arrow(slide, 1.48, in_y, in_x, in_y, arrow=False)
    add_dot(slide, in_x, in_y)

    # (a) Top bypass highway: Keep Healthy -> Selective Repair top
    add_rounded_path(
        slide,
        [(in_x, in_y), (in_x, 0.42), (11.52, 0.42), (11.52, 2.57)],
        corner_r=0.18, arrow_end=True
    )
    add_text(slide, 5.45, 0.08, 2.20, 0.30, "Keep Healthy", size=16.5, color=C_INK)

    # (b) Input -> Zero-Diagonal Peer Estimator
    add_arrow(slide, in_x, in_y, 2.55, in_y, arrow=True)

    # (c) Input -> Masked Selective SSM
    add_rounded_path(
        slide,
        [(in_x, in_y), (in_x, 1.72), (2.55, 1.72)],
        corner_r=0.14, arrow_end=True
    )

    # (d) Inside Group 1: Forecast (down) & Peer Fill (up)
    add_arrow(slide, 3.38, 2.16, 3.38, 2.63, arrow=True)
    add_arrow(slide, 4.12, 2.66, 4.12, 2.19, arrow=True)
    add_text(slide, 2.40, 2.25, 0.90, 0.30, "Forecast", size=14.0, color=C_MUTED, align=PP_ALIGN.RIGHT)
    add_text(slide, 4.20, 2.25, 0.88, 0.30, "Peer Fill", size=14.0, color=C_MUTED, align=PP_ALIGN.LEFT)

    # (e) Cached previous-state self-loop at lower-right of SSM + Query tap to Read-Only Bank
    #     Underpass 1 (drawn before Spatial View 2): Cached SSM state -> Read-Only Bank top
    add_rounded_path(
        slide,
        [(4.94, 1.74), (5.40, 1.74), (5.40, 2.04), (4.97, 2.04)],
        corner_r=0.09, arrow_end=True
    )
    add_text(slide, 5.46, 1.73, 0.58, 0.30, "Cached", size=13.0, color=C_MUTED, align=PP_ALIGN.LEFT)

    # Query branches directly off the Cached previous-state return line (strictly causal)
    add_dot(slide, 5.24, 2.04)
    add_rounded_path(
        slide,
        [(5.24, 2.04), (5.24, 3.99), (3.425, 3.99), (3.425, 4.51)],
        corner_r=0.13, arrow_end=True
    )
    add_text(slide, 3.92, 4.01, 0.84, 0.28, "Query", size=15.0, color=C_MUTED, align=PP_ALIGN.CENTER)

    # Clean Group-1-colored bridge gap where Spatial View 2 passes cleanly over Query
    add_bridge_gap(slide, 5.24, 3.02, w=0.14, h=0.14, fill=C_GROUP)

    # (f) Read-Only Bank -> Trimmed Consensus
    add_arrow(slide, 4.30, 4.93, 4.62, 4.93, arrow=True)

    # (g) Underpass 2 (drawn first): Peer Estimate -> Merge (+)
    add_rounded_path(
        slide,
        [(6.28, 3.02), (6.28, 4.06), (8.52, 4.06), (8.52, my - mr - 0.03)],
        corner_r=0.14, arrow_end=True
    )
    add_dot(slide, 6.28, 3.02)

    # Clean white bridge gap where Consensus -> Scorer passes cleanly over Peer -> Merge
    add_bridge_gap(slide, 6.94, 4.06, w=0.14, h=0.14, fill=C_WHITE)

    # (h) Three views converging cleanly into Three-View Scorer
    #   View 1 (Temporal from SSM upper-right -> top-left of Scorer, cleanly above Cached loop)
    add_rounded_path(
        slide,
        [(4.94, 1.44), (6.58, 1.44), (6.58, 2.84), (7.42, 2.84)],
        corner_r=0.14, arrow_end=True
    )
    #   View 2 (Spatial from Peer right edge -> middle-left of Scorer)
    add_arrow(slide, 4.94, 3.02, 7.42, 3.02, arrow=True)
    #   View 3 (Episodic from Trimmed Consensus -> Merge & up into bottom-left of Scorer)
    add_arrow(slide, 6.45, 4.93, mx - mr - 0.03, 4.93, arrow=True)
    add_dot(slide, 6.94, 4.93)
    add_rounded_path(
        slide,
        [(6.94, 4.93), (6.94, 3.22), (7.42, 3.22)],
        corner_r=0.12, arrow_end=True
    )

    # (i) Merge circle (+) -> Selective Repair bottom (Replace Flagged)
    add_rounded_path(
        slide,
        [(mx + mr, my), (11.52, my), (11.52, 3.59)],
        corner_r=0.18, arrow_end=True
    )
    add_text(slide, 9.75, 5.02, 1.72, 0.30, "Replace Flagged", size=15.5, color=C_INK)

    # (j) Three-View Scorer -> Damped Conformal Gate
    add_arrow(slide, 8.52, 2.64, 8.52, 2.23, arrow=True)

    # (k) Damped Conformal Gate -> Selective Repair (Edit Mask)
    add_rounded_path(
        slide,
        [(9.60, 1.82), (10.16, 1.82), (10.16, 3.08), (10.52, 3.08)],
        corner_r=0.14, arrow_end=True
    )
    add_text(slide, 9.95, 1.46, 1.16, 0.30, "Edit Mask", size=15.5, color=C_INK)

    # (l) Selective Repair -> Repaired Packet
    add_arrow(slide, 12.50, 3.08, 12.86, 3.08, arrow=True)

    # (m) Crisp DASHED feedback arrow: Causal Rollback (Gate -> Masked SSM top)
    add_rounded_path(
        slide,
        [(8.52, 1.44), (8.52, 0.88), (3.76, 0.88), (3.76, 1.25)],
        corner_r=0.14, color=C_FEEDBACK, lw=1.70, arrow_end=True, dash="dash"
    )
    add_text(slide, 5.45, 0.56, 2.20, 0.28, "Causal Rollback", size=15.5,
             italic=True, color=C_FEEDBACK)

    prs.save(PPTX_PATH)
    print(f"Saved editable PPTX: {PPTX_PATH}")

    # Export via Windows PowerPoint COM to vector PDF, crop tightly with PyMuPDF
    import fitz
    import win32com.client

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
    pad = 10.0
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
