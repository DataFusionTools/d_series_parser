"""Build local_data/presentation/SchemaGAN_soil_layers_method.pptx: the method first, the history in the appendix.

STATUS: METHOD (presentation). Needs python-pptx and the figures made by run_method.py, presentation/method_figures.py
and the history scripts.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # method modules + config

from PIL import Image
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import PP_ALIGN
from pptx.util import Emu, Inches, Pt

from config import HISTORY, METHOD_OUT, PRESENTATION

M, FIG = METHOD_OUT, PRESENTATION / "figures"
H1 = HISTORY / "step1_segmentation_alternatives"
H2 = HISTORY / "step2_ground_surface_alternatives"
H3 = HISTORY / "step3_simplification_alternatives"
OUT = PRESENTATION / "SchemaGAN_soil_layers_method.pptx"
NAVY, GREY, ACCENT = RGBColor(0x1F, 0x3A, 0x5F), RGBColor(0x55, 0x55, 0x55), RGBColor(0xC0, 0x50, 0x20)
HIST_BAR, HIST_BAND = RGBColor(0x6E, 0x6E, 0x6E), RGBColor(0xE4, 0xE4, 0xE4)
CLASS_ROWS = [("6", "Sand, incl. gravelly sand", "Ic < 2.05", "F2D16B"),
              ("5", "Sand mixtures", "2.05 – 2.60", "E8A65D"),
              ("4", "Silt mixtures", "2.60 – 2.95", "9CC97A"),
              ("3a", "Silty clay to clay", "2.95 – 3.30", "5FA8D3"),
              ("3b", "Potential organic clay", "3.30 – 3.60", "3D5A99"),
              ("2", "Potential organic soils / peat", "Ic ≥ 3.60", "5B3A29")]

prs = Presentation()
prs.slide_width, prs.slide_height = Inches(13.333), Inches(7.5)
BLANK = prs.slide_layouts[6]


def text(slide, x, y, w, h, lines, size=16, color=GREY, bold_first=False):
    """lines: list of str or (str, level). '!' at the start = header line without bullet."""
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = tb.text_frame
    tf.word_wrap = True
    for k, ln in enumerate(lines):
        s, lvl = (ln, 0) if isinstance(ln, str) else ln
        p = tf.paragraphs[0] if k == 0 else tf.add_paragraph()
        bullet = "• " if lvl == 0 else "– "
        if s.startswith("!"):
            s, bullet = s[1:], ""
        r = p.add_run()
        r.text = ("    " * lvl) + bullet + s
        r.font.size = Pt(size - 2 * lvl)
        r.font.color.rgb = NAVY if bullet == "" else color
        r.font.bold = bullet == "" or (bold_first and k == 0)
        p.space_after = Pt(4)
    return tb


def slide(title, subtitle=None, history=None):
    """history = 'step N · <status>' marks an appendix slide: grey title bar + grey band with the status."""
    s = prs.slides.add_slide(BLANK)
    bar = s.shapes.add_shape(MSO_SHAPE.RECTANGLE, 0, 0, prs.slide_width, Inches(0.95))
    bar.fill.solid(); bar.fill.fore_color.rgb = HIST_BAR if history else NAVY; bar.line.fill.background()
    tf = bar.text_frame
    tf.margin_left = Inches(0.4)
    r = tf.paragraphs[0].add_run(); r.text = title
    r.font.size, r.font.bold, r.font.color.rgb = Pt(26), True, RGBColor(255, 255, 255)
    tf.paragraphs[0].alignment = PP_ALIGN.LEFT
    y = 0.98
    if history:
        band = s.shapes.add_shape(MSO_SHAPE.RECTANGLE, 0, Inches(0.95), prs.slide_width, Inches(0.36))
        band.fill.solid(); band.fill.fore_color.rgb = HIST_BAND; band.line.fill.background()
        btf = band.text_frame; btf.margin_left = Inches(0.4); btf.margin_top = Emu(0)
        br = btf.paragraphs[0].add_run(); br.text = "HISTORY · " + history
        br.font.size, br.font.bold, br.font.color.rgb = Pt(12), True, ACCENT
        y = 1.3
    if subtitle:
        text(s, 0.4, y, 12.5, 0.4, ["!" + subtitle], size=13)
    text(s, 12.4, 7.05, 0.8, 0.35, ["!" + str(len(prs.slides))], size=10)
    return s


def divider(title, lines):
    s = prs.slides.add_slide(BLANK)
    bg = s.shapes.add_shape(MSO_SHAPE.RECTANGLE, 0, 0, prs.slide_width, prs.slide_height)
    bg.fill.solid(); bg.fill.fore_color.rgb = HIST_BAR; bg.line.fill.background()
    tb = text(s, 0.8, 2.0, 11.5, 1.2, ["!" + title], size=36)
    tb.text_frame.paragraphs[0].runs[0].font.color.rgb = RGBColor(255, 255, 255)
    tb = text(s, 0.8, 3.3, 11.5, 3.5, ["!" + ln for ln in lines], size=18)
    for p in tb.text_frame.paragraphs:
        p.runs[0].font.color.rgb = RGBColor(0xF0, 0xF0, 0xF0); p.runs[0].font.bold = False
    return s


def picture(s, path, x, y, w, h):
    """Insert image fitted inside the box (keeps aspect), centred."""
    iw, ih = Image.open(path).size
    scale = min(w / iw, h / ih)
    pw, ph = iw * scale, ih * scale
    s.shapes.add_picture(str(path), Inches(x + (w - pw) / 2), Inches(y + (h - ph) / 2), Inches(pw), Inches(ph))


def table(s, x, y, w, rows, col_w, size=12, header_fill=NAVY, fills=None, row_h=0.32):
    t = s.shapes.add_table(len(rows), len(rows[0]), Inches(x), Inches(y), Inches(w),
                           Inches(row_h * len(rows))).table
    for j, cw in enumerate(col_w):
        t.columns[j].width = Inches(cw)
    for i, row in enumerate(rows):
        for j, v in enumerate(row):
            c = t.cell(i, j)
            c.text = str(v)
            para = c.text_frame.paragraphs[0]
            para.runs[0].font.size = Pt(size)
            para.runs[0].font.bold = i == 0
            c.margin_top = c.margin_bottom = Emu(20000)
            if i == 0:
                c.fill.solid(); c.fill.fore_color.rgb = header_fill
                para.runs[0].font.color.rgb = RGBColor(255, 255, 255)
            elif fills and fills.get((i, j)):
                c.fill.solid(); c.fill.fore_color.rgb = RGBColor.from_string(fills[(i, j)])
    return t


def box(s, x, y, w, h, label, fill="DCE6F2", size=13, bold=True):
    b = s.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h))
    b.fill.solid(); b.fill.fore_color.rgb = RGBColor.from_string(fill); b.line.color.rgb = NAVY
    tf = b.text_frame; tf.word_wrap = True
    for k, ln in enumerate(label.split("\n")):
        p = tf.paragraphs[0] if k == 0 else tf.add_paragraph()
        p.alignment = PP_ALIGN.CENTER
        r = p.add_run(); r.text = ln
        r.font.size = Pt(size if k == 0 else size - 3); r.font.bold = bold and k == 0; r.font.color.rgb = NAVY
    return b


def arrow(s, x, y, w=0.35, h=0.3):
    a = s.shapes.add_shape(MSO_SHAPE.RIGHT_ARROW, Inches(x), Inches(y), Inches(w), Inches(h))
    a.fill.solid(); a.fill.fore_color.rgb = ACCENT; a.line.fill.background()


# =================================================================================== PART 1: THE METHOD
# ---------------------------------------------------------------------------------- title
s = prs.slides.add_slide(BLANK)
bg = s.shapes.add_shape(MSO_SHAPE.RECTANGLE, 0, 0, prs.slide_width, prs.slide_height)
bg.fill.solid(); bg.fill.fore_color.rgb = NAVY; bg.line.fill.background()
tb = text(s, 0.8, 2.0, 11.5, 1.8, ["!From SchemaGAN IC sections", "!to soil layers and D-Stability models"], size=36)
for p in tb.text_frame.paragraphs:
    p.runs[0].font.color.rgb = RGBColor(255, 255, 255)
tb = text(s, 0.8, 3.9, 11.5, 2.0, [
    "!The method (version 3): how it works, its settings and its results",
    "!Appendix: what else was tried and why it was not chosen",
    "!d_series_parser, branch feature/schemagan-clustering · test sections O62,7 · O63,5 · O65,7"], size=18)
for p in tb.text_frame.paragraphs:
    p.runs[0].font.color.rgb = RGBColor(0xDC, 0xE6, 0xF2); p.runs[0].font.bold = False

# ---------------------------------------------------------------------------------- problem
s = slide("The problem", "SchemaGAN gives a continuous IC image; D-Stability needs a handful of soil polygons")
picture(s, M / "cs_O65,7" / "step1_layers.png", 0.3, 1.45, 7.6, 3.0)
text(s, 8.1, 1.5, 5.0, 5.8, [
    "!Input",
    "SchemaGAN output: a 32 × 512 matrix of Robertson IC per cross-section",
    "1 pixel ≈ 0.22–0.30 m wide × 0.38 m high (section length / 512 columns; ground top to −5 m NAP / 32 rows)",
    "Pixels above the ground surface are empty",
    "!Wanted",
    "Soil layers as polygons → a D-Stability (.stix) model, automatically, for many sections",
    "!Requirements",
    "The number of layers is NOT fixed beforehand: 2 or 12 layers must work the same way",
    "Layers must look geologically plausible: not too coarse (real lenses lost), not too fine (tens of near-identical "
    "patches)",
    "Every setting has a physical meaning (IC units, pixels, metres)",
], size=15)
text(s, 0.3, 4.6, 7.6, 2.6, [
    "!Figure (O65,7): top = SchemaGAN IC input; bottom = the layers found by the method, coloured by soil class",
], size=12)

# ---------------------------------------------------------------------------------- classes
s = slide("Soil classes (Lengkeek / Robertson, as in the SchemaGAN class plot)",
          "Classes NAME the layers and will drive the soil parameters; layer BOUNDARIES come from IC differences")
rows = [("Class", "Soil behaviour", "IC range")] + [r[:3] for r in CLASS_ROWS]
table(s, 0.6, 1.6, 6.6, rows, [1.0, 3.6, 2.0], size=15, row_h=0.5,
      fills={(i + 1, 0): r[3] for i, r in enumerate(CLASS_ROWS)})
text(s, 7.6, 1.6, 5.4, 5.5, [
    "!Why not simply classify every pixel?",
    "IC values hovering around a class limit (e.g. 3.28 vs 3.33 at the 3.30 limit) create noisy, artificial "
    "lenses and stripes",
    "Two parts of one physical layer can end up in different classes",
    "!How the method uses the classes",
    "First find homogeneous regions from IC differences",
    "Each region gets the class of its MEAN IC",
    "Large regions of different classes are kept apart (soft class barrier, see step 1)",
    "Neighbouring regions of the same class become one layer",
    "Colours in all figures = these classes",
], size=15)

# ---------------------------------------------------------------------------------- overview
s = slide("The method at a glance: four steps", "python run_method.py → local_data/method/<section>/ (every step is saved)")
steps = [("1. Segmentation", "IC image → layers\n(smoothed region merging,\nsoft class barrier)"),
         ("2. Polygons + surface", "layers → polygons in metres,\ntop cut to the AHN\nground line"),
         ("3. Simplification", "remove the pixel staircase\nbetween layers (0.6 m)"),
         ("4. D-Stability", "hole-free, noded layers\n→ .stix → Bishop → FoS")]
for k, (a, b) in enumerate(steps):
    box(s, 0.4 + k * 3.25, 1.55, 2.8, 1.45, f"{a}\n{b}", size=15)
    if k < len(steps) - 1:
        arrow(s, 0.4 + k * 3.25 + 2.84, 2.1)
picture(s, M / "cs_O62,7" / "step2_polygons.png", 0.3, 3.25, 6.3, 1.9)
picture(s, M / "cs_O62,7" / "step3_simplified.png", 6.7, 3.25, 6.3, 1.9)
text(s, 0.3, 5.25, 12.7, 2.0, [
    "Left: after step 2 (pixel staircase between layers, AHN ground line on top). Right: after step 3 (what goes to "
    "D-Stability). All geometry in real coordinates: m along the section, m NAP",
    "Modules: segmentation.py (1) · ground_surface.py (2) · run_method.py (3, and runs everything) · "
    "dstability_export.py (4)",
    "Output per step: figures (.png), layer statistics (.csv), geometry (.geojson), models (.stix), report.txt",
], size=14)

# ---------------------------------------------------------------------------------- step 1 steps
s = slide("Step 1 · Segmentation, stage by stage", "O62,7 · the five stages a–e of the figure")
picture(s, FIG / "segmentation_steps_cs_O62,7.png", 0.15, 1.35, 7.4, 6.05)
text(s, 7.65, 1.35, 5.5, 6.0, [
    "!a) Input: IC per pixel",
    "!b) Pixel classes",
    "Only to define the classes, never used as geometry (noisy)",
    "!c) Smoothing along the layers",
    "Gaussian 3 px horizontal × 0.5 px vertical (≈ 0.9 × 0.19 m). Only steers WHERE boundaries go; classes and "
    "statistics always use the raw IC. Removes vertical striping",
    "!d) Region merging",
    "Start: every pixel is a region. Repeatedly merge the two touching regions with the closest mean IC. Stop when "
    "all touching regions differ by ≥ 0.3 IC",
    "Soft class barrier: two regions of different classes are not merged once BOTH are ≥ 150 px",
    "!e) Clean-up",
    "Regions < 120 px join the neighbour with the closest mean IC; touching regions of the same class are joined",
    "Each layer gets the class of its mean raw IC → 9 layers here",
], size=12)

# ---------------------------------------------------------------------------------- step 1 why
s = slide("Step 1 · Why region merging with a soft class barrier?",
          "Zoom on the dike of O62,7: a 3a body (light blue) inside 3b organic clay (dark blue)")
picture(s, FIG / "soft_barrier_lens_cs_O62,7.png", 0.2, 1.4, 12.9, 3.6)
text(s, 0.3, 5.05, 6.4, 2.3, [
    "!Region merging (stop at 0.3 IC difference)",
    "Example, one row: IC 2.00 2.05 2.10 3.30 3.40 → 2.00 + 2.05 + 2.10 and 3.30 + 3.40 → 2.05 vs 3.35 differ "
    "1.30 ≥ 0.3 → stop: 2 layers",
    "The number of layers follows from the data; 0.3 IC means the same on every section and resolution",
], size=13)
text(s, 6.8, 5.05, 6.3, 2.3, [
    "!The soft class barrier",
    "Without it, a body within 0.3 IC of its surroundings disappears even when it is another soil class (middle)",
    "A HARD barrier keeps it but creates 15–27 blocky layers (appendix)",
    "Soft: only large regions (≥ 150 px ≈ 12–17 m²) keep their class; small patches may still merge across a limit",
], size=13)

# ---------------------------------------------------------------------------------- step 2
s = slide("Step 2 · Polygons in real coordinates, top = AHN ground line",
          "Same AHN profile and same pixel mapping that vow_schGAN uses to make the SchemaGAN mask")
picture(s, M / "cs_O62,7" / "step3_surface_zoom.png", 0.2, 1.4, 7.4, 5.9)
text(s, 7.8, 1.4, 5.3, 5.9, [
    "!How it works",
    "1. Read the section frame (*_schemagan_frame.json): column width, row height, top level → every pixel in m and m NAP",
    "2. Read the AHN profile (gaps filled linearly, as in vow_schGAN)",
    "3. Check: frame + profile rebuild the SchemaGAN mask exactly (0 pixels differ in all three sections)",
    "4. Thin the AHN line to 5 cm detail (Douglas–Peucker): 30–50 points per section",
    "5. Extend the top soil pixel of every column up to the AHN line and cut everything above it. The difference is "
    "always < half a row (0.19 m) and goes to the layer directly underneath",
    "!Why",
    "The pixel top of the ground is a staircase with 90° steps; the AHN line is the real surface",
], size=13)
text(s, 0.3, 6.95, 7.4, 0.4, ["!O62,7 crest, true scale: pixels → cut to AHN (step 2) → simplified (step 3)"], size=11)

# ---------------------------------------------------------------------------------- step 3
s = slide("Step 3 · Simplification of the boundaries between layers",
          "shapely coverage_simplify on all layers at once, tolerance 0.6 m")
picture(s, M / "cs_O62,7" / "step2_polygons.png", 0.2, 1.45, 7.8, 2.6)
picture(s, M / "cs_O62,7" / "step3_simplified.png", 0.2, 4.15, 7.8, 2.6)
text(s, 8.2, 1.45, 4.9, 5.8, [
    "!How it works",
    "All layers are simplified together: neighbours keep exactly the same shared boundary → no gaps or overlaps",
    "Only the boundaries BETWEEN layers are simplified; the AHN surface, sides and bottom stay exact",
    "Tolerance 0.6 m ≈ two pixel widths: removes the staircase, keeps the shape of the layers",
    "!Effect (vertices)",
    "O62,7  7385 → 317",
    "O63,5  4833 → 195",
    "O65,7  6293 → 275",
    "No extra rounding/smoothing: it looked artificial and did not change the FoS (appendix)",
], size=13)

# ---------------------------------------------------------------------------------- step 4
s = slide("Step 4 · D-Stability model", "GEOLib (d-geolib) writes the .stix; the D-Stability Console calculates it")
picture(s, M / "cs_O65,7" / "step4_dstability_layers.png", 0.2, 1.4, 8.0, 2.6)
text(s, 0.3, 4.1, 12.8, 3.2, [
    "!What D-Stability needs that the polygons do not give for free",
    "No holes: a layer that surrounds a lens is split by a vertical cut line through the lens (only when needed)",
    "Neighbouring layers share exactly the same points along their common boundary (guaranteed by step 3)",
    "D-Stability stores a layer as an open list of points. If a shared edge is the implicit 'closing' edge of BOTH "
    "neighbours, it is ignored while slicing and a weak lens can be missed. The exporter chooses start points so this "
    "cannot happen",
    "Soil colours and textures per class are written explicitly (otherwise the calculated file shows one colour)",
], size=14)
text(s, 8.4, 1.4, 4.7, 2.6, [
    "!Model settings (provisional)",
    "One soil per layer (L<id>_<class>), parameters per class",
    "Dry: no water lines yet",
    "Bishop brute force, right-hand slope",
    "Grid 30 × 25 from the crest; 12 tangent lines",
    "Min. slip depth 1.5 m, length 5 m",
], size=13)

# ---------------------------------------------------------------------------------- results
s = slide("Results", "Three test sections; provisional soil parameters and dry model: compare, do not use for design")
picture(s, M / "cs_O65,7" / "step4_result.png", 0.2, 1.4, 8.4, 3.0)
table(s, 0.4, 4.6, 8.0, [("Section", "Layers", "Vertices", "FoS"),
                         ("O62,7", "9", "317", "3.604"),
                         ("O63,5", "10", "195", "2.394"),
                         ("O65,7", "12", "275", "1.804")],
      [2.6, 1.8, 1.8, 1.8], size=13, row_h=0.42)
text(s, 8.8, 1.4, 4.3, 5.9, [
    "!Reading the results",
    "The geometry is complete and valid: every layer, lens and the AHN surface reach D-Stability",
    "The FoS is NOT meaningful yet: soils are one provisional set per class and there is no water",
    "Layer statistics (IC mean, sd, percentiles, area) are saved per layer in layer_statistics.csv → basis for "
    "assigning parameters",
    "!Figure",
    "O65,7: critical slip circle and search grid",
], size=13)

# ---------------------------------------------------------------------------------- settings
s = slide("All settings of the method (v3)")
table(s, 0.4, 1.15, 12.5, [
    ("Step", "Setting", "Value", "In metres (O62,7 / O63,5 / O65,7)", "Why"),
    ("1", "IC difference to stop merging", "0.3 IC", "–", "well above SchemaGAN noise (sd ≈ 0.05 IC)"),
    ("1", "Smoothing (horizontal × vertical)", "3 × 0.5 px", "0.90 / 0.66 / 0.74 × 0.19 m", "removes vertical striping"),
    ("1", "Soft class barrier", "both regions ≥ 150 px", "17.2 / 12.5 / 14.0 m²", "keeps real lenses, no over-splitting"),
    ("1", "Minimum layer size", "120 px", "13.8 / 10.0 / 11.2 m²", "no slivers or tiny patches"),
    ("1", "Classes", "6 (Lengkeek / Robertson)", "–", "name + parameters per layer"),
    ("2", "Ground surface", "AHN, Douglas–Peucker", "0.05 m", "true surface, no 90° steps"),
    ("3", "Simplification tolerance", "internal boundaries only", "0.6 m", "removes staircase, keeps shapes"),
    ("4", "Slip search", "Bishop brute force", "grid 30 × 25, depth ≥ 1.5 m, length ≥ 5 m", "provisional"),
    ("4", "Soils / water", "one set per class / dry", "–", "provisional, next step"),
], [0.6, 3.1, 2.4, 3.3, 3.1], size=12, row_h=0.42)
text(s, 0.4, 5.6, 12.5, 1.6, [
    "Step-1 settings are in pixels and therefore depend on the pixel size of each section (columns: m per 1/512 of "
    "the section length). Converting them to m² is an open point",
    "All settings are constants at the top of segmentation.py, run_method.py and dstability_export.py",
], size=13)

# ---------------------------------------------------------------------------------- limits / next
s = slide("Limitations and next steps")
text(s, 0.5, 1.3, 6.1, 5.9, [
    "!Limitations of the current version",
    "Soil parameters are provisional (one set per class) and the model is dry → FoS only for comparison",
    "Step-1 sizes in pixels: the same setting means a different area on a longer section",
    "Tested on three sections only",
    "Segmentation follows SchemaGAN: errors in the SchemaGAN image become errors in the layers",
    "Without an AHN profile the surface falls back to the pixel staircase (fallback idea: ramps, appendix)",
], size=15)
text(s, 6.9, 1.3, 6.0, 5.9, [
    "!Next steps",
    "Soil parameters per layer from layer_statistics.csv",
    "Water levels from the existing D-Stability models",
    "Step-1 sizes in m² instead of pixels",
    "Extend d_series_parser's D-Stability writer (shared vertices, search settings, several soils)",
    "Move the method into a tested module and install it in the SchemaGAN project (pip install -e)",
    "Run on more sections and review the results with the team",
], size=15)

# =================================================================================== APPENDIX: HISTORY
divider("Appendix: how we got here", [
    "Everything below was tried while developing the method. Grey slides = history, not the method.",
    "Each slide says which step it belongs to and what replaced it.",
    "Files: local_data/history/<step>/… (README per folder) · scripts: experiments/schemagan_layers/history/",
])

# ---------------------------------------------------------------------------------- versions
s = slide("Versions of the method", history="overview · v1 and v2 replaced by v3 (current)")
table(s, 0.4, 1.55, 12.5, [
    ("Version", "What changed", "Why", "Layers", "Status"),
    ("v1", "Region merging, stop at 0.3 IC (old option E); 1 px = 1 m; surface from the pixel mask",
     "best of six segmentation options", "8 / 10 / 13", "replaced: loses lenses"),
    ("v2", "+ smoothing + soft class barrier + min layer 120 px (old 'B-coarse')",
     "keeps lenses with few layers", "9 / 10 / 12", "replaced: wrong scale, stair-stepped surface"),
    ("v3", "+ real pixel size from the vow_schGAN frame + AHN ground line + 0.6 m simplification of internal "
           "boundaries only", "real dimensions, natural surface", "9 / 10 / 12", "CURRENT METHOD"),
], [1.0, 5.0, 2.6, 1.4, 2.5], size=13, row_h=0.6, fills={(3, k): "FCE4D6" for k in range(5)})
text(s, 0.4, 4.4, 12.5, 2.9, [
    "!Where things are",
    "local_data/method/: current version only · local_data/history/earlier_versions/v1_…, v2_…: older versions",
    "local_data/history/step1…step4_…/: alternatives per method step, each with a README (status / what / result / "
    "decision / old name)",
    "!Old names you may still see in figures",
    "Options A–F, E2, 'B-coarse', 'Part A–D', pipeline_E / pipeline_Bcoarse: the mapping to the new names is in "
    "local_data/README.txt",
], size=14)

# ---------------------------------------------------------------------------------- original function
s = slide("Starting point: cluster_2d_surface in d_series_parser", history="before step 1 · not used")
text(s, 0.5, 1.5, 12.3, 5.5, [
    "!What it does",
    "Builds a Voronoi mesh from points, groups the cells with agglomerative clustering, outputs polygons",
    "!Why it does not fit SchemaGAN images",
    "Requires a fixed number of clusters (n_clusters) → conflicts with 'unknown number of layers'",
    "Crashes on 32-row images (the outer-boundary search finds no edges)",
    "Drops holes, so lenses inside a layer disappear",
    "A Voronoi mesh is unnecessary: SchemaGAN data is already a regular pixel grid",
    "!Decision",
    "Keep the original code untouched; build a new raster-based method on a separate branch, to be proposed upstream",
], size=17)

# ---------------------------------------------------------------------------------- segmentation options
s = slide("Six segmentation options compared",
          "O62,7 · figure titles use the old option letters (A = input, B = pixel classes)",
          history="step 1 · region merging (E) kept → extended to the method's segmentation")
picture(s, H1 / "segmentation_options" / "vote_cs_O62,7.png", 0.2, 1.7, 7.9, 5.6)
text(s, 8.2, 1.7, 4.9, 5.6, [
    "!Evaluated (none needs a number of layers)",
    "B  pixel classes: reference only, too noisy",
    "C  classify first + clean-up",
    "D  region merging, stop at 0.2 IC",
    "E  region merging, stop at 0.3 IC",
    "F  Ward clustering + distance threshold",
    "!Rejected earlier",
    "Felzenszwalb (> 100 regions), Gaussian mixture + BIC (always the maximum number of groups), the original Voronoi "
    "function",
    "!Outcome",
    "E chosen by vote → method v1. Next slides: how C, D/E and F work",
], size=13)

# ---------------------------------------------------------------------------------- C
s = slide("Option C: classify first, then clean up", history="step 1 · rejected")
picture(s, H1 / "options_explained" / "C_classify_first.png", 0.2, 1.4, 7.6, 5.9)
text(s, 7.9, 1.4, 5.2, 5.9, [
    "!How it works",
    "1. Every pixel gets the class of its own IC value",
    "2. Majority filter: each pixel takes the most common class in its 3 × 3 neighbourhood → removes speckles",
    "3. Touching pixels of the same class form one region",
    "4. Regions < 40 px join the neighbour with the most similar mean IC",
    "!Strength",
    "Most detail; very easy to explain",
    "!Weakness",
    "Boundaries follow the class limits exactly: IC 3.28 next to 3.32 becomes two layers, while 3.31 next to 3.59 "
    "stays one → artificial stripes and lenses",
    "!Polygons: 13 / 19 / 25 (O62,7 / O63,5 / O65,7)",
], size=13)

# ---------------------------------------------------------------------------------- D / E
s = slide("Options D and E: region merging, then classes",
          history="step 1 · E became method v1; the method adds smoothing + soft class barrier")
picture(s, H1 / "options_explained" / "DE_region_merging.png", 0.2, 1.4, 7.6, 5.9)
text(s, 7.9, 1.4, 5.2, 5.9, [
    "!How it works",
    "1. Every pixel is its own region",
    "2. Repeatedly merge the two TOUCHING regions with the closest mean IC",
    "3. Stop when all touching regions differ by ≥ 0.2 (D) or 0.3 IC (E)",
    "4. Regions < 40 px join their most similar neighbour",
    "5. Class of the MEAN IC; touching regions of the same class become one layer",
    "!Strengths",
    "Number of layers follows from the data; setting in IC units; deterministic; seconds per section",
    "!Weakness",
    "A body within 0.3 IC of its surroundings is merged away even if it is in another class → solved by the soft "
    "class barrier",
    "!Polygons: D 10 / 11 / 18 · E 8 / 10 / 13",
], size=12)

# ---------------------------------------------------------------------------------- F
s = slide("Option F: Ward hierarchical clustering with a threshold", history="step 1 · rejected")
picture(s, H1 / "options_explained" / "F_ward.png", 0.2, 1.4, 7.6, 4.6)
text(s, 7.9, 1.4, 5.2, 5.9, [
    "!How it works",
    "1. Every pixel is its own cluster; only touching clusters may merge",
    "2. Repeatedly merge the pair that increases the within-cluster IC variance the least",
    "3. Stop when the cheapest merge costs more than a threshold T (here 10)",
    "4. Then classes as in D/E",
    "!Why the threshold is a problem",
    "Merge cost = √n × ΔIC for two groups of n pixels",
    "T = 10: two 25 px groups merge even when 2.0 IC apart; two 1000 px groups stay apart from ≈ 0.32 IC",
    "→ T has no physical meaning and depends on region size and resolution",
    "!Result",
    "Fewest polygons (5 / 6 / 6), but real features vanish (e.g. the silt lens in O65,7)",
], size=12)

# ---------------------------------------------------------------------------------- comparison
s = slide("Segmentation options: comparison", history="step 1 · decision at the time: E → method v1")
table(s, 0.4, 1.5, 12.5, [
    ("Option", "Core idea", "Setting (unit)", "Polygons", "Main strength", "Main weakness"),
    ("C", "classify pixels, then clean up", "class table + 40 px", "13 / 19 / 25", "most detail",
     "artificial layers at class limits"),
    ("D", "region merging, then classes", "stop at 0.2 IC", "10 / 11 / 18", "physical setting",
     "more small units than needed"),
    ("E", "region merging, then classes", "stop at 0.3 IC", "8 / 10 / 13", "clean, plausible layers",
     "can lose a lens of another class"),
    ("F", "Ward clustering, then classes", "threshold T = 10 (no unit)", "5 / 6 / 6", "simplest",
     "drops real features; T depends on size"),
], [1.0, 2.9, 2.4, 1.6, 2.2, 2.4], size=13, row_h=0.5, fills={(3, k): "FCE4D6" for k in range(6)})
text(s, 0.4, 4.7, 12.5, 2.5, [
    "!What happened next",
    "E's lens weakness: first tried a hard class barrier (next slide), then the soft class barrier with smoothing, "
    "which became the segmentation of the method (v2, v3)",
], size=14)

# ---------------------------------------------------------------------------------- hard barrier
s = slide("Hard class barrier (old option E2)",
          "Left of O62,7: the 3a lens (mean IC 3.15) inside 3b clay (IC 3.36)",
          history="step 1 · rejected → replaced by the soft class barrier")
picture(s, H1 / "hard_class_barrier" / "region_merging_vs_hard_class_barrier.png", 0.2, 1.7, 8.6, 5.6)
text(s, 9.0, 1.7, 4.1, 5.6, [
    "!Region merging alone (v1)",
    "8 / 10 / 13 layers",
    "Lens merged away: 69 of 235 lens pixels kept",
    "!Hard class barrier",
    "Regions of different classes never merge once both are ≥ 40 px",
    "Lens kept (232 / 235)",
    "But 15 / 19 / 27 layers: blocky, many small patches",
    "!Outcome",
    "Look for something in between → soft barrier variants",
], size=14)

# ---------------------------------------------------------------------------------- statistics
s = slide("Do layers hide statistically different sub-layers?",
          "Colleague's point: two sands can differ; hard classes hide variability within a class",
          history="step 1 · rejected as splitting rule; layer statistics adopted")
picture(s, H1 / "sublayer_statistics" / "hidden_subzones_inside_E_layers.png", 0.2, 1.7, 7.6, 4.2)
text(s, 8.0, 1.7, 5.1, 5.6, [
    "!Test",
    "Every layer re-segmented on its own (finer: stop at 0.15 IC) → grey lines",
    "!Findings",
    "SchemaGAN noise is small (sd ≈ 0.05 IC)",
    "Statistical tests call almost EVERY pair 'different' because the fields are smooth → tens of patches",
    "With a practical difference (≥ 0.25–0.3 IC) only a few sub-layers remain (e.g. more vs less organic peat in O65,7)",
    "!Decision",
    "No statistical splitting",
    "IC statistics per layer are saved (layer_statistics.csv) → basis for parameters later",
], size=13)
text(s, 0.3, 6.0, 7.5, 1.2, ["Black = layer boundaries of v1; grey = possible sub-layers inside a layer"], size=12)

# ---------------------------------------------------------------------------------- soft barrier variants
s = slide("Soft class barrier variants", "Two additions to region merging; three variants tested (O62,7)",
          history="step 1 · 'B-coarse' ADOPTED = the method's segmentation (since v2)")
picture(s, H1 / "soft_barrier_variants" / "cs_O62,7_schemagan_output_masked_B_variants.png", 0.2, 1.7, 6.6, 5.6)
text(s, 7.0, 1.7, 6.1, 2.6, [
    "!Additions",
    "Light smoothing of IC before merging (3 px along x, 0.5 px along z); classes and statistics use the raw IC",
    "SOFT class barrier: regions of different classes stay apart only if BOTH are ≥ 150 px",
], size=13)
table(s, 7.1, 4.25, 5.9, [("Variant (old name)", "Layers", "Lens kept"),
                          ("region merging (E, v1)", "8 / 10 / 13", "69 / 235"),
                          ("hard barrier (E2)", "15 / 19 / 27", "232 / 235"),
                          ("B-medium (min 60 px)", "11 / 11 / 13", "234 / 235"),
                          ("B-coarse (min 120 px)", "9 / 10 / 12", "234 / 235"),
                          ("B-coarse + statistical sub-layers", "9 / 10 / 13", "234 / 235")],
      [3.2, 1.5, 1.2], size=12, fills={(4, 0): "FCE4D6", (4, 1): "FCE4D6", (4, 2): "FCE4D6"})
text(s, 7.0, 6.45, 6.1, 0.8, ["!B-coarse: the hard barrier's lens recovery with v1's number of layers"], size=14)

# ---------------------------------------------------------------------------------- surface problem
s = slide("The stair-stepped ground surface", "Method v2: 1 px = 1 m assumed and surface taken from the pixel mask",
          history="step 2 · replaced by the AHN ground line (v3)")
picture(s, H2 / "stair_step_diagnosis" / "cs_O62,7_surface_problem.png", 0.2, 1.7, 7.6, 5.6)
text(s, 7.9, 1.7, 5.2, 5.6, [
    "!Problem",
    "The pixel top of the ground is a staircase of 1-row steps",
    "Simplification only removes points, never moves them → 90° steps survive (6–10 per section)",
    "Scale: pixels are ≈ 0.22–0.30 × 0.38 m, not 1 × 1 m → models were 3.3–4.6× too long and 2.6× too high",
    "!Options considered",
    "S1: replace every step by a ramp",
    "S2: smooth the pixel ground line (Gaussian)",
    "Use the AHN profile itself (the line vow_schGAN used to make the mask)",
    "!Decision",
    "AHN profile (method v3); S1 is the fallback idea when no profile exists",
], size=13)

# ---------------------------------------------------------------------------------- simplification
s = slide("Simplification: tolerance and smoothing", "Top: 0.3 / 0.6 / 1.2 m on O62,7 · right: rounded boundaries",
          history="step 3 · 0.6 m ADOPTED; Chaikin smoothing rejected")
picture(s, H3 / "tolerance_comparison" / "cs_O62,7_tolerances.png", 0.2, 1.7, 6.5, 5.0)
picture(s, H3 / "chaikin_smoothing" / "cs_O65,7_C_zoom_dike.png", 6.8, 1.7, 3.8, 5.0)
text(s, 10.7, 1.7, 2.5, 5.6, [
    "!Tolerance",
    "0.3 m keeps more staircase, 1.2 m more simplification; 0.6 m chosen as compromise",
    "!Smoothing (old Part C)",
    "Chaikin corner cutting (C1) or raster blur (C2)",
    "< 1 % of pixels change layer; FoS change ≤ 0.012",
    "Looked artificial → rejected",
], size=11)
text(s, 0.3, 6.8, 10.3, 0.5, ["!Right figure made at pixel scale (1 px = 1 m): rows = staircase / simplify / C1 / C2"],
     size=11)

# ---------------------------------------------------------------------------------- D-Stability trials
s = slide("D-Stability geometry trials", "Why did two identical geometries give a different factor of safety?",
          history="step 4 · lessons ADOPTED in dstability_export.py")
text(s, 0.5, 1.8, 12.3, 5.4, [
    "!Test model: two soils and a weak lens (c, φ = 15°) cut by a fixed Bishop circle",
    "T1 without lens: FoS 2.454",
    "T9 with lens: FoS 2.330 (correct, the lens is seen)",
    "T3 with lens: FoS 2.359: SAME layers and soils, only the start point of two polygons differs",
    "!Cause (reproduced by rotating start points one at a time)",
    "D-Stability stores a layer as an open list of points; the edge from the last point back to the first is implicit",
    "When a shared edge is that implicit closing edge in BOTH neighbouring layers, it is ignored while slicing: the "
    "slices across the lens get the host soil",
    "!Adopted in the exporter",
    "Hole-free layers (cut lines through lenses) · every shared point in both layers · start points chosen so that no "
    "shared edge is a closing edge twice",
    "Files: local_data/history/step4_dstability_tests/geometry_trials (open T3 and T9 in D-Stability)",
], size=15)

# ---------------------------------------------------------------------------------- old FoS
s = slide("Factors of safety of earlier versions", "Provisional soils, dry; pixel-scale rows are distorted geometry",
          history="overview · only for comparing versions with each other")
table(s, 0.4, 1.8, 8.4, [("Version", "O62,7", "O63,5", "O65,7"),
                         ("v1: region merging (1 px = 1 m)", "2.539", "2.507", "1.829"),
                         ("hard class barrier (1 px = 1 m)", "2.169", "2.507", "1.949"),
                         ("v2: smoothing + soft barrier (1 px = 1 m)", "2.169", "2.102", "1.954"),
                         ("v2 + Chaikin smoothing (1 px = 1 m)", "2.169", "2.102", "1.942"),
                         ("v3: real scale + AHN surface (current)", "3.604", "2.394", "1.804")],
      [4.8, 1.2, 1.2, 1.2], size=13, row_h=0.45, fills={(5, k): "FCE4D6" for k in range(4)})
text(s, 9.1, 1.8, 4.0, 5.4, [
    "!Reading the numbers",
    "Segmentation matters: v1 vs v2 differs up to 0.4",
    "Boundary smoothing is negligible",
    "Real scale changes the FoS clearly: slopes are steeper but the dike is 2.6× lower, so the provisional cohesion "
    "counts relatively more; the net effect differs per section",
    "Absolute values mean nothing until real parameters and water levels are used",
], size=13)

OUT.parent.mkdir(parents=True, exist_ok=True)
prs.save(OUT)
print("saved", OUT, len(prs.slides), "slides")
