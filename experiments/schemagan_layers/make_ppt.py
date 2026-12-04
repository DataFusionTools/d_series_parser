"""Build local_data/SchemaGAN_layer_clustering_decisions.pptx from the saved experiment figures.

STATUS: FIGURES / DIAGNOSTICS.
Builds the decisions presentation from the figures in local_data (needs python-pptx).
"""
import sys
from pathlib import Path

from PIL import Image
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import PP_ALIGN
from pptx.util import Emu, Inches, Pt
from config import LOCAL_DATA

LD = LOCAL_DATA
OUT = LD / "SchemaGAN_layer_clustering_decisions.pptx"
NAVY, GREY, ACCENT = RGBColor(0x1F, 0x3A, 0x5F), RGBColor(0x55, 0x55, 0x55), RGBColor(0xC0, 0x50, 0x20)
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
    """lines: list of str or (str, level). Level-1 lines are indented bullets."""
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = tb.text_frame
    tf.word_wrap = True
    for k, ln in enumerate(lines):
        s, lvl = (ln, 0) if isinstance(ln, str) else ln
        p = tf.paragraphs[0] if k == 0 else tf.add_paragraph()
        bullet = "• " if lvl == 0 else "– "
        if s.startswith("!"):           # header line, no bullet
            s, bullet = s[1:], ""
        r = p.add_run()
        r.text = ("    " * lvl) + bullet + s
        r.font.size = Pt(size - 2 * lvl)
        r.font.color.rgb = NAVY if bullet == "" else color
        r.font.bold = bullet == "" or (bold_first and k == 0)
        p.space_after = Pt(4)
    return tb


def slide(title, subtitle=None):
    s = prs.slides.add_slide(BLANK)
    bar = s.shapes.add_shape(MSO_SHAPE.RECTANGLE, 0, 0, prs.slide_width, Inches(0.95))
    bar.fill.solid(); bar.fill.fore_color.rgb = NAVY; bar.line.fill.background()
    tf = bar.text_frame
    tf.margin_left = Inches(0.4)
    r = tf.paragraphs[0].add_run(); r.text = title
    r.font.size, r.font.bold, r.font.color.rgb = Pt(26), True, RGBColor(255, 255, 255)
    tf.paragraphs[0].alignment = PP_ALIGN.LEFT
    if subtitle:
        text(s, 0.4, 0.98, 12.5, 0.4, ["!" + subtitle], size=13)
    n = len(prs.slides)
    text(s, 12.4, 7.05, 0.8, 0.35, ["!" + str(n)], size=10)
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


# 1 -------------------------------------------------------------------- title
s = prs.slides.add_slide(BLANK)
bg = s.shapes.add_shape(MSO_SHAPE.RECTANGLE, 0, 0, prs.slide_width, prs.slide_height)
bg.fill.solid(); bg.fill.fore_color.rgb = NAVY; bg.line.fill.background()
tb = text(s, 0.8, 2.2, 11.5, 1.5, ["!From SchemaGAN IC sections to soil layers and D-Stability models"], size=36)
tb.text_frame.paragraphs[0].runs[0].font.color.rgb = RGBColor(255, 255, 255)
tb = text(s, 0.8, 3.9, 11.5, 1.5, ["!Options evaluated, decisions taken and the method we move forward with",
                                   "!Branch feature/schemagan-clustering of d_series_parser · test sections O62,7 · O63,5 · O65,7"],
          size=18)
for p in tb.text_frame.paragraphs:
    p.runs[0].font.color.rgb = RGBColor(0xDC, 0xE6, 0xF2); p.runs[0].font.bold = False

# 2 -------------------------------------------------------------------- problem
s = slide("The problem", "SchemaGAN gives a continuous IC image; D-Stability needs a handful of soil polygons")
picture(s, LD / r"pipeline_Bcoarse_AHN\cs_O65,7\step1_E_labels.png", 0.3, 1.45, 7.6, 3.0)
text(s, 8.1, 1.5, 5.0, 5.8, [
    "!Input",
    "SchemaGAN output: 32 × 512 matrix of Robertson IC; 1 pixel ≈ 0.22–0.30 m wide × 0.38 m high "
    "(section length / 512, from top level to −5 m NAP / 32)",
    "Pixels above the ground surface are empty (masked)",
    "!Wanted",
    "Soil layers as polygons → D-Stability (.stix) model, automatically, for many sections",
    "!Requirements",
    "Number of layers must NOT be fixed beforehand: 2 or 6 layers must work the same",
    "Layers must look geologically plausible: not too coarse (lose lenses), not too fine (tens of near-identical patches)",
    "Every setting should have a physical meaning (IC units, pixels, metres)",
    "Segmentation settings are in pixels (px); 1 px ≈ 0.08–0.11 m²",
], size=15)
text(s, 0.3, 4.6, 7.6, 2.6, [
    "!Figure: top = SchemaGAN IC input; bottom = result of the chosen method (regions coloured by soil class)",
], size=12)

# 3 -------------------------------------------------------------------- original function
s = slide("Starting point: cluster_2d_surface in d_series_parser", "Why the existing function could not be used as-is")
text(s, 0.5, 1.5, 12.3, 5.5, [
    "!What it does",
    "Builds a Voronoi mesh from points, groups the cells with agglomerative clustering, outputs polygons",
    "!Why it does not fit SchemaGAN images",
    "Requires a fixed number of clusters (n_clusters) → conflicts with 'unknown number of layers'",
    "Crashes on 32-row images (outer-boundary search finds no edges)",
    "Drops holes, so lenses inside a layer disappear",
    "Voronoi mesh is unnecessary: SchemaGAN data is already a regular pixel grid",
    "!Decision",
    "Keep the original code untouched; build a new raster-based pipeline on a separate branch, "
    "to be proposed upstream later",
], size=17)

# 4 -------------------------------------------------------------------- classes
s = slide("Soil classes used (Lengkeek / Robertson, as in the SchemaGAN class plot)",
          "Classes NAME the layers and will drive the parameters; layer BOUNDARIES come from IC contrast")
rows = [("Class", "Soil behaviour", "IC range")] + [r[:3] for r in CLASS_ROWS]
table(s, 0.6, 1.6, 6.6, rows, [1.0, 3.6, 2.0], size=15, row_h=0.5,
      fills={(i + 1, 0): r[3] for i, r in enumerate(CLASS_ROWS)})
text(s, 7.6, 1.6, 5.4, 5.5, [
    "!Why not just classify every pixel?",
    "IC values hovering around a class limit (e.g. 3.28 vs 3.33 at 3.30) create noisy, artificial lenses",
    "Two parts of one physical layer can end up in different classes",
    "!How we use the classes",
    "First find homogeneous regions from IC differences",
    "Then give each region the class of its MEAN IC",
    "Neighbouring regions of the same class become one layer",
    "Colours in all figures = these classes",
], size=15)

# 5 -------------------------------------------------------------------- pipeline overview
s = slide("The pipeline at a glance", "Every step is saved so it can be inspected (local_data/pipeline_*/<section>/step1 … step6)")
steps = [("1. Segment", "IC image → regions\n(region merging)"), ("2. Polygonise", "pixels → polygons,\ntop cut to AHN surface"),
         ("3. Simplify", "remove pixel staircase\n(0.6 m, internal edges)"), ("4. Make hole-free", "cut lines through\nlenses"),
         ("5. Export", "GEOLib → .stix\nsoils per class"), ("6. Calculate", "D-Stability Console\nBishop → FoS")]
for k, (a, b) in enumerate(steps):
    box(s, 0.35 + k * 2.15, 1.7, 1.8, 1.3, f"{a}\n{b}", size=14)
    if k < len(steps) - 1:
        arrow(s, 0.35 + k * 2.15 + 1.82, 2.2)
picture(s, LD / r"pipeline_Bcoarse_AHN\cs_O62,7\step2_raw_polygons.png", 0.3, 3.4, 6.3, 1.9)
picture(s, LD / r"pipeline_Bcoarse_AHN\cs_O62,7\step4_dstability_layers.png", 6.7, 3.4, 6.3, 1.9)
text(s, 0.3, 5.4, 12.7, 1.8, [
    "Left: step 2, raw polygons (pixel staircase inside, AHN ground line on top). Right: step 4, simplified, hole-free "
    "layers that go into D-Stability. All geometry in real coordinates: m along the section, m NAP",
    "Simplification works on the whole set of polygons at once (shapely coverage_simplify): neighbours keep exactly "
    "the same shared boundary → no gaps or overlaps",
], size=14)

# 6 -------------------------------------------------------------------- segmentation options
s = slide("Step 1: which segmentation method?", "Six approaches compared on the three sections (here O62,7); user vote → E")
picture(s, LD / r"figures\segmentation_options\vote_cs_O62,7.png", 0.2, 1.4, 7.9, 5.9)
text(s, 8.2, 1.4, 4.9, 5.9, [
    "!Evaluated (none needs a number of layers)",
    "B  pixel classes: reference only, too noisy",
    "C  classify first + clean-up: most detail, artificial lenses at class limits",
    "D  region merging, contrast 0.2 IC",
    "E  region merging, contrast 0.3 IC: clean, plausible layers",
    "F  Ward clustering + threshold: too coarse, threshold has no physical unit",
    "!Rejected earlier",
    "Felzenszwalb (>100 regions), Gaussian mixture + BIC (always max. groups), original Voronoi function",
    "!Next slides: how C, D/E and F work",
], size=13)

# 7 -------------------------------------------------------------------- C
s = slide("Option C: classify first, then clean up", "Pixel classes are made spatially coherent afterwards")
picture(s, LD / r"figures\method_explained\C_classify_first.png", 0.2, 1.4, 7.6, 5.9)
text(s, 7.9, 1.4, 5.2, 5.9, [
    "!How it works",
    "1. Every pixel gets the class of its own IC value (class table)",
    "2. Majority filter: each pixel takes the most common class in its 3 × 3 neighbourhood → removes speckles",
    "3. Touching pixels of the same class form one region",
    "4. Regions smaller than 40 px join the neighbour with the most similar mean IC",
    "!Settings",
    "Class table, filter size (3 × 3), minimum size (40 px)",
    "!Strength",
    "Most detail; very easy to explain",
    "!Weakness",
    "Boundaries follow the class limits exactly: IC 3.28 next to 3.32 becomes two layers, while 3.31 next to 3.59 "
    "stays one → artificial stripes and lenses (e.g. the 3a bands inside the 3b clay, left)",
    "!Polygons: 13 / 19 / 25 (O62,7 / O63,5 / O65,7)",
], size=13)

# 8 -------------------------------------------------------------------- D / E
s = slide("Options D and E: region merging, then classes", "Same algorithm; only the stop criterion (IC contrast) differs: D = 0.2, E = 0.3")
picture(s, LD / r"figures\method_explained\DE_region_merging.png", 0.2, 1.4, 7.6, 5.9)
text(s, 7.9, 1.4, 5.2, 5.9, [
    "!How it works",
    "1. Start: every pixel is its own region",
    "2. Repeatedly merge the two TOUCHING regions whose mean IC is closest; update the mean",
    "3. Stop when every pair of touching regions differs by at least the contrast (0.2 or 0.3 IC)",
    "4. Regions < 40 px join their most similar neighbour",
    "5. Each region gets the class of its MEAN IC; touching regions of the same class become one layer",
    "!Example (one row of pixels, contrast 0.3)",
    "IC 2.00 2.05 2.10 3.30 3.40 → merge 2.00+2.05, then +2.10, then 3.30+3.40 → left 2.05 vs 3.35: "
    "difference 1.30 ≥ 0.3 → stop: 2 layers",
    "!Strengths",
    "Number of layers follows from the data; contrast is in IC units, so it means the same on every section and "
    "resolution; deterministic; seconds per section",
    "!Weakness",
    "A body within 0.3 IC of its surroundings is merged away even if it is in another class (3a lens, slide 11)",
    "!Polygons: D 10 / 11 / 18 · E 8 / 10 / 13",
], size=12)

# 9 -------------------------------------------------------------------- F
s = slide("Option F: Ward hierarchical clustering with a threshold",
          "A standard clustering method (scikit-learn), used with a distance threshold instead of a fixed number of clusters")
picture(s, LD / r"figures\method_explained\F_ward.png", 0.2, 1.4, 7.6, 4.6)
text(s, 7.9, 1.4, 5.2, 5.9, [
    "!How it works",
    "1. Start: every pixel is its own cluster; only touching clusters may merge",
    "2. Repeatedly merge the pair that increases the total within-cluster IC variance the least",
    "3. Stop when the cheapest merge costs more than a threshold T (here T = 10)",
    "4. Then classes exactly as in D/E",
    "!Why the threshold is a problem",
    "Merge cost = √n × ΔIC for two groups of n pixels (verified numerically)",
    "T = 10: two 25 px groups merge even if they differ by 2.0 IC; two 1000 px groups stay apart from ≈ 0.32 IC",
    "→ T has no physical meaning and changes with region size and image resolution",
    "!Strength",
    "Simplest result, fewest polygons",
    "!Weakness",
    "Small but real features vanish (e.g. the silt lens in O65,7)",
    "!Polygons: 5 / 6 / 6",
], size=12)
text(s, 0.3, 6.1, 7.5, 1.2, [
    "!Difference with D/E: region merging compares MEAN IC only; Ward weighs the difference by region size"], size=12)

# 10 ------------------------------------------------------------------- comparison / decision
s = slide("Segmentation: comparison and decision")
table(s, 0.4, 1.2, 12.5, [
    ("Option", "Core idea", "Setting (unit)", "Polygons", "Main strength", "Main weakness"),
    ("C", "classify pixels, then clean up", "class table + 40 px", "13 / 19 / 25", "most detail",
     "artificial layers at class limits"),
    ("D", "region merging, then classes", "contrast 0.2 IC", "10 / 11 / 18", "physical setting",
     "more small units than needed"),
    ("E", "region merging, then classes", "contrast 0.3 IC", "8 / 10 / 13", "clean, plausible layers",
     "can lose a lens of another class"),
    ("F", "Ward clustering, then classes", "threshold T = 10 (no unit)", "5 / 6 / 6", "simplest",
     "drops real features; T depends on size"),
], [1.0, 2.9, 2.4, 1.6, 2.2, 2.4], size=13, row_h=0.5,
      fills={(3, k): "FCE4D6" for k in range(6)})
text(s, 0.4, 4.2, 12.5, 3.0, [
    "!Rejected before this comparison",
    "Felzenszwalb graph segmentation: > 100 regions per section; its scale parameter has no meaning for IC",
    "Gaussian mixture + BIC to choose the number of IC groups: always picks (close to) the maximum; spatially noisy",
    "Original Voronoi + agglomerative clustering: fixed number of clusters, crashes on 32-row images, drops lenses",
    "!Decision",
    "E (region merging, contrast 0.3) as the base method: the best balance between detail and simplicity, with a setting "
    "in IC units. Its lens weakness is addressed in the following slides",
], size=14)

# 11 ------------------------------------------------------------------- E vs E2 (lens)
s = slide("The lens problem: E versus E2", "E loses the 3a lens (left of O62,7); a hard class barrier (E2) keeps it but over-splits")
picture(s, LD / r"figures\E_vs_E2.png", 0.2, 1.4, 8.6, 5.9)
text(s, 9.0, 1.4, 4.1, 5.9, [
    "!E",
    "8 / 10 / 13 layers",
    "3a lens (mean IC 3.15 in 3b clay of 3.36) merged away: only 69 of 235 lens pixels kept",
    "!E2: hard class barrier",
    "Regions in different classes may never merge once they are ≥ 40 px",
    "Lens recovered (232 / 235)",
    "But 15 / 19 / 27 layers: blocky, many small patches",
    "!Verdict",
    "\"Something between E and E2\": keep the detail, less polygonal, softer classes",
], size=14)

# 12 ------------------------------------------------------------------- statistics
s = slide("Do layers hide statistically different sub-units?",
          "Colleague's point: two sands can be different; hard classes hide variability within a class")
picture(s, LD / r"A_layer_statistics\hidden_subzones_inside_E_layers.png", 0.2, 1.4, 7.6, 4.3)
text(s, 8.0, 1.4, 5.1, 5.9, [
    "!Test",
    "Every layer re-segmented on its own (finer contrast 0.15 IC) → grey lines",
    "!Findings",
    "SchemaGAN noise is small (sd ≈ 0.05 IC)",
    "Standard statistical tests call almost EVERY pair 'different' because the fields are smooth → "
    "they would create tens of patches",
    "Using a practical difference (≥ 0.25–0.3 IC) only a few sub-units remain (e.g. more vs less organic peat in O65,7)",
    "!Decision",
    "No statistical splitting for now (it changed almost nothing, see next slide)",
    "Per-layer IC statistics (mean, sd, percentiles…) are SAVED for every layer → basis for parameters later",
], size=13)
text(s, 0.3, 5.8, 7.5, 1.4, ["Black = layer boundaries of E; grey = possible sub-zones inside a layer"], size=12)

# 13 ------------------------------------------------------------------- B variants
s = slide("Finding the middle ground between E and E2", "Two additions to E; three variants tested (O62,7 shown, all sections in local_data)")
picture(s, LD / r"B_segmentation_variants\cs_O62,7_schemagan_output_masked_B_variants.png", 0.2, 1.4, 6.6, 5.9)
text(s, 7.0, 1.4, 6.1, 2.8, [
    "!Additions",
    "Light horizontal smoothing of IC before segmenting (3 px along x ≈ 0.7–0.9 m, 0.5 px along z ≈ 0.19 m). Only "
    "steers where boundaries go; classes and statistics use the raw IC",
    "SOFT class barrier: two regions in different classes stay apart only if BOTH are already ≥ 150 px (≈ 12–17 m²). "
    "Small patches can still cross a class limit",
], size=13)
table(s, 7.1, 4.3, 5.9, [("Variant", "Layers", "Lens kept"),
                          ("E", "8 / 10 / 13", "69 / 235"),
                          ("E2", "15 / 19 / 27", "232 / 235"),
                          ("B-medium (min 60 px)", "11 / 11 / 13", "234 / 235"),
                          ("B-coarse (min 120 px)", "9 / 10 / 12", "234 / 235"),
                          ("B-coarse + statistical sub-units", "9 / 10 / 13", "234 / 235")],
      [3.2, 1.5, 1.2], size=12, fills={(4, 0): "FCE4D6", (4, 1): "FCE4D6", (4, 2): "FCE4D6"})
text(s, 7.0, 6.4, 6.1, 0.8, ["!Decision: B-coarse: E2's lens recovery with E's number of layers"], size=14)

# 14 ------------------------------------------------------------------- boundary shape
s = slide("Step 3: how should the boundaries look?", "Same layers, different boundary treatment (O65,7, dike area)")
picture(s, LD / r"C_boundary_smoothing\cs_O65,7_C_zoom_dike.png", 0.2, 1.4, 7.4, 5.9)
text(s, 7.8, 1.4, 5.3, 5.9, [
    "!Options (top to bottom)",
    "Raw pixel staircase: thousands of vertices",
    "2 px simplification: straight segments, ~200–300 vertices",
    "C1: curved, smoothed internal boundaries",
    "C2: smoothed raster, then 1 px simplification",
    "!Observations",
    "All keep the same layers; < 1 % of pixels change layer",
    "Smoothing hardly changes the safety factor (≤ 0.012)",
    "C1 looks nice but artificial ('fake') → rejected",
    "!Decision: 2 px simplification (= 0.6 m at real scale), no extra smoothing",
    "Figure made before the real-scale step: axes are in pixels",
], size=14)

# 15 ------------------------------------------------------------------- real scale + surface problem
s = slide("Real scale and the top surface: the problem",
          "Pixels are not 1 m × 1 m, and the pixel top of the ground is a staircase with 90° steps")
picture(s, LD / r"D_top_surface\cs_O62,7_AHN_vs_mask.png", 0.2, 1.4, 7.6, 5.9)
text(s, 7.9, 1.4, 5.2, 5.9, [
    "!How the SchemaGAN image maps to the field (vow_schGAN)",
    "512 columns over the section length, 32 rows from the highest ground level to −5 m NAP",
    "→ 1 px ≈ 0.22–0.30 m wide × 0.38 m high (stored per section in *_schemagan_frame.json)",
    "A pixel is soil when its centre is at or below the AHN ground level",
    "!Problems in the first models (1 px = 1 m assumed)",
    "Models 3.3–4.6× too long and 2.6× too high; slopes 1.3–1.7× too gentle",
    "Ground surface = pixel staircase: every level change is a vertical 0.38 m step. Simplification only removes "
    "points, never moves them → 90° steps survive (6–10 per section)",
    "!Options considered for the surface",
    "S1: replace every step by a ramp (fallback)",
    "S2: smooth the pixel ground line (Gaussian)",
    "Use the AHN profile itself: the true surface, already used to make the mask",
], size=13)
text(s, 0.3, 6.95, 7.5, 0.4, ["!O62,7: red = AHN, blue = pixel top, black = old surface; bottom = crest at true scale"], size=11)

# 16 ------------------------------------------------------------------- surface solution
s = slide("Top surface solution: the AHN ground line", "Same profile and same mapping as SchemaGAN's own mask")
picture(s, LD / r"pipeline_Bcoarse_AHN\cs_O62,7\step3_surface_zoom.png", 0.2, 1.4, 7.4, 5.9)
text(s, 7.8, 1.4, 5.3, 5.9, [
    "!How it works",
    "1. Read the section frame and AHN profile (gaps filled linearly, as in vow_schGAN)",
    "2. Check: frame + profile rebuild the SchemaGAN mask exactly (0 pixels differ in all three sections)",
    "3. Thin the AHN line to 5 cm detail (Douglas–Peucker): 30–50 points per section",
    "4. Extend the top soil pixel of every column upward and cut everything at the AHN line. The difference "
    "is always < half a row (0.19 m) and goes to the layer directly underneath",
    "5. Simplify only the internal boundaries (0.6 m); surface, sides and bottom stay exact",
    "!Result",
    "Natural surface, no stairs; number of layers unchanged; no layer split by the cut",
    "S1 remains the fallback when no surface line is available",
], size=13)
text(s, 0.3, 6.95, 7.4, 0.4, ["!O62,7 crest, true scale: pixels → cut to AHN → final D-Stability geometry"], size=11)

# 17 ------------------------------------------------------------------- D-Stability export
s = slide("Steps 4–6: building a valid D-Stability model", "Practical lessons learnt by trial and error")
picture(s, LD / r"pipeline_Bcoarse_AHN\cs_O65,7\step4_dstability_layers.png", 0.2, 1.4, 8.0, 2.6)
text(s, 0.3, 4.1, 12.8, 3.2, [
    "!Things D-Stability needs that the polygons do not give for free",
    "No holes: a layer surrounding a lens is split by a vertical cut line through the lens",
    "Neighbouring layers must share exactly the same points on their common boundary (guaranteed by step 3)",
    "Hidden D-Stability pitfall found: a layer is stored as an open list of points. If a shared edge is the implicit "
    "'closing' edge of BOTH neighbouring layers, it is ignored during slicing → a weak lens was missed "
    "(FoS 2.359 instead of 2.330). The exporter now chooses start points so this cannot happen",
    "Soil colours/textures per class are written explicitly (otherwise the calculated file shows everything yellow)",
], size=14)
text(s, 8.4, 1.4, 4.7, 2.6, [
    "!Model settings (provisional)",
    "Soil per class with provisional parameters",
    "Dry, no water lines",
    "Bishop brute force, right (polder) slope",
    "Grid from the crest, ≥ 1 m spacing; tangent lines between model bottom and toe",
    "Min. slip depth 1.5 m, length 5 m",
], size=13)

# 18 ------------------------------------------------------------------- results
s = slide("D-Stability results", "Factor of safety (provisional soil parameters, dry: compare, do not use)")
picture(s, LD / r"pipeline_Bcoarse_AHN\cs_O65,7\step6_result.png", 0.2, 1.4, 8.4, 3.0)
table(s, 0.4, 4.55, 8.0, [("Method", "O62,7", "O63,5", "O65,7"),
                          ("E  (1 px = 1 m)", "2.539", "2.507", "1.829"),
                          ("E2  (1 px = 1 m)", "2.169", "2.507", "1.949"),
                          ("B-coarse, 2 px simplify  (1 px = 1 m)", "2.169", "2.102", "1.954"),
                          ("B-coarse + C1 smoothing  (1 px = 1 m)", "2.169", "2.102", "1.942"),
                          ("B-coarse, real scale + AHN surface (current)", "3.604", "2.394", "1.804")],
      [4.4, 1.2, 1.2, 1.2], size=12, row_h=0.4, fills={(5, k): "FCE4D6" for k in range(4)})
text(s, 8.8, 1.4, 4.3, 5.9, [
    "!Reading the numbers",
    "Rows 1–4: earlier runs on the distorted 1 px = 1 m geometry; only useful to compare methods with each other",
    "The method choice matters: E vs B-coarse differs up to 0.4 in FoS; boundary smoothing is negligible",
    "Real scale changes the FoS clearly: slopes are steeper, but the dike is 2.6× lower, so the (provisional) "
    "cohesion counts relatively more. The net effect differs per section",
    "Absolute values are meaningless until real parameters per layer and water levels are assigned",
], size=13)

# 19 ------------------------------------------------------------------- summary of choices
s = slide("Summary: current choices (we move forward with these)")
table(s, 0.4, 1.1, 12.5, [
    ("Step", "Choice", "Setting", "Why"),
    ("Geometry scale", "Section frame from vow_schGAN (*_schemagan_frame.json)", "1 px ≈ 0.22–0.30 m × 0.38 m", "real model dimensions (m, m NAP)"),
    ("Segmentation", "Region merging on IC", "stop at 0.3 IC difference", "number of layers follows from the data; physical unit"),
    ("Boundary steering", "Light smoothing of IC before merging", "3 px (x) × 0.5 px (z)", "less striping; raw IC kept for classes and stats"),
    ("Classes", "Lengkeek / Robertson, from layer MEAN IC", "6 classes", "naming + parameters; boundaries from IC contrast"),
    ("Lenses", "Soft class barrier", "both regions ≥ 150 px", "keeps real lenses without E2's over-splitting"),
    ("Minimum layer size", "Small regions join most similar neighbour", "120 px (≈ 10–14 m²)", "avoids slivers and tiny patches"),
    ("Same-class sub-units", "Not split", "-", "few meaningful ones; statistics saved instead"),
    ("Ground surface", "AHN profile, top pixels cut / extended to it", "Douglas–Peucker 5 cm", "true surface, no 90° stairs"),
    ("Boundary shape", "Simplify internal boundaries only", "0.6 m, no smoothing", "natural-looking, not artificial"),
    ("D-Stability export", "Hole-free layers, safe start points, class colours", "GEOLib", "valid models, lens never missed"),
    ("Layer statistics", "Saved per layer (IC mean, sd, percentiles…)", "layer_statistics.csv", "basis for parameters later"),
], [2.0, 4.1, 2.7, 3.7], size=11, row_h=0.36)
text(s, 0.4, 5.85, 12.5, 1.4, [
    "!Still provisional / next steps",
    "Soil parameters per layer from the statistics (step D) · water levels (from the existing D-Stability models) · "
    "segmentation sizes in m² so they do not depend on resolution · move code into a tested module in d_series_parser "
    "· install in the SchemaGAN project (pip install -e) · propose upstream",
], size=13)

prs.save(OUT)
print("saved", OUT, len(prs.slides), "slides")
