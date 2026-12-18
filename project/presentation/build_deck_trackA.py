"""Builds Day5_TrackA_Group1.pptx  (python-pptx; run:  python build_deck_trackA.py  from this folder).

Every number comes from project/Day5_project_trackA.ipynb (executed), from the saved model of my_service/,
or from the screenshots in img/ (taken on the running page and service).
"""
from pathlib import Path

from PIL import Image
from pptx import Presentation
from pptx.chart.data import CategoryChartData
from pptx.dml.color import RGBColor
from pptx.enum.chart import XL_CHART_TYPE, XL_LABEL_POSITION, XL_LEGEND_POSITION
from pptx.enum.dml import MSO_LINE
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Emu, Inches, Pt

HERE = Path(__file__).parent
IMG = HERE / "img"
OUT = HERE / "Day5_TrackA_Group1.pptx"

# ---- the look of the course deck -------------------------------------------------------------------------------
NAVY, ORANGE, BLUE, GREEN, RED, PURPLE = "0F172A", "D97706", "2563EB", "16A34A", "DC2626", "7C3AED"
CARD, MUTED, WHITE, LINE, SOFT = "F1F5F9", "475569", "FFFFFF", "CBD5E1", "E2E8F0"
FONT = "Calibri"
MONO = "Consolas"

prs = Presentation()
prs.slide_width, prs.slide_height = Inches(13.333), Inches(7.5)
BLANK = prs.slide_layouts[6]
LEFT, CW = 0.75, 11.83
warnings = []


def rgb(h):
    return RGBColor.from_string(h)


def est_lines(text, width_in, size, bold=False):
    """Rough line count for Calibri: average glyph = 0.49 em (0.53 bold)."""
    usable = width_in * 72 - 14.4
    per_line = max(1, int(usable / (size * (0.53 if bold else 0.49))))
    n = 0
    for para in str(text).split("\n"):
        words, cur, lines = para.split(" "), 0, 1
        for w in words:
            add = len(w) + (1 if cur else 0)
            if cur + add > per_line:
                lines, cur = lines + 1, len(w)
            else:
                cur += add
        n += lines
    return n


def text(slide, x, y, w, h, content, size=16, bold=False, color=NAVY, align=PP_ALIGN.LEFT, font=FONT,
         anchor=MSO_ANCHOR.TOP, spacing=1.0, check=True):
    """content: a string, or a list of paragraphs; a paragraph is a string or a list of (text, {bold,color,size}) runs."""
    box = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = box.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = anchor
    tf.margin_left = tf.margin_right = Inches(0.1)
    tf.margin_top = tf.margin_bottom = Inches(0.04)
    paras = content if isinstance(content, list) else [content]
    flat, total_lines = [], 0
    for i, para in enumerate(paras):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment, p.line_spacing = align, spacing
        if len(paras) > 1:
            p.space_after = Pt(size * 0.4)
        runs = para if isinstance(para, list) else [(para, {})]
        plain = ""
        for t, opt in runs:
            r = p.add_run()
            r.text = t
            r.font.name = opt.get("font", font)
            r.font.size = Pt(opt.get("size", size))
            r.font.bold = opt.get("bold", bold)
            r.font.color.rgb = rgb(opt.get("color", color))
            plain += t
        flat.append(plain)
        total_lines += est_lines(plain, w, max([o.get("size", size) for _, o in runs] or [size]), bold)
    need = total_lines * size * 1.2 * spacing / 72 + 0.1 + (len(paras) - 1) * size * 0.4 / 72
    if check and need > h + 0.02:
        warnings.append(f"slide {len(prs.slides)}: text may overflow ({need:.2f} in needed, {h:.2f} in box): {flat[0][:50]!r}")
    return box


def rect(slide, x, y, w, h, fill=CARD, line=None, radius=0.06, shape=MSO_SHAPE.ROUNDED_RECTANGLE):
    s = slide.shapes.add_shape(shape, Inches(x), Inches(y), Inches(w), Inches(h))
    if shape == MSO_SHAPE.ROUNDED_RECTANGLE:
        s.adjustments[0] = radius
    s.fill.solid()
    s.fill.fore_color.rgb = rgb(fill)
    if line:
        s.line.color.rgb = rgb(line)
        s.line.width = Pt(1)
    else:
        s.line.fill.background()
    s.shadow.inherit = False
    return s


def circle_number(slide, x, y, n, fill=BLUE, d=0.5):
    s = rect(slide, x, y, d, d, fill=fill, shape=MSO_SHAPE.OVAL)
    tf = s.text_frame
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
    p = tf.paragraphs[0]
    p.alignment = PP_ALIGN.CENTER
    r = p.add_run()
    r.text = str(n)
    r.font.size, r.font.bold, r.font.name = Pt(16), True, FONT
    r.font.color.rgb = rgb(WHITE)
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE


def new_slide(eyebrow, title, notes="", dark=False):
    s = prs.slides.add_slide(BLANK)
    n = len(prs.slides)
    if dark:
        bg = s.background.fill
        bg.solid()
        bg.fore_color.rgb = rgb(NAVY)
    else:
        text(s, LEFT, 0.42, CW, 0.35, eyebrow.upper(), size=13, bold=True, color=BLUE)
        text(s, LEFT, 0.78, CW, 0.85, title, size=29, bold=True, color=NAVY, check=False)
        if est_lines(title, CW, 30, True) > 1:
            warnings.append(f"slide {n}: title is longer than one line: {title!r}")
    foot = "ITLML801  ·  Machine Learning ToT  ·  Day 5  ·  Group 1, Track A"
    text(s, LEFT - 0.1, 7.0, 8, 0.3, foot, size=11, color=("94A3B8" if dark else MUTED), check=False)
    text(s, 11.9, 7.0, 0.8, 0.3, str(n), size=11, color=("94A3B8" if dark else MUTED), align=PP_ALIGN.RIGHT, check=False)
    if notes:
        s.notes_slide.notes_text_frame.text = notes
    return s


def table(slide, x, y, w, col_w, rows, header=True, size=15, row_h=0.5, bold_first_col=False, hl_rows=()):
    n_rows, n_cols = len(rows), len(rows[0])
    shape = slide.shapes.add_table(n_rows, n_cols, Inches(x), Inches(y), Inches(w), Inches(row_h * n_rows))
    tbl = shape.table
    tblPr = shape._element.graphic.graphicData.tbl.tblPr
    tblPr.set("bandRow", "0")
    tblPr.set("firstRow", "0")
    style = tblPr.find("{http://schemas.openxmlformats.org/drawingml/2006/main}tableStyleId")
    if style is not None:
        style.text = "{5940675A-B579-460E-94D1-54222C63F5DA}"          # "No style, table grid": we colour every cell ourselves
    for j, cw in enumerate(col_w):
        tbl.columns[j].width = Inches(cw)
    need_total = 0
    for i, row in enumerate(rows):
        row_need = row_h
        for j, val in enumerate(row):
            cell = tbl.cell(i, j)
            cell.margin_left = cell.margin_right = Inches(0.12)
            cell.margin_top = cell.margin_bottom = Inches(0.05)
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            cell.fill.solid()
            is_head = header and i == 0
            cell.fill.fore_color.rgb = rgb(BLUE if is_head else ("FEF3C7" if i in hl_rows else (CARD if i % 2 == 0 else WHITE)))
            light_borders(cell)
            tf = cell.text_frame
            tf.word_wrap = True
            p = tf.paragraphs[0]
            r = p.add_run()
            r.text = str(val)
            r.font.name, r.font.size = FONT, Pt(size)
            r.font.bold = is_head or (bold_first_col and j == 0)
            r.font.color.rgb = rgb(WHITE if is_head else NAVY)
            lines = est_lines(val, col_w[j], size, r.font.bold)
            row_need = max(row_need, lines * size * 1.2 / 72 + 0.14)
        tbl.rows[i].height = Inches(row_need)
        need_total += row_need
    if y + need_total > 6.9:
        warnings.append(f"slide {len(prs.slides)}: table ends at {y + need_total:.2f} in (limit 6.9)")
    return need_total


def light_borders(cell, color=LINE):
    from lxml import etree
    ns = "http://schemas.openxmlformats.org/drawingml/2006/main"
    tcPr = cell._tc.get_or_add_tcPr()
    for k, tag in enumerate(("lnL", "lnR", "lnT", "lnB")):
        ln = etree.SubElement(tcPr, f"{{{ns}}}{tag}", w="9525", cap="flat", cmpd="sng", algn="ctr")
        fill = etree.SubElement(ln, f"{{{ns}}}solidFill")
        etree.SubElement(fill, f"{{{ns}}}srgbClr", val=color)
        tcPr.remove(ln)
        tcPr.insert(k, ln)


def picture(slide, name, x, y, w=None, h=None, border=True):
    path = IMG / name
    iw, ih = Image.open(path).size
    if w and not h:
        h = w * ih / iw
    elif h and not w:
        w = h * iw / ih
    pic = slide.shapes.add_picture(str(path), Inches(x), Inches(y), Inches(w), Inches(h))
    if border:
        pic.line.color.rgb = rgb(LINE)
        pic.line.width = Pt(1)
    return w, h


def style_chart(chart, size=12):
    chart.font.size = Pt(size)
    chart.font.name = FONT
    chart.font.color.rgb = rgb(NAVY)


# ===============================================================================================================
# 1  Title
s = new_slide("", "", dark=True, notes=(
    "About 20 seconds. Group 1, Track A. We took the mid-year question of the school and went the whole way: data, "
    "optimization, a final model with its record, one honest test result, an interpretation, a running service. "
    "Say the names of the team here."))
text(s, LEFT - 0.1, 2.0, CW, 0.4, "ITLML801  ·  TEAM PROJECT  ·  GROUP 1  ·  TRACK A", size=16, bold=True, color=ORANGE)
text(s, LEFT - 0.1, 2.55, CW, 1.7, "Who needs support for the rest of the year?", size=46, bold=True, color=WHITE, check=False)
text(s, LEFT - 0.1, 4.45, 10.5, 1.0, ["A mid-year model for two schools, from the data to a running service.",
                                      "One column beat the tuning, and we say what that means."], size=20, color="E2E8F0")
text(s, LEFT - 0.1, 6.25, CW, 0.4, "JICA Rwanda QUEST Project  ·  Rwanda Polytechnic  ·  Kobe Institute of Computing  ·  Friday 18 December 2026",
     size=13, color="CBD5E1", check=False)

# 2  The question and what we hand in
s = new_slide("The school's question", "In January the school asks: who needs support now?", notes=(
    "About 40 seconds. Read the school's question. Then the data: 649 students of two schools; we locked 130 away "
    "before doing anything. 80 of the 519 we learn from are at risk (failed the final exam), 20 of the 130 in the "
    "locked set. The only new thing compared with Day 2 is one column, G1, the grade of the first period."))
rect(s, LEFT, 1.85, 5.6, 4.75)
text(s, LEFT + 0.15, 1.95, 5.3, 0.5, "The question", size=20, bold=True, color=BLUE)
text(s, LEFT + 0.15, 2.4, 5.3, 1.55, "“The grades of the first period are in. Can your model use them, to tell us who "
     "needs support for the rest of the year?”", size=18, color=NAVY)
text(s, LEFT + 0.15, 4.05, 5.3, 0.5, "The data", size=20, bold=True, color=BLUE)
text(s, LEFT + 0.15, 4.5, 5.3, 2.05, [
    "649 students of two schools, 31 columns.",
    "519 to learn from (80 at risk), 130 locked away (20 at risk).",
    "One new column: G1, the grade of the first period, from 0 to 20."], size=16)
text(s, 6.65, 1.85, 5.9, 0.5, "What we hand in", size=20, bold=True, color=NAVY)
table(s, 6.65, 2.35, 5.93, [3.9, 2.03], [
    ["Hand-in", "Slides"],
    ["1  Notebook, data to final model", "4 to 6"],
    ["2  Record, written before the test", "7"],
    ["3  One-page report", "11"],
    ["4  Running service, live", "12 to 14"],
    ["5  Three sentences", "15"]], size=16, row_h=0.55)

# 3  Form A map
s = new_slide("How to read this talk", "The five lines of Form A, and where we answer them", notes=(
    "About 30 seconds. We built the talk on Form A so that the room can fill it in as we go. A high score earns "
    "no points on that form; an honest record and a service that refuses nonsense do."))
table(s, LEFT, 1.85, CW, [3.3, 7.4, 1.13], [
    ["What the room looks for", "What we show", "Slides"],
    ["1  A method that can be trusted", "Preparation inside the pipeline, results with their spread, record written before the test, one opening", "4 to 7"],
    ["2  A decision, not only a score", "A threshold from a stated need (one student in five), and the result in students", "6, 7"],
    ["3  An interpretation with evidence", "A shuffle test, a one-change experiment, the mistakes and whom they fall on", "8 to 10"],
    ["4  A service that works, live", "A correct request, a refused request that names the field, the log", "12 to 14"],
    ["5  Responsibility", "Who may ask, whom the mistakes fall on, who answers", "15"]], size=15, row_h=0.62)

# 4  The path of part 1
s = new_slide("Part 1  ·  Data and optimization", "Six steps, and the test set only at the end", notes=(
    "About 40 seconds. Every comparison is a cross-validation on the 519 training students, three repeats of five "
    "folds, and the preparation (encoding, scaling) lives inside the pipeline so nothing leaks from one fold to "
    "the next. The test set takes no part until step 6."))
steps = [("Baselines that are not models", "rank by G1 alone; the Day 2 model without G1", BLUE),
         ("A search inside the pipeline", "grid search; gradient boosting", BLUE),
         ("One final model", "three sentences: tried, chose, why", BLUE),
         ("A threshold with the user", "“one student in five”, from cross-validation", GREEN),
         ("The record, written", "the record file, before the test", ORANGE),
         ("The test set, opened once", "and the model is not touched afterwards", RED)]
bw, gap = 1.8, 0.206
for i, (t1, t2, col) in enumerate(steps):
    x = LEFT + i * (bw + gap)
    rect(s, x, 1.95, bw, 2.75)
    circle_number(s, x + 0.15, 2.1, i + 1, fill=col)
    text(s, x + 0.05, 2.7, bw - 0.1, 0.95, t1, size=16, bold=True, color=NAVY)
    text(s, x + 0.05, 3.65, bw - 0.1, 1.0, t2, size=13, color=MUTED)
rect(s, LEFT, 5.05, CW, 1.45)
text(s, LEFT + 0.2, 5.15, CW - 0.4, 1.3, [
    [("The rules we kept.  ", {"bold": True}), ("Every comparison is a cross-validation (3 repeats of 5 folds) on the 519 training students. "
      "The preparation is inside the pipeline. Every result is given with its spread.", {})],
    [("A gain is compared with the noise.  ", {"bold": True}), ("“It has the highest number” is not a reason.", {})]], size=17)

# 5  The table of attempts (chart)
s = new_slide("Part 1  ·  The search, and what it found", "One column beat every kind of tuning", notes=(
    "About 60 seconds, the key slide of part 1. The model of Day 2 without G1 scores 0.846. The same settings "
    "with G1 score 0.949: 0.103 more, more than five times the standard deviation, so this gain is real. Then we "
    "searched: a grid of the logistic regression, gradient boosting, a logistic regression on G1 only. Every "
    "model that uses G1 lands between 0.947 and 0.949, with a spread of 0.017 to 0.022. They tie. And the "
    "baseline that is not a model at all, ranking students by G1, scores 0.948."))
cd = CategoryChartData()
rows5 = [("Day 2 model, without G1  (± 0.034)", 0.846), ("Rank by G1 alone, no model  (no spread)", 0.948),
         ("Day 2 settings, with G1  (± 0.019)", 0.949), ("Logistic regression, searched  (± 0.017)", 0.949),
         ("Gradient boosting  (± 0.022)", 0.947), ("Logistic regression on G1 only  (± 0.021)", 0.947)]
cd.categories = [a for a, _ in rows5]
cd.add_series("ROC-AUC, cross-validation, 519 students", [b for _, b in rows5])
gf = s.shapes.add_chart(XL_CHART_TYPE.BAR_CLUSTERED, Inches(LEFT), Inches(1.8), Inches(7.9), Inches(4.85), cd)
ch = gf.chart
style_chart(ch, 12)
ch.has_legend = False
ch.has_title = False
ch.category_axis.reverse_order = True
ch.category_axis.tick_labels.font.size = Pt(12)
ch.category_axis.format.line.color.rgb = rgb(LINE)
ch.value_axis.minimum_scale, ch.value_axis.maximum_scale = 0.5, 1.0
ch.value_axis.major_unit = 0.1
ch.value_axis.has_major_gridlines = True
ch.value_axis.major_gridlines.format.line.color.rgb = rgb(SOFT)
ch.value_axis.tick_labels.number_format = "0.0"
ch.value_axis.tick_labels.number_format_is_linked = False
plot = ch.plots[0]
plot.gap_width = 45
plot.has_data_labels = True
plot.data_labels.number_format = "0.000"
plot.data_labels.number_format_is_linked = False
plot.data_labels.position = XL_LABEL_POSITION.OUTSIDE_END
plot.data_labels.font.size = Pt(13)
plot.data_labels.font.bold = True
for idx, colr in enumerate([RED, ORANGE, BLUE, BLUE, BLUE, BLUE]):
    pt = plot.series[0].points[idx]
    pt.format.fill.solid()
    pt.format.fill.fore_color.rgb = rgb(colr)
text(s, LEFT, 6.62, 7.9, 0.3, "Axis starts at 0.5 (chance). Bars: mean ROC-AUC; in brackets the standard deviation over 15 folds.", size=11, color=MUTED, check=False)
rect(s, 8.95, 1.85, 3.63, 2.3)
text(s, 9.05, 1.9, 3.45, 0.85, "+0.103", size=40, bold=True, color=BLUE)
text(s, 9.05, 2.75, 3.45, 1.35, "from adding G1: 5.4 times the spread. A real gain.", size=16)
rect(s, 8.95, 4.3, 3.63, 2.3)
text(s, 9.05, 4.35, 3.45, 0.7, "0.947 – 0.949", size=30, bold=True, color=RED)
text(s, 9.05, 5.05, 3.45, 1.5, "every model with G1 ties, and the spread is 0.017 to 0.022. Tuning added nothing.", size=16)

# 6  The choice and the threshold
s = new_slide("Part 1  ·  The final model and the threshold", "A simple model, and a threshold from a need", notes=(
    "About 60 seconds. The choice: since every model with G1 ties, we took the logistic regression with the "
    "searched settings and all 31 columns, because it is the one we can explain. The threshold is a decision, "
    "not a score: the school's counsellors can follow one student in five, 104 of the 519. We took the 104 "
    "highest out-of-fold risks, so no student was judged by a model that had seen them. The cut is 0.2213. In "
    "cross-validation that calls in 113 (ties at the cut), 68 of them really at risk; 12 of the 80 at risk are "
    "missed. Calling 104 students at random would contain about 16 at risk."))
rect(s, LEFT, 1.85, 5.75, 4.75)
text(s, LEFT + 0.15, 1.95, 5.4, 0.5, "The model", size=20, bold=True, color=BLUE)
text(s, LEFT + 0.15, 2.45, 5.45, 4.1, [
    [("Logistic regression", {"bold": True}), (", all 31 columns, settings from the search (C = 0.03, l1_ratio = 0.5).", {})],
    [("Why this one.  ", {"bold": True}), ("All models with G1 tie, so we took the one we can explain.", {})],
    [("Only 3 of 57 weights are not zero:  ", {"bold": True}), ("G1, failures, and study time (almost zero).", {})],
    [("Next to it, a rule that is not a model:  ", {"bold": True}), ("rank by G1. It scores 0.948.", {})]], size=18, spacing=1.05)
rect(s, 6.7, 1.85, 5.88, 4.75)
text(s, 6.85, 1.95, 5.6, 0.5, "The threshold: 0.2213", size=20, bold=True, color=GREEN)
text(s, 6.85, 2.45, 5.6, 0.95, "The need, said by the school: “our counsellors can follow one student in five.” "
     "That is 104 of 519.", size=16)
table(s, 6.85, 3.55, 5.6, [3.5, 2.1], [
    ["In cross-validation, 519 students", "Students"],
    ["called in", "113"],
    ["of them really at risk", "68"],
    ["at risk and missed (of 80)", "12"],
    ["at risk, in 104 picked at random", "about 16"]], size=15, row_h=0.5)

# 7  The record and the honest test
s = new_slide("Part 1  ·  The record, then one honest test", "The record first. Then the test set, once.", notes=(
    "About 90 seconds. On the left: the record, a file of three lines written at 09:40 before the test set was "
    "opened. On the right, what the test said, as it is. 130 students never used before, 20 at risk. The model "
    "called in 38; 19 of them were really at risk and 19 were not. It found 19 of the 20 at risk and missed 1. "
    "ROC-AUC 0.921. Be honest about three things: 38 is more than the one in five we planned (26 students), "
    "because the cut of 0.2213 let through more students in the test than in cross-validation; the test score "
    "0.921 is lower than the cross-validation 0.949; and with only 20 students at risk, one student changes the "
    "counts a lot. We did not change anything after seeing it."))
rect(s, LEFT, 1.85, 4.1, 2.15, fill=NAVY)
text(s, LEFT + 0.15, 1.92, 3.8, 0.35, "my_final_model.json", size=13, bold=True, color=ORANGE, font=MONO, check=False)
text(s, LEFT + 0.15, 2.3, 3.85, 1.65, ['{', '  "model": "mid-year model of team A',
     '   (logistic regression with G1)",', '  "threshold": 0.2213,', '  "written": "2026-12-18T09:40"', '}'],
     size=12, color="E2E8F0", font=MONO, check=False)
text(s, LEFT, 4.05, 4.1, 0.9, "Written before the test set was opened. The model was not changed afterwards.", size=15, bold=True)
tiles = [("38", "called in, of 130 students", BLUE), ("19", "of them really at risk", GREEN),
         ("19", "of them not at risk", ORANGE), ("19 of 20", "at risk found; 1 missed", RED)]
for i, (big, small, col) in enumerate(tiles):
    x = 5.1 + (i % 2) * 3.81
    y = 1.85 + (i // 2) * 1.5
    rect(s, x, y, 3.67, 1.35)
    text(s, x + 0.1, y + 0.05, 3.4, 0.75, big, size=34, bold=True, color=col)
    text(s, x + 0.1, y + 0.8, 3.4, 0.5, small, size=15)
rect(s, LEFT, 5.0, CW, 1.6)
text(s, LEFT + 0.15, 5.05, CW - 0.3, 1.5, [
    [("ROC-AUC on the test set: 0.921.  ", {"bold": True}), ("Lower than 0.949 in cross-validation.", {})],
    [("38 is 29% of 130,  ", {"bold": True}), ("more than the one in five we planned (26). The cut let more through in the test than in cross-validation.", {})],
    [("Only 20 students were at risk:  ", {"bold": True}), ("one student moves the counts a lot. We report it as it is.", {})]], size=16)

# 8  What it relies on
s = new_slide("Part 2a  ·  Interpretation", "What the model relies on: one column", notes=(
    "About 60 seconds. Statement: the model relies on G1, and on almost nothing else. Evidence: we shuffled each "
    "column in the test set, one at a time, and measured how much the test ROC-AUC fell. Shuffling G1 costs "
    "0.348. Shuffling any other column costs 0.001 or less. And of 57 weights in the model, only 3 are not zero: "
    "G1 (-1.17, so a higher grade means less risk), failures (+0.26) and study time (-0.002)."))
cd = CategoryChartData()
cd.categories = ["G1", "study time", "failures", "paid classes", "absences"]
cd.add_series("Fall of the test ROC-AUC", [0.348, 0.001, 0.001, 0.000, 0.000])
gf = s.shapes.add_chart(XL_CHART_TYPE.COLUMN_CLUSTERED, Inches(LEFT), Inches(1.8), Inches(6.9), Inches(4.5), cd)
ch = gf.chart
style_chart(ch, 13)
ch.has_legend = False
ch.has_title = False
ch.value_axis.minimum_scale, ch.value_axis.maximum_scale = 0, 0.4
ch.value_axis.major_unit = 0.1
ch.value_axis.major_gridlines.format.line.color.rgb = rgb(SOFT)
ch.value_axis.tick_labels.number_format = "0.0"
ch.value_axis.tick_labels.number_format_is_linked = False
plot = ch.plots[0]
plot.gap_width = 60
plot.has_data_labels = True
plot.data_labels.number_format = "0.000"
plot.data_labels.number_format_is_linked = False
plot.data_labels.position = XL_LABEL_POSITION.OUTSIDE_END
plot.data_labels.font.size = Pt(14)
plot.data_labels.font.bold = True
for idx, colr in enumerate([RED, BLUE, BLUE, BLUE, BLUE]):
    pt = plot.series[0].points[idx]
    pt.format.fill.solid()
    pt.format.fill.fore_color.rgb = rgb(colr)
text(s, LEFT, 6.3, 6.9, 0.55, "Each column is shuffled in the test set, alone; the bar is how much the test ROC-AUC falls (the five largest of 31).", size=12, color=MUTED, check=False)
rect(s, 7.95, 1.85, 4.63, 2.35)
text(s, 8.05, 1.9, 4.4, 0.4, "The statement", size=18, bold=True, color=BLUE)
text(s, 8.05, 2.35, 4.4, 1.8, "The model relies on G1. Shuffle it and the test score falls by 0.348; shuffle any other column and it falls by 0.001 or less.", size=16)
rect(s, 7.95, 4.35, 4.63, 2.25)
text(s, 8.05, 4.4, 4.4, 0.4, "Inside the model", size=18, bold=True, color=BLUE)
table(s, 8.05, 4.85, 4.4, [2.2, 2.2], [["Weight (not zero)", "Value"], ["G1", "−1.170"], ["failures", "+0.264"], ["study time", "−0.002"]],
      size=14, row_h=0.4)

# 9  The experiment that changes one thing
s = new_slide("Part 2a  ·  Interpretation", "Change only G1: the risk falls from 62% to 1%", notes=(
    "About 60 seconds. This is the experiment that changes ONE thing: one test student at school GP with no past "
    "failures, G1 = 11; we change only G1. At G1 = 5 the risk is 62%; at 8, 31%; at 11, 11%; at 14, 3%; at 17, "
    "1%. The orange line is the threshold 0.2213: at G1 = 9 or lower the student is called in (risk 0.222 at 9, 0.156 at 10). We also tried "
    "other columns on the typical student: failures from 0 to 3 raises the risk from 11% to 34%; changing the "
    "school, absences, study time, alcohol or the wish to go on to higher education moved it by nothing."))
cd = CategoryChartData()
cd.categories = ["5", "8", "11", "14", "17"]
cd.add_series("Risk of failing, G1 changed alone", [0.618, 0.306, 0.107, 0.031, 0.009])
cd.add_series("Threshold 0.2213", [0.2213] * 5)
gf = s.shapes.add_chart(XL_CHART_TYPE.LINE_MARKERS, Inches(LEFT), Inches(1.8), Inches(7.4), Inches(4.8), cd)
ch = gf.chart
style_chart(ch, 13)
ch.has_title = False
ch.has_legend = True
ch.legend.position = XL_LEGEND_POSITION.BOTTOM
ch.legend.include_in_layout = False
ch.legend.font.size = Pt(13)
ch.value_axis.minimum_scale, ch.value_axis.maximum_scale = 0, 0.7
ch.value_axis.major_unit = 0.1
ch.value_axis.major_gridlines.format.line.color.rgb = rgb(SOFT)
ch.value_axis.tick_labels.number_format = "0%"
ch.value_axis.tick_labels.number_format_is_linked = False
ch.category_axis.has_title = True
ch.category_axis.axis_title.text_frame.text = "G1, the grade of the first period"
ch.category_axis.axis_title.text_frame.paragraphs[0].runs[0].font.size = Pt(13)
ch.category_axis.axis_title.text_frame.paragraphs[0].runs[0].font.bold = False
ch.category_axis.axis_title.text_frame.paragraphs[0].runs[0].font.name = FONT
risk_s, thr_s = ch.plots[0].series
risk_s.format.line.color.rgb = rgb(BLUE)
risk_s.format.line.width = Pt(3)
risk_s.smooth = False
risk_s.marker.format.fill.solid()
risk_s.marker.format.fill.fore_color.rgb = rgb(BLUE)
risk_s.data_labels.show_value = True
risk_s.data_labels.number_format = "0%"
risk_s.data_labels.number_format_is_linked = False
risk_s.data_labels.position = XL_LABEL_POSITION.ABOVE
risk_s.data_labels.font.size = Pt(13)
risk_s.data_labels.font.bold = True
thr_s.format.line.color.rgb = rgb(ORANGE)
thr_s.format.line.width = Pt(2.25)
thr_s.format.line.dash_style = MSO_LINE.DASH
thr_s.smooth = False
thr_s.marker.style = None
from pptx.enum.chart import XL_MARKER_STYLE
thr_s.marker.style = XL_MARKER_STYLE.NONE
rect(s, 8.4, 1.85, 4.18, 2.45)
text(s, 8.5, 1.9, 3.95, 0.4, "The experiment", size=18, bold=True, color=BLUE)
text(s, 8.5, 2.35, 3.95, 1.9, "One student (school GP, no past failures, G1 = 11). We change G1 and nothing else, and ask the model again.", size=17)
rect(s, 8.4, 4.45, 4.18, 2.15)
text(s, 8.5, 4.5, 3.95, 0.4, "Other columns, same way", size=18, bold=True, color=BLUE)
text(s, 8.5, 4.95, 3.95, 1.6, ["failures 0 → 3:  11% → 34%", "school, absences, study time, alcohol, higher education: no change at all"], size=16)

# 10  Mistakes and whom they fall on
s = new_slide("Part 2a  ·  The mistakes", "Two kinds of mistake, and whom they fall on", notes=(
    "About 60 seconds. False alarms: 19 of the 38 called in were not at risk. They fall on students who would "
    "have passed: they are put in the support programme without needing it. The miss: 1 of the 20 at risk. It is "
    "a student at school MS with G1 = 10, no past failures, 2 absences; the model gave 0.157, under the cut of "
    "0.2213. It falls on that student, who gets no help. Then group by group: among students who PASSED, how many "
    "were called in at each school. With the Day 2 model, MS students who passed were called in far more often "
    "(16 of 37, 43%) than GP students (12 of 73, 16%). With G1 the two schools are close: 12 of 73 (16%) and 7 of "
    "37 (19%). Small groups, so we say 'close', not 'equal'."))
rect(s, LEFT, 1.85, 3.75, 4.75)
text(s, LEFT + 0.15, 1.92, 3.5, 0.55, "19 false alarms", size=22, bold=True, color=ORANGE)
text(s, LEFT + 0.15, 2.5, 3.5, 4.0, ["19 of the 38 called in were not at risk.",
                                      "They fall on students who would have passed: they are put in the support programme without needing it, and carry the label."], size=18, spacing=1.05)
rect(s, 4.7, 1.85, 3.75, 4.75)
text(s, 4.85, 1.92, 3.5, 0.55, "1 missed", size=22, bold=True, color=RED)
text(s, 4.85, 2.5, 3.5, 4.0, ["1 of the 20 at risk was not called in: school MS, G1 = 10, no failures. Risk 0.157, under the cut of 0.2213.",
                              "It falls on that student, who gets no help."], size=18, spacing=1.05)
rect(s, 8.65, 1.85, 3.93, 4.75)
text(s, 8.8, 1.92, 3.7, 0.7, "Students who passed, but were called in", size=17, bold=True, color=BLUE)
table(s, 8.8, 2.75, 3.65, [1.05, 1.3, 1.3], [["School", "Day 2 model", "This model"], ["GP", "12 of 73", "12 of 73"], ["MS", "16 of 37", "7 of 37"]],
      size=14, row_h=0.5, hl_rows=(2,))
text(s, 8.8, 4.45, 3.7, 2.1, "With G1 the two schools are close (16% and 19%). Without it, MS was far higher (43%). Groups are small: we say close, not equal.",
     size=15, color=MUTED)

# 11  One-page report
REPORT = [
    ("1  The model and its test. ", "It proposes who needs support for the rest of the year, from the first-period grade (G1). "
                                     "Tested on 130 unseen students."),
    ("2  Results. ", "It proposed 38 students: 19 rightly, 19 not. It found 19 of the 20 at risk and missed 1."),
    ("3  The mistakes. ", "19 students who would pass get extra attention; the missed student (school MS, G1 = 10) gets none."),
    ("4  What it relies on. ", "G1, almost only: shuffling G1 lowers the test score by 0.348, any other column by 0.001 or less. "
                               "Changing only G1 from 5 to 17 takes one student's risk from 62% to 1%."),
    ("5  What we recommend. ", "Use it to open a conversation, never to decide. Ranking by G1 alone scores the same (0.948 against 0.949): "
                               "a simple rule may be enough. Only 20 students were at risk: the test says nothing about other schools."),
]
SENTENCES = [
    ("Who may ask this service, and how would you make sure?",
     "Only the school's counsellors and the head teacher, about students of their own school; each would have a personal key that the service "
     "checks, and only they may read the log, which keeps each student's answers."),
    ("Whom do the mistakes fall on?",
     "On the students: in the test, 19 of the 38 called in did not need support, and 1 of the 20 who did was missed (school MS, G1 = 10)."),
    ("Who answers for the decision, and can that person overrule the model?",
     "The head teacher, who decides who is supported and can overrule the model at any time, in either direction; our team answers for the model and its record."),
]
TABLE = [["Test: 130 students", "Count"], ["at risk", "20"], ["proposed", "38"], ["proposed, really at risk", "19"],
         ["proposed, not at risk", "19"], ["at risk, not proposed", "1"]]
words = sum(len((a + b).split()) for a, b in REPORT)
assert words <= 150, f"the report has {words} words"
s = new_slide(f"Part 2a  ·  The one-page report  ·  {words} words", "One page for a reader who never opens a notebook", notes=(
    "About 30 seconds. This is the page we give to the head teacher. At most 150 words and one table; counts, "
    "not rates; and one experiment that changes one thing. It also says, in its last line, that a simple rule "
    "may be enough: a model that is hardly better than a rule must earn its place."))
rect(s, LEFT, 1.85, 7.45, 4.8, fill=WHITE, line=LINE, radius=0.02)
text(s, LEFT + 0.2, 1.95, 7.05, 0.4, "Report to the head teacher  ·  mid-year support model", size=15, bold=True, color=BLUE)
text(s, LEFT + 0.2, 2.4, 7.05, 4.2, [[(a, {"bold": True}), (b, {})] for a, b in REPORT], size=15, spacing=1.02)
text(s, 8.5, 1.85, 4.08, 0.4, "The one table of the report", size=17, bold=True, color=NAVY)
table(s, 8.5, 2.35, 4.08, [2.2, 1.88], TABLE, size=14, row_h=0.44)
text(s, 8.5, 6.0, 4.08, 0.8, "At most 150 words and one table. Counts, not rates. One experiment that changes one thing.", size=13, color=MUTED)

# 12  Deployment
s = new_slide("Part 2b  ·  Deployment", "From the notebook to a service that checks itself", notes=(
    "About 40 seconds. We copied the service of Day 4, put our model and its label in it, and added one line to "
    "the contract by hand: G1 is an integer from 0 to 20. We started it and checked it against the notebook: the "
    "130 test students get the same risks, and the same 38 are flagged; the last line says True. Then the 7 tests "
    "of Lab 7: 7 of 7 passed. And a wrong input, G1 = 25, is refused with a sentence that names the field."))
steps = [("Our model and its label", "model + label, with the threshold and the library version", BLUE),
         ("A contract, by hand", "31 fields; one more line: G1 is an integer from 0 to 20", BLUE),
         ("Checked against the notebook", "130 students, the same 38 flagged: True", GREEN),
         ("Tests and a wrong input", "7 of 7 tests passed; G1 = 25 is refused (422)", GREEN)]
bw, gap = 2.78, 0.237
for i, (t1, t2, col) in enumerate(steps):
    x = LEFT + i * (bw + gap)
    rect(s, x, 1.85, bw, 2.55)
    circle_number(s, x + 0.15, 1.98, i + 1, fill=col)
    text(s, x + 0.05, 2.55, bw - 0.1, 0.85, t1, size=17, bold=True)
    text(s, x + 0.05, 3.35, bw - 0.1, 1.0, t2, size=14, color=MUTED)
rect(s, LEFT, 4.6, CW, 1.75, fill=NAVY)
text(s, LEFT + 0.2, 4.68, 6, 0.35, "To run it, in two windows", size=14, bold=True, color=ORANGE, check=False)
text(s, LEFT + 0.2, 5.05, CW - 0.4, 1.5, ["(mltot) ...\\project\\my_service>  python -m uvicorn app5_logged:app --port 8000",
                                          "(mltot) ...\\project\\my_page>     streamlit run teacher2.py        then open  http://localhost:8501", "Stop each one with Ctrl + C."],
     size=14, color="E2E8F0", font=MONO, check=False)

# 13  Live demo 1: the page
s = new_slide("Live demo  ·  The page for teachers", "The same student, only G1 changes: 51% then 2%", notes=(
    "Live demo, 2 minutes. Open http://localhost:8501 (the page runs on this laptop and talks to the service on "
    "port 8000). The page asks for 8 things; the other 23 answers are those of a typical student. Set G1 = 6 "
    "and press the button: 51%, above the threshold of 22%, 'Propose this student'. Set G1 = 15: 2%, below, 'No "
    "action'. The screenshots are from this very page, taken today. If the live page fails, show these."))
picture(s, "page_g1_6.png", 1.05, 1.8, h=4.75)
picture(s, "page_g1_15.png", 6.75, 1.8, h=4.75)
text(s, 1.05, 6.58, 5.1, 0.35, "G1 = 6  →  risk 51%, above 22%: proposed", size=14, bold=True, color=RED, check=False)
text(s, 6.75, 6.58, 5.1, 0.35, "G1 = 15  →  risk 2%, below 22%: no action", size=14, bold=True, color=GREEN, check=False)

# 14  Live demo 2: the service
s = new_slide("Live demo  ·  The service", "A correct request, a wrong one, and the log", notes=(
    "Live demo, 2 minutes. Open http://127.0.0.1:8000/docs, POST /predict, Try it out. First the correct "
    "student: 200 with the risk 0.934 and flagged true. Then the same student with G1 = 25: 422, and the message "
    "names the field, G1, and the limit 20. Then show the log: every request is written, including the refusal. "
    "Note that the log keeps the answers about the student; that is part of the responsibility on the next slides."))
text(s, LEFT, 1.78, 5.6, 0.35, "A correct student  \u2192  200", size=15, bold=True, color=GREEN, check=False)
w1, h1 = picture(s, "docs_ok_body.png", LEFT, 2.15, w=5.6)
y2 = 2.15 + h1 + 0.2
text(s, LEFT, y2, 5.6, 0.35, "The same student with G1 = 25  \u2192  422", size=15, bold=True, color=RED, check=False)
w2, h2 = picture(s, "docs_refused_body.png", LEFT, y2 + 0.37, w=5.6)
if y2 + 0.37 + h2 > 6.9:
    warnings.append(f"slide 14: screenshots end at {y2 + 0.37 + h2:.2f} in")
rect(s, 6.7, 1.85, 5.88, 4.75, fill=NAVY)
text(s, 6.9, 1.92, 5.5, 0.35, "The log  (predictions.jsonl)", size=14, bold=True, color=ORANGE, check=False)
text(s, 6.9, 2.35, 5.5, 3.2, ['{"time": "10:13:21",', ' "status": 200,', ' "endpoint": "/predict",', ' "risk": 0.934,', ' "flagged": true, ...}', '',
                              '{"time": "10:13:11",', ' "status": 422,', ' "endpoint": "/predict",', ' "problems": ["G1: Input should', '   be less than or equal to 20"]}'],
     size=13, color="E2E8F0", font=MONO, check=False)
text(s, 6.9, 6.0, 5.5, 0.55, "Every request is kept, with the answers about the student. Who reads the log matters.", size=13, color="CBD5E1")

# 15  Responsibility
s = new_slide("Responsibility", "Who asks, whom it affects, who answers", notes=(
    "About 60 seconds, the fifth line of Form A. Read the three sentences slowly. The model proposes; people "
    "decide. The log keeps the answers about each student, so reading it is limited too."))
cols3 = [BLUE, ORANGE, GREEN]
rows = [(q, cols3[i], a) for i, (q, a) in enumerate(SENTENCES)]
for i, (head, col, body) in enumerate(rows):
    y = 1.85 + i * 1.62
    rect(s, LEFT, y, CW, 1.48)
    rect(s, LEFT, y, 0.12, 1.48, fill=col, shape=MSO_SHAPE.RECTANGLE)
    text(s, LEFT + 0.3, y + 0.08, 3.3, 1.3, head, size=18, bold=True, color=col, anchor=MSO_ANCHOR.MIDDLE)
    text(s, LEFT + 3.7, y + 0.08, CW - 3.9, 1.35, body, size=14, anchor=MSO_ANCHOR.MIDDLE)

# 16  Recommendation, limits, question
s = new_slide("What we recommend", "Start a conversation, and ask if a rule is enough", notes=(
    "About 45 seconds. Our recommendation has three parts. Use: to open a conversation with a student, not to "
    "decide. Limits: tested on 130 students of two schools only, 20 at risk; it depends on G1, so it cannot "
    "speak before the first period is graded, and it would need a check if the grading changes. And the honest "
    "question: ranking by G1 alone scores the same in cross-validation. The model adds a threshold and a way to "
    "use other columns, but the school should decide if that is worth a service to look after. One question we "
    "would ask before using this service (Form A): who looks after the model when the grading scale changes?"))
cols = [("Use", GREEN, ["To open a conversation, never to decide.", "The counsellors see a proposal, then the student."]),
        ("Limits", ORANGE, ["Tested on 130 students of two schools; 20 were at risk.", "It speaks only once G1 exists, and relies on it almost alone.", "A change in grading needs a new test."]),
        ("Ask the school", RED, ["Ranking by G1 alone scores the same: 0.948 against 0.949.", "Is a simple rule enough, without a service to look after?"])]
cw3 = 3.78
for i, (head, col, items) in enumerate(cols):
    x = LEFT + i * (cw3 + 0.245)
    rect(s, x, 1.85, cw3, 4.0)
    text(s, x + 0.15, 1.92, cw3 - 0.3, 0.45, head, size=21, bold=True, color=col)
    text(s, x + 0.15, 2.5, cw3 - 0.3, 3.3, items, size=18, spacing=1.05)
rect(s, LEFT, 6.0, CW, 0.75, fill="FEF3C7")
text(s, LEFT + 0.2, 6.02, CW - 0.4, 0.7, "One question we would ask before using this service: who looks after the model when the grading scale changes?",
     size=15, bold=True, anchor=MSO_ANCHOR.MIDDLE)

# 17  Micro-teaching: the plan
s = new_slide("Micro-teaching  ·  15 minutes", "The step we teach: what a model relies on", notes=(
    "Start the 15 minutes here. One aim, said in the first minute: by the end, you can say which column a model "
    "relies on, and show the experiment that proves it. The room works on a running page, not on slides. "
    "Sources for another trainer: the Lab 6 guide (Step 4.3, the experiment that changes one thing) and the "
    "Colab demo of Track A, with the QR code it prints."))
rect(s, LEFT, 1.85, CW, 0.85, fill="DBEAFE")
text(s, LEFT + 0.2, 1.88, CW - 0.4, 0.8, [[("Aim.  ", {"bold": True, "color": BLUE}), ("By the end you can say which column a model relies on, and show the experiment that proves it.", {"bold": True})]],
     size=18, anchor=MSO_ANCHOR.MIDDLE)
table(s, LEFT, 2.9, CW, [1.5, 5.4, 4.93], [
    ["Minutes", "What we do", "Who does it"],
    ["0 – 1", "The aim, and the school's question", "the teacher says it"],
    ["1 – 3", "Predict first, in writing (next slide)", "everybody, alone"],
    ["3 – 8", "Change one thing on the running page, and read the risk", "the driver, the room watches"],
    ["8 – 11", "The shuffle test: G1 costs 0.348, the others 0.001", "the teacher, in the notebook"],
    ["11 – 14", "Pairs: three more changes on their own phone", "pairs, with the Colab page"],
    ["14 – 15", "The typical mistake, and the recap", "the teacher"]], size=15, row_h=0.52)

# 18  Micro-teaching: predict first
s = new_slide("Micro-teaching  ·  Predict, then look", "Predict first: what happens to the risk?", notes=(
    "Minute 1 to 3: give the room 90 seconds to write one prediction for each line BEFORE showing the answers. "
    "Then reveal them one by one on the running page. The typical student: GP, 17, no past failures, G1 = 11, "
    "risk 11%, threshold 22%. Typical mistake: believing that 31 columns means 31 things that matter. The "
    "model has 3 weights that are not zero and relies on one. What works against it: shuffle one column and "
    "watch the test score, and change one thing at a time."))
table(s, LEFT, 1.85, 7.3, [4.0, 1.5, 1.8], [
    ["Change ONE thing (the typical student, risk 11%)", "Your guess", "Answer"],
    ["G1 from 11 to 6", "", "51%"],
    ["G1 from 11 to 15", "", "2%"],
    ["failures from 0 to 3", "", "34%"],
    ["school from GP to MS", "", "11%"],
    ["absences from 2 to 20", "", "11%"],
    ["wants higher education: yes to no", "", "11%"]], size=15, row_h=0.56)
text(s, LEFT, 5.95, 7.3, 0.7, "Typical student: school GP, 17 years old, no past failures, G1 = 11. Threshold 22%.", size=13, color=MUTED)
rect(s, 8.35, 1.85, 4.23, 2.35)
text(s, 8.45, 1.9, 4.0, 0.4, "The typical mistake", size=18, bold=True, color=RED)
text(s, 8.45, 2.35, 4.0, 1.85, "“31 columns, so 31 things matter.” The model has 3 weights that are not zero, and relies on one.", size=15)
rect(s, 8.35, 4.35, 4.23, 2.3)
text(s, 8.45, 4.4, 4.0, 0.4, "What works against it", size=18, bold=True, color=GREEN)
text(s, 8.45, 4.85, 4.0, 1.75, ["Shuffle one column and watch the test score.", "Change one thing at a time, and write the guess first."], size=15)

# 19  Closing
s = new_slide("", "", dark=True, notes=(
    "About 30 seconds, then questions from the room (the other teams fill in Form A and Form B). Repeat the four "
    "things: a column beat the tuning, a rule may be enough, the record was written before the test and the "
    "result is reported as it is, and the service refuses nonsense."))
text(s, LEFT - 0.1, 1.2, CW, 0.4, "WHAT WE TAKE AWAY  ·  GROUP 1  ·  TRACK A", size=16, bold=True, color=ORANGE)
text(s, LEFT - 0.1, 1.7, CW, 1.0, "The score was not the finding.", size=40, bold=True, color=WHITE, check=False)
items = [("One column beat the tuning", "G1 raised ROC-AUC from 0.846 to 0.949; no search added anything."),
         ("A rule may be enough", "Ranking by G1 alone scores 0.948. A model must earn its place."),
         ("An honest record", "Written before the test: 19 of 20 found, 19 false alarms."),
         ("A service that refuses nonsense", "G1 = 25 gets a 422 that names the field; every request is logged.")]
for i, (a, b) in enumerate(items):
    y = 3.0 + i * 0.85
    circle_number(s, LEFT, y + 0.05, i + 1, fill=BLUE, d=0.5)
    text(s, LEFT + 0.7, y - 0.05, 5.0, 0.75, a, size=19, bold=True, color=WHITE, anchor=MSO_ANCHOR.MIDDLE, check=False)
    text(s, LEFT + 5.7, y - 0.05, 6.3, 0.75, b, size=15, color="CBD5E1", anchor=MSO_ANCHOR.MIDDLE)
text(s, LEFT - 0.1, 6.45, CW, 0.4, "Thank you.  Questions?", size=20, bold=True, color=ORANGE, check=False)

md = ["# Mid-year support model: report for the head teacher", "", "Group 1, Track A  ·  ITLML801, Day 5  ·  18 December 2026", ""]
md += [f"**{a.strip()}** {b}" + "\n" for a, b in REPORT]
md += ["| " + " | ".join(TABLE[0]) + " |", "|---|---|"] + ["| " + " | ".join(r) + " |" for r in TABLE[1:]]
md += ["", f"*({words} words, one table.)*", "", "---", "", "## Three sentences", ""]
md += [f"{i}. **{q}** {a}" + "\n" for i, (q, a) in enumerate(SENTENCES, 1)]
(HERE.parent / "my_report.md").write_text("\n".join(md))
prs.save(OUT)
print("saved", OUT.name, "|", len(prs.slides), "slides | report words:", words)
print("\n".join(warnings) if warnings else "no layout warnings")
