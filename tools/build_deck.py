"""Präsentation 1,5-Mio-Lauf (Glukose) + Gegenprobe Sepsis.

Aufruf: python build_deck.py <ausgabe.pptx> <curves.json>
"""
import json
import sys

from pptx import Presentation
from pptx.chart.data import CategoryChartData
from pptx.dml.color import RGBColor
from pptx.enum.chart import XL_CHART_TYPE, XL_MARKER_STYLE
from pptx.enum.dml import MSO_LINE_DASH_STYLE
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.util import Inches, Pt

OUT = sys.argv[1]
curves = json.load(open(sys.argv[2]))

HEAD, BODY = "Cambria", "Calibri"
DARK = RGBColor(0x0E, 0x2A, 0x33)
INK = RGBColor(0x1F, 0x2D, 0x33)
MUTED = RGBColor(0x5F, 0x6B, 0x70)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
TINT = RGBColor(0xEE, 0xF4, 0xF5)
CARD_D = RGBColor(0x17, 0x3D, 0x49)
ICE = RGBColor(0xBF, 0xDD, 0xE0)
GRID = RGBColor(0xDD, 0xE3, 0xE5)
LIGHTBAR = RGBColor(0xC9, 0xD2, 0xD5)
REFBAR = RGBColor(0x8A, 0x9A, 0xA0)
GOOD = RGBColor(0x1E, 0x8E, 0x5A)
BAD = RGBColor(0xC0, 0x39, 0x2B)
GOOD_T = RGBColor(0xE3, 0xF4, 0xEA)
BAD_T = RGBColor(0xFB, 0xE6, 0xE3)
COL = {
    "ppo_continuous": RGBColor(0x0F, 0x6E, 0x7A),
    "sac_continuous": RGBColor(0x2B, 0xB3, 0xA3),
    "ppo_discrete": RGBColor(0xE0, 0x7A, 0x5F),
    "dqn_discrete": RGBColor(0xF2, 0xA5, 0x41),
    "ensdqn_discrete": RGBColor(0xB2, 0x3A, 0x48),
    "bb": DARK,
}
TEAL, CORAL = COL["sac_continuous"], COL["ppo_discrete"]
NAMES = {
    "ppo_continuous": "PPO stufenlos",
    "ppo_discrete": "PPO Stufen",
    "sac_continuous": "SAC stufenlos",
    "dqn_discrete": "DQN Stufen",
    "ensdqn_discrete": "Ens-DQN Stufen",
}
# TIR ganzer Tag, letzte 10 % des Trainings (report.md, Mittel über Seeds)
FINAL_TIR = {"sac_continuous": 85.5, "dqn_discrete": 65.4, "ppo_continuous": 50.3, "ensdqn_discrete": 42.9,
             "ppo_discrete": 41.0}

prs = Presentation()
prs.slide_width, prs.slide_height = Inches(13.333), Inches(7.5)
BLANK = prs.slide_layouts[6]


def bg(slide, color):
    f = slide.background.fill
    f.solid()
    f.fore_color.rgb = color


def text(slide, x, y, w, h, runs, size=16, color=INK, font=BODY, bold=False, align=PP_ALIGN.LEFT,
         anchor=MSO_ANCHOR.TOP, name=None, italic=False, gap=6):
    """runs: str | Liste von Absätzen; Absatz = str oder Liste von (text, optionen)."""
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    if name:
        tb.name = name
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
    tf.vertical_anchor = anchor
    paras = [runs] if isinstance(runs, str) else runs
    for i, para in enumerate(paras):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = align
        if i > 0:
            p.space_before = Pt(gap)
        parts = [(para, {})] if isinstance(para, str) else para
        for t, o in parts:
            r = p.add_run()
            r.text = t
            r.font.name = o.get("font", font)
            r.font.size = Pt(o.get("size", size))
            r.font.bold = o.get("bold", bold)
            r.font.italic = o.get("italic", italic)
            r.font.color.rgb = o.get("color", color)
    return tb


def box(slide, x, y, w, h, fill, name=None, shape=MSO_SHAPE.ROUNDED_RECTANGLE, radius=0.08):
    s = slide.shapes.add_shape(shape, Inches(x), Inches(y), Inches(w), Inches(h))
    if name:
        s.name = name
    s.fill.solid()
    s.fill.fore_color.rgb = fill
    s.line.fill.background()
    if shape == MSO_SHAPE.ROUNDED_RECTANGLE:
        s.adjustments[0] = radius
    s.shadow.inherit = False
    return s


def dot(slide, x, y, d, color):
    return box(slide, x, y, d, d, color, shape=MSO_SHAPE.OVAL)


def arrow(slide, x, y, w, h, color=MUTED):
    return box(slide, x, y, w, h, color, shape=MSO_SHAPE.RIGHT_ARROW)


def title(slide, t, sub=None, color=INK, subcolor=MUTED):
    text(slide, 0.6, 0.45, 12.1, 0.7, t, size=32, color=color, font=HEAD, bold=True, name="Titel")
    if sub:
        text(slide, 0.6, 1.17, 12.1, 0.45, sub, size=16, color=subcolor, name="Untertitel")


def hint(slide, t, y=6.7, color=MUTED):
    text(slide, 0.6, y, 12.1, 0.45, [[("So lesen: ", {"bold": True}), (t, {})]], size=12, color=color,
         name="Lesehilfe")


def de(v, nd=1):
    return f"{v:.{nd}f}".replace(".", ",")


def legend_pair(slide, x, y, color):
    box(slide, x, y + 0.06, 0.3, 0.14, LIGHTBAR, shape=MSO_SHAPE.RECTANGLE)
    text(slide, x + 0.38, y, 1.2, 0.3, "Agent allein", size=11, color=MUTED)
    box(slide, x + 1.55, y + 0.06, 0.3, 0.14, color, shape=MSO_SHAPE.RECTANGLE)
    text(slide, x + 1.93, y, 1.6, 0.3, "mit Fallback", size=11, color=MUTED)


# ================================================================ Folie 1: Frage + Agenten
s = prs.slides.add_slide(BLANK)
bg(s, DARK)
text(s, 0.6, 0.5, 12.1, 0.9, "Die Glukose-Agenten: stufenlos oder in Stufen?", size=40, color=WHITE, font=HEAD,
     bold=True, name="Titel")
text(s, 0.6, 1.4, 12.1, 0.5,
     "5 Agenten im Glukose-Simulator · 1,5 Mio. Trainingsschritte · 2 Wiederholungen · Gegenprobe: Sepsis", size=17, color=ICE, name="Untertitel")

groups = [
    ("Stufenlos", "Dosis frei wählbar", TEAL,
     [("PPO", "lernt in Runden aus eigenen Versuchen", "ppo_continuous"),
      ("SAC", "lernt laufend aus allen bisherigen Erfahrungen", "sac_continuous")]),
    ("In Stufen", "nur 35 feste Dosen: 7 Basal-Stufen × 5 Bolus-Stufen", CORAL,
     [("PPO", "wie PPO links, nur mit festen Stufen", "ppo_discrete"),
      ("DQN", "bewertet jede der 35 Dosen einzeln", "dqn_discrete"),
      ("Ens-DQN", "5 DQN-Köpfe, wählt vorsichtig, wenn sie uneinig sind", "ensdqn_discrete")]),
]
for (gname, gdesc, gcol, agents), x0, w0 in zip(groups, [0.6, 5.0], [4.1, 7.73]):
    text(s, x0, 2.3, w0, 0.45, gname, size=24, color=gcol, font=HEAD, bold=True)
    text(s, x0, 2.78, w0, 0.4, gdesc, size=15, color=ICE)
    n = len(agents)
    cw = (w0 - 0.3 * (n - 1)) / n
    for i, (an, ad, key) in enumerate(agents):
        cx = x0 + i * (cw + 0.3)
        box(s, cx, 3.35, cw, 1.75, CARD_D, name=f"Karte {an} {gname}")
        dot(s, cx + 0.25, 3.6, 0.3, COL[key])
        text(s, cx + 0.7, 3.55, cw - 0.9, 0.4, an, size=21, color=WHITE, bold=True)
        text(s, cx + 0.25, 4.1, cw - 0.5, 0.9, ad, size=14, color=ICE)

box(s, 0.6, 5.45, 12.13, 1.45, CARD_D, name="TIR-Erklärung")
text(s, 0.9, 5.6, 1.6, 1.15, "TIR", size=44, color=TEAL, font=HEAD, bold=True, anchor=MSO_ANCHOR.MIDDLE)
text(s, 2.6, 5.6, 9.9, 1.15, [
    [("Hauptkennzahl: Anteil des Tages, in dem der Blutzucker im Zielbereich 70–180 mg/dl liegt. Höher ist besser.",
      {"color": WHITE, "bold": True})],
    [("Bricht ein Tag wegen Unter- oder Überzucker ab, zählt der Rest als verfehlt. "
      "Messlatte: klassischer Basal-Bolus-Regler (BB) mit 89 %.", {})],
], size=15, color=ICE, anchor=MSO_ANCHOR.MIDDLE)
s.notes_slide.notes_text_frame.text = (
    "Frage: Macht es einen Unterschied, ob der Agent Insulin stufenlos oder in festen Stufen dosiert? "
    "Zwei faire Paare: PPO stufenlos gegen PPO in Stufen (gleicher Algorithmus) und SAC gegen DQN (jeweils der "
    "Standard-Algorithmus für den Aktionsraum). Dazu ein Ensemble-DQN nach der Idee aus dem probly-Fork. "
    "Simulation: simglucose, ein Tag = 480 Messungen alle 3 Minuten. Alle Agenten starten mit derselben "
    "Verteilung der Dosen und nutzen dasselbe probly-Sicherheitsnetz.")

# ================================================================ Folie 2: Dynamikmodell mit probly in 5 Schritten
s = prs.slides.add_slide(BLANK)
bg(s, WHITE)
title(s, "probly im Training: das Dynamik-Ensemble in 5 Schritten",
      sub="Gilt für alle 5 Agenten gleich. probly misst, wie sicher sich das Modell über den nächsten Schritt ist.")
steps = [
    ("Sammeln", "jeder Schritt",
     "Zustand + Insulin → wie ändert sich der Blutzucker (CGM)? Kommt in einen Puffer.", "–"),
    ("Ensemble trainieren", "alle 1.000 Schritte",
     "Gauß-Netz sagt Mittel und Streuung der CGM-Änderung voraus, 5-fach.", "probly.method.ensemble"),
    ("Unsicherheit messen", "jeder Schritt, ab 5.000",
     "Die 5 Vorhersagen zerlegt in Rauschen (aleatorisch) und Unwissen (epistemisch).",
     ["representer +", "SecondOrderVariance-", "Decomposition"]),
    ("Neugier-Bonus", "jeder Schritt",
     "Belohnung + 0,05 × epistemische Unsicherheit: Unbekanntes lockt.", "epistemisch"),
    ("Fallback", "wenn sehr unsicher",
     "Über dem 95-%-Quantil übernimmt der BB-Regler die Dosis (≈ 5 % der Schritte).", "epistemisch"),
]
CW, GAPX, CY, CH = 2.25, 0.22, 1.9, 3.7
for i, (head, when, body, call) in enumerate(steps):
    x = 0.6 + i * (CW + GAPX)
    col = COL["ppo_continuous"] if i < 3 else (TEAL if i == 3 else COL["ensdqn_discrete"])
    box(s, x, CY, CW, CH, TINT, name=f"Schritt {i + 1}")
    dot(s, x + 0.2, CY + 0.2, 0.5, col)
    text(s, x + 0.2, CY + 0.2, 0.5, 0.5, str(i + 1), size=20, color=WHITE, bold=True, align=PP_ALIGN.CENTER,
         anchor=MSO_ANCHOR.MIDDLE)
    text(s, x + 0.2, CY + 0.85, CW - 0.4, 0.65, head, size=17, bold=True, font=HEAD)
    box(s, x + 0.2, CY + 1.5, CW - 0.4, 0.34, WHITE, radius=0.4)
    text(s, x + 0.2, CY + 1.5, CW - 0.4, 0.34, when, size=12, color=col, bold=True, align=PP_ALIGN.CENTER,
         anchor=MSO_ANCHOR.MIDDLE)
    text(s, x + 0.2, CY + 2.0, CW - 0.4, 1.0, body, size=13, color=MUTED)
    if call != "–":
        text(s, x + 0.2, CY + 2.98, CW - 0.4, 0.66, call, size=11, color=col, font="Consolas", bold=True, gap=0)
    if i < 4:
        arrow(s, x + CW + 0.02, CY + 0.32, GAPX - 0.04, 0.26, LIGHTBAR)
# Klammer: Schritte 4 + 5 = Wirkung aufs RL
text(s, 0.6 + 3 * (CW + GAPX), CY + CH + 0.1, 2 * CW + GAPX, 0.35, "↑ hier wirkt probly auf das Verhalten des Agenten",
     size=12, color=MUTED, bold=True, align=PP_ALIGN.CENTER)
box(s, 0.6, 6.15, 12.13, 0.75, DARK, name="Q-Ensemble")
text(s, 0.9, 6.15, 11.6, 0.75, [[("Zusätzlich nur im Ens-DQN: ", {"bold": True, "color": COL["dqn_discrete"]}),
                                 ("5 Q-Köpfe, softmax(Q) → probly quantify. Im Test vorsichtig: "
                                  "argmax(Mittel − 1 × Streuung der Köpfe).", {"color": WHITE})]], size=15,
     anchor=MSO_ANCHOR.MIDDLE)
s.notes_slide.notes_text_frame.text = (
    "glucose_rl/uncertainty.py und callbacks.py. 1) Jeder Übergang (Beobachtung, Insulin → CGM-Änderung) kommt in "
    "einen Puffer. 2) Alle 1.000 Umgebungsschritte 200 Gradientenschritte: ein Gauß-Netz (Mittel, Varianz), "
    "mit probly.method.ensemble zu 5 unabhängig initialisierten Mitgliedern gemacht. Danach wird die "
    "Referenz-Unsicherheit neu berechnet. 3) Ab 5.000 Schritten (Warmup) erzeugt probly.representer eine "
    "Stichprobe aus den 5 Gauß-Verteilungen, SecondOrderVarianceDecomposition zerlegt die Varianz in aleatorisch "
    "und epistemisch. 4) Explorations-Bonus beta 0,05, normiert mit der mittleren Referenz-Unsicherheit, begrenzt "
    "auf 3. 5) Liegt die epistemische Unsicherheit über dem 95-%-Quantil der Referenz, handelt der "
    "Basal-Bolus-Regler; im Replay-Puffer steht die tatsächlich ausgeführte Aktion. "
    "Ens-DQN (ensemble_dqn.py): Idee aus dem probly-Fork experiments/rl_uncertainty, K = 5 Köpfe mit "
    "Bootstrap-Masken, softmax(Q) als TorchCategoricalDistributionSample, Zerlegung mit quantify.")


# ================================================================ Folie 3: Scorecard TIR + Fallback
s = prs.slides.add_slide(BLANK)
bg(s, WHITE)
title(s, "Im Test: SAC mit Fallback ist fast so gut wie der Regler",
      sub="Testpatienten, je 5 Tage, Mittel über 2 Wiederholungen")
rows = [  # name, key, TIR allein, TIR mit Fallback, Fallback-Anteil, Schritte mit Fallback
    ("BB-Regler (Messlatte)", "bb", 89.3, None, None, 475.8),
    ("SAC stufenlos", "sac_continuous", 80.2, 87.0, 4.5, 472.4),
    ("DQN Stufen", "dqn_discrete", 75.2, 74.1, 6.5, 420.4),
    ("Ens-DQN Stufen", "ensdqn_discrete", 62.7, 63.1, 3.2, 372.7),
    ("PPO stufenlos", "ppo_continuous", 58.1, 59.4, 4.7, 415.9),
    ("PPO Stufen", "ppo_discrete", 45.9, 47.6, 5.5, 285.5),
]
X_NAME, X_BAR, BAR_W = 0.6, 3.3, 4.0
X_EFF, X_FB, X_H = 8.45, 9.95, 11.35
hy = 1.85
for x_, w_, t_ in [(X_NAME, 2.6, "Agent"), (X_BAR, 4.9, "TIR über den ganzen Tag"),
                   (X_EFF, 1.4, "Fallback-Effekt"), (X_FB, 1.4, "Fallback greift"),
                   (X_H, 1.5, "Tag überstanden")]:
    text(s, x_, hy, w_, 0.35, t_, size=13, color=MUTED, bold=True)
legend_pair(s, X_BAR, hy + 0.36, COL["ppo_continuous"])
ry = 2.6
RH = 0.68
for i, (name, key, a, f, fb, nsteps) in enumerate(rows):
    if i % 2 == 0:
        box(s, 0.45, ry - 0.06, 12.43, RH, TINT, shape=MSO_SHAPE.RECTANGLE, name=f"Zeile {i + 1}")
    dot(s, X_NAME, ry + 0.17, 0.2, COL[key])
    text(s, X_NAME + 0.32, ry + 0.05, 2.4, 0.45, name, size=15, bold=(key in ("bb", "sac_continuous")),
         anchor=MSO_ANCHOR.MIDDLE)
    if f is None:
        box(s, X_BAR, ry + 0.11, BAR_W * a / 100, 0.32, COL[key], shape=MSO_SHAPE.RECTANGLE)
        text(s, X_BAR + BAR_W * a / 100 + 0.08, ry + 0.05, 1.2, 0.45, f"{de(a, 0)} %", size=15, bold=True,
             anchor=MSO_ANCHOR.MIDDLE)
        text(s, X_EFF, ry + 0.05, 1.05, 0.45, "–", size=15, color=MUTED, align=PP_ALIGN.CENTER,
             anchor=MSO_ANCHOR.MIDDLE)
        text(s, X_FB, ry + 0.05, 1.2, 0.45, "–", size=15, color=MUTED, anchor=MSO_ANCHOR.MIDDLE)
    else:
        box(s, X_BAR, ry + 0.06, BAR_W * a / 100, 0.17, LIGHTBAR, shape=MSO_SHAPE.RECTANGLE)
        box(s, X_BAR, ry + 0.26, BAR_W * f / 100, 0.22, COL[key], shape=MSO_SHAPE.RECTANGLE)
        text(s, X_BAR + BAR_W * max(a, f) / 100 + 0.08, ry + 0.05, 1.3, 0.45,
             [[(f"{de(f, 0)} %", {"bold": True}), (f"  ({de(a, 0)})", {"color": MUTED, "size": 12})]], size=15,
             anchor=MSO_ANCHOR.MIDDLE)
        d = f - a
        box(s, X_EFF, ry + 0.09, 1.05, 0.36, GOOD_T if d >= 0 else BAD_T, radius=0.3)
        text(s, X_EFF, ry + 0.09, 1.05, 0.36, ("+" if d >= 0 else "−") + de(abs(d)), size=15, bold=True,
             color=GOOD if d >= 0 else BAD, align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE)
        text(s, X_FB, ry + 0.05, 1.2, 0.45, f"{de(fb)} %", size=15, anchor=MSO_ANCHOR.MIDDLE)
    text(s, X_H, ry + 0.05, 1.5, 0.45, [[(de(nsteps * 3 / 60), {"bold": True}),
                                         (" von 24 h", {"color": MUTED, "size": 12})]],
         size=15, anchor=MSO_ANCHOR.MIDDLE)
    ry += RH
hint(s, "„Fallback greift“ = Anteil der Schritte, in denen probly den BB-Regler einspringen lässt. "
        "SAC gewinnt 7 Punkte, DQN verliert leicht (Tage enden früher).")
s.notes_slide.notes_text_frame.text = (
    "TIR = Anteil des ganzen Tages im Bereich 70–180 mg/dl. Grauer Balken = Agent allein, farbiger Balken = "
    "derselbe Agent mit probly-Fallback. Tag überstanden = Stunden bis zum Abbruch (mit Fallback). "
    "Ens-DQN hier mit vorsichtiger Aktionswahl; ohne Vorsicht nur 38 % TIR (Unterzucker 7,5 % statt 4,3 %). "
    "Unterzucker (<70) Agent allein: SAC 0,7 %, DQN 1,0 %, PPO stufenlos 4,0 %, Ens-DQN 4,3 %, PPO Stufen 7,1 %. "
    "SAC gegen DQN, beide mit Fallback: gepaart signifikant (p = 0,003).")

# ================================================================ Folie 4: Lernkurven + TIR am Ende
s = prs.slides.add_slide(BLANK)
bg(s, WHITE)
title(s, "Im Training: SAC lernt am schnellsten und am besten",
      sub="TIR über den ganzen Tag während 1,5 Mio. Trainingsschritten, Mittel über 2 Wiederholungen")
text(s, 0.6, 1.85, 7.6, 0.35, "Lernkurven aller Agenten", size=15, bold=True)
cd = CategoryChartData()
tsteps = list(range(25000, 1500001, 25000))
cd.categories = [de(t / 1e6, 2) if t % 250000 == 0 else "" for t in tsteps]
order = ["sac_continuous", "dqn_discrete", "ppo_continuous", "ppo_discrete", "ensdqn_discrete"]
for k in order:
    cd.add_series(NAMES[k], curves[k])
gf = s.shapes.add_chart(XL_CHART_TYPE.LINE, Inches(0.5), Inches(2.25), Inches(7.7), Inches(4.35), cd)
gf.name = "Lernkurven"
ch = gf.chart
ch.has_legend = True
ch.legend.include_in_layout = False
from pptx.enum.chart import XL_LEGEND_POSITION
ch.legend.position = XL_LEGEND_POSITION.BOTTOM
ch.legend.font.size = Pt(12)
ch.legend.font.name = BODY
ch.legend.font.color.rgb = INK
va = ch.value_axis
va.minimum_scale, va.maximum_scale, va.major_unit = 0, 100, 25
va.has_major_gridlines = True
va.major_gridlines.format.line.color.rgb = GRID
va.format.line.fill.background()
va.tick_labels.number_format = '0" %"'
va.tick_labels.number_format_is_linked = False
ca = ch.category_axis
ca.format.line.color.rgb = GRID
ca.has_title = True
ca.axis_title.text_frame.text = "Trainingsschritte in Millionen"
for ax in (va, ca):
    ax.tick_labels.font.size = Pt(12)
    ax.tick_labels.font.color.rgb = MUTED
    ax.tick_labels.font.name = BODY
r = ca.axis_title.text_frame.paragraphs[0].runs[0]
r.font.size, r.font.bold, r.font.color.rgb, r.font.name = Pt(12), False, MUTED, BODY
for ser, k in zip(ch.plots[0].series, order):
    ser.smooth = True
    ser.marker.style = XL_MARKER_STYLE.NONE
    ln = ser.format.line
    ln.color.rgb = COL[k]
    ln.width = Pt(3)
    if k.endswith("discrete"):
        ln.dash_style = MSO_LINE_DASH_STYLE.DASH

# rechts: TIR aller Agenten am Ende des Trainings
RX, RW = 8.65, 4.08
box(s, RX - 0.2, 1.8, RW + 0.4, 4.85, TINT, name="TIR am Ende", radius=0.04)
text(s, RX, 1.95, RW, 0.35, "TIR am Ende des Trainings", size=15, bold=True)
text(s, RX, 2.3, RW, 0.3, "letzte 10 % der Schritte", size=12, color=MUTED)
BW = 2.6
by = 2.85
for k in sorted(order, key=lambda k: -FINAL_TIR[k]):
    v = FINAL_TIR[k]
    text(s, RX, by, RW, 0.3, NAMES[k], size=13, bold=(k == "sac_continuous"))
    box(s, RX, by + 0.33, BW * v / 100, 0.3, COL[k], shape=MSO_SHAPE.RECTANGLE)
    lx = RX + BW * v / 100 + 0.08
    if v > 75:  # Beschriftung sonst auf der BB-Linie
        lx = RX + BW * 0.893 + 0.1
    text(s, lx, by + 0.29, 0.9, 0.38, f"{de(v, 0)} %", size=14, bold=True,
         anchor=MSO_ANCHOR.MIDDLE)
    by += 0.74
# Messlatte BB-Regler als Linie
mx = RX + BW * 0.893
box(s, mx, 2.9, 0.025, 3.6, DARK, shape=MSO_SHAPE.RECTANGLE, name="BB-Linie")
text(s, mx - 0.8, 2.6, 1.6, 0.28, "BB-Regler 89 %", size=11, color=DARK, bold=True, align=PP_ALIGN.CENTER)
hint(s, "durchgezogen = stufenlos, gestrichelt = Stufen. Nur SAC übersteht ab ~120.000 Schritten ganze Tage; "
        "Stufen liegen 20 (DQN) bzw. 9 (PPO) Punkte hinter stufenlos.")
s.notes_slide.notes_text_frame.text = (
    "Werte über den ganzen Tag: Bricht eine Episode ab, zählt die restliche Zeit als verfehlt. Kurven geglättet "
    "(gleitendes Mittel über 25.000 Schritte), Mittel über 2 Seeds. TIR am Ende = Mittel der letzten 10 % des "
    "Trainings. Lerngeschwindigkeit (Fläche unter der Kurve): SAC 83 %, DQN 54 %, PPO stufenlos 50 %, "
    "PPO Stufen 41 %, Ens-DQN 37 %. Fallback im Training: SAC 4,9 %, PPO stufenlos 4,8 %, PPO Stufen 5,4 %, "
    "DQN 5,5 %, Ens-DQN 6,7 %. Ens-DQN schwankt, weil er im Training ohne Vorsicht wählt.")


# ================================================================ Folie 5: Glukose vs. Sepsis + Probleme
s = prs.slides.add_slide(BLANK)
bg(s, WHITE)
title(s, "Von Glukose zu Sepsis: drei Anpassungen nötig",
      sub="ICU-Sepsis (Choudhary et al., 2024): 716 Patientenzustände aus echten Intensivdaten")
cmp_rows = [
    ("Aufgabe", "Insulin, alle 3 min", "Infusion + Kreislaufmittel, alle 4 h"),
    ("Aktionen", "stufenlos oder 35 Stufen", "25 Stufen, nicht alle erlaubt"),
    ("Belohnung", "jeden Schritt", "nur am Ende: überlebt = 1"),
    ("Kennzahl", "TIR", "Überlebenswahrscheinlichkeit"),
    ("Agenten", "PPO, SAC, DQN, Ens-DQN", "DQN (SB3 + Paper-Nachbau)"),
    ("probly sagt voraus", "Blutzucker-Änderung", "SOFA-Score-Änderung"),
    ("Fallback", "BB-Regler (89 %)", "häufigste Ärzte-Aktion (79 %)"),
]
TX, TL, TG, TS = 0.6, 1.65, 1.95, 2.3   # x, Breite Label, Breite Glukose, Breite Sepsis
hy = 1.85
text(s, TX + TL, hy, TG, 0.35, "Glukose", size=15, bold=True, color=COL["ppo_continuous"])
text(s, TX + TL + TG + 0.1, hy, TS, 0.35, "Sepsis", size=15, bold=True, color=COL["dqn_discrete"])
ry = 2.3
for i, (lab, g, sp) in enumerate(cmp_rows):
    if i % 2 == 0:
        box(s, 0.45, ry - 0.04, TL + TG + TS + 0.25, 0.52, TINT, shape=MSO_SHAPE.RECTANGLE, name=f"Vergleich {i + 1}")
    text(s, TX, ry, TL - 0.1, 0.48, lab, size=13, bold=True, color=MUTED, anchor=MSO_ANCHOR.MIDDLE)
    text(s, TX + TL, ry, TG - 0.1, 0.48, g, size=13, anchor=MSO_ANCHOR.MIDDLE)
    text(s, TX + TL + TG + 0.1, ry, TS - 0.1, 0.48, sp, size=13, anchor=MSO_ANCHOR.MIDDLE)
    ry += 0.52

PX, PW = 6.85, 5.88
text(s, PX, hy, PW, 0.35, "Was ich nicht direkt übernehmen konnte", size=15, bold=True, color=BAD)
probs = [
    ("Aktionsmaske", "Nicht jede Behandlung ist in den Daten belegt. Ohne Maske wählt DQN meist unerlaubte "
                     "Aktionen und lernt nichts.", "Maske bei Wahl, Zufallsaktion und Ziel", "≈ +3 Punkte"),
    ("Lernrate 1e-3 → 1e-4", "Die Aktionen unterscheiden sich im Wert nur um 0,2–1 Punkt. Bei 1e-3 ist das "
                             "Netz-Rauschen größer, die Rangfolge wird zufällig.", "10× kleinere Lernrate",
     "78,5 → 82,6 %"),
    ("Neugier-Bonus", "Belohnung kommt nur am Ende. Ein konstanter Bonus bläht die Q-Werte stärker auf als "
                      "die Abstände zwischen den Aktionen.", "β 0,05 → 0,005, abklingend", "≈ +1 Punkt"),
]
py = 2.3
PH = 1.2
for i, (head, why, fix, eff) in enumerate(probs):
    box(s, PX, py, PW, PH, BAD_T, name=f"Problem {i + 1}")
    dot(s, PX + 0.18, py + 0.17, 0.38, BAD)
    text(s, PX + 0.18, py + 0.17, 0.38, 0.38, str(i + 1), size=15, color=WHITE, bold=True, align=PP_ALIGN.CENTER,
         anchor=MSO_ANCHOR.MIDDLE)
    text(s, PX + 0.7, py + 0.12, 3.3, 0.4, head, size=16, bold=True, font=HEAD)
    box(s, PX + PW - 1.55, py + 0.15, 1.4, 0.34, WHITE, radius=0.4)
    text(s, PX + PW - 1.55, py + 0.15, 1.4, 0.34, eff, size=12, bold=True, color=GOOD, align=PP_ALIGN.CENTER,
         anchor=MSO_ANCHOR.MIDDLE)
    text(s, PX + 0.7, py + 0.55, PW - 0.9, 0.7, [[(why + " ", {"color": MUTED}), ("Lösung: ", {"bold": True}),
                                                  (fix + ".", {})]], size=12)
    py += PH + 0.1
box(s, 0.6, 6.3, 12.13, 0.62, DARK, name="Zusammen")
text(s, 0.9, 6.3, 11.6, 0.62, [[("Zusammen: ", {"bold": True, "color": TEAL}),
                                 ("Maske + Lernrate heben den SB3-DQN von 77,9 % (≈ Zufall) auf 86,5 % Überleben. "
                                  "Optimum: 87,5 %.", {"color": WHITE})]], size=15, anchor=MSO_ANCHOR.MIDDLE)
s.notes_slide.notes_text_frame.text = (
    "Projekt sepsis_rl. ICU-Sepsis ist ein vereinfachtes MDP aus MIMIC-III, kein klinisches System. "
    "Aktionsmaske: info['admissible_actions']; unzulässige Aktionen haben als Übergang das Mittel der zulässigen und "
    "sind deshalb nie die beste Wahl. Ohne Maske waren nur 11 % der Greedy-Aktionen zulässig. Paper-DQN ohne Maske "
    "0,794 gegen mit Maske 0,825 (Ablation, 200.000 Episoden). "
    "Lernrate: unter Q* Median-Abstand beste − zweitbeste Aktion 0,002, im Mittel beste − mittlere 0,01. "
    "SB3-MLP mit lr 1e-3: 0,785, mit 1e-4: 0,826 (maskiert 0,834), jeweils nach 200.000 Episoden. "
    "Bonus: Belohnung nur am Episodenende, deshalb beta 0,005 statt 0,05; konstant hebt er die Q-Werte um ca. 0,03. "
    "Huber gegen MSE, Gradient-Clipping und Initialisierung spielen kaum eine Rolle. "
    "Endwerte 3 Seeds, 500.000 Episoden: SB3-DQN alt 0,779, mit Maske + lr 1e-4 0,865.")

# ================================================================ Folie 6: Ergebnis Sepsis
s = prs.slides.add_slide(BLANK)
bg(s, WHITE)
title(s, "Sepsis: DQN fast optimal, probly kostet 2–3 Punkte",
      sub="Überlebenswahrscheinlichkeit, exakt berechnet, Mittel über 3 Wiederholungen à 500.000 Episoden")
srows = [  # name, Wert Agent, Wert mit Fallback, Farbe, fett
    ("Optimal (berechnet)", 87.5, None, DARK, False),
    ("SB3-DQN, Maske + lr 1e-4", 86.5, None, COL["dqn_discrete"], True),
    ("Paper-DQN (Nachbau)", 85.9, None, COL["dqn_discrete"], False),
    ("+ probly, ohne Bonus", 85.0, 84.3, COL["ppo_continuous"], False),
    ("+ probly, Bonus abklingend", 84.7, 84.4, COL["ppo_continuous"], False),
    ("+ probly, Bonus konstant", 84.0, 83.8, COL["ppo_continuous"], False),
    ("Ärzte-Regel (= Fallback)", 78.7, None, REFBAR, False),
    ("SB3-DQN Standard (ohne Maske, 1e-3)", 77.9, None, CORAL, False),
]
LO, HI = 75.0, 90.0
NX, SX, SW = 0.6, 4.1, 4.0
text(s, NX, 1.85, 8.4, 0.35, "Achse beginnt bei 75 % (Zufall: 78 %)", size=13, color=MUTED, bold=True)
legend_pair(s, SX, 2.22, COL["ppo_continuous"])
ry = 2.62
RH = 0.5
for i, (name, a, f, c, b) in enumerate(srows):
    if i % 2 == 0:
        box(s, 0.45, ry - 0.02, 8.85, RH, TINT, shape=MSO_SHAPE.RECTANGLE, name=f"Sepsis Zeile {i + 1}")
    text(s, NX, ry, 3.4, 0.46, name, size=14, bold=b, anchor=MSO_ANCHOR.MIDDLE)
    wa = SW * (a - LO) / (HI - LO)
    if f is None:
        box(s, SX, ry + 0.08, wa, 0.3, c, shape=MSO_SHAPE.RECTANGLE)
        lbl = [[(f"{de(a)} %", {"bold": True})]]
    else:
        box(s, SX, ry + 0.04, wa, 0.15, LIGHTBAR, shape=MSO_SHAPE.RECTANGLE)
        box(s, SX, ry + 0.22, SW * (f - LO) / (HI - LO), 0.2, c, shape=MSO_SHAPE.RECTANGLE)
        lbl = [[(f"{de(f)} %", {"bold": True}), (f"  ({de(a)})", {"color": MUTED, "size": 12})]]
    text(s, SX + wa + 0.08, ry, 1.5, 0.46, lbl, size=14, anchor=MSO_ANCHOR.MIDDLE)
    ry += RH
# rechte Spalte: Kernaussagen
KX, KW = 9.65, 3.08
facts = [
    ("Lerntempo", "≥ 85 % ab ca. 150.000 Episoden, mit probly ca. 10.000 später."),
    ("Fallback greift", "in 13–14 % der Zustände (8 % der Schritte im Training)."),
    ("Warum schlechter?", "Ersatz (79 %) ist schwächer als der Agent. Und wo er greift, probiert der Agent "
                          "seine eigene Aktion nie aus."),
]
fy = 1.85
for head, body in facts:
    box(s, KX, fy, KW, 1.35, TINT, name=f"Fakt {head}")
    text(s, KX + 0.2, fy + 0.12, KW - 0.4, 1.15, [[(head, {"bold": True, "size": 15})],
                                                    [(body, {"color": MUTED})]], size=13, gap=3)
    fy += 1.5
hint(s, "grau = Agent allein, farbig = mit Fallback. Bei Glukose hilft der Fallback (Ersatz 89 % > Agent), "
        "bei Sepsis kostet er (Ersatz 79 % < Agent).")
s.notes_slide.notes_text_frame.text = (
    "Werte j_greedy_masked bzw. j_agent_fallback, exakt aus der bekannten Dynamik. "
    "SB3-DQN mit Maske und lr 1e-4: 0,865 ± 0,001. Paper-DQN: 0,859 (Paper: 0,86). "
    "Mit probly-Dynamikmodell (Ziel: SOFA-Änderung): Bonus konstant 0,840/0,838, abklingend 0,847/0,844, ohne Bonus "
    "0,850/0,843 (Agent allein / mit Fallback). Erste Episode mit J ≥ 0,85: 150–155k ohne, 160–165k mit probly. "
    "Ablation: konstanter Bonus erklärt ca. 0,010 des Verlusts, der Fallback im Training ca. 0,015. "
    "Expert-Policy aus den Daten 0,782, häufigste Ärzte-Aktion 0,787, Zufall 0,780, optimal 0,875. "
    "Laufzeit 19 min ohne, 82–92 min mit Dynamikmodell.")


prs.save(OUT)
print("saved", OUT)
