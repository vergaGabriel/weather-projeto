# -*- coding: utf-8 -*-
"""
Monta a apresentação .pptx da Hipótese da Cascata Abiótica-Biótica (CAB).
Usa os gráficos reais (imagens/) + ícones e infográficos customizados
(imagens/apresentacao/). Divisão para 4 apresentadores.
"""
import os
from pptx import Presentation
from pptx.util import Inches, Pt, Emu
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.enum.shapes import MSO_SHAPE
from PIL import Image

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
IMG = os.path.join(BASE, "imagens")
AP = os.path.join(IMG, "apresentacao")

# ---- Paleta ----
VERDE   = RGBColor(0x1B, 0x5E, 0x20)
VERDE2  = RGBColor(0x2E, 0x7D, 0x32)
VERDE3  = RGBColor(0x66, 0xBB, 0x6A)
TERRA   = RGBColor(0x6D, 0x4C, 0x41)
LARANJA = RGBColor(0xE6, 0x51, 0x00)
VERM    = RGBColor(0xC6, 0x28, 0x28)
ROXO    = RGBColor(0x6A, 0x1B, 0x9A)
AZUL    = RGBColor(0x15, 0x65, 0xC0)
CINZA   = RGBColor(0x37, 0x47, 0x4F)
CLARO   = RGBColor(0xF5, 0xF1, 0xE6)
BRANCO  = RGBColor(0xFF, 0xFF, 0xFF)
CINZA_C = RGBColor(0x90, 0xA4, 0xAE)

prs = Presentation()
prs.slide_width = Inches(13.333)
prs.slide_height = Inches(7.5)
SW, SH = prs.slide_width, prs.slide_height
BLANK = prs.slide_layouts[6]


# ----------------- helpers -----------------
def slide():
    return prs.slides.add_slide(BLANK)


def rect(s, x, y, w, h, fill, line=None, shape=MSO_SHAPE.RECTANGLE, line_w=None):
    sp = s.shapes.add_shape(shape, Inches(x), Inches(y), Inches(w), Inches(h))
    if fill is None:
        sp.fill.background()
    else:
        sp.fill.solid(); sp.fill.fore_color.rgb = fill
    if line is None:
        sp.line.fill.background()
    else:
        sp.line.color.rgb = line
        sp.line.width = Pt(line_w or 1)
    sp.shadow.inherit = False
    return sp


def txt(s, x, y, w, h, text, size=18, color=CINZA, bold=False, align=PP_ALIGN.LEFT,
        anchor=MSO_ANCHOR.TOP, italic=False, font="Calibri", line_sp=1.0):
    tb = s.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = tb.text_frame; tf.word_wrap = True
    tf.vertical_anchor = anchor
    tf.margin_left = Pt(2); tf.margin_right = Pt(2)
    tf.margin_top = Pt(1); tf.margin_bottom = Pt(1)
    lines = text.split("\n")
    for i, ln in enumerate(lines):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = align
        p.line_spacing = line_sp
        r = p.add_run(); r.text = ln
        f = r.font
        f.size = Pt(size); f.bold = bold; f.italic = italic
        f.color.rgb = color; f.name = font
    return tb


def bullets(s, x, y, w, h, items, size=16, color=CINZA, gap=6, marker="•  ", bold_first=False):
    tb = s.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = tb.text_frame; tf.word_wrap = True
    for i, it in enumerate(items):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.space_after = Pt(gap); p.line_spacing = 1.05
        bold = it.startswith("**")
        clean = it.replace("**", "")
        r = p.add_run(); r.text = marker + clean
        f = r.font; f.size = Pt(size); f.color.rgb = color; f.name = "Calibri"
        f.bold = bold or (bold_first and i == 0)
    return tb


def pic(s, path, x, y, w=None, h=None):
    kw = {}
    if w: kw["width"] = Inches(w)
    if h: kw["height"] = Inches(h)
    return s.shapes.add_picture(path, Inches(x), Inches(y), **kw)


def pic_fit(s, path, x, y, maxw, maxh, align="center", valign="middle"):
    """Insere imagem mantendo proporção dentro da caixa (maxw x maxh)."""
    iw, ih = Image.open(path).size
    ar = iw / ih
    w, h = maxw, maxw / ar
    if h > maxh:
        h, w = maxh, maxh * ar
    if align == "center":
        x = x + (maxw - w) / 2
    elif align == "right":
        x = x + (maxw - w)
    if valign == "middle":
        y = y + (maxh - h) / 2
    elif valign == "bottom":
        y = y + (maxh - h)
    return s.shapes.add_picture(path, Inches(x), Inches(y), Inches(w), Inches(h)), w, h


def fundo(s, cor=BRANCO):
    rect(s, -0.1, -0.1, 13.5, 7.7, cor)


def faixa_topo(s, titulo, kicker=None, cor=VERDE, num=None):
    """Cabeçalho padrão de slide de conteúdo."""
    rect(s, 0, 0, 13.333, 1.18, cor)
    rect(s, 0, 1.18, 13.333, 0.08, VERDE3)
    if kicker:
        txt(s, 0.55, 0.12, 11, 0.35, kicker.upper(), size=12, color=RGBColor(0xC8,0xE6,0xC9), bold=True)
    txt(s, 0.55, 0.40, 11.5, 0.72, titulo, size=26, color=BRANCO, bold=True,
        anchor=MSO_ANCHOR.MIDDLE if not kicker else MSO_ANCHOR.TOP)
    if num:
        rect(s, 12.35, 0.30, 0.6, 0.6, None, line=BRANCO, shape=MSO_SHAPE.OVAL, line_w=1.5)
        txt(s, 12.35, 0.30, 0.6, 0.6, num, size=16, color=BRANCO, bold=True,
            align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE)


def rodape(s, parte):
    txt(s, 0.55, 7.05, 9, 0.35, "AgroIntelligence v4  •  Hipótese da Cascata Abiótica-Biótica",
        size=9, color=CINZA_C)
    txt(s, 9.5, 7.05, 3.28, 0.35, parte, size=9, color=CINZA_C, align=PP_ALIGN.RIGHT, bold=True)


def card_icone(s, x, y, w, h, icon, titulo, sub, cor):
    rect(s, x, y, w, h, BRANCO, line=RGBColor(0xE0,0xE0,0xE0), line_w=1,
         shape=MSO_SHAPE.ROUNDED_RECTANGLE)
    rect(s, x, y, 0.12, h, cor, shape=MSO_SHAPE.ROUNDED_RECTANGLE)
    if icon and os.path.exists(icon):
        pic(s, icon, x + 0.25, y + 0.22, w=0.9)
    txt(s, x + 1.25, y + 0.18, w - 1.35, 0.5, titulo, size=15, color=cor, bold=True)
    txt(s, x + 1.25, y + 0.72, w - 1.35, h - 0.85, sub, size=11.5, color=CINZA, line_sp=1.0)


def I(name):
    return os.path.join(AP, name)


def G(name):
    return os.path.join(IMG, name)


# ===========================================================================
# 1. CAPA
# ===========================================================================
s = slide(); fundo(s, VERDE)
rect(s, 0, 0, 13.333, 7.5, VERDE)
rect(s, 0, 5.55, 13.333, 0.06, VERDE3)
# faixa lateral decorativa
rect(s, 0, 0, 0.35, 7.5, VERDE3)
txt(s, 0.9, 0.7, 11.5, 0.5, "TESE AGROINTELLIGENCE v4  •  ANÁLISE AVANÇADA COM MACHINE LEARNING",
    size=14, color=VERDE3, bold=True)
txt(s, 0.9, 1.7, 11.5, 2.6,
    "A Hipótese da Cascata\nAbiótica-Biótica",
    size=52, color=BRANCO, bold=True, line_sp=0.98)
txt(s, 0.95, 4.25, 11.3, 1.2,
    "Por que a safra 2025/2026 não foi morta pelas pragas — e como o clima "
    "derrubou a lavoura semanas antes, em silêncio.",
    size=19, color=RGBColor(0xC8,0xE6,0xC9), italic=True, line_sp=1.05)
txt(s, 0.9, 5.85, 11.5, 0.5,
    "Modelagem preditiva de colapso vegetal  •  SAI  •  PCA  •  K-Means  •  Gradient Boosting  •  CUSUM  •  Granger",
    size=13, color=BRANCO)
txt(s, 0.9, 6.5, 11.5, 0.5, "Apresentação em 4 partes  |  Grupo de 4 integrantes",
    size=13, color=VERDE3, bold=True)

# ===========================================================================
# 2. ROTEIRO / DIVISÃO DOS 4 APRESENTADORES
# ===========================================================================
s = slide(); fundo(s)
faixa_topo(s, "Roteiro da Apresentação — Divisão em 4 Partes", kicker="Como vamos defender a hipótese")
partes = [
    ("PARTE 1", "O Problema & A Hipótese", "Apresentador(a) 1",
     "A quebra de safra, a acusação ingênua (pragas), as 4 fontes de dados e o modelo da Cascata.",
     I("icon_lupa.png"), VERDE2),
    ("PARTE 2", "Fase I — Acumulação Latente", "Apresentador(a) 2",
     "O estresse invisível: VPD, balanço hídrico, SAI com lag de 21 dias (|r|=0,702) e o changepoint do CUSUM.",
     I("icon_fase1.png"), AZUL),
    ("PARTE 3", "Fase II — Ruptura Sistêmica", "Apresentador(a) 3",
     "O colapso: PCA (super-estressor), 3 regimes climáticos, queda sincrônica dos 4 talhões e o papel do solo.",
     I("icon_fase2.png"), VERM),
    ("PARTE 4", "Fase III + Veredito", "Apresentador(a) 4",
     "A retroalimentação das pragas, Granger reverso, atribuição do ML (82,5% clima) e as recomendações.",
     I("icon_fase3.png"), ROXO),
]
x0 = 0.55; y0 = 1.55; cw = 6.0; ch = 2.55; gx = 0.22; gy = 0.22
for i, (tag, tit, ap, desc, icon, cor) in enumerate(partes):
    cx = x0 + (i % 2) * (cw + gx)
    cy = y0 + (i // 2) * (ch + gy)
    rect(s, cx, cy, cw, ch, BRANCO, line=RGBColor(0xE0,0xE0,0xE0), line_w=1,
         shape=MSO_SHAPE.ROUNDED_RECTANGLE)
    rect(s, cx, cy, cw, 0.62, cor, shape=MSO_SHAPE.ROUNDED_RECTANGLE)
    rect(s, cx, cy+0.3, cw, 0.32, cor)
    txt(s, cx+0.25, cy, 3.5, 0.62, tag, size=15, color=BRANCO, bold=True, anchor=MSO_ANCHOR.MIDDLE)
    txt(s, cx+2.0, cy, cw-2.2, 0.62, ap, size=12, color=RGBColor(0xFF,0xFF,0xFF),
        bold=True, align=PP_ALIGN.RIGHT, anchor=MSO_ANCHOR.MIDDLE)
    if os.path.exists(icon):
        pic(s, icon, cx+0.25, cy+0.8, w=1.0)
    txt(s, cx+1.4, cy+0.78, cw-1.6, 0.6, tit, size=16, color=cor, bold=True)
    txt(s, cx+1.4, cy+1.4, cw-1.65, ch-1.5, desc, size=11.5, color=CINZA, line_sp=1.02)
rodape(s, "Roteiro")

# ===========================================================================
# PARTE 1 — divisor
# ===========================================================================
def divisor(tit_parte, sub, frase, cor, icon, num):
    s = slide(); fundo(s, cor)
    rect(s, 0, 0, 13.333, 7.5, cor)
    rect(s, 0, 0, 0.35, 7.5, BRANCO)
    txt(s, 1.0, 1.3, 10, 0.6, num, size=20, color=RGBColor(0xFF,0xFF,0xFF), bold=True)
    txt(s, 1.0, 1.9, 10.5, 1.8, tit_parte, size=46, color=BRANCO, bold=True, line_sp=0.98)
    txt(s, 1.0, 3.9, 10.5, 0.6, sub, size=22, color=RGBColor(0xEE,0xEE,0xEE), bold=True)
    txt(s, 1.05, 4.7, 9.5, 1.5, frase, size=17, color=RGBColor(0xEE,0xEE,0xEE),
        italic=True, line_sp=1.1)
    if os.path.exists(icon):
        pic(s, icon, 10.6, 5.4, w=1.8)
    return s

divisor("Parte 1", "O Problema & A Hipótese",
        "“O agrônomo viu lagartas e culpou as pragas. Os dados contam outra história.”",
        VERDE2, I("icon_lupa.png"), "PARTE 1 / 4")

# Slide 1.1 — A quebra de safra (acusação ingênua) + KPIs
s = slide(); fundo(s)
faixa_topo(s, "A Quebra de Safra 2025/2026", kicker="O que se viu a olho nu", cor=VERDE)
txt(s, 0.55, 1.5, 12.2, 0.9,
    "A safra colapsou. A explicação imediata do produtor foi visual: uma nuvem de "
    "lagartas (Spodoptera) e cigarrinhas devorando a lavoura. Mas correlação visual não é causa.",
    size=16, color=CINZA, line_sp=1.1)
pic_fit(s, G("5_pressao_pragas.png"), 0.55, 2.5, 7.4, 4.0)
txt(s, 8.2, 2.5, 4.6, 0.5, "A acusação:", size=16, color=VERM, bold=True)
bullets(s, 8.2, 3.0, 4.6, 3.4, [
    "**+8.600 capturas em 31 dias",
    "Pico de 1.862 capturas em 04/Fev",
    "Spodoptera spp. + Cigarrinhas",
    "Dano foliar visível e dramático",
    "Conclusão precipitada: “as pragas mataram a lavoura”",
], size=14, gap=10)
rodape(s, "Parte 1 — O Problema")

# Slide 1.2 — As 4 fontes de dados (cards com ícones)
s = slide(); fundo(s)
faixa_topo(s, "Quatro Fontes de Dados de Precisão (IoT)", kicker="A base de dados que cruzamos", cor=VERDE)
txt(s, 0.55, 1.45, 12.2, 0.5,
    "Unificamos quatro data warehouses agrícolas por timestamp diário — o que nenhum sensor isolado revela.",
    size=14, color=CINZA, italic=True)
fontes = [
    (I("icon_clima.png"), "Clima — Metos (IoT)", "118 dias horários (Nov/25–Fev/26)\nTemp., UR, chuva, evapotranspiração, VPD", LARANJA),
    (I("icon_solo.png"), "Solo — Cropman", "8 amostras (0–20 cm)\nV%, Alumínio tóxico, P, pH, CTC", TERRA),
    (I("icon_ndvi.png"), "Satélite — OneSoil", "4 talhões (Ago/25–Fev/26)\nNDVI = “verdade de campo” do vigor", VERDE2),
    (I("icon_pragas.png"), "Pragas — EKOS (IoT)", "Armadilhas eletrônicas (31 dias)\nContagem validada por IA", ROXO),
]
x = 0.55; cw = 6.0; ch = 2.0
for i, (icon, tit, sub, cor) in enumerate(fontes):
    cx = x + (i % 2) * (cw + 0.22)
    cy = 2.1 + (i // 2) * (ch + 0.22)
    card_icone(s, cx, cy, cw, ch, icon, tit, sub, cor)
txt(s, 0.55, 6.55, 12.2, 0.5,
    "→  Left join por dia + engenharia de features (lags, interações, SAI) gerou o dataset analítico.",
    size=13, color=VERDE, bold=True)
rodape(s, "Parte 1 — O Problema")

# Slide 1.3 — A Hipótese CAB (infográfico cascata)
s = slide(); fundo(s)
faixa_topo(s, "Nossa Hipótese: A Cascata Abiótica-Biótica (CAB)", kicker="A tese central", cor=VERDE)
txt(s, 0.55, 1.45, 12.2, 0.9,
    "O colapso NÃO foi a soma “X% clima + Y% pragas”. Foi um processo sequencial em 3 fases com "
    "retroalimentação: 100% do gatilho foi abiótico; as pragas amplificaram um sistema já em colapso.",
    size=15, color=CINZA, line_sp=1.1, bold=False)
pic_fit(s, I("g_cascata.png"), 0.4, 2.45, 12.5, 4.4)
rodape(s, "Parte 1 — O Problema")

# Slide 1.4 — Metodologia / pipeline
s = slide(); fundo(s)
faixa_topo(s, "Como Provamos: 6 Técnicas Independentes", kicker="Metodologia", cor=VERDE)
txt(s, 0.55, 1.5, 12.2, 0.6,
    "Cada método ataca a hipótese por um ângulo diferente. A força vem da CONVERGÊNCIA de evidências.",
    size=15, color=CINZA, italic=True)
metodos = [
    ("PCA", "Existe um único super-estressor climático?", AZUL),
    ("K-Means", "O clima define regimes com NDVI distinto?", VERDE2),
    ("Gradient Boosting", "Quem pesa mais: clima ou pragas?", LARANJA),
    ("CUSUM", "Quando — e por quê — o NDVI rompeu?", VERM),
    ("SAI (proposto)", "O estresse é cumulativo e defasado?", TERRA),
    ("Granger", "Quem veio antes: a queda ou as pragas?", ROXO),
]
x = 0.55; cw = 6.0; ch = 1.3
for i, (m, q, cor) in enumerate(metodos):
    cx = x + (i % 2) * (cw + 0.22)
    cy = 2.3 + (i // 2) * (ch + 0.18)
    rect(s, cx, cy, cw, ch, BRANCO, line=RGBColor(0xE0,0xE0,0xE0), line_w=1, shape=MSO_SHAPE.ROUNDED_RECTANGLE)
    rect(s, cx, cy, 1.7, ch, cor, shape=MSO_SHAPE.ROUNDED_RECTANGLE)
    txt(s, cx, cy, 1.7, ch, m, size=14, color=BRANCO, bold=True, align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE)
    txt(s, cx+1.85, cy, cw-2.0, ch, q, size=13.5, color=CINZA, anchor=MSO_ANCHOR.MIDDLE)
txt(s, 0.55, 6.7, 12.2, 0.4, "Validação temporal correta (TimeSeriesSplit), sem vazamento de futuro.",
    size=12, color=VERDE, bold=True, align=PP_ALIGN.CENTER)
rodape(s, "Parte 1 — O Problema")

# ===========================================================================
# PARTE 2 — Fase I
# ===========================================================================
divisor("Parte 2", "Fase I — Acumulação Latente",
        "“Por 14 a 21 dias o dano foi invisível. O SAI subia enquanto o NDVI fingia estar bem.”",
        AZUL, I("icon_fase1.png"), "PARTE 2 / 4")

# 2.1 estresse hidrico e termico
s = slide(); fundo(s)
faixa_topo(s, "O Colapso Hídrico e o Escaldamento Térmico", kicker="Fase I — o estresse abiótico", cor=AZUL)
pic_fit(s, G("1_balanco_hidrico.png"), 0.5, 1.5, 6.1, 4.4)
pic_fit(s, G("1_estresse_termico.png"), 6.7, 1.5, 6.1, 4.4)
txt(s, 0.55, 6.15, 12.2, 0.9,
    "A evapotranspiração drenou o sistema após as chuvas de dezembro (balanço hídrico negativo). "
    "Em paralelo: T. Máx > 34 °C com umidade de deserto (< 40%) → fechamento estomático e parada da fotossíntese.",
    size=13.5, color=CINZA, line_sp=1.05)
rodape(s, "Parte 2 — Fase I")

# 2.2 VPD — timeline integrada
s = slide(); fundo(s)
faixa_topo(s, "VPD: a Demanda Evaporativa Extrema", kicker="Fase I — o gatilho", cor=AZUL)
pic_fit(s, G("6_timeline_integrada.png"), 0.5, 1.45, 8.3, 5.4)
txt(s, 9.0, 1.6, 3.8, 0.5, "Leitura de cima p/ baixo:", size=14, color=AZUL, bold=True)
bullets(s, 9.0, 2.1, 3.85, 4.6, [
    "**NDVI** real (pontos) e interpolado",
    "**VPD** rompe o limiar severo (>3 kPa) repetidas vezes",
    "**Balanço hídrico** vira negativo (barras laranja)",
    "**Pragas** só explodem no fim — faixa rosa à direita",
    "O estresse climático precede tudo.",
], size=13, gap=12)
rodape(s, "Parte 2 — Fase I")

# 2.3 SAI — hero evidence
s = slide(); fundo(s)
faixa_topo(s, "SAI — O Índice que Revela o Dano Acumulado", kicker="Fase I — evidência-chave", cor=AZUL)
pic_fit(s, G("12g_stress_accumulation_index.png"), 0.5, 1.45, 8.0, 5.4)
rect(s, 8.7, 1.6, 4.15, 2.1, AZUL, shape=MSO_SHAPE.ROUNDED_RECTANGLE)
txt(s, 8.7, 1.7, 4.15, 0.9, "|r| = 0,702", size=40, color=BRANCO, bold=True, align=PP_ALIGN.CENTER)
txt(s, 8.7, 2.75, 4.15, 0.8, "SAI (14d) × NDVI com lag de 21 dias\n— a maior correlação de todo o estudo",
    size=12.5, color=BRANCO, align=PP_ALIGN.CENTER, line_sp=1.0)
bullets(s, 8.75, 3.95, 4.1, 2.9, [
    "Correlação instantânea ≈ 0 (r = −0,013)",
    "Com lag de 21 dias salta para 0,702",
    "**A planta “absorve” estresse por ~3 semanas antes de mostrar dano**",
    "Assinatura da Fase I: o efeito é cumulativo e defasado",
], size=13, gap=9)
rodape(s, "Parte 2 — Fase I")

# 2.4 CUSUM changepoint
s = slide(); fundo(s)
faixa_topo(s, "CUSUM: o VPD Mudou 15 Dias Antes do NDVI", kicker="Fase I — o relógio do dano", cor=AZUL)
pic_fit(s, G("12d_changepoint_cusum.png"), 0.5, 1.45, 8.0, 5.4)
txt(s, 8.7, 1.7, 4.15, 0.5, "A defasagem como prova:", size=15, color=AZUL, bold=True)
bullets(s, 8.7, 2.25, 4.15, 4.0, [
    "**Changepoint do VPD: 07/12/2025**",
    "**Changepoint do NDVI: 22/12/2025**",
    "→ 15 dias de atraso entre causa e sintoma",
    "Coerente com o lag ótimo de 14 dias (v2)",
    "O estresse se instalou antes; o NDVI só acusou depois.",
], size=13.5, gap=11)
rodape(s, "Parte 2 — Fase I")

# ===========================================================================
# PARTE 3 — Fase II
# ===========================================================================
divisor("Parte 3", "Fase II — Ruptura Sistêmica",
        "“Quando o limiar foi excedido, os 4 talhões colapsaram juntos — independente de solo ou manejo.”",
        VERM, I("icon_fase2.png"), "PARTE 3 / 4")

# 3.1 PCA
s = slide(); fundo(s)
faixa_topo(s, "PCA: Um Único Super-Estressor (PC1 = 63,7%)", kicker="Fase II — o driver único", cor=VERM)
pic_fit(s, G("12b_pca_analysis.png"), 0.5, 1.45, 8.0, 5.4)
txt(s, 8.7, 1.7, 4.15, 0.5, "O que o PC1 reúne:", size=15, color=VERM, bold=True)
bullets(s, 8.7, 2.25, 4.15, 4.0, [
    "**63,7% da variância em 1 só eixo**",
    "↑ VPD, evapotranspiração, Temp. Máx",
    "↓ chuva, umidade, balanço hídrico",
    "**Não são fatores independentes** — são a mesma onda de calor seco",
    "Dias com PC1 alto → NDVI mais baixo",
], size=13, gap=10)
rodape(s, "Parte 3 — Fase II")

# 3.2 K-Means regimes
s = slide(); fundo(s)
faixa_topo(s, "K-Means: Três Regimes Climáticos Distintos", kicker="Fase II — o clima define o vigor", cor=VERM)
pic_fit(s, G("12c_clustering_regimes.png"), 0.5, 1.45, 7.6, 5.4)
txt(s, 8.3, 1.65, 4.5, 0.5, "Sem supervisão, o clima separa:", size=14, color=VERM, bold=True)
regimes = [("Favorável", "34 dias • VPD 1,1 • BH +10", VERDE2),
           ("Moderado", "60 dias • VPD 2,4 • BH −0,5", LARANJA),
           ("Estresse Severo", "20 dias • VPD 3,2 • 8 dias seca", VERM)]
for i, (nome, det, cor) in enumerate(regimes):
    cy = 2.25 + i*0.95
    rect(s, 8.3, cy, 4.5, 0.82, BRANCO, line=cor, line_w=1.5, shape=MSO_SHAPE.ROUNDED_RECTANGLE)
    rect(s, 8.3, cy, 0.14, 0.82, cor, shape=MSO_SHAPE.ROUNDED_RECTANGLE)
    txt(s, 8.55, cy+0.05, 4.2, 0.4, nome, size=14, color=cor, bold=True)
    txt(s, 8.55, cy+0.42, 4.2, 0.35, det, size=11, color=CINZA)
txt(s, 8.3, 5.3, 4.55, 1.4,
    "O NDVI difere entre regimes — o contexto climático determina o vigor, independente de qualquer modelo.",
    size=12.5, color=CINZA, italic=True, line_sp=1.05)
rodape(s, "Parte 3 — Fase II")

# 3.3 colapso sincronico talhoes
s = slide(); fundo(s)
faixa_topo(s, "Colapso Sincrônico dos 4 Talhões", kicker="Fase II — a ruptura", cor=VERM)
pic_fit(s, G("7a_ndvi_por_talhao.png"), 0.5, 1.45, 8.3, 5.4)
txt(s, 9.0, 1.7, 3.85, 0.5, "A sincronia é a prova:", size=15, color=VERM, bold=True)
bullets(s, 9.0, 2.25, 3.85, 4.4, [
    "Todos os 4 talhões picam em **16/Jan**",
    "Caem juntos: queda de **25% a 54%** em 20 dias",
    "Solo bom ou ruim, manejo distinto — **mesmo timing**",
    "Causa local (solo/praga) daria quedas dessincronizadas",
    "Driver é **comum e externo**: o clima",
], size=13, gap=10)
rodape(s, "Parte 3 — Fase II")

# 3.4 ML per-talhao + solo
s = slide(); fundo(s)
faixa_topo(s, "ML por Talhão: Temperatura é #1 em TODOS", kicker="Fase II — uniformidade da causa", cor=VERM)
pic_fit(s, G("12h_per_talhao_ml.png"), 0.5, 1.45, 7.7, 5.4)
txt(s, 8.4, 1.65, 4.4, 0.5, "Ranking idêntico nos 4:", size=14, color=VERM, bold=True)
bullets(s, 8.4, 2.2, 4.45, 2.4, [
    "**Temp. Máxima 1ª em 4/4 talhões (35–40%)**",
    "VPD sempre em 2º (25–30%)",
    "Ordem: Temp > VPD > BH > Seca",
], size=13, gap=9)
rect(s, 8.4, 4.7, 4.45, 2.0, RGBColor(0xFB,0xE9,0xE7), shape=MSO_SHAPE.ROUNDED_RECTANGLE)
txt(s, 8.6, 4.85, 4.1, 0.45, "E o solo (Alumínio tóxico)?", size=13.5, color=TERRA, bold=True)
txt(s, 8.6, 5.3, 4.1, 1.35,
    "Talhões com solo PIOR não caíram mais. O solo afeta a RESILIÊNCIA (raiz rasa), "
    "não o GATILHO. Importa para o buffer, não para a causa.",
    size=12, color=CINZA, line_sp=1.05)
rodape(s, "Parte 3 — Fase II")

# ===========================================================================
# PARTE 4 — Fase III + Veredito
# ===========================================================================
divisor("Parte 4", "Fase III + Veredito Final",
        "“As pragas foram os urubus, não os assassinos. Chegaram depois — e os dados provam.”",
        ROXO, I("icon_fase3.png"), "PARTE 4 / 4")

# 4.1 timing pragas depois (grafico custom)
s = slide(); fundo(s)
faixa_topo(s, "As Pragas Chegaram DEPOIS da Queda", kicker="Fase III — retroalimentação biótica", cor=ROXO)
pic_fit(s, I("g_timing.png"), 0.5, 1.5, 8.5, 5.2)
txt(s, 9.2, 1.7, 3.65, 0.5, "Cronologia:", size=15, color=ROXO, bold=True)
bullets(s, 9.2, 2.25, 3.65, 4.2, [
    "NDVI começa a cair em **16/Jan**",
    "Pico de pragas em **04/Fev**",
    "→ ~19 dias **depois** do início do dano",
    "Tecido debilitado = alimento fácil para oportunistas",
    "A praga é **sintoma**, não doença",
], size=13, gap=11)
rodape(s, "Parte 4 — Veredito")

# 4.2 Granger
s = slide(); fundo(s)
faixa_topo(s, "Granger Reverso: a Queda Causa a Praga", kicker="Fase III — causalidade formal", cor=ROXO)
pic_fit(s, G("9_granger_causality.png"), 0.5, 1.5, 8.0, 5.3)
txt(s, 8.7, 1.7, 4.15, 0.5, "O teste decisivo:", size=15, color=ROXO, bold=True)
rect(s, 8.7, 2.25, 4.15, 1.25, RGBColor(0xE8,0xF5,0xE9), shape=MSO_SHAPE.ROUNDED_RECTANGLE)
txt(s, 8.85, 2.35, 3.85, 1.05, "NDVI↓ → Pragas↑\np = 0,004  ✓ significativo",
    size=15, color=VERDE, bold=True, line_sp=1.05, anchor=MSO_ANCHOR.MIDDLE)
rect(s, 8.7, 3.65, 4.15, 1.25, RGBColor(0xFB,0xE9,0xE7), shape=MSO_SHAPE.ROUNDED_RECTANGLE)
txt(s, 8.85, 3.75, 3.85, 1.05, "Pragas → NDVI↓\np = 0,565  ✗ NÃO significativo",
    size=15, color=VERM, bold=True, line_sp=1.05, anchor=MSO_ANCHOR.MIDDLE)
txt(s, 8.7, 5.1, 4.15, 1.5,
    "A direção causal é clara: a perda de vigor PRECEDE e causa o aumento de pragas — e não o contrário.",
    size=13, color=CINZA, italic=True, line_sp=1.1)
rodape(s, "Parte 4 — Veredito")

# 4.3 Veredito ML — donut + evolucao
s = slide(); fundo(s)
faixa_topo(s, "Veredito do Machine Learning", kicker="Fase III — atribuição honesta", cor=ROXO)
pic_fit(s, I("g_donut.png"), 0.4, 1.4, 6.5, 3.0, valign="top")
pic_fit(s, I("g_evolucao.png"), 0.4, 4.45, 6.5, 2.7, valign="top")
txt(s, 7.1, 1.6, 5.7, 0.5, "O que o ranking honesto mostra:", size=15, color=ROXO, bold=True)
bullets(s, 7.1, 2.2, 5.7, 4.8, [
    "Permutation Importance (sem viés de escala): **82,5% clima vs 17,5% pragas** no modelo básico",
    "Com lags e interações, o clima sobe para **93,4%** — pragas caem a 6,6%",
    "A “culpa” aparente das pragas era **defasagem do clima mal capturada**",
    "**Em todas as versões (v1→v4) o clima domina** com folga",
    "Nota técnica: R² negativo é esperado (NDVI 85% interpolado, limiar não-linear); não invalida o ranking de importância",
], size=12.5, gap=9)
rodape(s, "Parte 4 — Veredito")

# 4.4 8 linhas de evidencia (tabela)
s = slide(); fundo(s)
faixa_topo(s, "8 Linhas de Evidência Convergentes", kicker="Por que a hipótese se sustenta", cor=ROXO)
ev = [
    ("1", "Lag de 21 dias do SAI", "|r| = 0,702 (máximo do estudo)", "Fase I"),
    ("2", "Delay VPD→NDVI (CUSUM)", "15 dias (07/12 → 22/12)", "Fase I"),
    ("3", "Colapso sincrônico", "4 talhões picam em 16/Jan", "Fase II"),
    ("4", "PCA — PC1 63,7%", "Super-estressor térmico-hídrico", "Driver único"),
    ("5", "3 regimes (K-Means)", "NDVI distinto entre regimes", "Clima→NDVI"),
    ("6", "Permutation Importance", "82,5% clima / 17,5% pragas", "Clima domina"),
    ("7", "Granger reverso", "NDVI↓ precede Pragas↑ (p=0,004)", "Fase III"),
    ("8", "Ranking idêntico", "Temp>VPD>BH>Seca em 4/4", "Driver comum"),
]
y = 1.55; rh = 0.62
# cabeçalho
rect(s, 0.55, y, 12.25, 0.5, ROXO)
for cx, cw_, t in [(0.55,0.7,"#"),(1.25,4.4,"Evidência"),(5.65,5.0,"Achado"),(10.65,2.15,"Suporta")]:
    txt(s, cx, y, cw_, 0.5, t, size=13, color=BRANCO, bold=True, anchor=MSO_ANCHOR.MIDDLE,
        align=PP_ALIGN.CENTER if t=="#" else PP_ALIGN.LEFT)
y += 0.5
for i, (n, e, a, sup) in enumerate(ev):
    bg = BRANCO if i % 2 == 0 else RGBColor(0xF3,0xE5,0xF5)
    rect(s, 0.55, y, 12.25, rh, bg)
    txt(s, 0.55, y, 0.7, rh, n, size=13, color=ROXO, bold=True, align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE)
    txt(s, 1.25, y, 4.4, rh, e, size=12.5, color=CINZA, bold=True, anchor=MSO_ANCHOR.MIDDLE)
    txt(s, 5.65, y, 5.0, rh, a, size=12.5, color=CINZA, anchor=MSO_ANCHOR.MIDDLE)
    txt(s, 10.65, y, 2.15, rh, "✓ " + sup, size=12, color=VERDE2, bold=True, anchor=MSO_ANCHOR.MIDDLE)
    y += rh
rodape(s, "Parte 4 — Veredito")

# 4.5 Implicacoes agronomicas
s = slide(); fundo(s)
faixa_topo(s, "Implicações Agronômicas", kicker="O que muda na prática", cor=ROXO)
impl = [
    (I("icon_alerta.png"), "Prevenção > Reação", "Há 14–21 dias entre estresse e colapso visível: janela de ação. Alerta por SAI em tempo real dispara irrigação/colheita antecipada.", LARANJA),
    (I("icon_pragas.png"), "Praga é sintoma", "Pulverizar inseticida após o surto trata a febre, não a infecção. Controle biológico preventivo é mais adequado.", ROXO),
    (I("icon_solo.png"), "Solo = resiliência", "Al tóxico não foi o gatilho, mas reduz o buffer hídrico. Calagem profunda amplia a tolerância a ondas de calor.", TERRA),
    (I("icon_clima.png"), "Limiar operacional", "VPD > 2,5 kPa por 5+ dias + BH < −3 mm/dia por 7+ dias = alerta vermelho. Base para seguro paramétrico.", AZUL),
]
x = 0.55; cw = 6.0; ch = 2.05
for i, (icon, tit, sub, cor) in enumerate(impl):
    cx = x + (i % 2) * (cw + 0.22)
    cy = 1.5 + (i // 2) * (ch + 0.2)
    card_icone(s, cx, cy, cw, ch, icon, tit, sub, cor)
rodape(s, "Parte 4 — Veredito")

# ===========================================================================
# EXTRAS — O que podemos ACRESCENTAR à hipótese (resposta à pergunta)
# ===========================================================================
s = slide(); fundo(s)
faixa_topo(s, "O Que Podemos ACRESCENTAR à Hipótese", kicker="Como fortalecer ainda mais a CAB", cor=VERDE)
add = [
    ("Dimensão econômica", "Quantificar a perda em R$/ha e o ROI do alerta preventivo vs pulverização — conecta a tese ao bolso do produtor.", VERDE2),
    ("Anomalia climática", "Comparar 2025/26 com normais históricas (10–30 anos) para mostrar que foi um evento ANÔMALO — ancora a causalidade.", AZUL),
    ("Protótipo de alerta (SAI)", "Transformar o SAI de diagnóstico em previsão: gatilho operacional em tempo real, validando o valor preditivo.", LARANJA),
    ("Controle fenológico", "Separar fenologia de clima (modelar o estágio da cultura) — resolve o artefato do cluster 'Favorável'.", TERRA),
    ("4ª fase: amplificação", "Modelar o loop praga→mais queda→mais estresse: a retroalimentação que acelera o colapso final.", ROXO),
    ("Validação multi-safra", "Recalibrar o SAI e testar a CAB em 3+ safras para sair do estudo de caso único.", VERM),
]
x = 0.55; cw = 6.0; ch = 1.55
for i, (tit, sub, cor) in enumerate(add):
    cx = x + (i % 2) * (cw + 0.22)
    cy = 1.5 + (i // 2) * (ch + 0.15)
    rect(s, cx, cy, cw, ch, BRANCO, line=RGBColor(0xE0,0xE0,0xE0), line_w=1, shape=MSO_SHAPE.ROUNDED_RECTANGLE)
    rect(s, cx, cy, 0.12, ch, cor, shape=MSO_SHAPE.ROUNDED_RECTANGLE)
    rect(s, cx+0.32, cy+0.32, 0.55, 0.55, cor, shape=MSO_SHAPE.OVAL)
    txt(s, cx+0.32, cy+0.32, 0.55, 0.55, str(i+1), size=18, color=BRANCO, bold=True,
        align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE)
    txt(s, cx+1.05, cy+0.14, cw-1.2, 0.45, tit, size=14.5, color=cor, bold=True)
    txt(s, cx+1.05, cy+0.6, cw-1.2, ch-0.7, sub, size=11.5, color=CINZA, line_sp=1.0)
rodape(s, "Extensões da Hipótese")

# Limitacoes
s = slide(); fundo(s)
faixa_topo(s, "Limitações & Honestidade Científica", kicker="O que ainda fragiliza a tese", cor=CINZA)
txt(s, 0.55, 1.5, 12.2, 0.5, "Assumir os limites fortalece a defesa — não a enfraquece:",
    size=15, color=CINZA, italic=True)
bullets(s, 0.7, 2.2, 6.1, 4.5, [
    "**NDVI 85% interpolado** — série artificialmente suave",
    "**Pragas cobrem só 26%** dos dias (87 de 118 sem dado)",
    "**Mapeamento solo↔talhão aproximado** (sem GPS)",
    "**R² negativo** na validação temporal (não generaliza)",
], size=14, gap=14)
bullets(s, 6.95, 2.2, 5.9, 4.5, [
    "**Sinergia VPD×BH não significativa** (p=0,750)",
    "**SAI com pesos heurísticos** (não calibrados)",
    "**Estudo observacional** de uma única safra",
    "**Confundidor fenológico** no PCA/clusters",
], size=14, gap=14)
rect(s, 0.7, 6.15, 12.15, 0.85, RGBColor(0xE8,0xF5,0xE9), shape=MSO_SHAPE.ROUNDED_RECTANGLE)
txt(s, 0.9, 6.25, 11.8, 0.65,
    "Mesmo com essas ressalvas, 8 métodos independentes apontam na MESMA direção — é a convergência que sustenta a CAB.",
    size=13, color=VERDE, bold=True, anchor=MSO_ANCHOR.MIDDLE)
rodape(s, "Limitações")

# Conclusao final
s = slide(); fundo(s, VERDE)
rect(s, 0, 0, 13.333, 7.5, VERDE)
rect(s, 0, 0, 0.35, 7.5, VERDE3)
txt(s, 0.9, 0.7, 11.5, 0.5, "CONCLUSÃO — TESE CENTRAL", size=15, color=VERDE3, bold=True)
txt(s, 0.9, 1.35, 11.6, 1.6,
    "O colapso não foi a soma de fatores.\nFoi uma cascata abiótica-biótica.",
    size=34, color=BRANCO, bold=True, line_sp=1.0)
pic_fit(s, I("g_kpis.png"), 0.6, 3.2, 12.1, 1.5)
fechos = [
    ("Fase I", "Ondas de calor seco acumularam estresse por 14–21 dias — dano invisível.", AZUL),
    ("Fase II", "Limiar excedido: os 4 talhões colapsaram juntos (NDVI −25 a −54%).", VERM),
    ("Fase III", "Tecido debilitado atraiu pragas, que AMPLIFICARAM um colapso já em curso.", ROXO),
]
for i, (f, t, cor) in enumerate(fechos):
    cx = 0.6 + i*4.05
    rect(s, cx, 5.05, 3.85, 1.55, RGBColor(0xFF,0xFF,0xFF), shape=MSO_SHAPE.ROUNDED_RECTANGLE)
    rect(s, cx, 5.05, 3.85, 0.45, cor, shape=MSO_SHAPE.ROUNDED_RECTANGLE)
    txt(s, cx, 5.05, 3.85, 0.45, f, size=14, color=BRANCO, bold=True, align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE)
    txt(s, cx+0.2, 5.55, 3.45, 1.0, t, size=11.5, color=CINZA, line_sp=1.0, anchor=MSO_ANCHOR.MIDDLE)
txt(s, 0.9, 6.85, 11.5, 0.5,
    "Engenharia de dados protegendo o produtor: evitar gastar milhares em inseticida quando a resposta era o seguro contra o clima.",
    size=12.5, color=RGBColor(0xC8,0xE6,0xC9), italic=True)

# Slide obrigado
s = slide(); fundo(s, CINZA)
rect(s, 0, 0, 13.333, 7.5, CINZA)
txt(s, 0, 2.6, 13.333, 1.2, "Obrigado!", size=54, color=BRANCO, bold=True, align=PP_ALIGN.CENTER)
txt(s, 0, 3.9, 13.333, 0.6, "Perguntas?", size=24, color=VERDE3, align=PP_ALIGN.CENTER)
txt(s, 0, 4.8, 13.333, 0.5, "AgroIntelligence v4  •  Hipótese da Cascata Abiótica-Biótica  •  Safra 2025/2026",
    size=13, color=CINZA_C, align=PP_ALIGN.CENTER)

out = os.path.join(BASE, "Apresentacao_Cascata_Abiotica_Biotica.pptx")
prs.save(out)
print("Apresentação salva:", out)
print("Total de slides:", len(prs.slides._sldIdLst))
