# -*- coding: utf-8 -*-
"""
Gera ícones vetoriais simples e gráficos informativos customizados para a
apresentação da Hipótese da Cascata Abiótica-Biótica (CAB).
Saída: imagens/apresentacao/*.png
Tudo desenhado a partir dos dados reais / valores da tese — nada gerado por IA.
"""
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Circle, Rectangle, Polygon, FancyArrow
import matplotlib.patches as mpatches
import numpy as np
import pandas as pd

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(BASE, "imagens", "apresentacao")
os.makedirs(OUT, exist_ok=True)
CSV = os.path.join(BASE, "csvs")

# Paleta
VERDE   = "#1B5E20"
VERDE2  = "#2E7D32"
VERDE3  = "#66BB6A"
TERRA   = "#6D4C41"
LARANJA = "#E65100"
VERM    = "#C62828"
ROXO    = "#6A1B9A"
AZUL    = "#1565C0"
CINZA   = "#37474F"
AREIA   = "#F5F1E6"

plt.rcParams["font.family"] = "DejaVu Sans"
plt.rcParams["axes.edgecolor"] = CINZA


def salvar(fig, nome, transp=False):
    p = os.path.join(OUT, nome)
    fig.savefig(p, dpi=150, bbox_inches="tight", transparent=transp,
                facecolor=(fig.get_facecolor() if not transp else "none"))
    plt.close(fig)
    print("ok:", nome)


# ---------------------------------------------------------------------------
# ÍCONES VETORIAIS (transparentes) — clima, solo, satélite, praga, + fases
# ---------------------------------------------------------------------------
def _icon_canvas():
    fig, ax = plt.subplots(figsize=(2, 2))
    ax.set_xlim(0, 10); ax.set_ylim(0, 10); ax.axis("off")
    ax.set_aspect("equal")
    return fig, ax


def icon_termometro(cor=LARANJA):
    fig, ax = _icon_canvas()
    ax.add_patch(FancyBboxPatch((4.3, 2.8), 1.4, 5.2, boxstyle="round,pad=0.1,rounding_size=0.7",
                                fc="white", ec=cor, lw=3))
    ax.add_patch(Circle((5, 2.6), 1.3, fc=cor, ec=cor, lw=3))
    ax.add_patch(Rectangle((4.75, 2.6), 0.5, 4.8, fc=cor, ec="none"))
    for y in (4.0, 5.2, 6.4):
        ax.plot([6.0, 6.7], [y, y], color=cor, lw=2)
    salvar(fig, "icon_clima.png", transp=True)


def icon_gota(cor=AZUL):
    fig, ax = _icon_canvas()
    drop = Polygon([(5, 8.8), (7.6, 4.2), (6.6, 1.8), (3.4, 1.8), (2.4, 4.2)],
                   closed=True, fc=cor, ec=cor, lw=2)
    ax.add_patch(drop)
    ax.add_patch(Circle((5, 4.0), 2.6, fc=cor, ec="none"))
    ax.add_patch(Circle((4.2, 3.6), 0.9, fc="white", ec="none", alpha=0.6))
    salvar(fig, "icon_solo.png", transp=True)


def icon_satelite(cor=VERDE2):
    fig, ax = _icon_canvas()
    ax.add_patch(mpatches.Wedge((5, 4.5), 3.2, 20, 160, fc=cor, ec=cor, lw=2))
    ax.add_patch(Circle((5, 4.5), 0.7, fc="white", ec=cor, lw=2))
    ax.plot([5, 7.2], [7.7, 9.2], color=cor, lw=3)
    ax.add_patch(Circle((7.2, 9.2), 0.5, fc=cor, ec="none"))
    for r in (1.2, 1.9, 2.6):
        ax.add_patch(mpatches.Arc((7.2, 9.2), r*2, r*2, angle=0, theta1=200, theta2=290,
                                  color=cor, lw=1.5))
    salvar(fig, "icon_ndvi.png", transp=True)


def icon_inseto(cor=ROXO):
    fig, ax = _icon_canvas()
    ax.add_patch(mpatches.Ellipse((5, 4.6), 3.0, 4.4, fc=cor, ec=cor, lw=2))
    ax.add_patch(Circle((5, 7.2), 1.1, fc=cor, ec=cor, lw=2))
    for yy in (5.6, 4.4, 3.2):
        ax.plot([3.5, 1.8], [yy, yy-0.6], color=cor, lw=2)
        ax.plot([6.5, 8.2], [yy, yy-0.6], color=cor, lw=2)
    ax.plot([4.6, 4.0], [7.9, 9.0], color=cor, lw=2)
    ax.plot([5.4, 6.0], [7.9, 9.0], color=cor, lw=2)
    ax.plot([5, 5], [6.0, 2.6], color="white", lw=1.5)
    salvar(fig, "icon_pragas.png", transp=True)


def icon_relogio(cor=AZUL):       # Fase I — acumulação latente
    fig, ax = _icon_canvas()
    ax.add_patch(Circle((5, 5), 3.6, fc="white", ec=cor, lw=4))
    ax.plot([5, 5], [5, 7.6], color=cor, lw=4)
    ax.plot([5, 6.8], [5, 5], color=cor, lw=4)
    ax.add_patch(Circle((5, 5), 0.3, fc=cor, ec="none"))
    salvar(fig, "icon_fase1.png", transp=True)


def icon_quebra(cor=VERM):        # Fase II — ruptura
    fig, ax = _icon_canvas()
    ax.plot([1.5, 4], [8, 6], color=cor, lw=5, solid_capstyle="round")
    ax.add_patch(Polygon([(4.4, 6.6), (3.0, 4.8), (5.2, 4.4), (3.8, 2.0)],
                 closed=False, fill=False, ec=cor, lw=5, joinstyle="round"))
    salvar(fig, "icon_fase2.png", transp=True)


def icon_enxame(cor=ROXO):        # Fase III — retroalimentação biótica
    fig, ax = _icon_canvas()
    for (x, y, s) in [(3, 6, 1.0), (6.5, 7, 0.8), (5, 4, 1.1), (7.5, 4, 0.7), (2.5, 3, 0.7)]:
        ax.add_patch(mpatches.Ellipse((x, y), 1.2*s, 1.7*s, fc=cor, ec=cor, lw=1))
        ax.add_patch(Circle((x, y+1.0*s), 0.45*s, fc=cor, ec="none"))
    salvar(fig, "icon_fase3.png", transp=True)


def icon_alerta(cor=LARANJA):
    fig, ax = _icon_canvas()
    ax.add_patch(Polygon([(5, 9), (9, 1.5), (1, 1.5)], closed=True, fc=cor, ec=cor, lw=2))
    ax.plot([5, 5], [6.8, 4.0], color="white", lw=4)
    ax.add_patch(Circle((5, 3.0), 0.35, fc="white", ec="none"))
    salvar(fig, "icon_alerta.png", transp=True)


def icon_lupa(cor=VERDE):
    fig, ax = _icon_canvas()
    ax.add_patch(Circle((4.3, 5.7), 2.6, fill=False, ec=cor, lw=4))
    ax.plot([6.2, 8.4], [3.8, 1.6], color=cor, lw=5, solid_capstyle="round")
    salvar(fig, "icon_lupa.png", transp=True)


# ---------------------------------------------------------------------------
# GRÁFICO 1 — Infográfico da Cascata (3 fases horizontais)
# ---------------------------------------------------------------------------
def grafico_cascata():
    fig, ax = plt.subplots(figsize=(13, 4.4))
    fig.patch.set_facecolor("white")
    ax.set_xlim(0, 30); ax.set_ylim(0, 10); ax.axis("off")

    fases = [
        (0.5, AZUL,    "FASE I", "Acumulação Latente",
         ["Nov–Dez / 2025", "Estresse abiótico se acumula", "14–21 dias SEM sintoma visível",
          "SAI sobe • NDVI estável"]),
        (10.3, VERM,   "FASE II", "Ruptura Sistêmica",
         ["16/Jan → 05/Fev", "Limiar fisiológico excedido", "Colapso SINCRÔNICO dos 4 talhões",
          "NDVI cai 25–54% em 20 dias"]),
        (20.1, ROXO,   "FASE III", "Retroalimentação Biótica",
         ["26/Jan → Fev", "Tecido debilitado atrai pragas", "+8.600 capturas amplificam o dano",
          "Pragas chegam 14 dias DEPOIS"]),
    ]
    w = 9.0
    for x, cor, tag, titulo, linhas in fases:
        ax.add_patch(FancyBboxPatch((x, 1.2), w, 7.3, boxstyle="round,pad=0.1,rounding_size=0.4",
                                    fc=cor, ec="none", alpha=0.12))
        ax.add_patch(FancyBboxPatch((x, 7.7), w, 1.6, boxstyle="round,pad=0.1,rounding_size=0.4",
                                    fc=cor, ec="none"))
        ax.text(x + w/2, 8.5, f"{tag}", ha="center", va="center",
                color="white", fontsize=15, fontweight="bold")
        ax.text(x + w/2, 7.05, titulo, ha="center", va="center",
                color=cor, fontsize=12.5, fontweight="bold")
        for i, t in enumerate(linhas):
            peso = "bold" if i == 0 else "normal"
            ax.text(x + 0.5, 6.1 - i*1.15, ("• " + t) if i else t, ha="left", va="center",
                    color=CINZA, fontsize=10.5, fontweight=peso)
    # setas
    for x in (9.6, 19.4):
        ax.add_patch(FancyArrow(x, 4.8, 0.9, 0, width=0.5, head_width=1.3, head_length=0.5,
                                fc=CINZA, ec="none"))
    ax.text(15, 0.4, "Lag de acumulação: 14–21 dias  •  Evidência-chave: SAI(21d) × NDVI  →  |r| = 0,702",
            ha="center", fontsize=11, style="italic", color=VERDE)
    salvar(fig, "g_cascata.png")


# ---------------------------------------------------------------------------
# GRÁFICO 2 — Veredito do ML: donut clima vs pragas
# ---------------------------------------------------------------------------
def grafico_donut():
    fig, axes = plt.subplots(1, 2, figsize=(11, 5))
    fig.patch.set_facecolor("white")
    dados = [("Modelo Básico\n(5 features — comp. v3)", 82.5, 17.5),
             ("Modelo Expandido v4\n(lags + interações)", 93.4, 6.6)]
    for ax, (titulo, clima, pragas) in zip(axes, dados):
        w, _, auto = ax.pie([clima, pragas], colors=[VERDE2, ROXO],
                            startangle=90, counterclock=False,
                            autopct=lambda p: f"{p:.1f}%", pctdistance=0.78,
                            wedgeprops=dict(width=0.42, edgecolor="white", linewidth=3),
                            textprops=dict(color="white", fontweight="bold", fontsize=13))
        ax.text(0, 0.12, f"{clima:.0f}%", ha="center", fontsize=30, fontweight="bold", color=VERDE)
        ax.text(0, -0.22, "CLIMA", ha="center", fontsize=13, color=VERDE, fontweight="bold")
        ax.set_title(titulo, fontsize=12, fontweight="bold", color=CINZA)
    fig.legend([mpatches.Patch(color=VERDE2), mpatches.Patch(color=ROXO)],
               ["Fatores Climáticos (abióticos)", "Fator Biótico (pragas)"],
               loc="lower center", ncol=2, frameon=False, fontsize=12, bbox_to_anchor=(0.5, -0.02))
    fig.suptitle("Veredito do Machine Learning — Permutation Importance",
                 fontsize=15, fontweight="bold", color=VERDE)
    fig.subplots_adjust(bottom=0.14, top=0.86)
    salvar(fig, "g_donut.png")


# ---------------------------------------------------------------------------
# GRÁFICO 3 — Evolução da atribuição climática por versão (v1 → v4)
# ---------------------------------------------------------------------------
def grafico_evolucao():
    fig, ax = plt.subplots(figsize=(11, 5))
    fig.patch.set_facecolor("white")
    labels = ["v1\nDec.Tree\n(cumsum)", "v2\nDec.Tree", "v2\nRandom\nForest",
              "v3\nRF janela\nreal", "v4\nGB perm.\nbásica", "v4\nGB perm.\nexpandida"]
    clima = [87.9, 75.6, 75.9, 71.6, 82.5, 93.4]
    pragas = [0.0, 24.4, 24.1, 28.4, 17.5, 6.6]
    x = np.arange(len(labels))
    ax.bar(x, clima, color=VERDE2, label="Clima (%)", edgecolor="white")
    ax.bar(x, pragas, bottom=clima, color=ROXO, label="Pragas (%)", edgecolor="white")
    for i, (c, p) in enumerate(zip(clima, pragas)):
        ax.text(i, c/2, f"{c:.0f}%", ha="center", va="center", color="white", fontweight="bold")
        if p > 3:
            ax.text(i, c + p/2, f"{p:.0f}%", ha="center", va="center", color="white", fontweight="bold")
    ax.set_xticks(x); ax.set_xticklabels(labels, fontsize=9)
    ax.set_ylabel("Atribuição de importância (%)")
    ax.set_ylim(0, 105)
    ax.set_title("Evolução da Atribuição Climática vs Pragas (v1 → v4)",
                 fontsize=14, fontweight="bold", color=VERDE)
    ax.legend(loc="lower right", frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    ax.axhline(50, ls="--", color="grey", lw=0.8, alpha=0.5)
    salvar(fig, "g_evolucao.png")


# ---------------------------------------------------------------------------
# GRÁFICO 4 — Timing: pragas chegam DEPOIS da queda do NDVI (dados reais)
# ---------------------------------------------------------------------------
def grafico_timing():
    ndvi = pd.read_csv(os.path.join(CSV, "processed_ndvi.csv"), parse_dates=["Date"])
    pragas = pd.read_csv(os.path.join(CSV, "processed_ekos_pests.csv"), parse_dates=["Date"])
    ndvi = ndvi.dropna(subset=["b1_mean"])
    ndvi = ndvi[ndvi["Date"] >= "2025-12-15"]

    fig, ax1 = plt.subplots(figsize=(12, 5))
    fig.patch.set_facecolor("white")
    ax1.plot(ndvi["Date"], ndvi["b1_mean"], "-o", color=VERDE, lw=2.5, ms=5, label="NDVI (vigor vegetativo)")
    ax1.set_ylabel("NDVI", color=VERDE, fontweight="bold")
    ax1.tick_params(axis="y", labelcolor=VERDE)
    ax1.set_ylim(0.35, 0.88)

    ax2 = ax1.twinx()
    ax2.bar(pragas["Date"], pragas["Total_Pragas_Dia"], color=ROXO, alpha=0.45,
            width=1.0, label="Capturas de pragas/dia")
    ax2.set_ylabel("Capturas de pragas / dia", color=ROXO, fontweight="bold")
    ax2.tick_params(axis="y", labelcolor=ROXO)

    # marcadores de eventos
    ax1.axvline(pd.Timestamp("2026-01-16"), color=VERM, ls="--", lw=2)
    ax1.text(pd.Timestamp("2026-01-16"), 0.82, " Início da queda do NDVI (16/Jan)",
             color=VERM, fontsize=10, fontweight="bold", va="top")
    ax1.axvline(pd.Timestamp("2026-02-04"), color=ROXO, ls="--", lw=2)
    ax1.text(pd.Timestamp("2026-02-04"), 0.50, " Pico de pragas (04/Fev)\n ≈ 19 dias DEPOIS",
             color=ROXO, fontsize=10, fontweight="bold", va="bottom")

    ax1.set_title("Cronologia: a praga é CONSEQUÊNCIA, não causa\nA queda do NDVI precede a explosão de pragas",
                  fontsize=14, fontweight="bold", color=CINZA)
    ax1.spines[["top"]].set_visible(False); ax2.spines[["top"]].set_visible(False)
    salvar(fig, "g_timing.png")


# ---------------------------------------------------------------------------
# GRÁFICO 5 — "Faixa de números" (hero stats) p/ slide de impacto
# ---------------------------------------------------------------------------
def grafico_kpis():
    fig, ax = plt.subplots(figsize=(13, 2.6))
    fig.patch.set_facecolor("white")
    ax.set_xlim(0, 12); ax.set_ylim(0, 3); ax.axis("off")
    kpis = [("0,702", "correlação SAI×NDVI\n(lag 21 dias)", VERDE),
            ("82,5%", "do colapso atribuído\nao clima", LARANJA),
            ("15 dias", "VPD muda antes\ndo NDVI (CUSUM)", AZUL),
            ("+8.600", "capturas de pragas\n(amplificação)", ROXO),
            ("p=0,004", "Granger reverso\nNDVI↓ → Pragas↑", VERM)]
    w = 2.3
    for i, (num, txt, cor) in enumerate(kpis):
        x = 0.15 + i*2.36
        ax.add_patch(FancyBboxPatch((x, 0.2), w, 2.6, boxstyle="round,pad=0.05,rounding_size=0.2",
                                    fc=cor, ec="none", alpha=0.12))
        ax.text(x + w/2, 2.0, num, ha="center", fontsize=22, fontweight="bold", color=cor)
        ax.text(x + w/2, 0.85, txt, ha="center", fontsize=9.5, color=CINZA)
    salvar(fig, "g_kpis.png")


if __name__ == "__main__":
    icon_termometro(); icon_gota(); icon_satelite(); icon_inseto()
    icon_relogio(); icon_quebra(); icon_enxame(); icon_alerta(); icon_lupa()
    grafico_cascata(); grafico_donut(); grafico_evolucao(); grafico_timing(); grafico_kpis()
    print("\nTodos os assets gerados em:", OUT)
