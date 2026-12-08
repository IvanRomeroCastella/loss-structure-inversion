#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
figuras.py -- the paper's figures and Table 2 ("figuras" = figures): PDF for LaTeX + PNG preview, in results/figuras/.

Reads only results already computed: plano.json, curvas_forward_pares.json, zonas.json, zonas_media.json,
circuito_resumen_sin_cola.json. Palette: input table #257de0 (circle), output table #f47230 (square), context grey;
every series also has a direct label and its own marker shape, so the figures read in black and white.

  fig1_inversion    (a) damage in the degraded table vs loss cost; (b) hidden layers 1-6 vs loss cost. One point
                    per cross-seed pair.
  fig2_profundidad  (a) damage per layer, input and output table (thin: pairs, thick: mean); (b) rho(loss, damage)
                    per layer, BPE family.
  fig3_plano        all 8 conditions: mean and range over the 6 pairs, symlog x axis.
  tabla_circuito    Table 2 (LaTeX): loss, internal damage, generation cost, real words.
  figA_circuito     bits per character of the generated text by position (Appendix C).

USAGE:  python figuras.py
"""

import os
import json

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

SRC = os.path.dirname(os.path.abspath(__file__))
AQUI = os.path.dirname(SRC)   # repo root: corpus/, runs/, cache/, results/
SAL = os.path.join(AQUI, "results")
OUT = os.path.join(SAL, "figuras")
SEEDS = (42, 43, 44)
CRUZ = [(a, b) for a in SEEDS for b in SEEDS if a != b]        # order of vara.cruzados

AZUL, NARANJA = "#257de0", "#f47230"
GRIS, GRIS_CLARO = "#8a8a8a", "#d9d9d9"
TXT, TXT2 = "#191919", "#666666"
ESTILO = {"deg_ent": dict(color=AZUL, marker="o", nombre="input table degraded (deg_ent)"),
          "deg_sal": dict(color=NARANJA, marker="s", nombre="output table degraded (deg_sal)")}

plt.rcParams.update({
    "font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7,
    "legend.fontsize": 7, "axes.edgecolor": TXT2, "axes.labelcolor": TXT, "xtick.color": TXT2,
    "ytick.color": TXT2, "text.color": TXT, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": "#ececec", "grid.linewidth": 0.6, "axes.axisbelow": True,
    "pdf.fonttype": 42, "font.family": "DejaVu Sans", "lines.linewidth": 2,
})


def guardar(fig, nombre):
    os.makedirs(OUT, exist_ok=True)
    # no creation date and a fixed producer string in the files: the same data give the same bytes, so the figures
    # shipped in results/figuras/ do not change when the report is rebuilt
    meta = {"pdf": {"CreationDate": None, "Producer": None}, "png": {"Software": None}}
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(OUT, f"{nombre}.{ext}"), dpi=220, bbox_inches="tight", metadata=meta[ext])
    plt.close(fig)
    print(f"-> results/figuras/{nombre}.pdf / .png")


def puntos(cc):
    """(x, y) per cross pair: x = loss cost of the condition's seed; y = damage = 1 - r~ (mean over layers)."""
    x = [cc["delta_bpc"][SEEDS.index(s)] for s, _ in CRUZ]
    y = [1 - v for v in cc["cruzados"]["area"]]
    return np.array(x), np.array(y)


# ============================================================ fig 1
def fig1(pl):
    fig, axs = plt.subplots(1, 2, figsize=(5.5, 2.35), sharex=True, sharey=True)
    paneles = [("tabla_intervenida", "(a) Damage in the degraded table itself"),
               ("forward", "(b) Damage inside the network (layers 1–6)")]
    for ax, (plano, titulo) in zip(axs, paneles):
        cc = pl[plano]["contra_control"]
        techo = [1 - v for c in ("deg_ent", "deg_sal") for v in cc[c]["techo"]["area"]]
        if plano == "forward":
            techo = [1 - v for v in cc["deg_ent"]["techo"]["area"]]
        ax.scatter(np.zeros(len(techo)), techo, s=22, color=GRIS, edgecolor="white", linewidth=0.8, zorder=3)
        ax.annotate("control\n(seed to seed)", (0, max(techo)), xytext=(6, 8), textcoords="offset points",
                    fontsize=6.5, color=TXT2, va="bottom")
        for c, e in ESTILO.items():
            x, y = puntos(cc[c])
            ax.scatter(x, y, s=26, color=e["color"], marker=e["marker"], edgecolor="white", linewidth=0.8,
                       zorder=4)
        ax.set_title(titulo, loc="left", color=TXT)
        ax.set_xlim(-0.04, 0.62)
        ax.set_ylim(-0.08, 1.0)
        ax.set_xlabel("Loss cost: Δ bits per character vs control")
    axs[0].set_ylabel("Structural damage\n(0 = another seed, 1 = untrained)")
    # direct labels, in text ink, next to each cloud (panel a)
    cc = pl["tabla_intervenida"]["contra_control"]
    for c, (dx, dy, ha) in {"deg_ent": (-8, 0, "right"), "deg_sal": (0, 12, "center")}.items():
        x, y = puntos(cc[c])
        ax0 = axs[0]
        ax0.annotate("input table\n(deg_ent)" if c == "deg_ent" else "output table\n(deg_sal)",
                     (x.mean(), y.mean()), xytext=(dx, dy), textcoords="offset points", ha=ha, va="center",
                     fontsize=6.5, color=TXT)
    cc = pl["forward"]["contra_control"]
    for c, (dx, dy, ha) in {"deg_ent": (-8, 0, "right"), "deg_sal": (0, 12, "center")}.items():
        x, y = puntos(cc[c])
        axs[1].annotate("deg_ent" if c == "deg_ent" else "deg_sal", (x.mean(), y.mean()), xytext=(dx, dy),
                        textcoords="offset points", ha=ha, va="center", fontsize=6.5, color=TXT)
    h = [plt.Line2D([], [], ls="", marker=e["marker"], color=e["color"], markeredgecolor="white", markersize=5.5,
                    label=e["nombre"]) for e in ESTILO.values()]
    h.append(plt.Line2D([], [], ls="", marker="o", color=GRIS, markeredgecolor="white", markersize=5.5,
                        label="control pairs (noise ceiling)"))
    fig.legend(handles=h, loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.5, -0.1))
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    guardar(fig, "fig1_inversion")


# ============================================================ fig 2
def fig2(pares, zonas, zonas_media):
    fig, axs = plt.subplots(1, 2, figsize=(5.5, 2.3), gridspec_kw={"width_ratios": [1.35, 1]})
    ax = axs[0]
    capas = np.arange(9)
    ax.axvspan(0.5, 6.5, color="#f5f5f5", zorder=0)
    ax.text(3.5, -0.05, "shaded: layers averaged in Fig. 1b", ha="center", va="bottom", fontsize=6, color=TXT2)
    for c, e in ESTILO.items():
        curvas = np.array([1 - np.array(v) for v in pares[c].values()])
        for v in curvas:
            ax.plot(capas, v, color=e["color"], lw=0.7, alpha=0.35, zorder=2)
        m = curvas.mean(0)
        ax.plot(capas, m, color=e["color"], lw=2, marker=e["marker"], markersize=4, markeredgecolor="white",
                zorder=3)
        ax.annotate("deg_ent" if c == "deg_ent" else "deg_sal", (5, m[5]), xytext=(6, 4 if c == "deg_ent" else 7),
                    textcoords="offset points", ha="left", fontsize=6.5, color=TXT)
    ax.set_xticks(capas, ["emb"] + [str(i) for i in range(1, 9)])
    ax.set_xlabel("Layer (emb = input embeddings)")
    ax.set_ylabel("Structural damage")
    ax.set_ylim(-0.08, 1.1)
    ax.set_title("(a) The inversion flattens with depth", loc="left")
    ax = axs[1]
    r_ult = [c["rho"] for c in zonas["capas_bpe"]]
    r_med = [c["rho"] for c in zonas_media["capas_bpe"]]
    ax.axhline(0, color=TXT2, lw=0.6)
    assert np.allclose(r_ult, r_med), "the two readouts no longer coincide: draw both"
    ax.plot(capas, r_ult, color=TXT, lw=2, marker="o", markersize=3.5, markeredgecolor="white")
    ax.text(8, 0.08, "BPE family, n = 5 conditions\nidentical with last-token\nand mean-over-tokens readouts",
            ha="right", va="bottom", fontsize=6, color=TXT2)
    ax.set_xticks(capas, ["emb"] + [str(i) for i in range(1, 9)])
    ax.set_ylim(0, 1.05)
    ax.set_xlabel("Layer")
    ax.set_ylabel("Spearman ρ (loss cost, damage)")
    ax.set_title("(b) Order converges to the loss's", loc="left")
    fig.tight_layout()
    guardar(fig, "fig2_profundidad")


# ============================================================ fig 3
ETIQ = {"colapso09": "collapse (0.9)", "deg_ent": "input table", "deg_sal": "output table",
        "alpha05": "input LR ×0.5", "ciego": "frozen random input", "ambas_congel": "both frozen*",
        "reset": "trigrams, reset", "corrido": "trigrams, shifted"}
OFFS = {"colapso09": (6, -9), "deg_ent": (-6, 6), "deg_sal": (-8, -10), "alpha05": (6, 5), "ciego": (-6, 6),
        "ambas_congel": (6, 5), "reset": (6, 5), "corrido": (6, 4)}


def fig3(pl):
    cc = pl["forward"]["contra_control"]
    fig, ax = plt.subplots(figsize=(5.5, 2.9))
    ax.axvline(0, color=TXT2, lw=0.6, zorder=1)
    ax.text(0.0012, 0.97, f"seed-to-seed noise in loss: {pl['ruido_loss']['max']:.4f}\n(every condition lies outside it)",
            fontsize=6,
            color=TXT2, va="top")
    for c, et in ETIQ.items():
        x, y = puntos(cc[c])
        seg = c in ("reset", "corrido")
        col = ESTILO[c]["color"] if c in ESTILO else GRIS
        mk = ESTILO[c]["marker"] if c in ESTILO else ("D" if seg else "o")
        ax.errorbar(x.mean(), y.mean(), xerr=[[x.mean() - x.min()], [x.max() - x.mean()]],
                    yerr=[[y.mean() - y.min()], [y.max() - y.mean()]], fmt="none", ecolor=col, elinewidth=0.8,
                    alpha=0.7, zorder=2)
        ax.scatter([x.mean()], [y.mean()], s=34, marker=mk, color="white" if seg else col, edgecolor=col,
                   linewidth=1.2 if seg else 0.8, zorder=3)
        dx, dy = OFFS[c]
        ax.annotate(et, (x.mean(), y.mean()), xytext=(dx, dy), textcoords="offset points",
                    ha="left" if dx > 0 else "right", fontsize=6.5, color=TXT)
    ax.set_xscale("symlog", linthresh=0.003, linscale=0.25)
    ax.set_xticks([-0.03, -0.01, 0, 0.01, 0.03, 0.1, 0.3], ["−0.03", "−0.01", "0", "0.01", "0.03", "0.1", "0.3"])
    ax.set_xticks([], minor=True)
    ax.set_xlim(-0.04, 0.8)
    ax.set_ylim(-0.05, 1.0)
    ax.set_xlabel("Loss cost: Δ bits per character vs control (symlog)")
    ax.set_ylabel("Structural damage (layers 1–6)")
    h = [plt.Line2D([], [], ls="", marker="o", color=GRIS, markersize=5, label="BPE family"),
         plt.Line2D([], [], ls="", marker="D", color=GRIS, markerfacecolor="white", markersize=5,
                    label="segmentation family (readout-dependent)")]
    ax.legend(handles=h, frameon=False, loc="upper left", bbox_to_anchor=(0.0, 0.9))
    ax.set_title("All conditions: mean and range over the 6 cross-seed pairs", loc="left")
    fig.tight_layout()
    guardar(fig, "fig3_plano")


# ============================================================ closed loop: Table 2 + appendix curve
AQUA = "#00b894"
CIRC = os.path.join(SAL, "circuito_resumen_sin_cola.json")
NOMBRE_EN = {"control": "control", "colapso09": "collapse (0.9)", "deg_ent": "input table (deg_ent)",
             "deg_sal": "output table (deg_sal)", "alpha05": "input LR ×0.5", "ciego": "frozen random input",
             "ambas_congel": "both frozen", "reset": "trigrams, reset", "corrido": "trigrams, shifted"}


def tabla_circuito(pl, cr):
    """LaTeX (booktabs): loss, internal damage, generation. Ordered by loss cost."""
    cc = pl["forward"]["contra_control"]
    C = cr["condiciones"]
    filas = sorted([c for c in NOMBRE_EN if c != "control"], key=lambda c: -np.mean(cc[c]["delta_bpc"]))
    L = [r"\begin{tabular}{lrrrr}", r"\toprule",
         r"condition & $\Delta$bpc (loss) & damage (layers 1--6) & $\Delta$bpc (generation) & real words \\",
         r"\midrule"]
    tex = lambda t: t.replace("_", r"\_").replace("×", r"$\times$")
    num = lambda v, f: (format(v, f)).replace("-", "$-$")
    for c in filas:
        L.append(f"{tex(NOMBRE_EN[c])} & {num(np.mean(cc[c]['delta_bpc']), '+.3f')} & {cc[c]['y_area']:.2f} & "
                 f"{num(C[c]['dB'], '+.2f')} & {C[c]['frac_palabras']:.2f} \\\\")
    L += [r"\midrule", f"control & 0 & 0 & 0 & {C['control']['frac_palabras']:.2f} \\\\",
          f"seed noise & {pl['ruido_loss']['max']:.4f} & -- & {cr['ruido_B_controles']:.3f} & -- \\\\", r"\bottomrule", r"\end{tabular}"]
    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, "tabla_circuito.tex"), "w", encoding="utf-8") as f:
        f.write("\n".join(L) + "\n")
    print("-> results/figuras/tabla_circuito.tex")


def fig_a_circuito(cr):
    fig, ax = plt.subplots(figsize=(5.5, 2.6))
    x = np.arange(1, 6)
    xl = ["0–200", "200–400", "400–600", "600–800", "800–1000"]
    for c in ("alpha05", "ciego", "ambas_congel", "reset", "corrido"):
        ax.plot(x, cr["condiciones"][c]["curva"], color=GRIS_CLARO, lw=1, zorder=1)
    ax.plot(x, cr["humano"]["curva"], color=TXT2, lw=1.2, ls=(0, (3, 2)), zorder=2)
    ax.annotate("human text", (5, cr["humano"]["curva"][-1]), xytext=(6, 0), textcoords="offset points",
                fontsize=6.5, color=TXT, va="center")
    estilos = [("control", GRIS, "o", "control"), ("deg_ent", AZUL, "o", "deg_ent"),
               ("deg_sal", NARANJA, "s", "deg_sal"), ("colapso09", AQUA, "^", "collapse (0.9)")]
    for c, col, mk, et in estilos:
        por_s = np.array([cr["por_semilla"][c][s]["curva"] for s in cr["por_semilla"][c]])
        ax.fill_between(x, por_s.min(0), por_s.max(0), color=col, alpha=0.15, lw=0, zorder=2)
        m = np.array(cr["condiciones"][c]["curva"])
        ax.plot(x, m, color=col, lw=2, marker=mk, markersize=4, markeredgecolor="white", zorder=3)
        ax.annotate(et, (5, m[-1]), xytext=(6, {"deg_sal": 5, "colapso09": -6}.get(c, 4)),
                    textcoords="offset points", fontsize=6.5, color=TXT, va="center")
    ax.annotate("other conditions", (3, cr["condiciones"]["corrido"]["curva"][2]), xytext=(0, 6),
                textcoords="offset points", fontsize=6, color=TXT2, ha="center")
    ax.set_xticks(x, xl)
    ax.set_xlim(0.8, 5.9)
    ax.set_xlabel("Position in the generated continuation (characters)")
    ax.set_ylabel("Bits per character, read by\ncontrol models of other seeds")
    ax.set_title("Free generation (T = 1): no condition degrades faster than the control", loc="left")
    fig.tight_layout()
    guardar(fig, "figA_circuito")


def main():
    pl = json.load(open(os.path.join(SAL, "plano.json")))
    pares = json.load(open(os.path.join(SAL, "curvas_forward_pares.json")))
    z = json.load(open(os.path.join(SAL, "zonas.json")))
    zm = json.load(open(os.path.join(SAL, "zonas_media.json")))
    fig1(pl)
    fig2(pares, z, zm)
    fig3(pl)
    cr = json.load(open(CIRC))
    tabla_circuito(pl, cr)
    fig_a_circuito(cr)


if __name__ == "__main__":
    main()
