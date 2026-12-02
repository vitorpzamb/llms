"""
15_figura_tabela_qualidade.py
Figura e tabelas da seção 4.2 (qualidade das respostas: visão geral).

Figura: média de METEOR (linha de cima) e cosseno (linha de baixo) por pipeline,
        um painel por modelo, com IC 95% da média (aproximação normal: média ± 1,96·dp/√n).
        Com 4.719 perguntas, os intervalos são estreitos (cerca de ±0,005) e quase
        do tamanho do ponto.
        P1-P4 em ponto cheio, P5 (referência) em ponto vazado, teto extrativo tracejado.
Tabelas: média (desvio padrão) e mediana por pipeline e modelo, uma para cada métrica,
         já em LaTeX (vírgula decimal), com o P5 separado e o teto em nota.

Entrada: resultados_v3/resultados_P1..P5.csv, resultados_v3/oraculo/teto_extrativo.csv
Saída  : resultados_v3/figuras/qualidade_media.pdf (para o LaTeX) e .png (para conferir)
         resultados_v3/tabelas/tabela_meteor.tex, tabela_cosseno.tex, qualidade_resumo.csv

Como rodar (na raiz do projeto, venv com pandas, numpy e matplotlib):
    pip install matplotlib
    python scripts/analise/15_figura_tabela_qualidade.py
"""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter, MultipleLocator
import numpy as np
import pandas as pd

RAIZ   = Path(__file__).resolve().parents[2]
V3     = RAIZ / "resultados_v3"
FIG    = V3 / "figuras"
TAB    = V3 / "tabelas"
FIG.mkdir(exist_ok=True); TAB.mkdir(exist_ok=True)

PIPES   = ["P1", "P2", "P3", "P4", "P5"]
MODELOS = ["gemma:2b", "llama3", "mistral"]
METRICAS = {"meteor": "METEOR", "cosseno": "Similaridade de cosseno"}

# cores (texto em tinta neutra; uma cor só para os pontos)
COR_PONTO = "#2a78d6"
TINTA     = "#0b0b0b"
TINTA_2   = "#52514e"
GRADE     = "#e4e3df"

virgula = lambda x, casas=2: f"{x:.{casas}f}".replace(".", ",")


# ─── DADOS ───────────────────────────────────────────────────
d = pd.concat([pd.read_csv(V3 / f"resultados_{p}.csv", usecols=["pipeline", "modelo", "meteor", "cosseno"])
               for p in PIPES], ignore_index=True)
teto = pd.read_csv(V3 / "oraculo" / "teto_extrativo.csv")
teto_val = {"meteor": teto["teto_meteor"].mean(), "cosseno": teto["teto_cosseno"].mean()}

linhas = []
for (p, m), g in d.groupby(["pipeline", "modelo"]):
    for met in METRICAS:
        x = g[met].dropna()
        ep = x.std() / np.sqrt(len(x))
        linhas.append({"pipeline": p, "modelo": m, "metrica": met, "n": len(x),
                       "media": x.mean(), "dp": x.std(), "mediana": x.median(),
                       "ic_inf": x.mean() - 1.96 * ep, "ic_sup": x.mean() + 1.96 * ep})
res = pd.DataFrame(linhas)
res.to_csv(TAB / "qualidade_resumo.csv", index=False)


# ─── FIGURA ──────────────────────────────────────────────────
plt.rcParams.update({"font.size": 9, "axes.edgecolor": TINTA_2, "axes.labelcolor": TINTA,
                     "xtick.color": TINTA_2, "ytick.color": TINTA_2, "text.color": TINTA})
fig, eixos = plt.subplots(2, 3, figsize=(6.3, 4.6), sharey="row")
xpos = np.arange(len(PIPES))

for i, met in enumerate(METRICAS):
    for j, mod in enumerate(MODELOS):
        ax = eixos[i, j]
        s = res[(res["metrica"] == met) & (res["modelo"] == mod)].set_index("pipeline").loc[PIPES]
        for k, p in enumerate(PIPES):
            ref = p == "P5"
            ax.errorbar(k, s.loc[p, "media"],
                        yerr=[[s.loc[p, "media"] - s.loc[p, "ic_inf"]], [s.loc[p, "ic_sup"] - s.loc[p, "media"]]],
                        fmt="o", ms=5, capsize=2.5, elinewidth=1.2, capthick=1.2, color=COR_PONTO,
                        mfc="white" if ref else COR_PONTO, mec=COR_PONTO, mew=1.5, zorder=3)
        ax.axhline(teto_val[met], ls="--", lw=1, color=TINTA_2, zorder=1)
        ax.axvline(3.5, lw=0.8, color=GRADE, zorder=0)          # separa o P5
        ax.set_xticks(xpos, PIPES)
        ax.set_xlim(-0.6, len(PIPES) - 0.4)
        ax.grid(axis="y", color=GRADE, lw=0.6, zorder=0)
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(length=0)
        ax.yaxis.set_major_locator(MultipleLocator(0.05 if met == "meteor" else 0.02))
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: virgula(v)))
        if i == 0:
            ax.set_title(mod, fontsize=9, color=TINTA)
        if j == 0:
            ax.set_ylabel(METRICAS[met])
            ax.text(-0.45, teto_val[met], "teto extrativo", va="bottom", ha="left", fontsize=7.5, color=TINTA_2)

legenda = [Line2D([], [], marker="o", ls="", color=COR_PONTO, label="Pipelines avaliados (P1–P4)"),
           Line2D([], [], marker="o", ls="", mfc="white", mec=COR_PONTO, mew=1.5, label="Oráculo (P5, referência)"),
           Line2D([], [], ls="--", lw=1, color=TINTA_2, label="Teto extrativo")]
fig.legend(handles=legenda, loc="lower center", ncol=3, frameon=False, fontsize=8, bbox_to_anchor=(0.5, -0.01))
fig.tight_layout(rect=(0, 0.05, 1, 1))
fig.savefig(FIG / "qualidade_media.pdf", bbox_inches="tight")
fig.savefig(FIG / "qualidade_media.png", dpi=200, bbox_inches="tight")
plt.close(fig)


# ─── TABELAS LaTeX ───────────────────────────────────────────
def tabela(met):
    t = res[res["metrica"] == met].set_index(["pipeline", "modelo"])
    nome = METRICAS[met]
    cab = " & ".join(f"\\multicolumn{{2}}{{c|}}{{{m}}}" if k < 2 else f"\\multicolumn{{2}}{{c}}{{{m}}}"
                     for k, m in enumerate(MODELOS))
    corpo = []
    for p in PIPES:
        if p == "P5":
            corpo.append("\\hline")
        celulas = []
        for m in MODELOS:
            l = t.loc[(p, m)]
            celulas += [f"{virgula(l['media'], 4)} ({virgula(l['dp'], 4)})", virgula(l["mediana"], 4)]
        rot = "P5 (oráculo)" if p == "P5" else p
        corpo.append(f"{rot} & " + " & ".join(celulas) + " \\\\")
    return "\n".join([
        "\\begin{table}[htb]",
        "\\centering",
        f"\\caption{{{nome} das respostas por pipeline e modelo}}",
        f"\\label{{tab:qualidade_{met}}}",
        "\\small",
        "\\begin{tabular}{l|cc|cc|cc}",
        "\\hline",
        f"Pipeline & {cab} \\\\",
        " & Média (DP) & Mediana & Média (DP) & Mediana & Média (DP) & Mediana \\\\",
        "\\hline",
        *corpo,
        "\\hline",
        "\\end{tabular}",
        f"\\legend{{Nota: teto extrativo ({nome}) = {virgula(teto_val[met], 4)}. "
        f"DP = desvio padrão. n = 4.719 perguntas por célula.\\\\ Fonte: O autor (2026).}}",
        "\\end{table}",
    ])

for met in METRICAS:
    (TAB / f"tabela_{met}.tex").write_text(tabela(met), encoding="utf-8")

print(res.pivot_table(index="pipeline", columns=["metrica", "modelo"], values="media").round(4).to_string())
print(f"\nFigura: {FIG / 'qualidade_media.pdf'} (e .png)")
print(f"Tabelas: {TAB / 'tabela_meteor.tex'}, {TAB / 'tabela_cosseno.tex'}")