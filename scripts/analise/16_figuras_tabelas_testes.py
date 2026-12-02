"""
16_figuras_tabelas_testes.py
Figura e tabelas da seção 4.3 (testes de hipótese), a partir da saída do script 14.

1. Forest plot: r rank-bisserial com IC 95% de cada comparação de qualidade,
   um ponto por modelo, METEOR e cosseno lado a lado, faixa de ±0,1 (efeito desprezível).
2. Tabela de veredito: cada condição das hipóteses, por modelo e métrica (✓ / ×).
3. Tabelas completas para o apêndice: os 42 testes (METEOR, cosseno e tempo)
   + o complemento do tempo total.

Tudo é salvo e também mostrado no terminal.

Entrada: resultados_v3/testes/testes_pares.csv e veredito_hipoteses.csv (script 14)
Saída  : resultados_v3/figuras/forest_plot.pdf (e .png)
         resultados_v3/tabelas/tabela_veredito.tex
         resultados_v3/tabelas/apendice_testes_meteor.tex, _cosseno.tex, _tempo.tex

No LaTeX, os símbolos ✓ e × usam o pacote amssymb (\\usepackage{amssymb}).

Como rodar (na raiz do projeto, venv com pandas, numpy e matplotlib):
    python scripts/analise/16_figuras_tabelas_testes.py
"""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter, MultipleLocator
import numpy as np
import pandas as pd

pd.set_option("display.width", 220)
pd.set_option("display.max_columns", 30)

RAIZ = Path(__file__).resolve().parents[2]
V3   = RAIZ / "resultados_v3"
TES  = V3 / "testes"
FIG  = V3 / "figuras"
TAB  = V3 / "tabelas"
FIG.mkdir(exist_ok=True); TAB.mkdir(exist_ok=True)

MODELOS = ["gemma:2b", "llama3", "mistral"]
PARES   = ["P2 - P1", "P3 - P1", "P4 - P1", "P3 - P2", "P4 - P2", "P3 - P4"]
HIPOT   = {"P2 - P1": "H1", "P3 - P1": "H1", "P4 - P1": "H1, H3", "P3 - P2": "H2", "P4 - P2": "H3", "P3 - P4": "H4"}
METRICAS = {"meteor": "METEOR", "cosseno": "Similaridade de cosseno"}

# paleta validada (dataviz): azul, laranja, verde-água; marcadores diferentes como segunda codificação
COR = {"gemma:2b": "#2a78d6", "llama3": "#eb6834", "mistral": "#1baf7a"}
MARC = {"gemma:2b": "o", "llama3": "s", "mistral": "D"}
TINTA, TINTA_2, GRADE, FAIXA = "#0b0b0b", "#52514e", "#e4e3df", "#f0efec"

v = lambda x, c=3: f"{x:.{c}f}".replace(".", ",").replace("-", "−")
vt = lambda x, c=3: f"{x:.{c}f}".replace(".", ",")          # para o LaTeX (sinal de menos normal)
p_fmt = lambda p: "$<$ 0,001" if p < 0.001 else vt(p, 3)
par_tex = lambda p: p.replace(" - ", " $-$ ")

t   = pd.read_csv(TES / "testes_pares.csv")
ver = pd.read_csv(TES / "veredito_hipoteses.csv")


# ─── 1. FOREST PLOT ──────────────────────────────────────────
plt.rcParams.update({"font.size": 9, "axes.edgecolor": TINTA_2, "axes.labelcolor": TINTA,
                     "xtick.color": TINTA_2, "ytick.color": TINTA, "text.color": TINTA})
fig, eixos = plt.subplots(1, 2, figsize=(6.3, 4.2), sharey=True)
desloc = {"gemma:2b": 0.22, "llama3": 0.0, "mistral": -0.22}   # mesma ordem da legenda, de cima para baixo
ypos = {p: len(PARES) - 1 - i for i, p in enumerate(PARES)}

for ax, (met, nome) in zip(eixos, METRICAS.items()):
    ax.axvspan(-0.1, 0.1, color=FAIXA, zorder=0)
    ax.axvline(0, color=TINTA_2, lw=0.8, zorder=1)
    for i in range(len(PARES) - 1):
        ax.axhline(i + 0.5, color=GRADE, lw=0.6, zorder=0)
    s = t[(t["familia"] == "qualidade") & (t["variavel"] == met)]
    for _, l in s.iterrows():
        y = ypos[l["par"]] + desloc[l["modelo"]]
        ax.errorbar(l["r"], y, xerr=[[l["r"] - l["r_ic_inf"]], [l["r_ic_sup"] - l["r"]]],
                    fmt=MARC[l["modelo"]], ms=5, color=COR[l["modelo"]], elinewidth=1.4, capsize=0, zorder=3)
    ax.set_title(nome, fontsize=9)
    ax.set_xlim(-0.25, 0.4)
    ax.xaxis.set_major_locator(MultipleLocator(0.1))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _: v(x, 1)))
    ax.set_xlabel("r rank-bisserial (IC 95%)")
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.set_ylim(-0.7, len(PARES) - 0.5)
eixos[0].set_yticks([ypos[p] for p in PARES], [f"{p.replace(' - ', ' − ')}  ({HIPOT[p]})" for p in PARES])
for ax in eixos:
    ax.text(0, -0.55, "efeito desprezível", ha="center", va="bottom", fontsize=7, color=TINTA_2,
            bbox=dict(facecolor=FAIXA, edgecolor="none", pad=0.5))

leg = [Line2D([], [], marker=MARC[m], ls="", color=COR[m], label=m) for m in MODELOS]
fig.legend(handles=leg, loc="lower center", ncol=3, frameon=False, fontsize=8, bbox_to_anchor=(0.55, -0.01))
fig.tight_layout(rect=(0, 0.06, 1, 1))
fig.savefig(FIG / "forest_plot.pdf", bbox_inches="tight")
fig.savefig(FIG / "forest_plot.png", dpi=200, bbox_inches="tight")
plt.close(fig)

print("=" * 100)
print("1. FOREST PLOT: r e IC 95% (o que a figura mostra)")
print("=" * 100)
fp = t[t["familia"] == "qualidade"].copy()
fp["r [IC 95%]"] = fp.apply(lambda l: f"{l['r']:+.3f} [{l['r_ic_inf']:+.3f}; {l['r_ic_sup']:+.3f}]", axis=1)
print(fp.pivot_table(index="par", columns=["variavel", "modelo"], values="r [IC 95%]", aggfunc="first")
        .reindex(PARES).to_string())
print(f"Figura: {FIG / 'forest_plot.pdf'} (e .png)")


# ─── 2. TABELA DE VEREDITO ───────────────────────────────────
CONDICOES = [  # (rótulo, coluna no veredito_hipoteses.csv, True = linha-resumo em negrito | "sep" = só traço depois)
    ("H1: P2 $>$ P1", "H1_P2>P1", False), ("H1: P3 $>$ P1", "H1_P3>P1", False),
    ("H1: P4 $>$ P1", "H1_P4>P1", False), ("H1 (todas as condições)", "H1", True),
    ("H2: P3 $>$ P2", "H2_P3>P2", "sep"),
    ("H3: P4 $>$ P1", "H3_P4>P1", False), ("H3: P4 $\\approx$ P2", "H3_P4≈P2", False),
    ("H3: busca P4 mais rápida que P2", "H3_busca_P4<P2", False), ("H3 (todas as condições)", "H3", True),
    ("H4: P3 $>$ P4", "H4_P3>P4", False), ("H4: busca P3 mais lenta que P4", "H4_busca_P3>P4", False),
    ("H4 (todas as condições)", "H4", True),
]
simb = lambda b: "$\\checkmark$" if b else "$\\times$"
vv = ver.set_index(["metrica", "modelo"])

linhas_tex, linhas_term = [], []
for rot, col, resumo in CONDICOES:
    cel = [bool(vv.loc[(met, m), col]) for m in MODELOS for met in METRICAS]
    txt = f"\\textbf{{{rot}}}" if resumo is True else rot
    linhas_tex.append(f"{txt} & " + " & ".join(simb(c) for c in cel) + " \\\\")
    if resumo:
        linhas_tex.append("\\hline")
    linhas_term.append([rot.replace("$>$", ">").replace("$\\approx$", "≈")] + ["✓" if c else "×" for c in cel])

cab_mod = " & ".join(f"\\multicolumn{{2}}{{c}}{{{m}}}" for m in MODELOS)
tex_ver = "\n".join([
    "\\begin{table}[htb]",
    "\\centering",
    "\\caption{Resultado dos testes por hipótese, modelo e métrica}",
    "\\label{tab:veredito}",
    "\\small",
    "\\begin{tabular}{l|cc|cc|cc}",
    "\\hline",
    f"Condição & {cab_mod.replace('}{c}{', '}{c|}{', 2)} \\\\",
    " & METEOR & Cosseno & METEOR & Cosseno & METEOR & Cosseno \\\\",
    "\\hline",
    *linhas_tex,
    "\\end{tabular}",
    "\\legend{Nota: $\\checkmark$ = condição atendida; $\\times$ = não atendida. "
    "``A $>$ B'': teste de Wilcoxon significativo após correção de Holm ($\\alpha$ = 5\\%) e $r > 0$. "
    "``$\\approx$'': IC 95\\% do $r$ inteiramente entre $-0{,}1$ e $0{,}1$. "
    "As condições de tempo usam o tempo de recuperação.\\\\ Fonte: O autor (2026).}",
    "\\end{table}",
])
(TAB / "tabela_veredito.tex").write_text(tex_ver, encoding="utf-8")

print("\n" + "=" * 100)
print("2. TABELA DE VEREDITO (cada modelo: METEOR | cosseno)")
print("=" * 100)
cols = ["Condição"] + [f"{m} {'MET' if met == 'meteor' else 'COS'}" for m in MODELOS for met in METRICAS]
print(pd.DataFrame(linhas_term, columns=cols).to_string(index=False))
print(f"Tabela: {TAB / 'tabela_veredito.tex'}")


# ─── 3. TABELAS COMPLETAS (APÊNDICE) ─────────────────────────
def tabela_apendice(sub, titulo, rotulo, unidade=""):
    corpo = []
    for m in MODELOS:
        s = sub[sub["modelo"] == m]
        for k, (_, l) in enumerate(s.iterrows()):
            mod = f"\\multirow{{{len(s)}}}{{*}}{{{m}}}" if k == 0 else ""
            corpo.append(" & ".join([
                mod, par_tex(l["par"]),
                f"{vt(l['dif_media'], 4)} [{vt(l['dif_media_ic_inf'], 4)}; {vt(l['dif_media_ic_sup'], 4)}]",
                f"{vt(l['r'])} [{vt(l['r_ic_inf'])}; {vt(l['r_ic_sup'])}]",
                f"{vt(l['A_vence_%'], 1)} / {vt(l['empate_%'], 1)} / {vt(l['B_vence_%'], 1)}",
                vt(l["r_sem_empates"]), p_fmt(l["p_holm"]),
            ]) + " \\\\")
        corpo.append("\\hline")
    return "\n".join([
        "\\begin{table}[htb]",
        "\\centering",
        f"\\caption{{{titulo}}}",
        f"\\label{{{rotulo}}}",
        "\\footnotesize",
        "\\resizebox{\\textwidth}{!}{%",
        "\\begin{tabular}{llccccc}",
        "\\hline",
        f"Modelo & Par (A $-$ B) & Dif. média{unidade} [IC 95\\%] & $r$ [IC 95\\%] & A / empate / B (\\%) & $r$ sem empates & $p$ (Holm) \\\\",
        "\\hline",
        *corpo,
        "\\end{tabular}}",
        "\\legend{Nota: teste de Wilcoxon pareado bilateral, empates divididos entre as duas direções; "
        "$r$ = correlação rank-bisserial; IC 95\\% por bootstrap (2.000 reamostragens); "
        "n = 4.719 perguntas por comparação.\\\\ Fonte: O autor (2026).}",
        "\\end{table}",
    ])

apendices = {
    "meteor":  (t[(t["familia"] == "qualidade") & (t["variavel"] == "meteor")],
                "Testes de Wilcoxon pareados: METEOR", "tab:apendice_meteor", ""),
    "cosseno": (t[(t["familia"] == "qualidade") & (t["variavel"] == "cosseno")],
                "Testes de Wilcoxon pareados: similaridade de cosseno", "tab:apendice_cosseno", ""),
    "tempo":   (t[t["familia"].isin(["tempo", "complementar"])].assign(
                    par=lambda x: x["par"] + np.where(x["variavel"] == "tempo_total_s", " (total)", " (recuperação)")),
                "Testes de Wilcoxon pareados: tempo (H3, H4 e complemento do tempo total)", "tab:apendice_tempo", " (s)"),
}
print("\n" + "=" * 100)
print("3. TABELAS DO APÊNDICE")
print("=" * 100)
for nome, (sub, titulo, rotulo, un) in apendices.items():
    (TAB / f"apendice_testes_{nome}.tex").write_text(tabela_apendice(sub, titulo, rotulo, un), encoding="utf-8")
    print(f"\n{titulo}:")
    print(sub[["modelo", "par", "dif_media", "r", "r_ic_inf", "r_ic_sup", "empate_%", "r_sem_empates", "p_holm"]]
          .to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    print(f"Tabela: {TAB / f'apendice_testes_{nome}.tex'}")
print("\nAs tabelas do apêndice usam \\multirow (pacote multirow) e os símbolos usam amssymb.")