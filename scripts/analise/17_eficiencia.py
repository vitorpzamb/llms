"""
17_eficiencia.py
Tabela e figura da seção 4.4 (eficiência computacional). P1 a P4 (o P5 não tem busca real).

1. Tabela: médias por pipeline e modelo de tokens do prompt e da resposta e do tempo
   por etapa (busca, leitura, geração, total). Médias porque somam (busca + leitura +
   geração ≈ total); as medianas saem no terminal.
2. Figura: qualidade × tempo, um ponto por pipeline e modelo (tempo total médio no
   eixo x, METEOR e cosseno médios no eixo y, dois painéis).
3. Terminal: as tabelas acima, a participação de cada etapa no tempo total, a
   velocidade (tokens/s) e o custo extra de cada pipeline em relação ao P1.

Entrada: resultados_v3/resultados_P1..P4.csv
Saída  : resultados_v3/tabelas/tabela_tempo.tex
         resultados_v3/figuras/qualidade_tempo.pdf (e .png)
         resultados_v3/tabelas/eficiencia_resumo.csv

Como rodar (na raiz do projeto, venv com pandas, numpy e matplotlib):
    python scripts/analise/17_eficiencia.py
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
FIG  = V3 / "figuras"
TAB  = V3 / "tabelas"
FIG.mkdir(exist_ok=True); TAB.mkdir(exist_ok=True)

PIPES   = ["P1", "P2", "P3", "P4"]
MODELOS = ["gemma:2b", "llama3", "mistral"]
COLS = ["tokens_prompt", "tokens_resposta", "tempo_retrieval_s", "tempo_leitura_s",
        "tempo_geracao_s", "tempo_total_s", "meteor", "cosseno"]

# paleta validada (a mesma do forest plot) + marcadores como segunda codificação
COR  = {"gemma:2b": "#2a78d6", "llama3": "#eb6834", "mistral": "#1baf7a"}
MARC = {"gemma:2b": "o", "llama3": "s", "mistral": "D"}
TINTA, TINTA_2, GRADE = "#0b0b0b", "#52514e", "#e4e3df"
# posição do rótulo de cada pipeline em relação ao ponto (em pontos tipográficos)
ROT = {"P1": (-7, 0, "right", "center"), "P2": (0, 7, "center", "bottom"),
       "P3": (7, 0, "left", "center"), "P4": (0, -7, "center", "top")}
# ajustes onde os rótulos de modelos diferentes se encostam (conferidos na figura)
ROT_AJUSTE = {("llama3", "P1", "meteor"): (0, -7, "center", "top"),
              ("llama3", "P1", "cosseno"): (0, -7, "center", "top"),
              ("mistral", "P4", "cosseno"): (7, 0, "left", "center")}

vt = lambda x, c=3: f"{x:.{c}f}".replace(".", ",")
milhar = lambda x: f"{x:,.0f}".replace(",", ".")


# ─── DADOS ───────────────────────────────────────────────────
d = pd.concat([pd.read_csv(V3 / f"resultados_{p}.csv", usecols=["pipeline", "modelo"] + COLS)
               for p in PIPES], ignore_index=True)
g = d.groupby(["modelo", "pipeline"])
media, mediana = g[COLS].mean(), g[COLS].median()
media.to_csv(TAB / "eficiencia_resumo.csv")


# ─── 1. TABELA LaTeX ─────────────────────────────────────────
outros_ms = 1000 * (media["tempo_total_s"] - media[["tempo_retrieval_s", "tempo_leitura_s", "tempo_geracao_s"]].sum(axis=1))
corpo = []
for m in MODELOS:
    for k, p in enumerate(PIPES):
        l = media.loc[(m, p)]
        mod = f"\\multirow{{{len(PIPES)}}}{{*}}{{{m}}}" if k == 0 else ""
        corpo.append(" & ".join([
            mod, p, milhar(l["tokens_prompt"]), milhar(l["tokens_resposta"]),
            vt(l["tempo_retrieval_s"]), vt(l["tempo_leitura_s"]), vt(l["tempo_geracao_s"]),
            vt(l["tempo_total_s"]),
        ]) + " \\\\")
    corpo.append("\\hline")
tex = "\n".join([
    "\\begin{table}[htb]",
    "\\centering",
    "\\caption{Tokens e tempo médio por etapa, por pipeline e modelo}",
    "\\label{tab:tempo}",
    "\\small",
    "\\begin{tabular}{llcccccc}",
    "\\hline",
    " & & \\multicolumn{2}{c}{Tokens} & \\multicolumn{4}{c}{Tempo médio (s)} \\\\",
    "Modelo & Pipeline & Prompt & Resposta & Busca & Leitura & Geração & Total \\\\",
    "\\hline",
    *corpo,
    "\\end{tabular}",
    "\\legend{Nota: médias de 4.719 perguntas. O total inclui, além das etapas mostradas, "
    f"a carga do modelo e custos de comunicação e processamento interno do Ollama "
    f"(de {outros_ms.min():.0f} a {outros_ms.max():.0f} ms em média). "
    "No P3, a busca inclui o reranqueamento.\\\\ Fonte: O autor (2026).}",
    "\\end{table}",
])
(TAB / "tabela_tempo.tex").write_text(tex, encoding="utf-8")


# ─── 2. FIGURA: QUALIDADE × TEMPO ────────────────────────────
plt.rcParams.update({"font.size": 9, "axes.edgecolor": TINTA_2, "axes.labelcolor": TINTA,
                     "xtick.color": TINTA_2, "ytick.color": TINTA_2, "text.color": TINTA})
fig, eixos = plt.subplots(1, 2, figsize=(6.3, 3.4))
for ax, (met, nome) in zip(eixos, [("meteor", "METEOR médio"), ("cosseno", "Cosseno médio")]):
    for m in MODELOS:
        for p in PIPES:
            x, y = media.loc[(m, p), "tempo_total_s"], media.loc[(m, p), met]
            ax.plot(x, y, MARC[m], color=COR[m], ms=6, zorder=3)
            dx, dy, ha, va = ROT_AJUSTE.get((m, p, met), ROT[p])
            ax.annotate(p, (x, y), xytext=(dx, dy), textcoords="offset points",
                        ha=ha, va=va, fontsize=7, color=TINTA_2)
    ax.set_xlabel("Tempo total médio por pergunta (s)")
    ax.set_ylabel(nome)
    ax.set_xlim(0, 2.25)
    ax.xaxis.set_major_locator(MultipleLocator(0.5))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: vt(v, 1)))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: vt(v, 2)))
    ax.grid(color=GRADE, lw=0.6, zorder=0)
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(length=0)
    ax.margins(y=0.12)
leg = [Line2D([], [], marker=MARC[m], ls="", color=COR[m], label=m) for m in MODELOS]
fig.legend(handles=leg, loc="lower center", ncol=3, frameon=False, fontsize=8, bbox_to_anchor=(0.5, -0.02))
fig.tight_layout(rect=(0, 0.07, 1, 1))
fig.savefig(FIG / "qualidade_tempo.pdf", bbox_inches="tight")
fig.savefig(FIG / "qualidade_tempo.png", dpi=200, bbox_inches="tight")
plt.close(fig)


# ─── 3. TERMINAL ─────────────────────────────────────────────
def secao(t):
    print("\n" + "=" * 100); print(t); print("=" * 100)

tempos = ["tempo_retrieval_s", "tempo_leitura_s", "tempo_geracao_s", "tempo_total_s"]
secao("1. MÉDIAS (o que vai na tabela)")
print(media[["tokens_prompt", "tokens_resposta"] + tempos].round(4).to_string())
secao("MEDIANAS (para comparação)")
print(mediana[["tokens_prompt", "tokens_resposta"] + tempos].round(4).to_string())

secao("PARTICIPAÇÃO DE CADA ETAPA NO TEMPO TOTAL (%, a partir das médias)")
part = media[tempos[:3]].div(media["tempo_total_s"], axis=0) * 100
part["outros"] = 100 - part.sum(axis=1)
print(part.round(1).to_string())

secao("VELOCIDADE (tokens por segundo, soma de tokens / soma de tempo)")
vel = pd.DataFrame({"geracao_tok_s": g["tokens_resposta"].sum() / g["tempo_geracao_s"].sum(),
                    "leitura_tok_s": g["tokens_prompt"].sum() / g["tempo_leitura_s"].sum()})
print(vel.round(1).to_string())

secao("CUSTO EXTRA EM RELAÇÃO AO P1 (tempo total médio, s e %)")
extra = []
for m in MODELOS:
    base = media.loc[(m, "P1"), "tempo_total_s"]
    for p in PIPES[1:]:
        t = media.loc[(m, p), "tempo_total_s"]
        extra.append({"modelo": m, "pipeline": p, "total_s": t, "extra_s": t - base, "extra_%": 100 * (t - base) / base})
print(pd.DataFrame(extra).round(3).to_string(index=False))

secao("2. FIGURA QUALIDADE × TEMPO (pontos)")
print(media[["tempo_total_s", "meteor", "cosseno"]].round(4).to_string())

print(f"\nTabela: {TAB / 'tabela_tempo.tex'}")
print(f"Figura: {FIG / 'qualidade_tempo.pdf'} (e .png)")