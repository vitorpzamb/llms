"""
18_escada_gargalo.py
Cálculos, tabelas e figura da seção 4.6 (onde está o gargalo). Só descritivo: médias
e intervalos de confiança por bootstrap pareado nas perguntas, sem testes de hipótese.

1. Escada: médias de P1, P2, P3, P4, P5 e do teto extrativo, nas mesmas perguntas.
2. Distâncias (com IC 95%):
     ganho da busca      P3 - P1
     perda da busca      P5 - P3   (e P5 - P2, P5 - P4)
     perda no modelo     teto - P5
     limite da métrica   1 - teto
     lacuna fechada      (P3 - P1) / (P5 - P1)
3. Pergunta a pergunta: % de perguntas em que P3 e P5 passam do teto.
4. Acerto x erro da busca (acerto@3) em P2, P3 e P4, com o P1 nas mesmas perguntas.
5. Figura da escada e tabelas em LaTeX. Tudo também sai no terminal.

Entrada: resultados_v3/resultados_P1..P5.csv, resultados_v3/oraculo/teto_extrativo.csv,
         dataset enelpol/rag-mini-bioasq (trechos relevantes, para o acerto@3)
Saída  : resultados_v3/figuras/escada.pdf (e .png)
         resultados_v3/tabelas/tabela_escada_meteor.tex, tabela_escada_cosseno.tex,
         tabela_acerto_erro.tex, escada_resumo.csv, acerto_erro_resumo.csv

Como rodar (na raiz do projeto, venv com pandas, numpy, matplotlib e datasets):
    python scripts/analise/18_escada_gargalo.py
"""

import ast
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

PIPES    = ["P1", "P2", "P3", "P4", "P5"]
MODELOS  = ["gemma:2b", "llama3", "mistral"]
METRICAS = {"meteor": "METEOR", "cosseno": "Cosseno"}
B, SEMENTE = 2000, 42

COR  = {"gemma:2b": "#2a78d6", "llama3": "#eb6834", "mistral": "#1baf7a"}
MARC = {"gemma:2b": "o", "llama3": "s", "mistral": "D"}
TINTA, TINTA_2, GRADE = "#0b0b0b", "#52514e", "#e4e3df"

vt = lambda x, c=3: "–" if pd.isna(x) else f"{x:.{c}f}".replace(".", ",")
ic = lambda m, a, b, c=3: f"{vt(m, c)} [{vt(a, c)}; {vt(b, c)}]"
rng = np.random.default_rng(SEMENTE)


def secao(t):
    print("\n" + "=" * 100); print(t); print("=" * 100)


# ─── DADOS ───────────────────────────────────────────────────
print("Carregando...")
d = {}
for p in PIPES:
    cols = ["modelo", "pergunta_id", "meteor", "cosseno"] + (["ids_trechos"] if p in ("P2", "P3", "P4") else [])
    d[p] = pd.read_csv(V3 / f"resultados_{p}.csv", usecols=cols, dtype={"pergunta_id": str, "ids_trechos": str})
teto = pd.read_csv(V3 / "oraculo" / "teto_extrativo.csv", dtype={"pergunta_id": str})
teto = teto.dropna(subset=["teto_meteor"]).set_index("pergunta_id")       # 1 pergunta sem frase fica de fora

from datasets import load_dataset
qa = load_dataset("enelpol/rag-mini-bioasq", "question-answer-passages")
qa = pd.concat([qa["train"].to_pandas(), qa["test"].to_pandas()], ignore_index=True)
lista = lambda v: [str(x) for x in (ast.literal_eval(v) if isinstance(v, str) else v)]
relevantes = dict(zip(qa["id"].astype(str), qa["relevant_passage_ids"].apply(lambda v: set(lista(v)))))


def matriz(modelo, met):
    """Tabela pergunta x (P1..P5, teto), só perguntas presentes em todos."""
    cols = {p: d[p][d[p]["modelo"] == modelo].set_index("pergunta_id")[met] for p in PIPES}
    cols["teto"] = teto[f"teto_{met}"]
    return pd.DataFrame(cols).dropna()


# ─── 1-3. ESCADA, DISTÂNCIAS E PERGUNTA A PERGUNTA ───────────
DIST = {  # nome: função sobre as médias (dict) -> valor
    "Ganho da busca (P3 − P1)":       lambda m: m["P3"] - m["P1"],
    "Perda da busca (P5 − P3)":       lambda m: m["P5"] - m["P3"],
    "Perda da busca do P2 (P5 − P2)": lambda m: m["P5"] - m["P2"],
    "Perda da busca do P4 (P5 − P4)": lambda m: m["P5"] - m["P4"],
    "Perda no modelo (teto − P5)":    lambda m: m["teto"] - m["P5"],
    "Limite da métrica (1 − teto)":   lambda m: 1 - m["teto"],
    "Lacuna P1→P5 fechada pelo P3":   lambda m: (m["P3"] - m["P1"]) / (m["P5"] - m["P1"]),
}
linhas = []
for met in METRICAS:
    for mod in MODELOS:
        X = matriz(mod, met)
        A = X.to_numpy()
        n = len(A)
        medias = dict(zip(X.columns, A.mean(axis=0)))
        boot = np.empty((B, A.shape[1]))
        for k in range(B):
            boot[k] = A[rng.integers(0, n, n)].mean(axis=0)
        bmed = [dict(zip(X.columns, b)) for b in boot]
        for nome in list(X.columns):
            vals = boot[:, list(X.columns).index(nome)]
            linhas.append({"metrica": met, "modelo": mod, "tipo": "degrau", "nome": nome, "valor": medias[nome],
                           "ic_inf": np.percentile(vals, 2.5), "ic_sup": np.percentile(vals, 97.5), "n": n})
        for nome, f in DIST.items():
            vals = np.array([f(b) for b in bmed])
            linhas.append({"metrica": met, "modelo": mod, "tipo": "distancia", "nome": nome, "valor": f(medias),
                           "ic_inf": np.percentile(vals, 2.5), "ic_sup": np.percentile(vals, 97.5), "n": n})
        for p in ["P3", "P5"]:
            linhas.append({"metrica": met, "modelo": mod, "tipo": "pergunta", "nome": f"% perguntas com {p} acima do teto",
                           "valor": 100 * (X[p] > X["teto"]).mean(), "ic_inf": np.nan, "ic_sup": np.nan, "n": n})
        linhas.append({"metrica": met, "modelo": mod, "tipo": "pergunta", "nome": "Mediana de teto − P5 por pergunta",
                       "valor": (X["teto"] - X["P5"]).median(), "ic_inf": np.nan, "ic_sup": np.nan, "n": n})
esc = pd.DataFrame(linhas)
esc.to_csv(TAB / "escada_resumo.csv", index=False)

for met, nome_met in METRICAS.items():
    secao(f"ESCADA E DISTÂNCIAS: {nome_met.upper()} (média [IC 95%])")
    s = esc[esc["metrica"] == met].copy()
    s["texto"] = s.apply(lambda l: ic(l["valor"], l["ic_inf"], l["ic_sup"]) if l["tipo"] != "pergunta"
                         else f"{l['valor']:.3f}", axis=1)
    print(s.pivot_table(index="nome", columns="modelo", values="texto", aggfunc="first", sort=False).to_string())
print(f"\nPerguntas usadas por modelo: {esc['n'].iloc[0]:,} (as que têm teto calculado)")


# ─── 4. ACERTO x ERRO DA BUSCA ───────────────────────────────
ae = []
for p in ["P2", "P3", "P4"]:
    s = d[p][d[p]["modelo"] == "llama3"].set_index("pergunta_id")["ids_trechos"].fillna("")
    acerto = pd.Series({i: bool(set(t.split("|")) & relevantes.get(i, set())) for i, t in s.items()})
    for met in METRICAS:
        for mod in MODELOS:
            x  = d[p][d[p]["modelo"] == mod].set_index("pergunta_id")[met]
            x1 = d["P1"][d["P1"]["modelo"] == mod].set_index("pergunta_id")[met]
            for grupo, mask in [("acerta", acerto), ("erra", ~acerto)]:
                ids = mask[mask].index
                a, a1 = x.reindex(ids).to_numpy(), x1.reindex(ids).to_numpy()
                n = len(ids)
                bm = np.array([[a[j].mean(), a1[j].mean()] for j in (rng.integers(0, n, n) for _ in range(B))])
                ae.append({"pipeline": p, "metrica": met, "modelo": mod, "grupo": grupo, "n": n,
                           "pct_perguntas": 100 * n / len(acerto),
                           "media_pipeline": a.mean(), "ic_inf": np.percentile(bm[:, 0], 2.5), "ic_sup": np.percentile(bm[:, 0], 97.5),
                           "media_P1": a1.mean(), "P1_ic_inf": np.percentile(bm[:, 1], 2.5), "P1_ic_sup": np.percentile(bm[:, 1], 97.5),
                           "pipeline_menos_P1": a.mean() - a1.mean()})
ae = pd.DataFrame(ae)
ae.to_csv(TAB / "acerto_erro_resumo.csv", index=False)
secao("ACERTO x ERRO DA BUSCA (acerto@3), com o P1 nas mesmas perguntas")
print(ae[["pipeline", "metrica", "modelo", "grupo", "pct_perguntas", "media_pipeline", "ic_inf", "ic_sup",
          "media_P1", "pipeline_menos_P1"]].round(4).to_string(index=False))


# ─── 5a. FIGURA DA ESCADA ────────────────────────────────────
DEGRAUS = [("P1", "P1"), ("P3", "P3"), ("P5", "P5"), ("teto", "Teto")]   # significado de cada degrau vai na legenda da figura
plt.rcParams.update({"font.size": 9, "axes.edgecolor": TINTA_2, "axes.labelcolor": TINTA,
                     "xtick.color": TINTA, "ytick.color": TINTA_2, "text.color": TINTA})
fig, eixos = plt.subplots(1, 2, figsize=(6.3, 3.4))
for ax, (met, nome_met) in zip(eixos, METRICAS.items()):
    for mod in MODELOS:
        s = esc[(esc["metrica"] == met) & (esc["modelo"] == mod) & (esc["tipo"] == "degrau")].set_index("nome")
        y = [s.loc[k, "valor"] for k, _ in DEGRAUS]
        ax.plot(range(len(DEGRAUS)), y, "-", color=COR[mod], lw=1.5, marker=MARC[mod], ms=5, zorder=3)
    ax.set_xticks(range(len(DEGRAUS)), [r for _, r in DEGRAUS])
    ax.set_ylabel(f"{nome_met} médio")
    ax.yaxis.set_major_locator(MultipleLocator(0.05 if met == "meteor" else 0.02))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: vt(v, 2)))
    ax.grid(axis="y", color=GRADE, lw=0.6, zorder=0)
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(length=0)
    ax.set_xlim(-0.3, len(DEGRAUS) - 0.7)
leg = [Line2D([], [], marker=MARC[m], color=COR[m], lw=1.5, ms=5, label=m) for m in MODELOS]
fig.legend(handles=leg, loc="lower center", ncol=3, frameon=False, fontsize=8, bbox_to_anchor=(0.5, -0.02))
fig.tight_layout(rect=(0, 0.07, 1, 1))
fig.savefig(FIG / "escada.pdf", bbox_inches="tight")
fig.savefig(FIG / "escada.png", dpi=200, bbox_inches="tight")
plt.close(fig)


# ─── 5b. TABELAS LaTeX ───────────────────────────────────────
ORDEM = ["P1", "P2", "P4", "P3", "P5", "teto"]
ROTULO = {"P1": "P1 (sem contexto)", "P2": "P2", "P3": "P3 (melhor busca)", "P4": "P4",
          "P5": "P5 (contexto certo)", "teto": "Teto extrativo"}
for met, nome_met in METRICAS.items():
    s = esc[esc["metrica"] == met]
    def cel(nome, tipo):
        out = []
        for mod in MODELOS:
            l = s[(s["modelo"] == mod) & (s["nome"] == nome) & (s["tipo"] == tipo)].iloc[0]
            if nome.startswith("Lacuna"):
                out.append(ic(100 * l["valor"], 100 * l["ic_inf"], 100 * l["ic_sup"], 1) + "\\%")
            else:
                out.append(ic(l["valor"], l["ic_inf"], l["ic_sup"]))
        return " & ".join(out)
    corpo = ["\\multicolumn{4}{l}{\\textit{Médias}} \\\\"]
    corpo += [f"{ROTULO[k]} & {cel(k, 'degrau')} \\\\" for k in ORDEM]
    corpo += ["\\hline", "\\multicolumn{4}{l}{\\textit{Distâncias}} \\\\"]
    tex_nome = lambda n: n.replace("−", "$-$").replace("→", "$\\to$")
    corpo += [tex_nome(n) + " & " + cel(n, "distancia") + " \\\\" for n in DIST]
    tex = "\n".join([
        "\\begin{table}[htb]",
        "\\centering",
        f"\\caption{{Escada de qualidade e distâncias entre os degraus: {nome_met}}}",
        f"\\label{{tab:escada_{met}}}",
        "\\footnotesize",
        "\\resizebox{\\textwidth}{!}{%",
        "\\begin{tabular}{lccc}",
        "\\hline",
        " & " + " & ".join(MODELOS) + " \\\\",
        "\\hline",
        *corpo,
        "\\hline",
        "\\end{tabular}}",
        "\\legend{Nota: médias nas perguntas com teto calculado; entre colchetes, IC 95\\% por bootstrap "
        "pareado nas perguntas (2.000 reamostragens).\\\\ Fonte: O autor (2026).}",
        "\\end{table}",
    ])
    (TAB / f"tabela_escada_{met}.tex").write_text(tex, encoding="utf-8")

corpo = []
for p in ["P2", "P3", "P4"]:
    for k, mod in enumerate(MODELOS):
        cels = []
        for grupo in ["acerta", "erra"]:
            l = ae[(ae["pipeline"] == p) & (ae["metrica"] == "meteor") & (ae["modelo"] == mod) & (ae["grupo"] == grupo)].iloc[0]
            cels += [ic(l["media_pipeline"], l["ic_inf"], l["ic_sup"]), ic(l["media_P1"], l["P1_ic_inf"], l["P1_ic_sup"])]
        pct = ae[(ae["pipeline"] == p) & (ae["grupo"] == "erra")]["pct_perguntas"].iloc[0]
        rot = f"\\multirow{{3}}{{*}}{{{p} ({vt(pct, 1)}\\% erra)}}" if k == 0 else ""
        corpo.append(f"{rot} & {mod} & " + " & ".join(cels) + " \\\\")
    corpo.append("\\hline")
tex = "\n".join([
    "\\begin{table}[htb]",
    "\\centering",
    "\\caption{METEOR quando a busca acerta e quando erra, comparado ao P1 nas mesmas perguntas}",
    "\\label{tab:acerto_erro}",
    "\\footnotesize",
    "\\resizebox{\\textwidth}{!}{%",
    "\\begin{tabular}{llcccc}",
    "\\hline",
    " & & \\multicolumn{2}{c}{Busca acerta} & \\multicolumn{2}{c}{Busca erra} \\\\",
    "Pipeline & Modelo & Pipeline & P1 & Pipeline & P1 \\\\",
    "\\hline",
    *corpo,
    "\\end{tabular}}",
    "\\legend{Nota: ``acerta'' = pelo menos um dos 3 trechos recuperados é relevante (acerto@3). "
    "Entre colchetes, IC 95\\% por bootstrap (2.000 reamostragens).\\\\ Fonte: O autor (2026).}",
    "\\end{table}",
])
(TAB / "tabela_acerto_erro.tex").write_text(tex, encoding="utf-8")

print(f"\nFigura : {FIG / 'escada.pdf'} (e .png)")
print(f"Tabelas: {TAB / 'tabela_escada_meteor.tex'}, {TAB / 'tabela_escada_cosseno.tex'}, {TAB / 'tabela_acerto_erro.tex'}")