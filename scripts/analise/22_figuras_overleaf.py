"""
22_figuras_overleaf.py
Redesenha as 7 figuras do TCC (todas menos o delineamento) no tamanho exato em que
aparecem no Overleaf, com letras maiores e termos em inglês em itálico.
Não refaz nenhuma análise: lê os CSVs já salvos pelos scripts 15 a 21.

Cada figura é desenhada com a largura = fração do \\includegraphics x largura do texto,
para que o LaTeX não amplie nem reduza a figura (a letra fica no tamanho definido aqui).

Saída: resultados_v3/figuras_overleaf/<nome>.pdf  (mesmos nomes usados no Overleaf)
       resultados_v3/figuras_overleaf/previas/<nome>.png  (para conferir)
No Overleaf: pasta figuras/ -> Upload -> selecionar os 7 PDFs -> substituir.

Como rodar (na raiz do projeto, venv com pandas, numpy e matplotlib):
    python scripts/analise/22_figuras_overleaf.py
"""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter, MultipleLocator
import numpy as np
import pandas as pd

# ─── CONFIGURAÇÃO ────────────────────────────────────────────
LARGURA_TEXTO_CM = 16.0          # \textwidth do documento (confira com \the\textwidth no Overleaf)
LARGURA = {                      # mesma fração do \includegraphics[width=...\textwidth]
    "cotovelo_silhueta":  0.90,
    "qualidade_media":    0.95,
    "forest_plot":        0.95,
    "qualidade_tempo":    0.95,
    "escada":             0.95,
    "importancia_tokens": 1.00,
    "diagnostico_tokens": 1.00,
}
FONTE = {"base": 10.5, "rotulo": 11, "marcas": 10, "legenda": 10, "anotacao": 9}

RAIZ = Path(__file__).resolve().parents[2]
V3   = RAIZ / "resultados_v3"
SAI  = V3 / "figuras_overleaf"
PREV = SAI / "previas"
SAI.mkdir(exist_ok=True); PREV.mkdir(exist_ok=True)

MODELOS = ["gemma:2b", "llama3", "mistral"]
COR  = {"gemma:2b": "#2a78d6", "llama3": "#eb6834", "mistral": "#1baf7a"}   # paleta validada
MARC = {"gemma:2b": "o", "llama3": "s", "mistral": "D"}
AZUL, TINTA, TINTA_2, GRADE, FAIXA = "#2a78d6", "#0b0b0b", "#52514e", "#e4e3df", "#f0efec"

plt.rcParams.update({
    "font.size": FONTE["base"], "axes.labelsize": FONTE["rotulo"], "axes.titlesize": FONTE["rotulo"],
    "xtick.labelsize": FONTE["marcas"], "ytick.labelsize": FONTE["marcas"], "legend.fontsize": FONTE["legenda"],
    "axes.edgecolor": TINTA_2, "axes.labelcolor": TINTA, "text.color": TINTA,
    "xtick.color": TINTA_2, "ytick.color": TINTA_2, "mathtext.fontset": "dejavusans",
})

it = lambda palavra: r"$\mathit{" + palavra + "}$"           # termo em inglês em itálico
vt = lambda x, c=2: f"{x:.{c}f}".replace(".", ",").replace("-", "−")
milhar = lambda v, _: f"{v:,.0f}".replace(",", ".")


def figura(nome, altura_cm, ncols=1, nrows=1, **kw):
    largura_pol = LARGURA[nome] * LARGURA_TEXTO_CM / 2.54
    return plt.subplots(nrows, ncols, figsize=(largura_pol, altura_cm / 2.54), **kw)


def estilo(ax, grade="y"):
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(length=0)
    if grade:
        ax.grid(axis=grade, color=GRADE, lw=0.6, zorder=0)


def salvar(fig, nome, legenda_rect=None):
    fig.tight_layout(rect=legenda_rect or (0, 0, 1, 1))
    fig.savefig(SAI / f"{nome}.pdf")                                  # sem bbox_inches: tamanho exato
    fig.savefig(PREV / f"{nome}.png", dpi=200)
    plt.close(fig)
    print(f"  {nome}.pdf  ({LARGURA[nome] * LARGURA_TEXTO_CM:.1f} cm de largura)")


def legenda_modelos(fig, y=-0.01, linha=False):
    h = [Line2D([], [], marker=MARC[m], ls="-" if linha else "", lw=1.6, color=COR[m], ms=6, label=m) for m in MODELOS]
    fig.legend(handles=h, loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.5, y))


print(f"Gerando figuras em {SAI}")

# ─── 1. INÉRCIA E SILHUETA (resumo_k.csv do script 02) ───────
rk = pd.read_csv(RAIZ / "dados" / "clusters" / "resumo_k.csv")
kcol = "k" if "k" in rk.columns else "K"
fig, (a1, a2) = figura("cotovelo_silhueta", 6.8, ncols=2)
for ax, col, rot, fmt in [(a1, "inercia", "Inércia", milhar),
                          (a2, "silhueta", "Silhueta (cosseno)", lambda v, _: vt(v, 2))]:
    ax.plot(rk[kcol], rk[col], "-o", color=AZUL, lw=1.8, ms=6, zorder=3)
    ax.axvline(15, ls="--", lw=1, color=TINTA_2, zorder=1)
    ax.set_xlabel("Número de grupos (K)"); ax.set_ylabel(rot)
    ax.set_xticks([k for k in rk[kcol] if k != 15])          # 15 fica indicado pela linha tracejada
    ax.yaxis.set_major_formatter(FuncFormatter(fmt))
    estilo(ax, "both")
a2.set_ylim(0, 0.10); a2.yaxis.set_major_locator(MultipleLocator(0.02))
y_ann = rk["inercia"].max() - 0.12 * (rk["inercia"].max() - rk["inercia"].min())
a1.annotate("K = 15", xy=(15, y_ann), xytext=(17, y_ann), fontsize=FONTE["anotacao"], color=TINTA_2, va="center")
salvar(fig, "cotovelo_silhueta")

# ─── 2. MÉDIAS E IC DA QUALIDADE (qualidade_resumo.csv do script 15) ──
qr = pd.read_csv(V3 / "tabelas" / "qualidade_resumo.csv")
teto = pd.read_csv(V3 / "oraculo" / "teto_extrativo.csv")
teto_val = {"meteor": teto["teto_meteor"].mean(), "cosseno": teto["teto_cosseno"].mean()}
PIPES5 = ["P1", "P2", "P3", "P4", "P5"]
fig, eixos = figura("qualidade_media", 11.5, ncols=3, nrows=2, sharey="row")
for i, (met, nome) in enumerate([("meteor", "METEOR"), ("cosseno", "Cosseno")]):
    for j, mod in enumerate(MODELOS):
        ax = eixos[i, j]
        s = qr[(qr["metrica"] == met) & (qr["modelo"] == mod)].set_index("pipeline").loc[PIPES5]
        for k, p in enumerate(PIPES5):
            ax.errorbar(k, s.loc[p, "media"], yerr=[[s.loc[p, "media"] - s.loc[p, "ic_inf"]], [s.loc[p, "ic_sup"] - s.loc[p, "media"]]],
                        fmt="o", ms=6, capsize=2.5, elinewidth=1.2, color=AZUL,
                        mfc="white" if p == "P5" else AZUL, mew=1.5, zorder=3)
        ax.axhline(teto_val[met], ls="--", lw=1, color=TINTA_2, zorder=1)
        ax.axvline(3.5, lw=0.8, color=GRADE, zorder=0)
        ax.set_xticks(range(5), PIPES5); ax.set_xlim(-0.6, 4.6)
        ax.yaxis.set_major_locator(MultipleLocator(0.05 if met == "meteor" else 0.02))
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: vt(v, 2)))
        estilo(ax)
        if i == 0:
            ax.set_title(mod)
        if j == 0:
            ax.set_ylabel(nome)
leg = [Line2D([], [], marker="o", ls="", color=AZUL, ms=6, label=f"P1–P4"),
       Line2D([], [], marker="o", ls="", mfc="white", mec=AZUL, mew=1.5, ms=6, label="P5 (oráculo)"),
       Line2D([], [], ls="--", lw=1, color=TINTA_2, label="Teto extrativo")]
fig.legend(handles=leg, loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.5, -0.01))
salvar(fig, "qualidade_media", (0, 0.06, 1, 1))

# ─── 3. FOREST PLOT (testes_pares.csv do script 14) ──────────
tp = pd.read_csv(V3 / "testes" / "testes_pares.csv")
PARES = ["P2 - P1", "P3 - P1", "P4 - P1", "P3 - P2", "P4 - P2", "P3 - P4"]
HIP = {"P2 - P1": "H1", "P3 - P1": "H1", "P4 - P1": "H1, H3", "P3 - P2": "H2", "P4 - P2": "H3", "P3 - P4": "H4"}
desloc = {"gemma:2b": 0.22, "llama3": 0.0, "mistral": -0.22}
ypos = {p: len(PARES) - 1 - i for i, p in enumerate(PARES)}
fig, eixos = figura("forest_plot", 10.5, ncols=2, sharey=True)
for ax, (met, nome) in zip(eixos, [("meteor", "METEOR"), ("cosseno", "Cosseno")]):
    ax.axvspan(-0.1, 0.1, color=FAIXA, zorder=0)
    ax.axvline(0, color=TINTA_2, lw=0.8, zorder=1)
    for i in range(len(PARES) - 1):
        ax.axhline(i + 0.5, color=GRADE, lw=0.6, zorder=0)
    for _, l in tp[(tp["familia"] == "qualidade") & (tp["variavel"] == met)].iterrows():
        y = ypos[l["par"]] + desloc[l["modelo"]]
        ax.errorbar(l["r"], y, xerr=[[l["r"] - l["r_ic_inf"]], [l["r_ic_sup"] - l["r"]]], fmt=MARC[l["modelo"]],
                    ms=5.5, color=COR[l["modelo"]], elinewidth=1.5, capsize=0, zorder=3)
    ax.set_title(nome); ax.set_xlim(-0.25, 0.4)
    ax.xaxis.set_major_locator(MultipleLocator(0.1))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _: vt(x, 1)))
    ax.set_xlabel(r"$r_{rb}$ (IC 95%)")
    ax.spines[["top", "right", "left"]].set_visible(False); ax.tick_params(length=0)
    ax.set_ylim(-0.7, len(PARES) - 0.5)
eixos[0].set_yticks([ypos[p] for p in PARES], [f"{p.replace(' - ', ' − ')} ({HIP[p]})" for p in PARES])
legenda_modelos(fig)
salvar(fig, "forest_plot", (0, 0.07, 1, 1))

# ─── 4. QUALIDADE x TEMPO (eficiencia_resumo.csv do script 17) ──
ef = pd.read_csv(V3 / "tabelas" / "eficiencia_resumo.csv").set_index(["modelo", "pipeline"])
ROT = {"P1": (-8, 0, "right", "center"), "P2": (0, 8, "center", "bottom"),
       "P3": (8, 0, "left", "center"), "P4": (0, -8, "center", "top")}
AJ = {("llama3", "P1", "meteor"): (0, -8, "center", "top"), ("llama3", "P1", "cosseno"): (0, -8, "center", "top"),
      ("mistral", "P4", "cosseno"): (0, -8, "center", "top"),
      ("gemma:2b", "P4", "meteor"): (8, 0, "left", "center"), ("gemma:2b", "P4", "cosseno"): (8, 0, "left", "center")}
fig, eixos = figura("qualidade_tempo", 9.0, ncols=2)
for ax, (met, nome) in zip(eixos, [("meteor", "METEOR médio"), ("cosseno", "Cosseno médio")]):
    for m in MODELOS:
        for p in ["P1", "P2", "P3", "P4"]:
            x, y = ef.loc[(m, p), "tempo_total_s"], ef.loc[(m, p), met]
            ax.plot(x, y, MARC[m], color=COR[m], ms=7, zorder=3)
            dx, dy, ha, va = AJ.get((m, p, met), ROT[p])
            ax.annotate(p, (x, y), xytext=(dx, dy), textcoords="offset points", ha=ha, va=va,
                        fontsize=FONTE["anotacao"], color=TINTA_2)
    ax.set_xlabel("Tempo total médio (s)"); ax.set_ylabel(nome)
    ax.set_xlim(0, 2.25); ax.xaxis.set_major_locator(MultipleLocator(0.5))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: vt(v, 1)))
    ax.yaxis.set_major_locator(MultipleLocator(0.02))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: vt(v, 2)))
    estilo(ax, "both"); ax.margins(y=0.14)
legenda_modelos(fig)
salvar(fig, "qualidade_tempo", (0, 0.08, 1, 1))

# ─── 5. ESCADA (escada_resumo.csv do script 18) ──────────────
es = pd.read_csv(V3 / "tabelas" / "escada_resumo.csv")
DEG = ["P1", "P3", "P5", "teto"]
fig, eixos = figura("escada", 8.0, ncols=2)
for ax, (met, nome) in zip(eixos, [("meteor", "METEOR médio"), ("cosseno", "Cosseno médio")]):
    for m in MODELOS:
        s = es[(es["metrica"] == met) & (es["modelo"] == m) & (es["tipo"] == "degrau")].set_index("nome")
        ax.plot(range(4), [s.loc[k, "valor"] for k in DEG], "-", marker=MARC[m], color=COR[m], lw=1.8, ms=6, zorder=3)
    ax.set_xticks(range(4), ["P1", "P3", "P5", "Teto"]); ax.set_xlim(-0.3, 3.3)
    ax.set_ylabel(nome)
    ax.yaxis.set_major_locator(MultipleLocator(0.05 if met == "meteor" else 0.02))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: vt(v, 2)))
    estilo(ax)
legenda_modelos(fig, linha=True)
salvar(fig, "escada", (0, 0.08, 1, 1))

# ─── 6. IMPORTÂNCIA DAS VARIÁVEIS (importancia.csv do script 21) ──
imp = pd.read_csv(V3 / "ml_tokens" / "importancia.csv", index_col=0)
NOMES = {"Tokens do prompt": f"{it('Tokens')} do {it('prompt')}", "Pipeline": it("Pipeline")}
imp.index = [NOMES.get(n, n) for n in imp.index]
imp = imp.iloc[::-1]
fig, ax = figura("importancia_tokens", 7.0)
ax.barh(imp.index, imp["mean"], xerr=imp["std"], color=AZUL, height=0.6,
        error_kw=dict(ecolor=TINTA_2, lw=1.2), zorder=3)
ax.set_xlabel(f"Aumento do MAE ao permutar a variável ({it('tokens')})")
ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: vt(v, 0)))
ax.tick_params(axis="y", colors=TINTA)
estilo(ax, "x")
salvar(fig, "importancia_tokens")

# ─── 7. DIAGNÓSTICO (previsoes_oof.csv do script 21) ─────────
pr = pd.read_csv(V3 / "ml_tokens" / "previsoes_oof.csv")
y, yh = pr["tokens_obs"].to_numpy(), pr["prev_XGBoost"].to_numpy()
fig, (a1, a2) = figura("diagnostico_tokens", 7.5, ncols=2)
lim = np.percentile(np.r_[y, yh], 99.5)
a1.hexbin(yh, y, gridsize=40, extent=(0, lim, 0, lim), mincnt=1, bins="log", cmap="Blues")
a1.plot([0, lim], [0, lim], ls="--", lw=1, color=TINTA_2)
a1.set_xlabel(f"{it('Tokens')} previstos"); a1.set_ylabel(f"{it('Tokens')} observados")
erro = y - yh
# erros fora de [-100; 100] não são desenhados (antes eram somados na última barra, criando um pico
# artificial); a quantidade fica escrita no gráfico
dentro = erro[(erro >= -100) & (erro <= 100)]
contagens, _, _ = a2.hist(dentro, bins=np.linspace(-100, 100, 51), color=AZUL, zorder=3)
a2.set_ylim(0, contagens.max() * 1.22)                       # espaço para o texto no alto
n_acima, n_abaixo = int((erro > 100).sum()), int((erro < -100).sum())
pct = lambda n: f"{100 * n / len(erro):.1f}".replace(".", ",")
txt = f"Erro > 100: {milhar(n_acima, None)} ({pct(n_acima)}%)"
if n_abaixo:
    txt += f"\nErro < −100: {milhar(n_abaixo, None)} ({pct(n_abaixo)}%)"
a2.text(0.98, 0.97, txt, transform=a2.transAxes, ha="right", va="top", fontsize=FONTE["anotacao"], color=TINTA_2,
        bbox=dict(facecolor="white", edgecolor="none", pad=1.5), zorder=5)
print(f"  diagnóstico: {n_acima} respostas com erro > 100 e {n_abaixo} com erro < -100 (não desenhadas)")
a2.axvline(0, color=TINTA_2, lw=1, ls="--")
a2.set_xlabel("Erro (observado − previsto)"); a2.set_ylabel("Respostas")
a2.yaxis.set_major_formatter(FuncFormatter(milhar))
for a in (a1, a2):
    estilo(a, "both")
salvar(fig, "diagnostico_tokens")

print(f"\nPrévias em {PREV}. Confira antes de subir no Overleaf.")