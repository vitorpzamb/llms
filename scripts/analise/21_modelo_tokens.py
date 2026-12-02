"""
21_modelo_tokens.py
Modelo de ML: previsão da quantidade de tokens de saída antes da geração.

Pergunta: as características da pergunta e do contexto recuperado melhoram a previsão
dos tokens gerados em relação a estimativas baseadas só no modelo de linguagem e no pipeline?

Parte 0 - Integridade da base (ausentes, valores inválidos, extremos) e grupos de perguntas
          conectadas por trechos relevantes (os mesmos do script 19), usados na validação.
Parte 1 - Análise exploratória dos tokens de saída (distribuição, variação dentro de cada
          combinação modelo x pipeline, quanto da variância o modelo x pipeline explica).
Parte 2 - XGBoost (objetivo count:poisson) com validação cruzada de 5 partes agrupada pelos
          grupos de perguntas conectadas, comparado a duas linhas de base:
            Baseline 1: média geral do treino
            Baseline 2: média por modelo x pipeline no treino
          Métricas: MAE, RMSE e R² (geral, por modelo e por pipeline), erro no treino x teste
          (sobreajuste) e IC 95% por bootstrap agrupado da melhora do XGBoost sobre a Baseline 2.
Parte 3 - Interpretação: importância por permutação (aumento do MAE) e SHAP médio absoluto
          (calculado pelo próprio XGBoost, sem biblioteca extra).
Parte 4 - Diagnóstico: observado x previsto e distribuição dos erros (figura).

Variáveis explicativas (todas conhecidas antes da geração):
  modelo, pipeline, palavras da pergunta, primeira palavra da pergunta (aproxima o tipo:
  sim/não, lista, definição...), tokens do prompt, similaridade média dos trechos (P2-P4)
  e nota média do reranqueador (P3). No P1 as variáveis de contexto ficam vazias (NaN),
  o que o XGBoost trata diretamente.

Hiperparâmetros fixos (sem ajuste), para não exigir validação aninhada.

Entrada: resultados_v3/resultados_P1..P4.csv
Saída  : resultados_v3/ml_tokens/ (CSVs, tabela LaTeX, figura) e resumo no terminal
         (cópia em resultados_v3/ml_tokens/resumo_ml_tokens.txt)

Como rodar (na raiz do projeto, venv com pandas, numpy, matplotlib e datasets):
    pip install xgboost scikit-learn
    python scripts/analise/21_modelo_tokens.py
"""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import ast
import xgboost as xgb
from sklearn.model_selection import GroupKFold

pd.set_option("display.width", 220)
pd.set_option("display.max_columns", 30)

RAIZ = Path(__file__).resolve().parents[2]
V3   = RAIZ / "resultados_v3"
SAI  = V3 / "ml_tokens"
SAI.mkdir(exist_ok=True)

PIPES, MODELOS = ["P1", "P2", "P3", "P4"], ["gemma:2b", "llama3", "mistral"]
N_FOLDS, SEMENTE, N_PRIMEIRAS, B = 5, 42, 12, 1000
PARAMS = dict(objective="count:poisson", n_estimators=600, learning_rate=0.05, max_depth=6,
              subsample=0.8, colsample_bytree=0.8, min_child_weight=5, tree_method="hist",
              enable_categorical=True, random_state=SEMENTE, n_jobs=-1)
TINTA, TINTA_2, GRADE, COR = "#0b0b0b", "#52514e", "#e4e3df", "#2a78d6"

linhas_txt = []
def out(t=""):
    print(t); linhas_txt.append(str(t))
def secao(t):
    out("\n" + "=" * 100); out(t); out("=" * 100)
vt = lambda x, c=2: f"{x:.{c}f}".replace(".", ",")


# ─── DADOS ───────────────────────────────────────────────────
print("Carregando...")
blocos = []
for p in PIPES:
    cab = pd.read_csv(V3 / f"resultados_{p}.csv", nrows=0).columns
    cols = ["modelo", "pergunta_id", "pergunta", "tokens_prompt", "tokens_resposta"] + \
           [c for c in ["dist_media_rag", "score_medio_reranker"] if c in cab]
    b = pd.read_csv(V3 / f"resultados_{p}.csv", usecols=cols, dtype={"pergunta_id": str})
    b["pipeline"] = p
    blocos.append(b)
df = pd.concat(blocos, ignore_index=True)
df["dist_media_rag"] = pd.to_numeric(df.get("dist_media_rag"), errors="coerce")
df["score_medio_reranker"] = pd.to_numeric(df.get("score_medio_reranker"), errors="coerce")

# ─── PARTE 0: INTEGRIDADE E GRUPOS ───────────────────────────
secao("PARTE 0. INTEGRIDADE DA BASE E GRUPOS DE PERGUNTAS")
tr_ = pd.to_numeric(df["tokens_resposta"], errors="coerce")
tp_ = pd.to_numeric(df["tokens_prompt"], errors="coerce")
out(f"Linhas: {len(df):,} | esperado (4 pipelines x 3 modelos x perguntas): "
    f"{4 * 3 * df['pergunta_id'].nunique():,}")
out(f"Duplicadas (pipeline, modelo, pergunta): {df.duplicated(['pipeline', 'modelo', 'pergunta_id']).sum()}")
out(f"Ausentes: tokens_resposta {tr_.isna().sum()} | tokens_prompt {tp_.isna().sum()} | pergunta {df['pergunta'].isna().sum()}")
out(f"Valores inválidos: tokens_resposta <= 0: {(tr_ <= 0).sum()} | tokens_prompt <= 0: {(tp_ <= 0).sum()}")
out(f"Extremos: tokens_resposta >= 512 (limite): {(tr_ >= 512).sum()} | > p99,9 ({tr_.quantile(.999):.0f}): "
    f"{(tr_ > tr_.quantile(.999)).sum()}")
out("Ausência estrutural esperada: similaridade só em P2-P4 e nota do reranqueador só no P3:")
out(df.assign(sim=df["dist_media_rag"].notna(), rer=df["score_medio_reranker"].notna())
      .groupby("pipeline")[["sim", "rer"]].mean().mul(100).round(1).to_string())
df = df[tr_.notna() & (tr_ > 0)].reset_index(drop=True)

try:                                                      # grupos de perguntas conectadas (como no script 19)
    from datasets import load_dataset
    qa = load_dataset("enelpol/rag-mini-bioasq", "question-answer-passages")
    qa = pd.concat([qa["train"].to_pandas(), qa["test"].to_pandas()], ignore_index=True)
    ids_q = qa["id"].astype(str).tolist()
    rels = qa["relevant_passage_ids"].apply(lambda v: [str(x) for x in (ast.literal_eval(v) if isinstance(v, str) else v)])
    pai = list(range(len(ids_q)))
    def raiz(i):
        while pai[i] != i:
            pai[i] = pai[pai[i]]; i = pai[i]
        return i
    dono = {}
    for i, rel in enumerate(rels):
        for t in rel:
            if t in dono:
                a_, b_ = raiz(i), raiz(dono[t])
                if a_ != b_:
                    pai[a_] = b_
            else:
                dono[t] = i
    grupo_de = {q: raiz(i) for i, q in enumerate(ids_q)}
    df["grupo"] = df["pergunta_id"].map(grupo_de).fillna(-1).astype(int)
    out(f"\nGrupos de perguntas conectadas: {df['grupo'].nunique():,} (validação e bootstrap agrupados por eles)")
except Exception as e:
    df["grupo"] = df["pergunta_id"]
    out(f"\nDataset indisponível ({e}); validação agrupada por pergunta.")

# variáveis da pergunta
df["palavras_pergunta"] = df["pergunta"].astype(str).str.split().str.len()
prim = df["pergunta"].astype(str).str.strip().str.split().str[0].str.lower().str.strip("?,.:;")
topo = prim.value_counts().head(N_PRIMEIRAS).index
df["primeira_palavra"] = prim.where(prim.isin(topo), "outra")

y = df["tokens_resposta"].astype(float).to_numpy()
grupos = df["grupo"].to_numpy()
X = pd.DataFrame({
    "modelo": pd.Categorical(df["modelo"], categories=MODELOS),
    "pipeline": pd.Categorical(df["pipeline"], categories=PIPES),
    "palavras_pergunta": df["palavras_pergunta"].astype(float),
    "primeira_palavra": pd.Categorical(df["primeira_palavra"]),
    "tokens_prompt": df["tokens_prompt"].astype(float),
    "similaridade_media": 1 - df["dist_media_rag"],          # distância -> similaridade (NaN no P1)
    "nota_reranker": df["score_medio_reranker"],              # só P3
})
NOMES = {"modelo": "Modelo de linguagem", "pipeline": "Pipeline", "palavras_pergunta": "Palavras da pergunta",
         "primeira_palavra": "Primeira palavra (tipo)", "tokens_prompt": "Tokens do prompt",
         "similaridade_media": "Similaridade média dos trechos", "nota_reranker": "Nota do reranqueador"}
out(f"Observações: {len(df):,} | perguntas: {df['pergunta_id'].nunique():,}")


# ─── PARTE 1: ANÁLISE EXPLORATÓRIA ───────────────────────────
secao("PARTE 1. ANÁLISE EXPLORATÓRIA DOS TOKENS DE SAÍDA")
q = np.percentile(y, [0, 5, 25, 50, 75, 95, 100])
out(f"Geral: média {y.mean():.1f} | dp {y.std():.1f} | variância/média {y.var() / y.mean():.1f} "
    f"(1 = Poisson; > 1 = sobredispersão)")
out("Quantis (0, 5, 25, 50, 75, 95, 100%): " + " | ".join(f"{v:.0f}" for v in q))
out(f"Respostas no limite de 512 tokens: {(y >= 512).sum()}")

cel = df.groupby(["modelo", "pipeline"])["tokens_resposta"].agg(["mean", "std", "median", "min", "max"])
cel["cv"] = cel["std"] / cel["mean"]
out("\nPor modelo x pipeline:")
out(cel.round(2).to_string())
media_cel = df.groupby(["modelo", "pipeline"])["tokens_resposta"].transform("mean").to_numpy()
r2_cel = 1 - ((y - media_cel) ** 2).sum() / ((y - y.mean()) ** 2).sum()
media_mod = df.groupby("modelo")["tokens_resposta"].transform("mean").to_numpy()
r2_mod = 1 - ((y - media_mod) ** 2).sum() / ((y - y.mean()) ** 2).sum()
out(f"\nVariância explicada só pelo modelo: {100 * r2_mod:.1f}% | por modelo x pipeline: {100 * r2_cel:.1f}% "
    f"| sobra dentro das combinações: {100 * (1 - r2_cel):.1f}%")
out("\nMédia de tokens de saída por primeira palavra da pergunta (todas as combinações):")
out(df.groupby("primeira_palavra")["tokens_resposta"].agg(["count", "mean", "std"]).sort_values("mean").round(1).to_string())
cel.reset_index().to_csv(SAI / "exploratoria_celulas.csv", index=False)


# ─── PARTE 2: VALIDAÇÃO CRUZADA ──────────────────────────────
secao(f"PARTE 2. XGBOOST x LINHAS DE BASE (validação cruzada de {N_FOLDS} partes, agrupada por grupos de perguntas)")
def metricas(obs, prev):
    return {"MAE": np.mean(np.abs(obs - prev)), "RMSE": np.sqrt(np.mean((obs - prev) ** 2)),
            "R2": 1 - ((obs - prev) ** 2).sum() / ((obs - obs.mean()) ** 2).sum()}

oof = {k: np.zeros(len(y)) for k in ["Baseline 1 (média geral)", "Baseline 2 (modelo x pipeline)", "XGBoost"]}
dobras, perm, shap_abs, treino = [], [], [], []
rng = np.random.default_rng(SEMENTE)
chave = df["modelo"] + "|" + df["pipeline"]
for k, (tr, te) in enumerate(GroupKFold(n_splits=N_FOLDS).split(X, y, grupos)):
    oof["Baseline 1 (média geral)"][te] = y[tr].mean()
    oof["Baseline 2 (modelo x pipeline)"][te] = chave.iloc[te].map(
        pd.Series(y[tr]).groupby(chave.iloc[tr].to_numpy()).mean()).to_numpy()
    mod = xgb.XGBRegressor(**PARAMS).fit(X.iloc[tr], y[tr])
    prev = mod.predict(X.iloc[te]); oof["XGBoost"][te] = prev
    for nome in oof:
        dobras.append({"dobra": k + 1, "modelo_ml": nome, **metricas(y[te], oof[nome][te])})
    treino.append({"dobra": k + 1, **{f"{m_}_treino": v for m_, v in metricas(y[tr], mod.predict(X.iloc[tr])).items()},
                   **{f"{m_}_teste": v for m_, v in metricas(y[te], prev).items()}})
    # importância por permutação (aumento do MAE na dobra de teste)
    mae0 = np.mean(np.abs(y[te] - prev))
    for c in X.columns:
        Xp = X.iloc[te].copy()
        Xp[c] = Xp[c].to_numpy()[rng.permutation(len(te))]
        if isinstance(X[c].dtype, pd.CategoricalDtype):
            Xp[c] = pd.Categorical(Xp[c], categories=X[c].cat.categories)
        perm.append({"dobra": k + 1, "variavel": c, "aumento_MAE": np.mean(np.abs(y[te] - mod.predict(Xp))) - mae0})
    # SHAP (contribuições na escala do log da média, objetivo Poisson)
    contrib = mod.get_booster().predict(xgb.DMatrix(X.iloc[te], enable_categorical=True), pred_contribs=True)
    shap_abs.append(np.abs(contrib[:, :-1]).mean(axis=0))
    print(f"  dobra {k + 1}/{N_FOLDS} concluída")

dob = pd.DataFrame(dobras)
res = dob.groupby("modelo_ml")[["MAE", "RMSE", "R2"]].agg(["mean", "std"])
res = res.reindex(list(oof))
dob.to_csv(SAI / "metricas_por_dobra.csv", index=False)
out("Média (desvio entre as dobras):")
out(res.round(3).to_string())
b2, xg = res.loc["Baseline 2 (modelo x pipeline)", ("MAE", "mean")], res.loc["XGBoost", ("MAE", "mean")]
out(f"\nRedução do MAE do XGBoost em relação à Baseline 2: {b2 - xg:.2f} tokens ({100 * (b2 - xg) / b2:.1f}%)")
ganho = dob.pivot(index="dobra", columns="modelo_ml", values="MAE")
out(f"XGBoost melhor que a Baseline 2 em {int((ganho['XGBoost'] < ganho['Baseline 2 (modelo x pipeline)']).sum())} "
    f"de {N_FOLDS} dobras")

out("\nMAE por modelo de linguagem (previsões fora da amostra):")
por_mod = []
for m in MODELOS:
    s = (df["modelo"] == m).to_numpy()
    por_mod.append({"modelo": m, **{n: np.mean(np.abs(y[s] - oof[n][s])) for n in oof}, "media_tokens": y[s].mean()})
pm = pd.DataFrame(por_mod); pm.to_csv(SAI / "mae_por_modelo.csv", index=False)
out(pm.round(2).to_string(index=False))

out("\nMAE por pipeline (previsões fora da amostra):")
por_pipe = []
for p in PIPES:
    s = (df["pipeline"] == p).to_numpy()
    por_pipe.append({"pipeline": p, **{n: np.mean(np.abs(y[s] - oof[n][s])) for n in oof}, "media_tokens": y[s].mean()})
pp = pd.DataFrame(por_pipe); pp.to_csv(SAI / "mae_por_pipeline.csv", index=False)
out(pp.round(2).to_string(index=False))

out("\nSobreajuste do XGBoost (treino x teste, por dobra):")
tt = pd.DataFrame(treino); tt.to_csv(SAI / "treino_x_teste.csv", index=False)
out(tt.round(3).to_string(index=False))
out(f"MAE médio: treino {tt['MAE_treino'].mean():.2f} | teste {tt['MAE_teste'].mean():.2f} "
    f"| diferença {tt['MAE_teste'].mean() - tt['MAE_treino'].mean():.2f} "
    f"(o que importa é o teste ficar estável entre as dobras e abaixo das linhas de base)")

# IC 95% por bootstrap agrupado da melhora sobre a Baseline 2 (previsões fora da amostra)
ex, eb = np.abs(y - oof["XGBoost"]), np.abs(y - oof["Baseline 2 (modelo x pipeline)"])
gtab = pd.DataFrame({"g": grupos, "ax": ex, "ab": eb, "qx": ex ** 2, "qb": eb ** 2, "n": 1}).groupby("g").sum()
G = gtab.to_numpy(); ng = len(G)
dmae, drmse = [], []
for _ in range(B):
    s_ = G[rng.integers(0, ng, ng)].sum(axis=0)
    dmae.append((s_[1] - s_[0]) / s_[4]); drmse.append(np.sqrt(s_[3] / s_[4]) - np.sqrt(s_[2] / s_[4]))
out(f"\nMelhora do XGBoost sobre a Baseline 2 (bootstrap por grupos, {B} reamostragens):")
out(f"  MAE:  {eb.mean() - ex.mean():.2f} tokens | IC 95% [{np.percentile(dmae, 2.5):.2f}; {np.percentile(dmae, 97.5):.2f}]")
out(f"  RMSE: {np.sqrt((eb ** 2).mean()) - np.sqrt((ex ** 2).mean()):.2f} tokens | IC 95% "
    f"[{np.percentile(drmse, 2.5):.2f}; {np.percentile(drmse, 97.5):.2f}]")

pd.DataFrame({"pergunta_id": df["pergunta_id"], "modelo": df["modelo"], "pipeline": df["pipeline"],
              "tokens_obs": y, **{f"prev_{n}": v for n, v in oof.items()}}).to_csv(SAI / "previsoes_oof.csv", index=False)


# ─── PARTE 3: INTERPRETAÇÃO ──────────────────────────────────
secao("PARTE 3. IMPORTÂNCIA DAS VARIÁVEIS")
imp = pd.DataFrame(perm).groupby("variavel")["aumento_MAE"].agg(["mean", "std"])
imp["shap_medio_abs"] = pd.Series(np.mean(shap_abs, axis=0), index=X.columns)
imp = imp.sort_values("mean", ascending=False)
imp.index = [NOMES[i] for i in imp.index]
imp.to_csv(SAI / "importancia.csv")
out("Permutação = aumento do MAE (tokens) ao embaralhar a variável | SHAP = contribuição média absoluta (escala log)")
out(imp.round(3).to_string())


# ─── TABELA E FIGURA ─────────────────────────────────────────
corpo = []
for n in oof:
    l = res.loc[n]
    corpo.append(f"{n} & {vt(l[('MAE', 'mean')])} ({vt(l[('MAE', 'std')])}) & "
                 f"{vt(l[('RMSE', 'mean')])} ({vt(l[('RMSE', 'std')])}) & "
                 f"{vt(l[('R2', 'mean')], 3)} ({vt(l[('R2', 'std')], 3)}) \\\\")
tex = "\n".join([
    "\\begin{table}[htb]", "\\centering",
    "\\caption{Desempenho na previsão dos tokens de saída}", "\\label{tab:ml_tokens}", "\\small",
    "\\begin{tabular}{lccc}", "\\hline", "Modelo & MAE (tokens) & RMSE (tokens) & $R^2$ \\\\", "\\hline",
    *corpo, "\\hline", "\\end{tabular}",
    f"\\legend{{Nota: média (desvio padrão) em validação cruzada de {N_FOLDS} partes agrupada por pergunta; "
    f"n = {len(y):,} respostas (4 pipelines $\\times$ 3 modelos $\\times$ {df['pergunta_id'].nunique():,} perguntas).".replace(",", ".")
    + "\\\\ Fonte: O autor (2026).}",
    "\\end{table}",
])
(SAI / "tabela_ml_tokens.tex").write_text(tex, encoding="utf-8")

plt.rcParams.update({"font.size": 9, "axes.edgecolor": TINTA_2, "text.color": TINTA,
                     "xtick.color": TINTA_2, "ytick.color": TINTA})
fig, ax = plt.subplots(figsize=(6.3, 2.9))
ordem = imp.iloc[::-1]
ax.barh(ordem.index, ordem["mean"], xerr=ordem["std"], color=COR, height=0.6,
        error_kw=dict(ecolor=TINTA_2, lw=1), zorder=3)
ax.set_xlabel("Aumento do MAE ao embaralhar a variável (tokens)")
ax.grid(axis="x", color=GRADE, lw=0.6, zorder=0)
ax.spines[["top", "right"]].set_visible(False)
ax.tick_params(length=0)
ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: vt(v, 1)))
fig.tight_layout()
fig.savefig(SAI / "importancia_tokens.pdf", bbox_inches="tight")
fig.savefig(SAI / "importancia_tokens.png", dpi=200, bbox_inches="tight")
plt.close(fig)

# figura de diagnóstico: observado x previsto e distribuição dos erros (XGBoost, fora da amostra)
fig, (a1, a2) = plt.subplots(1, 2, figsize=(6.3, 2.9))
lim = np.percentile(np.r_[y, oof["XGBoost"]], 99.5)
hb = a1.hexbin(oof["XGBoost"], y, gridsize=45, extent=(0, lim, 0, lim), mincnt=1, bins="log", cmap="Blues")
a1.plot([0, lim], [0, lim], ls="--", lw=1, color=TINTA_2)
a1.set_xlabel("Tokens previstos"); a1.set_ylabel("Tokens observados")
erro = y - oof["XGBoost"]
a2.hist(np.clip(erro, -100, 100), bins=60, color=COR, zorder=3)
a2.axvline(0, color=TINTA_2, lw=1, ls="--")
a2.set_xlabel("Erro (observado − previsto)"); a2.set_ylabel("Respostas")
for a in (a1, a2):
    a.spines[["top", "right"]].set_visible(False); a.tick_params(length=0)
    a.grid(color=GRADE, lw=0.6, zorder=0)
fig.tight_layout()
fig.savefig(SAI / "diagnostico_tokens.pdf", bbox_inches="tight")
fig.savefig(SAI / "diagnostico_tokens.png", dpi=200, bbox_inches="tight")
plt.close(fig)
secao("PARTE 4. DIAGNÓSTICO DOS ERROS (XGBoost, fora da amostra)")
out(f"Erro médio (viés): {erro.mean():+.2f} | mediana {np.median(erro):+.2f} | "
    f"|erro| <= 10 tokens: {100 * (np.abs(erro) <= 10).mean():.1f}% | <= 20: {100 * (np.abs(erro) <= 20).mean():.1f}%")
out("Erro médio por modelo x pipeline (viés):")
out(pd.DataFrame({"modelo": df["modelo"], "pipeline": df["pipeline"], "erro": erro})
      .pivot_table(index="modelo", columns="pipeline", values="erro", aggfunc="mean").round(2).to_string())

(SAI / "resumo_ml_tokens.txt").write_text("\n".join(linhas_txt), encoding="utf-8")
print(f"\nArquivos em {SAI}")