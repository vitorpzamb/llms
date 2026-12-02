"""
19_analise_sensibilidade.py
Análise de sensibilidade dos testes de hipótese (script 14). Verifica se as conclusões
dependem das escolhas de método.

 1. Pareamento e integridade dos registros (P1-P4, por modelo)
 2. Precisão numérica das diferenças (empates exatos x quase empates; resposta idêntica x nota idêntica)
 3. Simetria das diferenças pareadas (assimetria, média x mediana)
 4. Teste t pareado (média) x Wilcoxon (postos)
 5. Tratamento dos empates: wilcox (descarta), pratt e zsplit (usado)
 6. Holm com família única dos 45 testes x famílias separadas
 7. Margens de equivalência (0,05 | 0,10 | 0,15) x IC 90% e 95% (H3: P4 - P2)
 8. Compartilhamento de trechos relevantes entre perguntas (grupos de perguntas conectadas)
 9. Bootstrap por grupos de perguntas x bootstrap simples
10. Estabilidade da escolha do P4 (K e nº de grupos) em divisões das perguntas
    -> opcional: precisa de chromadb e sentence-transformers (pula com aviso se faltar)

Entrada: resultados_v3/resultados_P1..P4.csv, dataset enelpol/rag-mini-bioasq,
         (parte 10) dados/chroma_db e dados/clusters/kXX/
Saída  : resultados_v3/sensibilidade/*.csv e resumo_sensibilidade.txt (cópia do terminal)

Como rodar (na raiz do projeto, venv com pandas, numpy, scipy e datasets):
    python scripts/analise/19_analise_sensibilidade.py
    (para a parte 10: pip install chromadb sentence-transformers)
"""

import ast
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata, skew, ttest_1samp, wilcoxon

pd.set_option("display.width", 220)
pd.set_option("display.max_columns", 30)
pd.set_option("display.max_rows", 200)

RAIZ = Path(__file__).resolve().parents[2]
V3   = RAIZ / "resultados_v3"
SAI  = V3 / "sensibilidade"
SAI.mkdir(exist_ok=True)

MODELOS  = ["gemma:2b", "llama3", "mistral"]
PIPES    = ["P1", "P2", "P3", "P4"]
PARES_Q  = [("P2", "P1"), ("P3", "P1"), ("P4", "P1"), ("P3", "P2"), ("P4", "P2"), ("P3", "P4")]
METRICAS = ["meteor", "cosseno"]
PARES_T  = [("P4", "P2", "tempo_retrieval_s", "tempo"), ("P3", "P4", "tempo_retrieval_s", "tempo"),
            ("P3", "P4", "tempo_total_s", "complementar")]
B, SEMENTE, ALFA = 2000, 42, 0.05
LIMITES  = [0.05, 0.10, 0.15]
N_DIVISOES, ESPACO_MAX = 200, 0.25           # parte 10: regra = maior acerto@3 com espaço médio <= 25%
rng = np.random.default_rng(SEMENTE)
inicio = time.time()

linhas_txt = []
def out(t=""):
    print(t); linhas_txt.append(str(t))
def secao(t):
    out("\n" + "=" * 100); out(t); out("=" * 100)
def salvar(df, nome):
    df.to_csv(SAI / nome, index=False)


# ─── FUNÇÕES ─────────────────────────────────────────────────
def r_rb(d, modo="zsplit"):
    """Correlação rank-bisserial conforme o tratamento dos empates."""
    if modo == "wilcox":
        d = d[d != 0]
        if len(d) == 0:
            return np.nan
        pos = rankdata(np.abs(d))
        return (pos[d > 0].sum() - pos[d < 0].sum()) / pos.sum()
    pos = rankdata(np.abs(d))
    wp, wn, wz = pos[d > 0].sum(), pos[d < 0].sum(), pos[d == 0].sum()
    if modo == "pratt":
        return (wp - wn) / (wp + wn) if (wp + wn) > 0 else np.nan
    return (wp - wn) / (wp + wn + wz)                    # zsplit: empates meio a meio


def holm(p):
    p = np.asarray(p, dtype=float)
    ordem, m, aj, acc = np.argsort(p), len(p), np.empty(len(p)), 0.0
    for i, j in enumerate(ordem):
        acc = max(acc, (m - i) * p[j]); aj[j] = min(1.0, acc)
    return aj


def p_wilcoxon(d, modo):
    try:
        return wilcoxon(d, zero_method=modo, alternative="two-sided", method="approx").pvalue
    except ValueError:                                   # todas as diferenças zero
        return 1.0


# ─── DADOS ───────────────────────────────────────────────────
print("Carregando...")
cols = ["modelo", "pergunta_id", "resposta", "meteor", "cosseno", "tempo_retrieval_s", "tempo_total_s"]
d = {p: pd.read_csv(V3 / f"resultados_{p}.csv", usecols=cols, dtype={"pergunta_id": str},
                    keep_default_na=False, na_values=[""]) for p in PIPES}
for p in PIPES:
    d[p]["resposta"] = d[p]["resposta"].fillna("").astype(str)

from datasets import load_dataset
qa_raw = load_dataset("enelpol/rag-mini-bioasq", "question-answer-passages")
qa = pd.concat([qa_raw["train"].to_pandas().assign(divisao="train"),
                qa_raw["test"].to_pandas().assign(divisao="test")], ignore_index=True)
qa["id"] = qa["id"].astype(str)
lista = lambda v: [str(x) for x in (ast.literal_eval(v) if isinstance(v, str) else v)]
qa["rel"] = qa["relevant_passage_ids"].apply(lista)

def pares(a, b, col, modelo, extra=False):
    x = d[a][d[a]["modelo"] == modelo].set_index("pergunta_id")
    y = d[b][d[b]["modelo"] == modelo].set_index("pergunta_id")
    j = x[[col, "resposta"]].join(y[[col, "resposta"]], lsuffix="_a", rsuffix="_b", how="inner")
    dif = (j[f"{col}_a"] - j[f"{col}_b"]).to_numpy(dtype=float)
    return (dif, j) if extra else dif


# ─── 1. PAREAMENTO E INTEGRIDADE ─────────────────────────────
secao("1. PAREAMENTO E INTEGRIDADE DOS REGISTROS")
tab, ids_ref = [], set(qa["id"])
for p in PIPES:
    for m in MODELOS:
        s = d[p][d[p]["modelo"] == m]
        tab.append({"pipeline": p, "modelo": m, "linhas": len(s), "ids_unicos": s["pergunta_id"].nunique(),
                    "duplicadas": s["pergunta_id"].duplicated().sum(),
                    "fora_do_dataset": len(set(s["pergunta_id"]) - ids_ref),
                    "faltando": len(ids_ref - set(s["pergunta_id"])),
                    "meteor_nulo": s["meteor"].isna().sum(), "cosseno_nulo": s["cosseno"].isna().sum(),
                    "tempo_nulo": s[["tempo_retrieval_s", "tempo_total_s"]].isna().sum().sum()})
t1 = pd.DataFrame(tab); salvar(t1, "1_integridade.csv")
out(t1.to_string(index=False))
alinh = all(set(d[p][d[p]["modelo"] == m]["pergunta_id"]) == ids_ref for p in PIPES for m in MODELOS)
out(f"\nTodos os pipelines e modelos têm exatamente as mesmas {len(ids_ref):,} perguntas: {alinh}")


# ─── 2. PRECISÃO NUMÉRICA ────────────────────────────────────
secao("2. PRECISÃO NUMÉRICA DAS DIFERENÇAS")
tab = []
for met in METRICAS:
    for m in MODELOS:
        for a, b in PARES_Q:
            dif, j = pares(a, b, met, m, extra=True)
            igual = (j["resposta_a"].str.strip() == j["resposta_b"].str.strip()).to_numpy()
            tab.append({"metrica": met, "modelo": m, "par": f"{a} - {b}",
                        "empate_exato_%": 100 * (dif == 0).mean(),
                        "quase_empate_1e-6_%": 100 * ((dif != 0) & (np.abs(dif) < 1e-6)).mean(),
                        "quase_empate_1e-4_%": 100 * ((dif != 0) & (np.abs(dif) < 1e-4)).mean(),
                        "resposta_identica_%": 100 * igual.mean(),
                        "identica_mas_nota_diferente": int((igual & (dif != 0)).sum()),
                        "nota_igual_resposta_diferente": int((~igual & (dif == 0)).sum())})
t2 = pd.DataFrame(tab); salvar(t2, "2_precisao_numerica.csv")
out(t2.round(3).to_string(index=False))
out("\nLeitura: 'quase_empate' > 0 indicaria ruído numérico criando falsas vitórias; "
    "'identica_mas_nota_diferente' > 0 indicaria métrica não determinística.")


# ─── 3. SIMETRIA ─────────────────────────────────────────────
secao("3. SIMETRIA DAS DIFERENÇAS PAREADAS")
tab = []
for met in METRICAS:
    for m in MODELOS:
        for a, b in PARES_Q:
            dif = pares(a, b, met, m)
            nz = dif[dif != 0]
            q1, q2, q3 = np.percentile(nz, [25, 50, 75]) if len(nz) else (np.nan,) * 3
            tab.append({"metrica": met, "modelo": m, "par": f"{a} - {b}",
                        "assimetria_todas": skew(dif), "assimetria_sem_empates": skew(nz) if len(nz) > 2 else np.nan,
                        "bowley_sem_empates": (q3 + q1 - 2 * q2) / (q3 - q1) if len(nz) and q3 > q1 else np.nan,
                        "media": dif.mean(), "mediana": np.median(dif),
                        "(media-mediana)/dp": (dif.mean() - np.median(dif)) / dif.std()})
t3 = pd.DataFrame(tab); salvar(t3, "3_simetria.csv")
out(t3.round(4).to_string(index=False))
out("\nLeitura: |assimetria| < 0,5 e Bowley perto de 0 indicam diferenças aproximadamente simétricas. "
    "A simetria só é necessária para ler o Wilcoxon como diferença de medianas; a leitura pelo r "
    "('qual pipeline vence mais vezes') não depende dela.")


# ─── 4 e 5. TESTE t E TRATAMENTO DOS EMPATES ─────────────────
secao("4. TESTE t PAREADO x WILCOXON  |  5. TRATAMENTO DOS EMPATES (wilcox, pratt, zsplit)")
tab = []
for met in METRICAS:
    for m in MODELOS:
        for a, b in PARES_Q:
            dif = pares(a, b, met, m)
            l = {"metrica": met, "modelo": m, "par": f"{a} - {b}", "dif_media": dif.mean(),
                 "dz_cohen": dif.mean() / dif.std(ddof=1), "p_t": ttest_1samp(dif, 0).pvalue}
            for modo in ["wilcox", "pratt", "zsplit"]:
                l[f"p_{modo}"] = p_wilcoxon(dif, modo)
                l[f"r_{modo}"] = r_rb(dif, modo)
            tab.append(l)
t45 = pd.DataFrame(tab)
for col in ["p_t", "p_wilcox", "p_pratt", "p_zsplit"]:
    t45[col + "_holm"] = holm(t45[col])
t45["sup_t"]      = (t45["p_t_holm"] < ALFA) & (t45["dif_media"] > 0)
for modo in ["wilcox", "pratt", "zsplit"]:
    t45[f"sup_{modo}"] = (t45[f"p_{modo}_holm"] < ALFA) & (t45[f"r_{modo}"] > 0)
t45["inf_t"]      = (t45["p_t_holm"] < ALFA) & (t45["dif_media"] < 0)
t45["inf_zsplit"] = (t45["p_zsplit_holm"] < ALFA) & (t45["r_zsplit"] < 0)
salvar(t45, "4_5_t_e_empates.csv")
out(t45[["metrica", "modelo", "par", "dif_media", "dz_cohen", "p_t_holm", "r_wilcox", "r_pratt", "r_zsplit",
         "p_wilcox_holm", "p_pratt_holm", "p_zsplit_holm"]].round(4).to_string(index=False))

out("\nConclusão 'A > B' (significativo após Holm e na direção positiva), por método:")
out(t45[["metrica", "modelo", "par", "sup_t", "sup_wilcox", "sup_pratt", "sup_zsplit"]].to_string(index=False))
dif_t = t45[t45["sup_t"] != t45["sup_zsplit"]]
out(f"\nComparações em que o teste t e o Wilcoxon (zsplit) chegam a conclusões diferentes: {len(dif_t)}")
if len(dif_t):
    out(dif_t[["metrica", "modelo", "par", "dif_media", "p_t_holm", "r_zsplit", "p_zsplit_holm"]].round(4).to_string(index=False))
for modo in ["wilcox", "pratt"]:
    n = (t45[f"sup_{modo}"] != t45["sup_zsplit"]).sum()
    out(f"Comparações em que {modo} difere do zsplit na conclusão: {n}")


# ─── 6. HOLM COM FAMÍLIA ÚNICA ───────────────────────────────
secao("6. HOLM: FAMÍLIA ÚNICA DOS 45 TESTES x FAMÍLIAS SEPARADAS")
todos = [{"familia": "qualidade", "variavel": l["metrica"], "modelo": l["modelo"], "par": l["par"],
          "p": l["p_zsplit"], "r": l["r_zsplit"]} for _, l in t45.iterrows()]
for a, b, col, fam in PARES_T:
    for m in MODELOS:
        dif = pares(a, b, col, m)
        todos.append({"familia": fam, "variavel": col, "modelo": m, "par": f"{a} - {b}",
                      "p": p_wilcoxon(dif, "zsplit"), "r": r_rb(dif)})
t6 = pd.DataFrame(todos)
t6["p_holm_familia"] = np.nan
for fam, g in t6.groupby("familia"):
    t6.loc[g.index, "p_holm_familia"] = holm(g["p"])
t6["p_holm_unico"] = holm(t6["p"])
t6["sig_familia"], t6["sig_unico"] = t6["p_holm_familia"] < ALFA, t6["p_holm_unico"] < ALFA
salvar(t6, "6_holm.csv")
mud = t6[t6["sig_familia"] != t6["sig_unico"]]
out(f"Testes: {len(t6)} | significativos (famílias): {t6['sig_familia'].sum()} | "
    f"significativos (família única): {t6['sig_unico'].sum()} | mudam: {len(mud)}")
if len(mud):
    out(mud.round(4).to_string(index=False))
lim = t6[(t6["p_holm_unico"] > 0.001) & (t6["p_holm_unico"] < 0.2)]
out("\nTestes perto do limite (p ajustado entre 0,001 e 0,2), nas duas correções:")
out(lim[["familia", "variavel", "modelo", "par", "p", "p_holm_familia", "p_holm_unico"]].round(4).to_string(index=False)
    if len(lim) else "(nenhum)")


# ─── 7. MARGENS E NÍVEL DO IC (H3) ───────────────────────────
secao("7. EQUIVALÊNCIA P4 x P2: MARGENS (0,05 | 0,10 | 0,15) x IC 90% E 95%")
tab, boot_simples = [], {}
for met in METRICAS:
    for m in MODELOS:
        dif = pares("P4", "P2", met, m)
        n = len(dif)
        rs = np.array([r_rb(dif[rng.integers(0, n, n)]) for _ in range(B)])
        boot_simples[(met, m)] = rs
        for nivel, (lo, hi) in [("90%", (5, 95)), ("95%", (2.5, 97.5))]:
            a_, b_ = np.percentile(rs, [lo, hi])
            l = {"metrica": met, "modelo": m, "r": r_rb(dif), "IC": nivel, "ic_inf": a_, "ic_sup": b_}
            for L in LIMITES:
                l[f"equivalente_±{L:.2f}"] = bool(a_ > -L and b_ < L)
            tab.append(l)
t7 = pd.DataFrame(tab); salvar(t7, "7_equivalencia.csv")
out(t7.round(4).to_string(index=False))
out("\nCasos equivalentes (de 6), por margem e nível do IC:")
out(t7.groupby("IC")[[f"equivalente_±{L:.2f}" for L in LIMITES]].sum().to_string())
out("Obs.: o teste TOST usual a 5% corresponde ao IC de 90%; o IC de 95% é mais conservador.")


# ─── 8. COMPARTILHAMENTO DE TRECHOS ENTRE PERGUNTAS ──────────
secao("8. COMPARTILHAMENTO DE TRECHOS RELEVANTES ENTRE PERGUNTAS")
pai = list(range(len(qa)))
def raiz(i):
    while pai[i] != i:
        pai[i] = pai[pai[i]]; i = pai[i]
    return i
dono = {}
for i, rel in enumerate(qa["rel"]):
    for t in rel:
        if t in dono:
            ra, rb_ = raiz(i), raiz(dono[t])
            if ra != rb_:
                pai[ra] = rb_
        else:
            dono[t] = i
qa["grupo"] = [raiz(i) for i in range(len(qa))]
tam = qa["grupo"].map(qa["grupo"].value_counts())
cont_trecho = pd.Series([t for rel in qa["rel"] for t in set(rel)]).value_counts()
t8 = pd.DataFrame([{
    "perguntas": len(qa), "grupos": qa["grupo"].nunique(),
    "perguntas_isoladas_%": 100 * (tam == 1).mean(),
    "perguntas_que_compartilham_%": 100 * (tam > 1).mean(),
    "maior_grupo": int(tam.max()), "maior_grupo_%": 100 * tam.max() / len(qa),
    "trechos_relevantes_distintos": len(cont_trecho),
    "trechos_em_mais_de_1_pergunta_%": 100 * (cont_trecho > 1).mean(),
    "perguntas_repetidas_(texto_igual)": int(qa["question"].str.strip().str.lower().duplicated().sum()),
}])
salvar(t8, "8_compartilhamento.csv")
out(t8.T.round(2).to_string(header=False))
out("\nTamanho dos grupos (nº de perguntas por grupo):")
out(qa["grupo"].value_counts().value_counts().sort_index().rename("n_grupos").to_string())


# ─── 9. BOOTSTRAP POR GRUPOS ─────────────────────────────────
secao("9. BOOTSTRAP POR GRUPOS DE PERGUNTAS x BOOTSTRAP SIMPLES")
maior_pct = t8["maior_grupo_%"].iloc[0]
if maior_pct > 50:
    out(f"O maior grupo tem {maior_pct:.1f}% das perguntas: o bootstrap por grupos não é informativo. Pulado.")
else:
    grupo_de = dict(zip(qa["id"], qa["grupo"]))
    tab = []
    for met in METRICAS:
        for m in MODELOS:
            for a, b in PARES_Q:
                dif, j = pares(a, b, met, m, extra=True)
                g = pd.Series(j.index.map(grupo_de))
                idx_g = [np.flatnonzero(g.to_numpy() == k) for k in g.unique()]
                ng, n = len(idx_g), len(dif)
                r_g, m_g, r_s, m_s = [], [], [], []
                for _ in range(B):
                    sel = np.concatenate([idx_g[k] for k in rng.integers(0, ng, ng)])
                    r_g.append(r_rb(dif[sel])); m_g.append(dif[sel].mean())
                    s = rng.integers(0, n, n)
                    r_s.append(r_rb(dif[s])); m_s.append(dif[s].mean())
                pc = lambda v: np.percentile(v, [2.5, 97.5])
                (rgl, rgh), (rsl, rsh) = pc(r_g), pc(r_s)
                (mgl, mgh), (msl, msh) = pc(m_g), pc(m_s)
                tab.append({"metrica": met, "modelo": m, "par": f"{a} - {b}", "r": r_rb(dif),
                            "r_ic_simples": f"[{rsl:+.3f}; {rsh:+.3f}]", "r_ic_grupos": f"[{rgl:+.3f}; {rgh:+.3f}]",
                            "largura_r_grupos/simples": (rgh - rgl) / (rsh - rsl),
                            "media_ic_simples": f"[{msl:+.4f}; {msh:+.4f}]", "media_ic_grupos": f"[{mgl:+.4f}; {mgh:+.4f}]",
                            "zero_fora_do_ic_grupos": bool(rgl > 0 or rgh < 0),
                            "P4≈P2_±0,10_grupos": bool(rgl > -0.1 and rgh < 0.1) if (a, b) == ("P4", "P2") else None})
        print(f"  bootstrap por grupos: {met} concluído | {time.time() - inicio:.0f}s")
    t9 = pd.DataFrame(tab); salvar(t9, "9_bootstrap_grupos.csv")
    out(t9.round(3).to_string(index=False))
    out(f"\nRazão média das larguras (grupos / simples): {t9['largura_r_grupos/simples'].mean():.3f} "
        "(perto de 1 = a dependência entre perguntas quase não afeta a incerteza)")


# ─── 10. ESTABILIDADE DA ESCOLHA DO P4 ───────────────────────
secao("10. ESTABILIDADE DA ESCOLHA DO P4 (K e nº de grupos) EM DIVISÕES DAS PERGUNTAS")
try:
    import chromadb
    from sentence_transformers import SentenceTransformer
except ImportError:
    out("Pulado: instale chromadb e sentence-transformers para rodar esta parte "
        "(pip install chromadb sentence-transformers).")
else:
    col_db = chromadb.PersistentClient(path=str(RAIZ / "dados" / "chroma_db")).get_collection("bioasq_corpus")
    ids, blocos = [], []
    for off in range(0, col_db.count(), 5000):
        r = col_db.get(limit=5000, offset=off, include=["embeddings"])
        ids.extend(r["ids"]); blocos.append(np.asarray(r["embeddings"], dtype=np.float32))
    X = np.vstack(blocos); X /= np.linalg.norm(X, axis=1, keepdims=True)
    pos = {i: k for k, i in enumerate(ids)}
    print("  embeddings das perguntas (CPU)...")
    Q = SentenceTransformer("all-MiniLM-L6-v2", device="cpu").encode(
        qa["question"].astype(str).tolist(), batch_size=64, normalize_embeddings=True, convert_to_numpy=True)
    rel_idx = [np.array([pos[t] for t in rel if t in pos]) for rel in qa["rel"]]

    KS, NS = [5, 10, 15, 20, 30, 40, 50], [1, 2, 3]
    configs = [(k, n) for k in KS for n in NS]
    rot, cent = {}, {}
    for k in KS:
        pasta = RAIZ / "dados" / "clusters" / f"k{k:02d}"
        rr = pd.read_csv(pasta / "rotulos.csv", dtype={"id": str})
        lab = np.empty(len(ids), dtype=np.int32); lab[[pos[i] for i in rr["id"]]] = rr["cluster"].to_numpy()
        c = np.load(pasta / "centroides.npy").astype(np.float32); c /= np.linalg.norm(c, axis=1, keepdims=True)
        rot[k], cent[k] = lab, c
    H = np.zeros((len(qa), len(configs)), dtype=bool)       # acerto@3 por pergunta e configuração
    E = np.zeros((len(qa), len(configs)))                   # fração do corpus pesquisada
    hit_p2 = np.zeros(len(qa), dtype=bool)
    for i0 in range(0, len(qa), 500):
        S = X @ Q[i0:i0 + 500].T
        for jq in range(S.shape[1]):
            i, s, rel = i0 + jq, S[:, jq], rel_idx[i0 + jq]
            top = np.argpartition(-s, 3)[:3]; hit_p2[i] = np.isin(top, rel).any()
            for c_i, (k, n) in enumerate(configs):
                esc = np.argsort(-(cent[k] @ Q[i]))[:n]
                mask = np.isin(rot[k], esc)
                cand = np.flatnonzero(mask)
                t3 = cand[np.argpartition(-s[cand], 3)[:3]]
                H[i, c_i], E[i, c_i] = np.isin(t3, rel).any(), mask.mean()
        print(f"  busca refeita: {min(i0 + 500, len(qa)):,}/{len(qa):,} | {time.time() - inicio:.0f}s")

    geral = pd.DataFrame({"K": [k for k, _ in configs], "n_grupos": [n for _, n in configs],
                          "acerto@3_%": 100 * H.mean(axis=0), "espaco_%": 100 * E.mean(axis=0)})
    out(f"Conferência com o 03b (dados completos): P2 acerto@3 = {100 * hit_p2.mean():.1f}%")
    out(geral.round(1).to_string(index=False))

    def escolher(idx):
        ac, es = H[idx].mean(axis=0), E[idx].mean(axis=0)
        ok = np.flatnonzero(es <= ESPACO_MAX)
        return ok[np.argmax(ac[ok])]
    alvo = configs.index((15, 3))
    escolha_total = configs[escolher(np.arange(len(qa)))]
    out(f"\nRegra: maior acerto@3 entre as configurações com espaço médio <= {ESPACO_MAX:.0%}. "
        f"Com todas as perguntas, a regra escolhe K={escolha_total[0]}, {escolha_total[1]} grupo(s).")

    reg = []
    for rep in range(N_DIVISOES):
        perm = rng.permutation(len(qa)); A, Bm = perm[: len(qa) // 2], perm[len(qa) // 2:]
        c = escolher(A)
        reg.append({"rep": rep, "K": configs[c][0], "n_grupos": configs[c][1],
                    "acerto_A": 100 * H[A, c].mean(), "acerto_B": 100 * H[Bm, c].mean(),
                    "acerto_B_K15n3": 100 * H[Bm, alvo].mean()})
    t10 = pd.DataFrame(reg); salvar(t10, "10_divisoes_p4.csv")
    freq = t10.groupby(["K", "n_grupos"]).size().rename("vezes").reset_index()
    freq["%"] = 100 * freq["vezes"] / N_DIVISOES
    out(f"\n{N_DIVISOES} divisões aleatórias em metades (escolhe na metade A, avalia na B):")
    out(freq.sort_values("vezes", ascending=False).round(1).to_string(index=False))
    otim = t10["acerto_A"] - t10["acerto_B"]
    out(f"\nOtimismo (acerto na metade que escolheu - na metade que não viu): média {otim.mean():+.2f} p.p. "
        f"| IC 95% [{np.percentile(otim, 2.5):+.2f}; {np.percentile(otim, 97.5):+.2f}]")
    out(f"Acerto na metade não vista: configuração escolhida {t10['acerto_B'].mean():.2f}% | "
        f"K=15 com 3 grupos {t10['acerto_B_K15n3'].mean():.2f}%")

    tr = np.flatnonzero(qa["divisao"].to_numpy() == "train"); te = np.flatnonzero(qa["divisao"].to_numpy() == "test")
    c = escolher(tr)
    out(f"\nDivisão oficial do dataset (treino {len(tr):,} | teste {len(te):,}): treino escolhe "
        f"K={configs[c][0]}, {configs[c][1]} grupo(s) | acerto no treino {100 * H[tr, c].mean():.1f}% "
        f"| no teste {100 * H[te, c].mean():.1f}% | K=15 com 3 grupos no teste {100 * H[te, alvo].mean():.1f}%")


(SAI / "resumo_sensibilidade.txt").write_text("\n".join(linhas_txt), encoding="utf-8")
print(f"\nConcluído em {(time.time() - inicio) / 60:.1f} min. Arquivos em {SAI}")