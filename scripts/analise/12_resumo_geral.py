"""
12_resumo_geral.py
Resumo completo de tudo o que foi feito, lido só dos arquivos salvos (não chama o LLM).
Imprime no terminal e salva uma cópia em resultados_v3/resumo_geral.txt.

 1. Configuração das rodadas e do índice
 2. Dataset e corpus (tamanhos, trechos relevantes, truncamento nos tokenizadores)
 3. Agrupamento (inércia, silhueta, tamanho dos grupos)
 4. Testes de busca feitos antes da rodada (03 e 03b)
 5. Integridade da v3 e do P5
 6. Recuperação na rodada (acerto@3, trechos relevantes, rota do P4, sobreposição)
 7. Qualidade (METEOR e cosseno por pipeline e modelo, teto extrativo, P5)
 8. Comparações par a par, descritivas (vitórias, empates, derrotas)
 9. Qualidade quando a busca acerta x quando erra
10. Características das respostas (tamanho, cortadas, "o contexto não informa")
11. Eficiência (tempos por etapa, tokens, velocidade de geração, horas de GPU)
12. Arquivos de diagnóstico já salvos (cache, v2 x v3, teto, ambiente, tempos de busca)

Como rodar (na raiz do projeto, venv ativada):
    python scripts/analise/12_resumo_geral.py
"""

import ast
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

pd.set_option("display.width", 200)
pd.set_option("display.max_columns", 50)
pd.set_option("display.max_rows", 200)

RAIZ  = Path(__file__).resolve().parents[2]
V3    = RAIZ / "resultados_v3"
V2    = RAIZ / "resultados_v2"
CLUST = RAIZ / "dados" / "clusters"
SAIDA = V3 / "resumo_geral.txt"
PIPES = ["P1", "P2", "P3", "P4", "P5"]
RAG   = ["P2", "P3", "P4", "P5"]
MODS  = ["gemma:2b", "llama3", "mistral"]
TEMPOS = ["tempo_retrieval_s", "tempo_carga_s", "tempo_leitura_s", "tempo_geracao_s",
          "tempo_ollama_s", "tempo_total_s"]

linhas = []
def out(txt=""):
    print(txt)
    linhas.append(str(txt))

def sec(titulo):
    out("\n" + "=" * 90)
    out(titulo)
    out("=" * 90)

def ler_txt(arq):
    if arq.exists():
        out(f"--- {arq.relative_to(RAIZ)} ---")
        out(arq.read_text(encoding="utf-8").strip())
    else:
        out(f"(não encontrado: {arq.relative_to(RAIZ)})")


# ─── CARGA ───────────────────────────────────────────────────
print("Carregando arquivos...")
d = {}
for p in PIPES:
    arq = V3 / f"resultados_{p}.csv"
    if arq.exists():
        df = pd.read_csv(arq, dtype={"pergunta_id": str, "ids_trechos": str, "clusters_escolhidos": str})
        df["resposta"] = df["resposta"].fillna("").astype(str)
        d[p] = df
pipes_ok = [p for p in PIPES if p in d]
todos = pd.concat([d[p] for p in pipes_ok], ignore_index=True)

from datasets import load_dataset
qa = load_dataset("enelpol/rag-mini-bioasq", "question-answer-passages")
qa = pd.concat([qa["train"].to_pandas(), qa["test"].to_pandas()], ignore_index=True)
qa["id"] = qa["id"].astype(str)

def para_lista(v):
    if isinstance(v, str):
        v = ast.literal_eval(v)
    return [str(x) for x in v]
qa["rel"] = qa["relevant_passage_ids"].apply(para_lista)
relevantes = dict(zip(qa["id"], qa["rel"].apply(set)))

import chromadb
col = chromadb.PersistentClient(path=str(RAIZ / "dados" / "chroma_db")).get_collection("bioasq_corpus")
ids_corpus, docs = [], []
for off in range(0, col.count(), 5000):
    r = col.get(limit=5000, offset=off, include=["documents"])
    ids_corpus.extend(r["ids"]); docs.extend(r["documents"])
N = len(ids_corpus)


# 1. CONFIGURAÇÃO ─────────────────────────────────────────────
sec("1. CONFIGURAÇÃO DAS RODADAS E DO ÍNDICE")
ler_txt(RAIZ / "dados" / "indice_info.txt")
for nome in ["config_rodada.json", "config_rodada_p5.json"]:
    arq = V3 / nome
    if arq.exists():
        out(f"\n--- resultados_v3/{nome} ---")
        out(json.dumps(json.loads(arq.read_text(encoding="utf-8")), indent=1, ensure_ascii=False))


# 2. DATASET E CORPUS ─────────────────────────────────────────
sec("2. DATASET E CORPUS")
n_rel = qa["rel"].apply(len)
ids_set = set(ids_corpus)
n_rel_ok = qa["rel"].apply(lambda l: sum(x in ids_set for x in l))
pal = lambda s: s.astype(str).str.split().str.len()
out(f"Perguntas: {len(qa):,}   |   Trechos no corpus: {N:,}")
out(f"Trechos relevantes por pergunta (no gabarito): média {n_rel.mean():.2f} | mediana {n_rel.median():.0f} "
    f"| mín {n_rel.min()} | máx {n_rel.max()}")
out(f"  dos quais existem no corpus:                 média {n_rel_ok.mean():.2f} | mediana {n_rel_ok.median():.0f} "
    f"| perguntas com 0: {(n_rel_ok == 0).sum()} | com menos de 3: {(n_rel_ok < 3).sum()} ({100*(n_rel_ok < 3).mean():.1f}%)")
for nome, s in [("Pergunta", qa["question"]), ("Resposta de referência", qa["answer"]), ("Trecho do corpus", pd.Series(docs))]:
    w = pal(s)
    out(f"{nome:<24} palavras: média {w.mean():6.1f} | mediana {w.median():5.0f} | p95 {w.quantile(.95):5.0f} | máx {w.max()}")
usados = set().union(*qa["rel"].apply(set))
out(f"Trechos do corpus que são relevantes para alguma pergunta: {len(usados & ids_set):,} ({100*len(usados & ids_set)/N:.1f}%)")

try:
    from transformers import AutoTokenizer
    for nome, rep, lim in [("all-MiniLM-L6-v2", "sentence-transformers/all-MiniLM-L6-v2", 256),
                           ("MedCPT (só o trecho)", "ncbi/MedCPT-Cross-Encoder", 512)]:
        tok = AutoTokenizer.from_pretrained(rep)
        n_tok = np.array([len(x) for x in tok(docs, add_special_tokens=True, truncation=False)["input_ids"]])
        out(f"Tokens por trecho, {nome}: média {n_tok.mean():.0f} | mediana {np.median(n_tok):.0f} | "
            f"p95 {np.percentile(n_tok, 95):.0f} | acima de {lim}: {(n_tok > lim).sum():,} ({100*(n_tok > lim).mean():.1f}%)")
except Exception as e:
    out(f"(tokenização não calculada: {e})")


# 3. AGRUPAMENTO ──────────────────────────────────────────────
sec("3. AGRUPAMENTO (K-MEANS)")
if (CLUST / "resumo_k.csv").exists():
    out(pd.read_csv(CLUST / "resumo_k.csv").to_string(index=False))
tam = []
for pasta in sorted(CLUST.glob("k*"), key=lambda p: int(p.name[1:]) if p.name[1:].isdigit() else 0):
    if (pasta / "rotulos.csv").exists():
        c = pd.read_csv(pasta / "rotulos.csv")["cluster"].value_counts()
        tam.append({"K": int(pasta.name[1:]), "menor": c.min(), "mediana": int(c.median()), "maior": c.max(),
                    "maior/menor": round(c.max() / c.min(), 1), "cv": round(c.std() / c.mean(), 2),
                    "%_maior": round(100 * c.max() / c.sum(), 1)})
out("\nTamanho dos grupos (trechos):")
out(pd.DataFrame(tam).to_string(index=False))
rot15 = pd.read_csv(CLUST / "k15" / "rotulos.csv", dtype={"id": str})
c15 = rot15["cluster"].value_counts().sort_index()
out("\nK = 15, trechos por grupo:")
out(pd.DataFrame({"cluster": c15.index, "n_trechos": c15.values,
                  "%_corpus": (100 * c15.values / c15.sum()).round(2)}).to_string(index=False))


# 4. TESTES DE BUSCA ──────────────────────────────────────────
sec("4. TESTES DE BUSCA ANTES DA RODADA (03 e 03b)")
for nome in ["teste_busca.csv", "teste_busca_p4.csv"]:
    arq = V2 / nome
    if arq.exists():
        out(f"\n--- resultados_v2/{nome} ---")
        out(pd.read_csv(arq).to_string(index=False))
    else:
        out(f"(não encontrado: resultados_v2/{nome})")


# 5. INTEGRIDADE ──────────────────────────────────────────────
sec("5. INTEGRIDADE DA V3 E DO P5")
tab = []
for p in pipes_ok:
    for m in MODS:
        s = d[p][d[p]["modelo"] == m]
        tab.append({"pipeline": p, "modelo": m, "linhas": len(s),
                    "faltando": len(qa) - s["pergunta_id"].nunique(),
                    "duplicadas": s["pergunta_id"].duplicated().sum(),
                    "vazias": (s["resposta"].str.strip() == "").sum(),
                    "cortadas_512": (s["tokens_resposta"] >= 512).sum(),
                    "maior_prompt": s["tokens_prompt"].max()})
out(pd.DataFrame(tab).to_string(index=False))
for arq in ["erros.csv", "erros_p5.csv"]:
    out(f"{arq}: {'EXISTE, verificar' if (V3 / arq).exists() else 'não existe (nenhum erro)'}")


# 6. RECUPERAÇÃO NA RODADA ────────────────────────────────────
sec("6. RECUPERAÇÃO NA RODADA (a busca não depende do modelo; usado o llama3)")
rec = {}
for p in [x for x in RAG if x in d]:
    s = d[p][d[p]["modelo"] == "llama3"].set_index("pergunta_id")
    trechos = s["ids_trechos"].fillna("").apply(lambda x: [t for t in x.split("|") if t])
    n_ok = pd.Series([len(set(t) & relevantes.get(i, set())) for i, t in trechos.items()], index=trechos.index)
    rec[p] = pd.DataFrame({"trechos": trechos, "n_relevantes": n_ok})
tab = []
for p, r in rec.items():
    tab.append({"pipeline": p, "acerto@3_%": round(100 * (r["n_relevantes"] > 0).mean(), 1),
                "relevantes_entre_os_3": round(r["n_relevantes"].mean(), 2),
                "precisao@3_%": round(100 * (r["n_relevantes"] / r["trechos"].str.len().clip(lower=1)).mean(), 1),
                "3_de_3_relevantes_%": round(100 * (r["n_relevantes"] == 3).mean(), 1),
                "trechos_enviados_médio": round(r["trechos"].str.len().mean(), 2)})
out(pd.DataFrame(tab).to_string(index=False))

if "P3" in d:
    s = d["P3"][d["P3"]["modelo"] == "llama3"]
    cob = [bool(set(str(c).split("|")) & relevantes.get(i, set())) for i, c in zip(s["pergunta_id"], s["ids_candidatos"])]
    out(f"\nP3: cobertura dos 20 candidatos (algum relevante entre os 20): {100*np.mean(cob):.1f}%")
    out(f"P3: nota média do reranker nos 3 escolhidos: média {s['score_medio_reranker'].mean():.3f} | "
        f"mediana {s['score_medio_reranker'].median():.3f}")

if "P4" in d:
    s = d["P4"][d["P4"]["modelo"] == "llama3"]
    lab = dict(zip(rot15["id"], rot15["cluster"]))
    escolh = s["clusters_escolhidos"].astype(str).apply(lambda x: {int(v) for v in re.findall(r"\d+", x)})
    rota = [bool({lab[r] for r in relevantes.get(i, set()) if r in lab} & e) for i, e in zip(s["pergunta_id"], escolh)]
    esp = s["tamanho_espaco_busca"].astype(float)
    esp_pct = 100 * esp / N if esp.max() > 1 else 100 * esp
    out(f"\nP4: rota certa (algum relevante nos 3 grupos escolhidos): {100*np.mean(rota):.1f}%")
    out(f"P4: espaço de busca (% do corpus): média {esp_pct.mean():.1f} | mediana {esp_pct.median():.1f} | "
        f"mín {esp_pct.min():.1f} | máx {esp_pct.max():.1f}")
    out(f"P4: comparações por pergunta: média {(esp_pct/100*N).mean():,.0f} de {N:,}")
    freq = pd.Series([c for e in escolh for c in e]).value_counts().sort_index()
    out("P4: quantas vezes cada grupo foi escolhido: " + ", ".join(f"{k}:{v}" for k, v in freq.items()))

def comparar(a, b):
    j = rec[a][["trechos"]].join(rec[b][["trechos"]], lsuffix="_a", rsuffix="_b")
    mesmo_conj = (j["trechos_a"].apply(set) == j["trechos_b"].apply(set)).mean()
    mesma_ord = (j["trechos_a"] == j["trechos_b"]).mean()
    inter = j.apply(lambda r: len(set(r["trechos_a"]) & set(r["trechos_b"])), axis=1).mean()
    return {"par": f"{a} x {b}", "mesmos_3_trechos_%": round(100 * mesmo_conj, 1),
            "mesma_ordem_%": round(100 * mesma_ord, 1), "trechos_em_comum_médio": round(inter, 2)}
out("\nSobreposição dos trechos recuperados:")
out(pd.DataFrame([comparar(a, b) for a, b in [("P2", "P3"), ("P2", "P4"), ("P3", "P4"), ("P2", "P5"), ("P3", "P5")]
                  if a in rec and b in rec]).to_string(index=False))


# 7. QUALIDADE ────────────────────────────────────────────────
sec("7. QUALIDADE (METEOR e cosseno)")
for met in ["meteor", "cosseno"]:
    g = todos.groupby(["pipeline", "modelo"])[met]
    t = pd.DataFrame({"média": g.mean(), "dp": g.std(), "mediana": g.median(),
                      "p25": g.quantile(.25), "p75": g.quantile(.75)}).round(4)
    out(f"\n{met.upper()} por pipeline e modelo:")
    out(t.to_string())
    out(f"\n{met.upper()} médio (linhas = pipeline, colunas = modelo):")
    piv = todos.pivot_table(index="pipeline", columns="modelo", values=met, aggfunc="mean")
    piv["média_3_modelos"] = piv.mean(axis=1)
    out(piv.round(4).to_string())

teto_arq = V3 / "oraculo" / "teto_extrativo.csv"
if teto_arq.exists():
    teto = pd.read_csv(teto_arq)
    tm, tc = teto["teto_meteor"].mean(), teto["teto_cosseno"].mean()
    out(f"\nTeto extrativo: METEOR {tm:.4f} | cosseno {tc:.4f}")
    out("Média de cada pipeline como % do teto extrativo e do P5 (mesmo modelo):")
    piv_m = todos.pivot_table(index="pipeline", columns="modelo", values="meteor", aggfunc="mean")
    piv_c = todos.pivot_table(index="pipeline", columns="modelo", values="cosseno", aggfunc="mean")
    out("  METEOR, % do teto:\n" + (100 * piv_m / tm).round(1).to_string())
    if "P5" in piv_m.index:
        out("  METEOR, % do P5:\n" + (100 * piv_m / piv_m.loc["P5"]).round(1).to_string())
        out("  Cosseno, % do P5:\n" + (100 * piv_c / piv_c.loc["P5"]).round(1).to_string())
        lac = (piv_m.loc["P5"] - piv_m.loc["P1"])
        out("  Quanto de lacuna P1 -> P5 cada pipeline fecha (METEOR, %):")
        out((100 * (piv_m - piv_m.loc["P1"]) / lac).round(1).to_string())


# 8. COMPARAÇÕES PAR A PAR ────────────────────────────────────
sec("8. COMPARAÇÕES PAR A PAR (mesma pergunta e modelo; descritivo, sem teste)")
pares = [("P2", "P1"), ("P3", "P1"), ("P4", "P1"), ("P3", "P2"), ("P4", "P2"), ("P3", "P4"), ("P5", "P3"), ("P5", "P1")]
for met in ["meteor", "cosseno"]:
    tab = []
    for a, b in pares:
        if a not in d or b not in d:
            continue
        j = d[a][["modelo", "pergunta_id", met]].merge(d[b][["modelo", "pergunta_id", met]],
                                                       on=["modelo", "pergunta_id"], suffixes=("_a", "_b"))
        for m, s in j.groupby("modelo"):
            dif = s[f"{met}_a"] - s[f"{met}_b"]
            tab.append({"par": f"{a} - {b}", "modelo": m, "dif_média": round(dif.mean(), 4),
                        "dif_mediana": round(dif.median(), 4),
                        "A_vence_%": round(100 * (dif > 1e-9).mean(), 1),
                        "empate_%": round(100 * (dif.abs() <= 1e-9).mean(), 1),
                        "B_vence_%": round(100 * (dif < -1e-9).mean(), 1)})
    out(f"\n{met.upper()}:")
    out(pd.DataFrame(tab).to_string(index=False))


# 9. QUALIDADE x ACERTO DA BUSCA ──────────────────────────────
sec("9. QUALIDADE QUANDO A BUSCA ACERTA x QUANDO ERRA (acerto@3)")
tab = []
for p in [x for x in ["P2", "P3", "P4"] if x in rec]:
    hit = (rec[p]["n_relevantes"] > 0)
    for m in MODS:
        s = d[p][d[p]["modelo"] == m].set_index("pergunta_id")
        s1 = d["P1"][d["P1"]["modelo"] == m].set_index("pergunta_id")
        h = hit.reindex(s.index)
        tab.append({"pipeline": p, "modelo": m,
                    "meteor_acerta": round(s.loc[h, "meteor"].mean(), 4),
                    "meteor_erra": round(s.loc[~h, "meteor"].mean(), 4),
                    "P1_nas_que_acerta": round(s1.loc[h[h].index, "meteor"].mean(), 4),
                    "P1_nas_que_erra": round(s1.loc[h[~h].index, "meteor"].mean(), 4),
                    "cos_acerta": round(s.loc[h, "cosseno"].mean(), 4),
                    "cos_erra": round(s.loc[~h, "cosseno"].mean(), 4)})
out(pd.DataFrame(tab).to_string(index=False))
out("(P1_nas_que_...: nota do P1 nas mesmas perguntas, para separar o efeito do contexto da dificuldade da pergunta)")


# 10. RESPOSTAS ───────────────────────────────────────────────
sec("10. CARACTERÍSTICAS DAS RESPOSTAS")
padrao = re.compile(r"(context|passage)s? (does|do) not|not (mentioned|provided|stated|specified) in the|"
                    r"no information|does not (provide|contain|mention)|cannot be determined|not enough information|"
                    r"i (don't|do not) know|unable to (answer|determine)", re.I)
todos["palavras"] = todos["resposta"].str.split().str.len()
todos["diz_sem_info"] = todos["resposta"].str.contains(padrao)
g = todos.groupby(["pipeline", "modelo"])
out(pd.DataFrame({"palavras_média": g["palavras"].mean().round(1),
                  "palavras_mediana": g["palavras"].median(),
                  "tokens_resp_média": g["tokens_resposta"].mean().round(1),
                  "cortadas_512": g["tokens_resposta"].apply(lambda x: (x >= 512).sum()),
                  "diz_que_falta_info_%": (100 * g["diz_sem_info"].mean()).round(1)}).to_string())
out(f"\nReferência: {pal(qa['answer']).mean():.1f} palavras em média.")
out("(diz_que_falta_info: busca por expressões como 'the context does not mention'; contagem aproximada)")


# 11. EFICIÊNCIA ──────────────────────────────────────────────
sec("11. EFICIÊNCIA")
for nome, f in [("MEDIANA", "median"), ("MÉDIA", "mean")]:
    out(f"\nTempos em segundos ({nome}):")
    out(todos.groupby(["pipeline", "modelo"])[TEMPOS].agg(f).round(4).to_string())
out("\nBusca (s), independente do modelo, todas as linhas:")
out(todos.groupby("pipeline")["tempo_retrieval_s"].describe(percentiles=[.5, .95]).round(4).to_string())
g = todos.groupby(["pipeline", "modelo"])
out("\nTokens e velocidade:")
out(pd.DataFrame({"tokens_prompt_média": g["tokens_prompt"].mean().round(1),
                  "tokens_prompt_máx": g["tokens_prompt"].max(),
                  "tokens_resp_média": g["tokens_resposta"].mean().round(1),
                  "tokens_por_s_geracao": (g["tokens_resposta"].sum() / g["tempo_geracao_s"].sum()).round(1),
                  "tokens_prompt_por_s_leitura": (g["tokens_prompt"].sum() / g["tempo_leitura_s"].sum()).round(0),
                  "horas_total": (g["tempo_total_s"].sum() / 3600).round(2)}).to_string())
out("\nHoras somadas (tempo_total_s) por pipeline: " +
    ", ".join(f"{p} {h:.2f}h" for p, h in (todos.groupby("pipeline")["tempo_total_s"].sum() / 3600).items()))
out(f"Horas somadas, tudo: {todos['tempo_total_s'].sum()/3600:.2f}h (sem as recargas do modelo entre pipelines)")
if "timestamp" in todos.columns:
    for p in pipes_ok:
        ts = pd.to_datetime(d[p]["timestamp"], errors="coerce")
        out(f"{p}: primeira resposta {ts.min()} | última {ts.max()}")


# 12. DIAGNÓSTICOS SALVOS ─────────────────────────────────────
sec("12. ARQUIVOS DE DIAGNÓSTICO JÁ SALVOS")
for arq in [V3 / "diagnostico_tempo.txt", V3 / "conferencia.txt", V3 / "oraculo" / "teto_resumo.txt",
            V3 / "tempos_busca" / "resumo.txt"]:
    out(""); ler_txt(arq)
for arq in [V3 / "ambiente" / "ollama_vram.csv", V3 / "ambiente" / "revisoes_huggingface.csv"]:
    out("")
    if arq.exists():
        out(f"--- {arq.relative_to(RAIZ)} ---")
        out(pd.read_csv(arq).to_string(index=False))
    else:
        out(f"(não encontrado: {arq.relative_to(RAIZ)})")
amb = V3 / "ambiente" / "ambiente.txt"
if amb.exists():
    out("\n--- resultados_v3/ambiente/ambiente.txt (sem o nvidia-smi completo) ---")
    out(amb.read_text(encoding="utf-8").split("===== gpu_resumo")[0].strip())
    ns = amb.read_text(encoding="utf-8").split("===== gpu_resumo =====")
    if len(ns) > 1:
        out("\nnvidia-smi:\n" + ns[1].strip()[:1500])

SAIDA.write_text("\n".join(linhas), encoding="utf-8")
print(f"\nSalvo em {SAIDA}")