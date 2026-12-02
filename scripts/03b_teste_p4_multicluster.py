"""
03b_teste_p4_multicluster.py
Teste da busca do P4 procurando nos N clusters mais próximos da pergunta
(N = 1, 2, 3), para todos os K. Não chama o LLM nem os rerankers.

Entrada : dados/chroma_db/, dados/clusters/kXX/
Saída   : resultados_v2/teste_busca_p4.csv

Como rodar (na raiz do projeto, com a venv ativada):
    python scripts/03b_teste_p4_multicluster.py
"""

import ast
import time
from pathlib import Path

import numpy as np
import pandas as pd
import chromadb
from datasets import load_dataset
from sentence_transformers import SentenceTransformer

# ─── CONFIGURAÇÃO ────────────────────────────────────────────
RAIZ           = Path(__file__).resolve().parents[1]
PASTA_CHROMA   = RAIZ / "dados" / "chroma_db"
PASTA_CLUSTERS = RAIZ / "dados" / "clusters"
ARQUIVO_SAIDA  = RAIZ / "resultados_v2" / "teste_busca_p4.csv"
COLECAO        = "bioasq_corpus"
DEVICE         = "cuda"
K_VALORES      = [5, 10, 15, 20, 30, 40, 50]
N_CLUSTERS     = [1, 2, 3]       # em quantos clusters o P4 procura

inicio = time.time()

# ─── CORPUS ──────────────────────────────────────────────────
print("[1/3] Lendo embeddings do ChromaDB...")
colecao = chromadb.PersistentClient(path=str(PASTA_CHROMA)).get_collection(COLECAO)
ids, blocos = [], []
for offset in range(0, colecao.count(), 5000):
    r = colecao.get(limit=5000, offset=offset, include=["embeddings"])
    ids.extend(r["ids"])
    blocos.append(np.asarray(r["embeddings"], dtype=np.float32))
X = np.vstack(blocos)
X /= np.linalg.norm(X, axis=1, keepdims=True)
N = len(ids)
pos = {id_: i for i, id_ in enumerate(ids)}

# ─── PERGUNTAS ───────────────────────────────────────────────
print("[2/3] Carregando perguntas...")
qa = load_dataset("enelpol/rag-mini-bioasq", "question-answer-passages")
df = pd.concat([qa["train"].to_pandas(), qa["test"].to_pandas()], ignore_index=True)

def para_conjunto(v):
    if isinstance(v, str):
        v = ast.literal_eval(v)
    return {pos[str(x)] for x in v if str(x) in pos}

relevantes = [para_conjunto(v) for v in df["relevant_passage_ids"]]
perguntas  = df["question"].astype(str).tolist()
nq = len(perguntas)
Q = SentenceTransformer("all-MiniLM-L6-v2", device=DEVICE).encode(
    perguntas, batch_size=256, normalize_embeddings=True, convert_to_numpy=True).astype(np.float32)

clusters = {}
for k in K_VALORES:
    pasta = PASTA_CLUSTERS / f"k{k:02d}"
    rot   = pd.read_csv(pasta / "rotulos.csv", dtype={"id": str})
    label = np.empty(N, dtype=np.int32)
    label[[pos[i] for i in rot["id"]]] = rot["cluster"].to_numpy()
    clusters[k] = {"centroides": np.load(pasta / "centroides.npy"), "label": label,
                   "idx": {c: np.where(label == c)[0] for c in range(k)}}

# ─── BUSCA ───────────────────────────────────────────────────
print("[3/3] Simulando a busca...")
acerto3 = {(k, n): np.zeros(nq, bool) for k in K_VALORES for n in N_CLUSTERS}
acerto5 = {(k, n): np.zeros(nq, bool) for k in K_VALORES for n in N_CLUSTERS}
espaco  = {(k, n): np.zeros(nq) for k in K_VALORES for n in N_CLUSTERS}
rota    = {(k, n): np.zeros(nq, bool) for k in K_VALORES for n in N_CLUSTERS}
p2_3, p2_5 = np.zeros(nq, bool), np.zeros(nq, bool)

for ini in range(0, nq, 500):
    S = Q[ini:ini + 500] @ X.T
    for j, sims in enumerate(S):
        qi  = ini + j
        rel = relevantes[qi]
        top = np.argpartition(-sims, 5)[:5]
        top = top[np.argsort(-sims[top])]
        p2_3[qi], p2_5[qi] = bool(set(top[:3]) & rel), bool(set(top) & rel)

        for k in K_VALORES:
            ordem_c = np.argsort(-(clusters[k]["centroides"] @ Q[qi]))   # clusters do mais ao menos próximo
            cl_rel  = {clusters[k]["label"][r] for r in rel}
            for n in N_CLUSTERS:
                escolhidos = ordem_c[:n]
                idx = np.concatenate([clusters[k]["idx"][c] for c in escolhidos])
                t   = idx[np.argsort(-sims[idx])[:5]]
                acerto3[(k, n)][qi] = bool(set(t[:3]) & rel)
                acerto5[(k, n)][qi] = bool(set(t) & rel)
                espaco[(k, n)][qi]  = len(idx) / N
                rota[(k, n)][qi]    = bool(cl_rel & set(escolhidos))

linhas = [{"metodo": "P2 (corpus inteiro)", "k": None, "n_clusters": None,
           "acerto_3": 100 * p2_3.mean(), "acerto_5": 100 * p2_5.mean(),
           "espaco_busca_pct": 100.0, "rota_certa_pct": None}]
for k in K_VALORES:
    for n in N_CLUSTERS:
        linhas.append({"metodo": "P4", "k": k, "n_clusters": n,
                       "acerto_3": 100 * acerto3[(k, n)].mean(), "acerto_5": 100 * acerto5[(k, n)].mean(),
                       "espaco_busca_pct": 100 * espaco[(k, n)].mean(),
                       "rota_certa_pct": 100 * rota[(k, n)].mean()})

res = pd.DataFrame(linhas).round(1)
res["perda_vs_p2"] = (res["acerto_3"] - res.loc[0, "acerto_3"]).round(1)
res.to_csv(ARQUIVO_SAIDA, index=False)
print()
print(res.to_string(index=False))
print(f"\nperda_vs_p2: pontos de acerto (3 trechos) a menos que o P2")
print(f"Concluído em {time.time()-inicio:.0f}s. Salvo em {ARQUIVO_SAIDA}")