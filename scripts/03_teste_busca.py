"""
03_teste_busca.py
Avalia a BUSCA de trechos de cada pipeline, sem chamar o LLM.

Para cada pergunta, o dataset informa quais trechos são os corretos
(relevant_passage_ids). O teste verifica se algum trecho correto está
entre os trechos que cada pipeline mandaria ao LLM.

Responde três decisões antes da rodada completa:
  1. Qual K usar no P4 (compara todos os K com o P2)
  2. Mandar 3 ou 5 trechos ao LLM
  3. Qual reranker usar no P3 (ms-marco atual vs MedCPT)

Entrada : dados/chroma_db/, dados/clusters/kXX/
Saída   : resultados_v2/teste_busca.csv

Como rodar (na raiz do projeto, com a venv ativada):
    python scripts/03_teste_busca.py
"""

import ast
import time
from pathlib import Path

import numpy as np
import pandas as pd
import chromadb
from datasets import load_dataset
from sentence_transformers import SentenceTransformer, CrossEncoder

# ─── CONFIGURAÇÃO ────────────────────────────────────────────
RAIZ           = Path(__file__).resolve().parents[1]
PASTA_CHROMA   = RAIZ / "dados" / "chroma_db"
PASTA_CLUSTERS = RAIZ / "dados" / "clusters"
ARQUIVO_SAIDA  = RAIZ / "resultados_v2" / "teste_busca.csv"
COLECAO        = "bioasq_corpus"
DEVICE         = "cuda"
K_VALORES      = [5, 10, 15, 20, 30, 40, 50]
POOL_P3        = 20        # candidatos que o reranker do P3 avalia
RERANKERS      = {
    "P3 ms-marco (atual)": "cross-encoder/ms-marco-MiniLM-L-6-v2",
    "P3 MedCPT":           "ncbi/MedCPT-Cross-Encoder",
}

inicio = time.time()
ARQUIVO_SAIDA.parent.mkdir(parents=True, exist_ok=True)

# ─── 1. CORPUS (do índice) ───────────────────────────────────
print("[1/5] Lendo trechos e embeddings do ChromaDB...")
colecao = chromadb.PersistentClient(path=str(PASTA_CHROMA)).get_collection(COLECAO)
ids, docs, blocos = [], [], []
for offset in range(0, colecao.count(), 5000):
    r = colecao.get(limit=5000, offset=offset, include=["embeddings", "documents"])
    ids.extend(r["ids"])
    docs.extend(r["documents"])
    blocos.append(np.asarray(r["embeddings"], dtype=np.float32))
X = np.vstack(blocos)
X /= np.linalg.norm(X, axis=1, keepdims=True)
N = len(ids)
pos = {id_: i for i, id_ in enumerate(ids)}
print(f"  {N:,} trechos")

# ─── 2. PERGUNTAS ────────────────────────────────────────────
print("\n[2/5] Carregando perguntas e trechos corretos...")
qa = load_dataset("enelpol/rag-mini-bioasq", "question-answer-passages")
df = pd.concat([qa["train"].to_pandas(), qa["test"].to_pandas()], ignore_index=True)

def para_conjunto(v):
    if isinstance(v, str):
        v = ast.literal_eval(v)
    return {str(x) for x in v}

relevantes = [para_conjunto(v) for v in df["relevant_passage_ids"]]
# só índices de trechos que existem no corpus
relevantes_idx = [{pos[r] for r in rel if r in pos} for rel in relevantes]
sem_relevante = sum(1 for r in relevantes_idx if not r)
perguntas = df["question"].astype(str).tolist()
nq = len(perguntas)
print(f"  {nq:,} perguntas | média de {np.mean([len(r) for r in relevantes_idx]):.1f} trechos corretos por pergunta")
if sem_relevante:
    print(f"  Aviso: {sem_relevante} perguntas sem trecho correto no corpus (contam como erro)")

emb_model = SentenceTransformer("all-MiniLM-L6-v2", device=DEVICE)
Q = emb_model.encode(perguntas, batch_size=256, normalize_embeddings=True,
                     convert_to_numpy=True, show_progress_bar=True).astype(np.float32)

# ─── 3. CLUSTERS DE CADA K ───────────────────────────────────
clusters = {}
for k in K_VALORES:
    pasta = PASTA_CLUSTERS / f"k{k:02d}"
    rot   = pd.read_csv(pasta / "rotulos.csv", dtype={"id": str})
    label = np.empty(N, dtype=np.int32)
    label[[pos[i] for i in rot["id"]]] = rot["cluster"].to_numpy()
    clusters[k] = {
        "centroides": np.load(pasta / "centroides.npy"),
        "label": label,
        "idx": {c: np.where(label == c)[0] for c in range(k)},
    }

# ─── 4. BUSCA: P2 E P4 ───────────────────────────────────────
print("\n[3/5] Simulando a busca do P2 e do P4 (todos os K)...")
top_p2   = np.zeros((nq, POOL_P3), dtype=np.int64)          # top-20 no corpus inteiro
top_p4   = {k: np.zeros((nq, 5), dtype=np.int64) for k in K_VALORES}
espaco   = {k: np.zeros(nq) for k in K_VALORES}              # fração do corpus comparada
rota_ok  = {k: np.zeros(nq, dtype=bool) for k in K_VALORES}  # cluster escolhido tem trecho correto?

for ini in range(0, nq, 500):
    S = Q[ini:ini + 500] @ X.T                                # similaridade com todo o corpus
    for j, sims in enumerate(S):
        qi = ini + j
        cand = np.argpartition(-sims, POOL_P3)[:POOL_P3]
        top_p2[qi] = cand[np.argsort(-sims[cand])]
        for k in K_VALORES:
            c   = int(np.argmax(clusters[k]["centroides"] @ Q[qi]))   # rota: cluster mais próximo
            idx = clusters[k]["idx"][c]
            top_p4[k][qi] = idx[np.argsort(-sims[idx])[:5]]          # top-5 só dentro do cluster
            espaco[k][qi] = len(idx) / N
            rota_ok[k][qi] = any(clusters[k]["label"][r] == c for r in relevantes_idx[qi])

def acerto(top, n):
    """% de perguntas com pelo menos um trecho correto entre os n primeiros."""
    return 100 * np.mean([bool(set(top[i, :n]) & relevantes_idx[i]) for i in range(nq)])

linhas = [
    {"metodo": "P2 (corpus inteiro)", "acerto_3": acerto(top_p2, 3), "acerto_5": acerto(top_p2, 5),
     "espaco_busca_pct": 100.0, "rota_certa_pct": None},
    {"metodo": f"Teto do P3 (top-{POOL_P3})", "acerto_3": acerto(top_p2, POOL_P3), "acerto_5": None,
     "espaco_busca_pct": 100.0, "rota_certa_pct": None},
]
for k in K_VALORES:
    linhas.append({"metodo": f"P4 K={k}", "acerto_3": acerto(top_p4[k], 3), "acerto_5": acerto(top_p4[k], 5),
                   "espaco_busca_pct": 100 * espaco[k].mean(), "rota_certa_pct": 100 * rota_ok[k].mean()})

# ─── 5. RERANKING: P3 ────────────────────────────────────────
print(f"\n[4/5] Reranking do P3 sobre os mesmos {POOL_P3} candidatos...")
pares = [(perguntas[qi], docs[i]) for qi in range(nq) for i in top_p2[qi]]
for nome, modelo in RERANKERS.items():
    try:
        t0 = time.time()
        ce = CrossEncoder(modelo, max_length=512, device=DEVICE)
        notas = np.asarray(ce.predict(pares, batch_size=128, show_progress_bar=True)).reshape(nq, POOL_P3)
        ordem = np.argsort(-notas, axis=1)
        top_p3 = np.take_along_axis(top_p2, ordem, axis=1)
        linhas.append({"metodo": nome, "acerto_3": acerto(top_p3, 3), "acerto_5": acerto(top_p3, 5),
                       "espaco_busca_pct": 100.0, "rota_certa_pct": None})
        print(f"  {nome}: {time.time()-t0:.0f}s")
        del ce
    except Exception as e:
        print(f"  ERRO com {nome}: {e}")

# ─── RESULTADO ───────────────────────────────────────────────
print("\n[5/5] Resultado")
res = pd.DataFrame(linhas).round(1)
res.to_csv(ARQUIVO_SAIDA, index=False)
print(res.to_string(index=False))
print("\nacerto_3 / acerto_5 : % de perguntas com algum trecho correto entre os 3 / 5 escolhidos")
print("espaco_busca_pct    : % do corpus comparado com a pergunta (média)")
print("rota_certa_pct      : % de perguntas em que o cluster escolhido contém algum trecho correto")
print(f"\nConcluído em {time.time()-inicio:.0f}s. Salvo em {ARQUIVO_SAIDA}")