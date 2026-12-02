"""
02_clusterizacao.py
Agrupa os trechos do corpus em clusters (K-means) para vários valores de K.
A escolha final do K é feita depois, no 03_teste_busca.py, comparando
recall e tamanho do espaço de busca do P4 para cada K.

Entrada : dados/chroma_db/   (gerado pelo 01_embeddings.py)
Saída   : dados/clusters/kXX/centroides.npy   (centróides normalizados, K x 384)
          dados/clusters/kXX/rotulos.csv      (id do trecho -> cluster)
          dados/clusters/resumo_k.csv         (métricas de cada K)
          dados/clusters/cotovelo_silhueta.png

Como rodar (na raiz do projeto, com a venv ativada):
    python scripts/02_clusterizacao.py
"""

import time
from pathlib import Path

import numpy as np
import pandas as pd
import chromadb
import matplotlib
matplotlib.use("Agg")                     # salva o gráfico sem abrir janela
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

# ─── CONFIGURAÇÃO ────────────────────────────────────────────
RAIZ           = Path(__file__).resolve().parents[1]
PASTA_CHROMA   = RAIZ / "dados" / "chroma_db"
PASTA_CLUSTERS = RAIZ / "dados" / "clusters"
COLECAO        = "bioasq_corpus"
K_VALORES      = [5, 10, 15, 20, 30, 40, 50]
SEED           = 42
AMOSTRA_SIL    = 8000     # amostra para a silhueta (cálculo é quadrático)
BATCH          = 5000

inicio = time.time()
PASTA_CLUSTERS.mkdir(parents=True, exist_ok=True)

# ─── 1. EMBEDDINGS DO ÍNDICE ─────────────────────────────────
print("[1/3] Lendo embeddings do ChromaDB...")
colecao = chromadb.PersistentClient(path=str(PASTA_CHROMA)).get_collection(COLECAO)
total   = colecao.count()

ids, blocos = [], []
for offset in range(0, total, BATCH):
    r = colecao.get(limit=BATCH, offset=offset, include=["embeddings"])
    ids.extend(r["ids"])
    blocos.append(np.asarray(r["embeddings"], dtype=np.float32))

X = np.vstack(blocos)
X /= np.linalg.norm(X, axis=1, keepdims=True)     # garante norma 1
print(f"  {X.shape[0]:,} trechos x {X.shape[1]} dimensões")

# amostra fixa para a silhueta
rng      = np.random.default_rng(SEED)
idx_sil  = rng.choice(len(X), size=min(AMOSTRA_SIL, len(X)), replace=False)

# ─── 2. K-MEANS PARA CADA K ──────────────────────────────────
print(f"\n[2/3] K-means para K = {K_VALORES}")
resumo = []

for k in K_VALORES:
    t0 = time.time()
    km = KMeans(n_clusters=k, n_init=10, random_state=SEED).fit(X)
    rotulos = km.labels_

    # centróides normalizados (para comparar com a pergunta por cosseno)
    centroides = km.cluster_centers_ / np.linalg.norm(km.cluster_centers_, axis=1, keepdims=True)

    tamanhos = np.bincount(rotulos, minlength=k)
    silhueta = silhouette_score(X[idx_sil], rotulos[idx_sil], metric="cosine")

    # fração do corpus que o P4 compara, em média, se as perguntas caírem
    # nos clusters na mesma proporção dos trechos: soma de (n_k / N)^2
    frac_busca = float(np.sum((tamanhos / len(X)) ** 2))

    pasta_k = PASTA_CLUSTERS / f"k{k:02d}"
    pasta_k.mkdir(exist_ok=True)
    np.save(pasta_k / "centroides.npy", centroides.astype(np.float32))
    pd.DataFrame({"id": ids, "cluster": rotulos}).to_csv(pasta_k / "rotulos.csv", index=False)

    resumo.append({
        "k": k,
        "inercia": round(float(km.inertia_), 2),
        "silhueta": round(float(silhueta), 4),
        "menor_cluster": int(tamanhos.min()),
        "maior_cluster": int(tamanhos.max()),
        "frac_busca_esperada": round(frac_busca, 4),
    })
    print(f"  K={k:2d} | silhueta {silhueta:.4f} | clusters de {tamanhos.min():,} a {tamanhos.max():,} trechos "
          f"| busca esperada {frac_busca*100:5.1f}% do corpus | {time.time()-t0:.0f}s")

df = pd.DataFrame(resumo)
df.to_csv(PASTA_CLUSTERS / "resumo_k.csv", index=False)

# ─── 3. GRÁFICO ──────────────────────────────────────────────
print("\n[3/3] Gerando gráfico...")
fig, ax = plt.subplots(1, 2, figsize=(11, 4))
ax[0].plot(df["k"], df["inercia"], "o-")
ax[0].set(title="Cotovelo (inércia)", xlabel="K", ylabel="Inércia")
ax[1].plot(df["k"], df["silhueta"], "o-", color="tab:orange")
ax[1].set(title="Silhueta (cosseno)", xlabel="K", ylabel="Silhueta média")
for a in ax:
    a.set_xticks(df["k"])
    a.grid(alpha=0.3)
fig.tight_layout()
fig.savefig(PASTA_CLUSTERS / "cotovelo_silhueta.png", dpi=150)

print("\nResumo:")
print(df.to_string(index=False))
print(f"\nConcluído em {time.time()-inicio:.0f}s. Arquivos em {PASTA_CLUSTERS}")