"""
01_embeddings.py
Gera os embeddings dos trechos do corpus BioASQ e cria o índice no ChromaDB.

Entrada : dataset enelpol/rag-mini-bioasq (config "text-corpus")
Saída   : dados/chroma_db/          (índice vetorial, distância de cosseno)
          dados/indice_info.txt      (registro do que foi gerado)

Roda do zero: se o índice já existir, ele é apagado e recriado.
Como rodar (na raiz do projeto, com a venv ativada):
    python scripts/01_embeddings.py
"""

import time
from pathlib import Path

import numpy as np
import chromadb
from datasets import load_dataset
from sentence_transformers import SentenceTransformer

# ─── CONFIGURAÇÃO ────────────────────────────────────────────
RAIZ             = Path(__file__).resolve().parents[1]   # pasta do projeto
PASTA_CHROMA     = RAIZ / "dados" / "chroma_db"
ARQUIVO_INFO     = RAIZ / "dados" / "indice_info.txt"
COLECAO          = "bioasq_corpus"
MODELO_EMBEDDING = "all-MiniLM-L6-v2"
DEVICE           = "cuda"
BATCH_ENCODE     = 256      # trechos por lote na GPU
BATCH_CHROMA     = 5000     # trechos por lote ao gravar no índice

inicio = time.time()

# ─── 1. CORPUS ───────────────────────────────────────────────
print("[1/4] Carregando corpus BioASQ...")
corpus = load_dataset("enelpol/rag-mini-bioasq", "text-corpus")["test"].to_pandas()
textos = corpus["passage"].astype(str).tolist()
ids    = [str(i) for i in corpus["id"].tolist()]

if len(set(ids)) != len(ids):
    raise ValueError("IDs duplicados no corpus — o índice não pode ser criado assim.")
print(f"  {len(textos):,} trechos carregados")

# ─── 2. EMBEDDINGS ───────────────────────────────────────────
print(f"\n[2/4] Gerando embeddings com {MODELO_EMBEDDING} (device={DEVICE})...")
modelo = SentenceTransformer(MODELO_EMBEDDING, device=DEVICE)
embeddings = modelo.encode(
    textos,
    batch_size=BATCH_ENCODE,
    show_progress_bar=True,
    normalize_embeddings=True,   # vetores de norma 1 (cosseno = produto escalar)
    convert_to_numpy=True,
)
print(f"  Embeddings: {embeddings.shape}")

# ─── 3. ÍNDICE NO CHROMADB ───────────────────────────────────
print(f"\n[3/4] Criando índice em {PASTA_CHROMA} ...")
PASTA_CHROMA.mkdir(parents=True, exist_ok=True)
client = chromadb.PersistentClient(path=str(PASTA_CHROMA))

try:
    client.delete_collection(COLECAO)       # garante índice limpo
    print("  Índice anterior apagado.")
except Exception:
    pass

colecao = client.create_collection(name=COLECAO, metadata={"hnsw:space": "cosine"})

for i in range(0, len(textos), BATCH_CHROMA):
    colecao.add(
        ids=ids[i:i + BATCH_CHROMA],
        embeddings=embeddings[i:i + BATCH_CHROMA].tolist(),
        documents=textos[i:i + BATCH_CHROMA],
    )
    print(f"  {min(i + BATCH_CHROMA, len(textos)):>6,} / {len(textos):,} gravados")

total = colecao.count()
if total != len(textos):
    raise RuntimeError(f"Índice com {total} trechos, esperado {len(textos)}.")

# ─── 4. VERIFICAÇÕES ─────────────────────────────────────────
print("\n[4/4] Verificações")

# 4a. distância é mesmo cosseno? Busca um trecho com o próprio embedding:
#     a distância deve ser ~0, e a do 2º colocado deve bater com 1 - cosseno.
res = colecao.query(query_embeddings=[embeddings[0].tolist()], n_results=2)
id_2   = res["ids"][0][1]
d_2    = res["distances"][0][1]
cos_2  = float(embeddings[0] @ embeddings[ids.index(id_2)])
print(f"  Auto-busca: 1º = {res['ids'][0][0]} (esperado {ids[0]}), distância {res['distances'][0][0]:.4f} (esperado ~0)")
print(f"  2º colocado: distância Chroma {d_2:.4f}  vs  1 - cosseno {1 - cos_2:.4f} (devem ser iguais)")
if abs(d_2 - (1 - cos_2)) > 1e-3:
    print("  ATENÇÃO: a distância não parece ser de cosseno. Me avise antes de continuar.")

# 4b. busca de exemplo
pergunta = "What is the role of BRCA1 in DNA repair?"
q   = modelo.encode(pergunta, normalize_embeddings=True).tolist()
res = colecao.query(query_embeddings=[q], n_results=3)
print(f"\n  Pergunta de teste: {pergunta}")
for k, (doc, dist) in enumerate(zip(res["documents"][0], res["distances"][0]), 1):
    print(f"   [{k}] dist {dist:.4f} | {doc[:120]}...")

# ─── REGISTRO ────────────────────────────────────────────────
duracao = time.time() - inicio
ARQUIVO_INFO.write_text(
    f"Gerado em: {time.strftime('%Y-%m-%d %H:%M:%S')}\n"
    f"Corpus: enelpol/rag-mini-bioasq (text-corpus)\n"
    f"Trechos indexados: {total}\n"
    f"Modelo de embedding: {MODELO_EMBEDDING} (normalizado)\n"
    f"Distância: cosseno (hnsw:space=cosine)\n"
    f"chromadb: {chromadb.__version__}\n"
    f"Duração: {duracao:.0f}s\n",
    encoding="utf-8",
)
print(f"\nConcluído em {duracao:.0f}s. Registro salvo em {ARQUIVO_INFO}")