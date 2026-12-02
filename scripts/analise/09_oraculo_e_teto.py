"""
09_oraculo_e_teto.py
Prepara o pipeline oráculo (P5) e calcula o teto extrativo. Não usa o LLM.

1. Trechos do oráculo: para cada pergunta, entre os trechos corretos do gabarito
   (relevant_passage_ids), escolhe os 3 mais parecidos com a pergunta (cosseno).
   Perguntas com menos de 3 trechos corretos usam todos os disponíveis.
   A escolha é salva e lida depois pelo 10_rodar_p5_oraculo.py.

2. Teto extrativo: divide esses mesmos 3 trechos em frases e calcula, para cada
   frase, o METEOR e o cosseno em relação à resposta de referência (do mesmo jeito
   que os pipelines). Guarda a melhor frase de cada métrica. A média é a nota que
   daria para tirar só copiando a melhor frase do contexto certo.
   Atenção: é um teto otimista, porque a frase é escolhida olhando a referência.

Entrada : dados/chroma_db/, dataset enelpol/rag-mini-bioasq
Saída   : resultados_v3/oraculo/trechos_oraculo.csv   (usado pelo script 10)
          resultados_v3/oraculo/teto_extrativo.csv    (uma linha por pergunta)
          resultados_v3/oraculo/teto_resumo.txt

Como rodar (na raiz do projeto, com a venv ativada):
    python scripts/analise/09_oraculo_e_teto.py
"""

import ast
import time
from pathlib import Path

import numpy as np
import pandas as pd
import chromadb
import nltk
from datasets import load_dataset
from nltk.translate.meteor_score import meteor_score
from sentence_transformers import SentenceTransformer

RAIZ         = Path(__file__).resolve().parents[2]
PASTA_CHROMA = RAIZ / "dados" / "chroma_db"
SAIDA        = RAIZ / "resultados_v3" / "oraculo"
COLECAO      = "bioasq_corpus"
MODELO_EMB   = "all-MiniLM-L6-v2"
DEVICE       = "cuda"
TOP_K        = 3
MIN_PALAVRAS = 3            # ignora "frases" muito curtas (restos de pontuação)

SAIDA.mkdir(parents=True, exist_ok=True)
for pacote in ["wordnet", "omw-1.4", "punkt", "punkt_tab"]:
    nltk.download(pacote, quiet=True)
inicio = time.time()

# ─── 1. CORPUS E PERGUNTAS ───────────────────────────────────
print("[1/4] Corpus (ChromaDB)...")
colecao = chromadb.PersistentClient(path=str(PASTA_CHROMA)).get_collection(COLECAO)
ids, textos, blocos = [], [], []
for offset in range(0, colecao.count(), 5000):
    r = colecao.get(limit=5000, offset=offset, include=["embeddings", "documents"])
    ids.extend(r["ids"]); textos.extend(r["documents"])
    blocos.append(np.asarray(r["embeddings"], dtype=np.float32))
X = np.vstack(blocos)
X /= np.linalg.norm(X, axis=1, keepdims=True)
pos = {id_: i for i, id_ in enumerate(ids)}

print("[2/4] Perguntas e trechos corretos...")
qa = load_dataset("enelpol/rag-mini-bioasq", "question-answer-passages")
df = pd.concat([qa["train"].to_pandas(), qa["test"].to_pandas()], ignore_index=True)

def para_lista(v):
    if isinstance(v, str):
        v = ast.literal_eval(v)
    return [pos[str(x)] for x in v if str(x) in pos]

emb = SentenceTransformer(MODELO_EMB, device=DEVICE)
Q = emb.encode(df["question"].astype(str).tolist(), batch_size=256,
               normalize_embeddings=True, convert_to_numpy=True)

# ─── 2. TRECHOS DO ORÁCULO ───────────────────────────────────
print("[3/4] Escolhendo os trechos do oráculo...")
linhas_or = []
for i, row in df.iterrows():
    rel = para_lista(row["relevant_passage_ids"])
    if rel:
        sims = X[rel] @ Q[i]
        ordem = np.argsort(-sims)[:TOP_K]
        escolhidos = [rel[j] for j in ordem]
        dist = float(np.mean(1 - sims[ordem]))
    else:
        escolhidos, dist = [], np.nan
    linhas_or.append({
        "pergunta_id": str(row["id"]),
        "n_trechos_corretos": len(rel),
        "n_trechos_usados": len(escolhidos),
        "ids_trechos": "|".join(ids[j] for j in escolhidos),
        "dist_media_rag": round(dist, 4) if escolhidos else "",
    })
oraculo = pd.DataFrame(linhas_or)
oraculo.to_csv(SAIDA / "trechos_oraculo.csv", index=False)
n_usados = oraculo["n_trechos_usados"]
print(f"  {len(oraculo):,} perguntas | 3 trechos: {(n_usados == 3).sum():,} | "
      f"menos de 3: {((n_usados > 0) & (n_usados < 3)).sum():,} | sem trecho: {(n_usados == 0).sum():,}")

# ─── 3. TETO EXTRATIVO ───────────────────────────────────────
print("[4/4] Teto extrativo (melhor frase dos trechos do oráculo)...")
frases, dona = [], []
for i, row in oraculo.iterrows():
    for id_ in filter(None, row["ids_trechos"].split("|")):
        for f in nltk.sent_tokenize(textos[pos[id_]]):
            if len(f.split()) >= MIN_PALAVRAS:
                frases.append(f); dona.append(i)
dona = np.array(dona)
print(f"  {len(frases):,} frases ({len(frases)/len(oraculo):.1f} por pergunta)")

refs = df["answer"].astype(str).tolist()
E_f = emb.encode(frases, batch_size=256, normalize_embeddings=True, convert_to_numpy=True, show_progress_bar=True)
E_r = emb.encode(refs,   batch_size=256, normalize_embeddings=True, convert_to_numpy=True)
cos = np.einsum("ij,ij->i", E_f, E_r[dona])

ref_tok = [nltk.word_tokenize(r.lower()) for r in refs]
met = np.empty(len(frases))
for k, (f, i) in enumerate(zip(frases, dona)):
    met[k] = meteor_score([ref_tok[i]], nltk.word_tokenize(f.lower()))
    if (k + 1) % 20000 == 0:
        print(f"  METEOR: {k+1:,}/{len(frases):,} frases | {time.time()-inicio:.0f}s")

linhas_teto = []
for i, row in oraculo.iterrows():
    sel = np.where(dona == i)[0]
    if len(sel) == 0:
        linhas_teto.append({"pergunta_id": row["pergunta_id"], "n_frases": 0})
        continue
    bm, bc = sel[np.argmax(met[sel])], sel[np.argmax(cos[sel])]
    linhas_teto.append({
        "pergunta_id": row["pergunta_id"], "n_frases": len(sel),
        "teto_meteor": round(float(met[bm]), 4), "frase_meteor": frases[bm],
        "teto_cosseno": round(float(cos[bc]), 4), "frase_cosseno": frases[bc],
    })
teto = pd.DataFrame(linhas_teto)
teto.to_csv(SAIDA / "teto_extrativo.csv", index=False)

# ─── RESUMO ──────────────────────────────────────────────────
resumo = [
    "TETO EXTRATIVO (melhor frase dos 3 trechos do oráculo, por pergunta)",
    f"  METEOR  médio: {teto['teto_meteor'].mean():.4f}   mediana: {teto['teto_meteor'].median():.4f}",
    f"  Cosseno médio: {teto['teto_cosseno'].mean():.4f}   mediana: {teto['teto_cosseno'].median():.4f}",
    f"  Perguntas sem frase (sem trecho correto): {(teto['n_frases'] == 0).sum()}",
]
v3 = RAIZ / "resultados_v3"
if all((v3 / f"resultados_P{p}.csv").exists() for p in range(1, 5)):
    resumo.append("\nPara comparação, médias da v3 (média dos 3 modelos):")
    for p in range(1, 5):
        d = pd.read_csv(v3 / f"resultados_P{p}.csv", usecols=["meteor", "cosseno"])
        resumo.append(f"  P{p}: METEOR {d['meteor'].mean():.4f} | cosseno {d['cosseno'].mean():.4f}")
texto = "\n".join(resumo)
print("\n" + texto)
(SAIDA / "teto_resumo.txt").write_text(texto, encoding="utf-8")
print(f"\nConcluído em {time.time()-inicio:.0f}s. Arquivos em {SAIDA}")