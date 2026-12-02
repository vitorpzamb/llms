"""
04_rodar_pipelines.py
Roda os 4 pipelines (P1-P4) com os 3 LLMs sobre as 4.719 perguntas do BioASQ.

  P1  LLM base, sem busca
  P2  busca os 3 trechos mais parecidos no corpus inteiro
  P3  busca 20 no corpus inteiro -> reranker MedCPT -> 3 melhores
  P4  escolhe os 3 clusters (K=15) mais próximos da pergunta -> busca 3 trechos só neles

Busca: exata (similaridade de cosseno com NumPy) nos três pipelines com RAG.
ChromaDB: só armazenamento dos embeddings e textos (lido uma vez no início).
Ordem: para cada modelo, blocos de 100 perguntas; dentro do bloco, as 100 no P1, depois no P2,
       no P3 e no P4 (a ordem dos pipelines gira a cada bloco).
Cache: o Ollama guarda dezenas de prompts já lidos e pula a leitura quando um prompt se repete
       (P2 e P4 têm o mesmo prompt em ~73% das perguntas). Para nenhum pipeline aproveitar o
       cache de outro, o modelo é DESCARREGADO da GPU ao fim de cada pipeline dentro do bloco,
       o que apaga o cache. O script confere isso antes de começar.

Entrada : dados/chroma_db/, dados/clusters/k15/
Saída   : resultados_v3/resultados_P1.csv ... resultados_P4.csv
          resultados_v3/erros.csv, log_rodada.txt, config_rodada.json

Como rodar (na raiz do projeto, com a venv ativada e o Ollama aberto):
    python scripts/04_rodar_pipelines.py              # rodada completa
    python scripts/04_rodar_pipelines.py --teste 10   # teste com 10 perguntas (salva em resultados_v3/teste/)

Se a rodada for interrompida, é só rodar o mesmo comando de novo: ela continua de onde parou.
"""

import argparse
import csv
import json
import time
from collections import deque
from pathlib import Path

import numpy as np
import pandas as pd
import requests
import chromadb
import nltk
from datasets import load_dataset
from nltk.translate.meteor_score import meteor_score
from sentence_transformers import SentenceTransformer, CrossEncoder

# ─── CONFIGURAÇÃO ────────────────────────────────────────────
RAIZ            = Path(__file__).resolve().parents[1]
PASTA_CHROMA    = RAIZ / "dados" / "chroma_db"
PASTA_CLUSTERS  = RAIZ / "dados" / "clusters" / "k15"
COLECAO         = "bioasq_corpus"

MODELOS         = ["llama3", "mistral", "gemma:2b"]
PIPELINES       = ["P1", "P2", "P3", "P4"]

OLLAMA_URL      = "http://127.0.0.1:11434"   # IPv4 direto: no Windows, "localhost" tenta IPv6 antes e perde ~2 s por chamada
OPCOES_LLM      = {"temperature": 0, "num_predict": 512, "num_ctx": 4096}
TIMEOUT_OLLAMA  = 300          # segundos por chamada

MODELO_EMB      = "all-MiniLM-L6-v2"
RERANKER        = "ncbi/MedCPT-Cross-Encoder"
DEVICE          = "cuda"

TOP_K           = 3            # trechos enviados ao LLM (P2, P3, P4)
POOL_P3         = 20           # candidatos avaliados pelo reranker
N_CLUSTERS_P4   = 3            # clusters em que o P4 procura

BLOCO           = 100          # perguntas por bloco (ver "Ordem" e "Cache" no cabeçalho)

# ─── ARGUMENTOS ──────────────────────────────────────────────
parser = argparse.ArgumentParser()
parser.add_argument("--teste", type=int, default=None,
                    help="roda só as N primeiras perguntas, salvando em resultados_v3/teste/")
parser.add_argument("--ignorar-cache", action="store_true",
                    help="roda mesmo se o teste de cache falhar (não recomendado)")
args = parser.parse_args()

PASTA_SAIDA = RAIZ / "resultados_v3" / ("teste" if args.teste else "")
PASTA_SAIDA.mkdir(parents=True, exist_ok=True)
ARQ_LOG     = PASTA_SAIDA / "log_rodada.txt"
ARQ_ERROS   = PASTA_SAIDA / "erros.csv"


sessao = requests.Session()   # reaproveita a conexão com o Ollama entre chamadas


def log(msg):
    """Imprime e grava no arquivo de log."""
    print(msg, flush=True)
    with open(ARQ_LOG, "a", encoding="utf-8") as f:
        f.write(msg + "\n")


# ─── COLUNAS DOS CSVs ────────────────────────────────────────
COLS_BASE = [
    "pipeline", "modelo", "pergunta_id", "pergunta", "ground_truth", "resposta",
    "meteor", "cosseno", "tokens_prompt", "tokens_resposta", "tokens_total",
    "tempo_retrieval_s", "tempo_ollama_s", "tempo_carga_s", "tempo_leitura_s",
    "tempo_geracao_s", "tempo_total_s", "timestamp",
]
COLS_RAG = ["ids_trechos", "trechos_usados", "dist_media_rag"]
COLUNAS = {
    "P1": COLS_BASE,
    "P2": COLS_BASE + COLS_RAG,
    "P3": COLS_BASE + COLS_RAG + ["ids_candidatos", "score_medio_reranker"],
    "P4": COLS_BASE + COLS_RAG + ["clusters_escolhidos", "tamanho_espaco_busca"],
}
ARQ_CSV = {p: PASTA_SAIDA / f"resultados_{p}.csv" for p in PIPELINES}


# ─── 1. RECURSOS ─────────────────────────────────────────────
log("=" * 70)
log(f"INÍCIO {time.strftime('%Y-%m-%d %H:%M:%S')}  |  modo: {'TESTE ' + str(args.teste) if args.teste else 'COMPLETO'}")
log("=" * 70)

for pacote in ["wordnet", "omw-1.4", "punkt", "punkt_tab"]:
    nltk.download(pacote, quiet=True)

# Ollama no ar?
try:
    versao_ollama = sessao.get(f"{OLLAMA_URL}/api/version", timeout=10).json().get("version")
    tags = sessao.get(f"{OLLAMA_URL}/api/tags", timeout=10).json().get("models", [])
    digests = {m["name"]: m.get("digest", "")[:12] for m in tags}
except Exception as e:
    raise SystemExit(f"Não consegui falar com o Ollama em {OLLAMA_URL}. Ele está aberto? ({e})")
for m in MODELOS:
    if not any(n == m or n.startswith(m + ":") for n in digests):
        raise SystemExit(f"Modelo '{m}' não encontrado no Ollama. Rode: ollama pull {m}")

log("[1/4] Corpus (ChromaDB)...")
colecao = chromadb.PersistentClient(path=str(PASTA_CHROMA)).get_collection(COLECAO)
ids_corpus, textos_corpus, blocos = [], [], []
for offset in range(0, colecao.count(), 5000):
    r = colecao.get(limit=5000, offset=offset, include=["embeddings", "documents"])
    ids_corpus.extend(r["ids"])
    textos_corpus.extend(r["documents"])
    blocos.append(np.asarray(r["embeddings"], dtype=np.float32))
X = np.vstack(blocos)
X /= np.linalg.norm(X, axis=1, keepdims=True)
N = len(ids_corpus)
pos = {id_: i for i, id_ in enumerate(ids_corpus)}
log(f"  {N:,} trechos")

log("[2/4] Clusters (K=15)...")
centroides = np.load(PASTA_CLUSTERS / "centroides.npy").astype(np.float32)
rotulos = pd.read_csv(PASTA_CLUSTERS / "rotulos.csv", dtype={"id": str})
label = np.empty(N, dtype=np.int32)
label[[pos[i] for i in rotulos["id"]]] = rotulos["cluster"].to_numpy()
idx_cluster = {c: np.where(label == c)[0] for c in range(len(centroides))}
X_cluster   = {c: np.ascontiguousarray(X[idx]) for c, idx in idx_cluster.items()}  # sub-matrizes prontas
log(f"  {len(centroides)} clusters, de {min(map(len, idx_cluster.values())):,} a {max(map(len, idx_cluster.values())):,} trechos")

log("[3/4] Perguntas...")
qa = load_dataset("enelpol/rag-mini-bioasq", "question-answer-passages")
df_qa = pd.concat([qa["train"].to_pandas(), qa["test"].to_pandas()], ignore_index=True)
if args.teste:
    df_qa = df_qa.head(args.teste)
perguntas = list(zip(df_qa["id"].astype(str), df_qa["question"].astype(str), df_qa["answer"].astype(str)))
log(f"  {len(perguntas):,} perguntas")

log(f"[4/4] Modelos de embedding e reranker (device={DEVICE})...")
emb_model = SentenceTransformer(MODELO_EMB, device=DEVICE)
reranker  = CrossEncoder(RERANKER, max_length=512, device=DEVICE)

# registro da configuração e das versões
import torch, transformers, sentence_transformers
(PASTA_SAIDA / "config_rodada.json").write_text(json.dumps({
    "inicio": time.strftime("%Y-%m-%d %H:%M:%S"),
    "modelos": MODELOS, "digests_ollama": digests, "versao_ollama": versao_ollama,
    "opcoes_llm": OPCOES_LLM, "top_k": TOP_K, "pool_p3": POOL_P3, "bloco": BLOCO,
    "controle_cache": "modelo descarregado ao fim de cada pipeline em cada bloco",
    "k_clusters": len(centroides), "n_clusters_p4": N_CLUSTERS_P4,
    "modelo_embedding": MODELO_EMB, "reranker": RERANKER,
    "n_perguntas": len(perguntas), "n_trechos": N,
    "versoes": {"torch": torch.__version__, "transformers": transformers.__version__,
                "sentence_transformers": sentence_transformers.__version__,
                "chromadb": chromadb.__version__, "nltk": nltk.__version__},
}, indent=2, ensure_ascii=False), encoding="utf-8")


# ─── 2. FUNÇÕES ──────────────────────────────────────────────
def prompt_base(pergunta):
    return (f"You are a biomedical expert. Answer the following question accurately "
            f"based on your knowledge, in 1 to 3 sentences.\n\n"
            f"Question: {pergunta}\n\nAnswer:")


def prompt_contexto(pergunta, trechos):
    ctx = "\n\n".join(f"[{i+1}] {t}" for i, t in enumerate(trechos))
    return (f"You are a biomedical expert. Use the following context passages to answer "
            f"the question accurately, in 1 to 3 sentences.\n\n"
            f"Context:\n{ctx}\n\nQuestion: {pergunta}\n\nAnswer:")


def embedding(texto):
    return emb_model.encode(texto, normalize_embeddings=True, convert_to_numpy=True).astype(np.float32)


def top_n(sims, n):
    """Posições dos n maiores valores, do maior para o menor."""
    cand = np.argpartition(-sims, n)[:n]
    return cand[np.argsort(-sims[cand])]


def busca_p2(pergunta):
    q    = embedding(pergunta)
    sims = X @ q
    top  = top_n(sims, TOP_K)
    return top, sims[top], {}


def busca_p3(pergunta):
    q     = embedding(pergunta)
    sims  = X @ q
    cand  = top_n(sims, POOL_P3)
    notas = np.asarray(reranker.predict([(pergunta, textos_corpus[i]) for i in cand],
                                        batch_size=POOL_P3, show_progress_bar=False))
    ordem = np.argsort(-notas)[:TOP_K]
    top   = cand[ordem]
    return top, sims[top], {
        "ids_candidatos": "|".join(ids_corpus[i] for i in cand),
        "score_medio_reranker": round(float(notas[ordem].mean()), 4),
    }


def busca_p4(pergunta):
    q          = embedding(pergunta)
    escolhidos = np.argsort(-(centroides @ q))[:N_CLUSTERS_P4]          # rota
    idx        = np.concatenate([idx_cluster[c] for c in escolhidos])
    sims_loc   = np.concatenate([X_cluster[c] @ q for c in escolhidos])  # só nos clusters
    loc        = top_n(sims_loc, TOP_K)
    return idx[loc], sims_loc[loc], {
        "clusters_escolhidos": "|".join(str(int(c)) for c in escolhidos),
        "tamanho_espaco_busca": int(len(idx)),
    }


BUSCAS = {"P2": busca_p2, "P3": busca_p3, "P4": busca_p4}


def chamar_ollama(modelo, prompt):
    payload = {"model": modelo, "prompt": prompt, "stream": False,
               "options": OPCOES_LLM, "keep_alive": "30m"}
    t0 = time.perf_counter()
    r  = sessao.post(f"{OLLAMA_URL}/api/generate", json=payload, timeout=TIMEOUT_OLLAMA)
    r.raise_for_status()
    t  = time.perf_counter() - t0
    d  = r.json()
    return {
        "resposta":        d.get("response", "").strip(),
        "tempo_ollama_s":  round(t, 3),
        "tokens_prompt":   d.get("prompt_eval_count", 0),
        "tokens_resposta": d.get("eval_count", 0),
        "tempo_carga_s":   round(d.get("load_duration", 0) / 1e9, 3),
        "tempo_leitura_s": round(d.get("prompt_eval_duration", 0) / 1e9, 3),
        "tempo_geracao_s": round(d.get("eval_duration", 0) / 1e9, 3),
    }


def metricas(resposta, ground_truth):
    m  = meteor_score([nltk.word_tokenize(ground_truth.lower())], nltk.word_tokenize(resposta.lower()))
    e  = emb_model.encode([resposta, ground_truth], normalize_embeddings=True, convert_to_numpy=True)
    return round(float(m), 4), round(float(e[0] @ e[1]), 4)


def rodar(pipeline, modelo, pid, pergunta, gt):
    """Executa um pipeline para uma pergunta e devolve a linha do CSV."""
    t_inicio = time.perf_counter()

    extra, t_ret = {}, 0.0
    if pipeline == "P1":
        prompt = prompt_base(pergunta)
    else:
        t0 = time.perf_counter()
        top, sims, extra = BUSCAS[pipeline](pergunta)
        t_ret = time.perf_counter() - t0
        trechos = [textos_corpus[i] for i in top]
        prompt  = prompt_contexto(pergunta, trechos)
        extra.update({
            "ids_trechos":    "|".join(ids_corpus[i] for i in top),
            "trechos_usados": " ||| ".join(trechos),
            "dist_media_rag": round(float(np.mean(1 - sims)), 4),   # distância de cosseno média
        })

    llm     = chamar_ollama(modelo, prompt)
    t_total = time.perf_counter() - t_inicio          # medido antes das métricas
    m, c    = metricas(llm["resposta"], gt)

    return {
        "pipeline": pipeline, "modelo": modelo, "pergunta_id": pid,
        "pergunta": pergunta, "ground_truth": gt, "meteor": m, "cosseno": c,
        "tokens_total": llm["tokens_prompt"] + llm["tokens_resposta"],
        "tempo_retrieval_s": round(t_ret, 4), "tempo_total_s": round(t_total, 3),
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        **llm, **extra,
    }


def salvar(pipeline, linha):
    arq  = ARQ_CSV[pipeline]
    novo = not arq.exists()
    with open(arq, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=COLUNAS[pipeline])
        if novo:
            w.writeheader()
        w.writerow({c: linha.get(c, "") for c in COLUNAS[pipeline]})


def registrar_erro(pipeline, modelo, pid, erro):
    novo = not ARQ_ERROS.exists()
    with open(ARQ_ERROS, "a", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        if novo:
            w.writerow(["timestamp", "pipeline", "modelo", "pergunta_id", "erro"])
        w.writerow([time.strftime("%Y-%m-%d %H:%M:%S"), pipeline, modelo, pid, str(erro)[:300]])


def ja_feitos():
    """Conjunto de (pipeline, modelo, pergunta_id) já salvos — para retomar."""
    feitos = set()
    for p, arq in ARQ_CSV.items():
        if arq.exists():
            d = pd.read_csv(arq, usecols=["modelo", "pergunta_id"], dtype=str)
            feitos.update((p, m, i) for m, i in zip(d["modelo"], d["pergunta_id"]))
    return feitos


def fmt_tempo(seg):
    h, resto = divmod(int(seg), 3600)
    return f"{h}h{resto // 60:02d}min"


def descarregar(modelo):
    """Tira o modelo da GPU. Encerra o processo do modelo e, com ele, o cache de prompts."""
    sessao.post(f"{OLLAMA_URL}/api/generate", json={"model": modelo, "keep_alive": 0},
                timeout=TIMEOUT_OLLAMA)


def aquecer(modelo):
    """Carrega o modelo com um texto qualquer, para o tempo de carga não entrar nas respostas."""
    chamar_ollama(modelo, "Hello")


def verificar_cache(modelo):
    """Lê A, lê A de novo (deve vir do cache), descarrega o modelo e lê A outra vez.
    Se a última leitura voltar a ser lenta, a descarga apaga o cache e a rodada pode seguir."""
    texto = " ".join(f"Sentence {i} of the cache check mentions protein P{i}." for i in range(80)) + "\nAnswer:"
    def leitura():
        d = sessao.post(f"{OLLAMA_URL}/api/generate", timeout=TIMEOUT_OLLAMA, json={
            "model": modelo, "prompt": texto, "stream": False, "keep_alive": "30m",
            "options": {**OPCOES_LLM, "num_predict": 1}}).json()
        return d.get("prompt_eval_duration", 0) / 1e9
    leitura()
    t_cache = leitura()
    descarregar(modelo)
    aquecer(modelo)
    t_depois = leitura()
    descarregar(modelo)
    ok = t_depois > 3 * t_cache
    log(f"  Teste de cache: repetido {t_cache*1000:.0f} ms | depois de descarregar {t_depois*1000:.0f} ms -> "
        f"{'OK, a descarga apaga o cache' if ok else 'FALHOU: o cache sobreviveu à descarga'}")
    return ok


# ─── 3. EXECUÇÃO ─────────────────────────────────────────────
feitos      = ja_feitos()
total       = len(MODELOS) * len(perguntas) * len(PIPELINES)
pendentes   = total - len(feitos)
log(f"\nTotal de respostas: {total:,}  |  já feitas: {len(feitos):,}  |  pendentes: {pendentes:,}")
if pendentes == 0:
    log("Nada a fazer: todas as respostas já estão salvas.")
    raise SystemExit

janela      = deque(maxlen=200)     # duração das últimas chamadas, para a estimativa
feitas_agora, erros = 0, 0
inicio      = time.perf_counter()

try:
    for i_modelo, modelo in enumerate(MODELOS):
        if all((p, modelo, pid) in feitos for pid, _, _ in perguntas for p in PIPELINES):
            log(f"\n[{modelo}] já concluído, pulando.")
            continue

        log(f"\n{'─'*70}\nMODELO: {modelo}  |  {time.strftime('%H:%M:%S')}\n{'─'*70}")
        aquecer(modelo)
        if not verificar_cache(modelo) and not args.ignorar_cache:
            log("  A descarga do modelo não apagou o cache. Interrompendo para não gerar tempos enviesados.")
            raise SystemExit

        for i_bloco, ini in enumerate(range(0, len(perguntas), BLOCO)):
            bloco = perguntas[ini:ini + BLOCO]
            giro  = i_bloco % len(PIPELINES)                        # gira a ordem dos pipelines
            ordem = PIPELINES[giro:] + PIPELINES[:giro]
            for pipeline in ordem:
                pendentes_bloco = [(pid, q, gt) for pid, q, gt in bloco if (pipeline, modelo, pid) not in feitos]
                if not pendentes_bloco:
                    continue
                aquecer(modelo)                     # carrega o modelo (cache vazio)
                for pid, pergunta, gt in pendentes_bloco:
                    t0 = time.perf_counter()
                    for tentativa in (1, 2):
                        try:
                            salvar(pipeline, rodar(pipeline, modelo, pid, pergunta, gt))
                            feitos.add((pipeline, modelo, pid))
                            feitas_agora += 1
                            break
                        except Exception as e:
                            if tentativa == 2:
                                erros += 1
                                registrar_erro(pipeline, modelo, pid, e)
                                log(f"  ERRO [{pipeline}][{modelo}] pergunta {pid}: {e}")
                            else:
                                log(f"  aviso [{pipeline}][{modelo}] pergunta {pid}: {e} (tentando de novo)")
                                time.sleep(5)
                    janela.append(time.perf_counter() - t0)
                descarregar(modelo)                 # apaga o cache antes do próximo pipeline

            media  = np.mean(janela) if janela else 0
            restam = total - len(feitos)
            ritmo  = (time.perf_counter() - inicio) / max(feitas_agora, 1)   # inclui as recargas
            log(f"  [{modelo}] perguntas {ini + len(bloco):,}/{len(perguntas):,} | "
                f"{media:.1f}s por resposta | concluído {len(feitos)/total*100:5.1f}% | "
                f"falta ~{fmt_tempo(ritmo * restam)} | erros: {erros} | {time.strftime('%H:%M:%S')}")

except KeyboardInterrupt:
    log("\nInterrompido pelo usuário. Rode o mesmo comando de novo para continuar de onde parou.")
    raise SystemExit

# ─── 4. RESUMO ───────────────────────────────────────────────
log(f"\n{'='*70}\nFIM {time.strftime('%Y-%m-%d %H:%M:%S')}  |  "
    f"{feitas_agora:,} respostas nesta execução em {fmt_tempo(time.perf_counter() - inicio)}  |  erros: {erros}")
for p, arq in ARQ_CSV.items():
    if arq.exists():
        d = pd.read_csv(arq)
        log(f"\n{p}: {len(d):,} linhas")
        log(d.groupby("modelo")[["meteor", "cosseno", "tempo_total_s", "tokens_resposta"]].mean().round(4).to_string())
if erros:
    log(f"\nHouve {erros} erros (ver {ARQ_ERROS}). Rode o comando de novo para tentar só os que faltaram.")