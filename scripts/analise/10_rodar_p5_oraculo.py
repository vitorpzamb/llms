"""
10_rodar_p5_oraculo.py
Roda o pipeline oráculo (P5) com os 3 LLMs sobre as 4.719 perguntas.

  P5  não faz busca: recebe direto os trechos corretos do gabarito, escolhidos
      pelo 09_oraculo_e_teto.py (os 3 mais parecidos com a pergunta).
      É uma condição de REFERÊNCIA (teto de qualidade com busca perfeita),
      não um sistema concorrente.

Protocolo idêntico ao da v3 (04_rodar_pipelines.py): mesmo prompt dos pipelines com
RAG, mesmas opções do LLM, blocos de 100 perguntas com o modelo descarregado ao fim
de cada bloco (cache limpo), e a mesma verificação de cache antes de começar.

Entrada : dados/chroma_db/ (textos), resultados_v3/oraculo/trechos_oraculo.csv
Saída   : resultados_v3/resultados_P5.csv, log_rodada_p5.txt, erros_p5.csv, config_rodada_p5.json

Como rodar (na raiz do projeto, com a venv ativada e o Ollama aberto):
    python scripts/analise/10_rodar_p5_oraculo.py              # rodada completa
    python scripts/analise/10_rodar_p5_oraculo.py --teste 10   # teste (salva em resultados_v3/teste_p5/)

Se for interrompida, é só rodar o mesmo comando de novo: continua de onde parou.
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
from sentence_transformers import SentenceTransformer

# ─── CONFIGURAÇÃO (igual à v3) ───────────────────────────────
RAIZ           = Path(__file__).resolve().parents[2]
PASTA_CHROMA   = RAIZ / "dados" / "chroma_db"
ARQ_ORACULO    = RAIZ / "resultados_v3" / "oraculo" / "trechos_oraculo.csv"
COLECAO        = "bioasq_corpus"
MODELOS        = ["llama3", "mistral", "gemma:2b"]
OLLAMA_URL     = "http://127.0.0.1:11434"
OPCOES_LLM     = {"temperature": 0, "num_predict": 512, "num_ctx": 4096}
TIMEOUT_OLLAMA = 300
MODELO_EMB     = "all-MiniLM-L6-v2"
DEVICE         = "cuda"
BLOCO          = 100

parser = argparse.ArgumentParser()
parser.add_argument("--teste", type=int, default=None)
parser.add_argument("--ignorar-cache", action="store_true")
args = parser.parse_args()

PASTA_SAIDA = RAIZ / "resultados_v3" / ("teste_p5" if args.teste else "")
PASTA_SAIDA.mkdir(parents=True, exist_ok=True)
ARQ_CSV   = PASTA_SAIDA / "resultados_P5.csv"
ARQ_LOG   = PASTA_SAIDA / "log_rodada_p5.txt"
ARQ_ERROS = PASTA_SAIDA / "erros_p5.csv"
COLUNAS   = ["pipeline", "modelo", "pergunta_id", "pergunta", "ground_truth", "resposta",
             "meteor", "cosseno", "tokens_prompt", "tokens_resposta", "tokens_total",
             "tempo_retrieval_s", "tempo_ollama_s", "tempo_carga_s", "tempo_leitura_s",
             "tempo_geracao_s", "tempo_total_s", "timestamp",
             "ids_trechos", "trechos_usados", "dist_media_rag", "n_trechos_corretos"]

sessao = requests.Session()


def log(msg):
    print(msg, flush=True)
    with open(ARQ_LOG, "a", encoding="utf-8") as f:
        f.write(msg + "\n")


# ─── RECURSOS ────────────────────────────────────────────────
log("=" * 70)
log(f"INÍCIO P5 {time.strftime('%Y-%m-%d %H:%M:%S')}  |  modo: {'TESTE ' + str(args.teste) if args.teste else 'COMPLETO'}")
log("=" * 70)
for pacote in ["wordnet", "omw-1.4", "punkt", "punkt_tab"]:
    nltk.download(pacote, quiet=True)

if not ARQ_ORACULO.exists():
    raise SystemExit(f"Arquivo {ARQ_ORACULO} não encontrado. Rode antes: python scripts/analise/09_oraculo_e_teto.py")

try:
    versao_ollama = sessao.get(f"{OLLAMA_URL}/api/version", timeout=10).json().get("version")
    tags = sessao.get(f"{OLLAMA_URL}/api/tags", timeout=10).json().get("models", [])
    digests = {m["name"]: m.get("digest", "")[:12] for m in tags}
except Exception as e:
    raise SystemExit(f"Não consegui falar com o Ollama em {OLLAMA_URL}. Ele está aberto? ({e})")

log("[1/3] Textos do corpus (ChromaDB)...")
colecao = chromadb.PersistentClient(path=str(PASTA_CHROMA)).get_collection(COLECAO)
texto_por_id = {}
for offset in range(0, colecao.count(), 5000):
    r = colecao.get(limit=5000, offset=offset, include=["documents"])
    texto_por_id.update(zip(r["ids"], r["documents"]))

log("[2/3] Perguntas e trechos do oráculo...")
qa = load_dataset("enelpol/rag-mini-bioasq", "question-answer-passages")
df_qa = pd.concat([qa["train"].to_pandas(), qa["test"].to_pandas()], ignore_index=True)
if args.teste:
    df_qa = df_qa.head(args.teste)
perguntas = list(zip(df_qa["id"].astype(str), df_qa["question"].astype(str), df_qa["answer"].astype(str)))
oraculo = pd.read_csv(ARQ_ORACULO, dtype={"pergunta_id": str, "ids_trechos": str}, keep_default_na=False)
oraculo = oraculo.set_index("pergunta_id")
log(f"  {len(perguntas):,} perguntas")

log(f"[3/3] Modelo de embedding (device={DEVICE})...")
emb_model = SentenceTransformer(MODELO_EMB, device=DEVICE)

(PASTA_SAIDA / "config_rodada_p5.json").write_text(json.dumps({
    "inicio": time.strftime("%Y-%m-%d %H:%M:%S"), "pipeline": "P5 (oráculo)",
    "modelos": MODELOS, "digests_ollama": digests, "versao_ollama": versao_ollama,
    "opcoes_llm": OPCOES_LLM, "bloco": BLOCO,
    "controle_cache": "modelo descarregado ao fim de cada bloco",
    "trechos": "até 3 trechos corretos do gabarito, os mais parecidos com a pergunta",
}, indent=2, ensure_ascii=False), encoding="utf-8")


# ─── FUNÇÕES (iguais às do 04) ───────────────────────────────
def prompt_base(pergunta):
    return (f"You are a biomedical expert. Answer the following question accurately "
            f"based on your knowledge, in 1 to 3 sentences.\n\n"
            f"Question: {pergunta}\n\nAnswer:")


def prompt_contexto(pergunta, trechos):
    ctx = "\n\n".join(f"[{i+1}] {t}" for i, t in enumerate(trechos))
    return (f"You are a biomedical expert. Use the following context passages to answer "
            f"the question accurately, in 1 to 3 sentences.\n\n"
            f"Context:\n{ctx}\n\nQuestion: {pergunta}\n\nAnswer:")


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
    m = meteor_score([nltk.word_tokenize(ground_truth.lower())], nltk.word_tokenize(resposta.lower()))
    e = emb_model.encode([resposta, ground_truth], normalize_embeddings=True, convert_to_numpy=True)
    return round(float(m), 4), round(float(e[0] @ e[1]), 4)


def rodar(modelo, pid, pergunta, gt):
    t_inicio = time.perf_counter()
    t0 = time.perf_counter()
    info    = oraculo.loc[pid]
    ids_tr  = [i for i in info["ids_trechos"].split("|") if i]
    trechos = [texto_por_id[i] for i in ids_tr]
    t_ret   = time.perf_counter() - t0
    prompt  = prompt_contexto(pergunta, trechos) if trechos else prompt_base(pergunta)

    llm     = chamar_ollama(modelo, prompt)
    t_total = time.perf_counter() - t_inicio
    m, c    = metricas(llm["resposta"], gt)
    return {
        "pipeline": "P5", "modelo": modelo, "pergunta_id": pid,
        "pergunta": pergunta, "ground_truth": gt, "meteor": m, "cosseno": c,
        "tokens_total": llm["tokens_prompt"] + llm["tokens_resposta"],
        "tempo_retrieval_s": round(t_ret, 4), "tempo_total_s": round(t_total, 3),
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "ids_trechos": "|".join(ids_tr), "trechos_usados": " ||| ".join(trechos),
        "dist_media_rag": info["dist_media_rag"], "n_trechos_corretos": info["n_trechos_corretos"],
        **llm,
    }


def salvar(linha):
    novo = not ARQ_CSV.exists()
    with open(ARQ_CSV, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=COLUNAS)
        if novo:
            w.writeheader()
        w.writerow({c: linha.get(c, "") for c in COLUNAS})


def registrar_erro(modelo, pid, erro):
    novo = not ARQ_ERROS.exists()
    with open(ARQ_ERROS, "a", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        if novo:
            w.writerow(["timestamp", "pipeline", "modelo", "pergunta_id", "erro"])
        w.writerow([time.strftime("%Y-%m-%d %H:%M:%S"), "P5", modelo, pid, str(erro)[:300]])


def ja_feitos():
    if not ARQ_CSV.exists():
        return set()
    d = pd.read_csv(ARQ_CSV, usecols=["modelo", "pergunta_id"], dtype=str)
    return set(zip(d["modelo"], d["pergunta_id"]))


def fmt_tempo(seg):
    h, resto = divmod(int(seg), 3600)
    return f"{h}h{resto // 60:02d}min"


def descarregar(modelo):
    sessao.post(f"{OLLAMA_URL}/api/generate", json={"model": modelo, "keep_alive": 0}, timeout=TIMEOUT_OLLAMA)


def aquecer(modelo):
    chamar_ollama(modelo, "Hello")


def verificar_cache(modelo):
    texto = " ".join(f"Sentence {i} of the cache check mentions protein P{i}." for i in range(80)) + "\nAnswer:"
    def leitura():
        d = sessao.post(f"{OLLAMA_URL}/api/generate", timeout=TIMEOUT_OLLAMA, json={
            "model": modelo, "prompt": texto, "stream": False, "keep_alive": "30m",
            "options": {**OPCOES_LLM, "num_predict": 1}}).json()
        return d.get("prompt_eval_duration", 0) / 1e9
    leitura()
    t_cache = leitura()
    descarregar(modelo); aquecer(modelo)
    t_depois = leitura()
    descarregar(modelo)
    ok = t_depois > 3 * t_cache
    log(f"  Teste de cache: repetido {t_cache*1000:.0f} ms | depois de descarregar {t_depois*1000:.0f} ms -> "
        f"{'OK, a descarga apaga o cache' if ok else 'FALHOU: o cache sobreviveu à descarga'}")
    return ok


# ─── EXECUÇÃO ────────────────────────────────────────────────
feitos  = ja_feitos()
total   = len(MODELOS) * len(perguntas)
log(f"\nTotal de respostas P5: {total:,}  |  já feitas: {len(feitos):,}  |  pendentes: {total - len(feitos):,}")
if len(feitos) >= total:
    log("Nada a fazer: todas as respostas já estão salvas.")
    raise SystemExit

janela, feitas_agora, erros = deque(maxlen=200), 0, 0
inicio = time.perf_counter()
try:
    for modelo in MODELOS:
        if all((modelo, pid) in feitos for pid, _, _ in perguntas):
            log(f"\n[{modelo}] já concluído, pulando.")
            continue
        log(f"\n{'─'*70}\nMODELO: {modelo}  |  {time.strftime('%H:%M:%S')}\n{'─'*70}")
        aquecer(modelo)
        if not verificar_cache(modelo) and not args.ignorar_cache:
            log("  A descarga do modelo não apagou o cache. Interrompendo.")
            raise SystemExit

        for ini in range(0, len(perguntas), BLOCO):
            pend = [(pid, q, gt) for pid, q, gt in perguntas[ini:ini + BLOCO] if (modelo, pid) not in feitos]
            if not pend:
                continue
            aquecer(modelo)
            for pid, pergunta, gt in pend:
                t0 = time.perf_counter()
                for tentativa in (1, 2):
                    try:
                        salvar(rodar(modelo, pid, pergunta, gt))
                        feitos.add((modelo, pid)); feitas_agora += 1
                        break
                    except Exception as e:
                        if tentativa == 2:
                            erros += 1; registrar_erro(modelo, pid, e)
                            log(f"  ERRO [P5][{modelo}] pergunta {pid}: {e}")
                        else:
                            log(f"  aviso [P5][{modelo}] pergunta {pid}: {e} (tentando de novo)")
                            time.sleep(5)
                janela.append(time.perf_counter() - t0)
            descarregar(modelo)

            ritmo = (time.perf_counter() - inicio) / max(feitas_agora, 1)
            log(f"  [{modelo}] perguntas {min(ini + BLOCO, len(perguntas)):,}/{len(perguntas):,} | "
                f"{np.mean(janela):.1f}s por resposta | concluído {len(feitos)/total*100:5.1f}% | "
                f"falta ~{fmt_tempo(ritmo * (total - len(feitos)))} | erros: {erros} | {time.strftime('%H:%M:%S')}")
except KeyboardInterrupt:
    log("\nInterrompido. Rode o mesmo comando de novo para continuar de onde parou.")
    raise SystemExit

log(f"\n{'='*70}\nFIM P5 {time.strftime('%Y-%m-%d %H:%M:%S')}  |  "
    f"{feitas_agora:,} respostas em {fmt_tempo(time.perf_counter() - inicio)}  |  erros: {erros}")
d = pd.read_csv(ARQ_CSV)
log(f"\nP5: {len(d):,} linhas")
log(d.groupby("modelo")[["meteor", "cosseno", "tempo_total_s", "tokens_resposta"]].mean().round(4).to_string())