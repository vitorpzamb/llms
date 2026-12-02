"""
11_registro_final_maquina.py
Última coleta no PC principal, antes de ele ser formatado. Salva tudo o que depende
desta máquina, para que as análises depois só precisem dos arquivos.

1. Ambiente  : CPU, RAM, disco, sistema, GPU (nvidia-smi -q), pip freeze
2. Revisões  : commit exato no Hugging Face do MiniLM, do MedCPT e do dataset
3. Ollama    : versão, digests completos, /api/show de cada modelo (quantização,
               template, parâmetros) e memória de vídeo ocupada por cada um
4. Clusters  : tamanho de cada grupo, para todos os K testados
5. Busca     : tempo de cada etapa da busca, pergunta a pergunta
               (embedding, busca P2, reranqueamento P3, rota e busca P4)
6. Manifesto : SHA-256 de todos os arquivos de dados/ e resultados_v3/,
               para conferir a cópia no SSD

Saída: resultados_v3/ambiente/          (1, 2, 3)
       dados/clusters/tamanhos_clusters.csv  (4)
       resultados_v3/tempos_busca/      (5)
       manifesto_sha256.csv na raiz     (6)

Como rodar (na raiz do projeto, venv ativada, Ollama aberto, nada mais usando a GPU):
    python scripts/analise/11_registro_final_maquina.py
Para conferir a cópia no SSD depois do robocopy:
    python scripts/analise/11_registro_final_maquina.py --conferir E:\\bioasq
"""

import argparse
import hashlib
import json
import platform
import subprocess
import sys
import time
from pathlib import Path

import pandas as pd

RAIZ       = Path(__file__).resolve().parents[2]
MANIFESTO  = RAIZ / "manifesto_sha256.csv"
PASTAS_MAN = ["dados", "resultados_v3"]


def sha256(arq):
    h = hashlib.sha256()
    with open(arq, "rb") as f:
        for bloco in iter(lambda: f.read(1 << 20), b""):
            h.update(bloco)
    return h.hexdigest()


# ─── MODO CONFERÊNCIA (pode rodar em qualquer máquina) ───────
parser = argparse.ArgumentParser()
parser.add_argument("--conferir", default=None, help="pasta da cópia a conferir contra o manifesto")
parser.add_argument("--n-busca", type=int, default=None, help="limita o teste de busca a N perguntas")
args = parser.parse_args()

if args.conferir:
    destino = Path(args.conferir)
    man = pd.read_csv(MANIFESTO if MANIFESTO.exists() else destino / "manifesto_sha256.csv")
    faltam, diferentes = [], []
    for i, r in man.iterrows():
        arq = destino / r["arquivo"]
        if not arq.exists():
            faltam.append(r["arquivo"])
        elif sha256(arq) != r["sha256"]:
            diferentes.append(r["arquivo"])
        if (i + 1) % 200 == 0:
            print(f"  {i+1:,}/{len(man):,} arquivos conferidos")
    print(f"\n{len(man):,} arquivos no manifesto | faltando: {len(faltam)} | diferentes: {len(diferentes)}")
    for a in faltam[:20]:     print("  FALTA:", a)
    for a in diferentes[:20]: print("  DIFERENTE:", a)
    print("Cópia OK." if not faltam and not diferentes else "Cópia com problemas, copie de novo.")
    sys.exit()


# ─── COLETA ──────────────────────────────────────────────────
import numpy as np
import requests

AMB = RAIZ / "resultados_v3" / "ambiente"
AMB.mkdir(parents=True, exist_ok=True)
OLLAMA_URL = "http://127.0.0.1:11434"
MODELOS    = ["llama3", "mistral", "gemma:2b"]
inicio     = time.time()


def rodar_cmd(cmd):
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=120, shell=isinstance(cmd, str)).stdout
    except Exception as e:
        return f"(falhou: {e})"


# 1. AMBIENTE ─────────────────────────────────────────────────
print("[1/6] Ambiente...")
ps = lambda c: rodar_cmd(["powershell", "-NoProfile", "-Command", c])
partes = {
    "python":   sys.version,
    "sistema":  platform.platform(),
    "cpu":      ps("Get-CimInstance Win32_Processor | Format-List Name,NumberOfCores,NumberOfLogicalProcessors,MaxClockSpeed"),
    "ram":      ps("Get-CimInstance Win32_PhysicalMemory | Format-Table Manufacturer,PartNumber,Capacity,Speed -AutoSize"),
    "disco":    ps("Get-CimInstance Win32_DiskDrive | Format-Table Model,Size,InterfaceType -AutoSize"),
    "windows":  ps("Get-CimInstance Win32_OperatingSystem | Format-List Caption,Version,BuildNumber"),
    "gpu_resumo": rodar_cmd(["nvidia-smi"]),
}
(AMB / "ambiente.txt").write_text(
    "\n\n".join(f"===== {k} =====\n{v}" for k, v in partes.items()), encoding="utf-8")
(AMB / "nvidia_smi_q.txt").write_text(rodar_cmd(["nvidia-smi", "-q"]), encoding="utf-8")
(AMB / "pip_freeze.txt").write_text(rodar_cmd([sys.executable, "-m", "pip", "freeze"]), encoding="utf-8")

# 2. REVISÕES DO HUGGING FACE ─────────────────────────────────
print("[2/6] Revisões do Hugging Face...")
try:
    from huggingface_hub import scan_cache_dir
    linhas = []
    for repo in scan_cache_dir().repos:
        for rev in repo.revisions:
            linhas.append({"repo": repo.repo_id, "tipo": repo.repo_type,
                           "commit": rev.commit_hash, "refs": ",".join(rev.refs),
                           "tamanho_mb": round(rev.size_on_disk / 1e6, 1)})
    pd.DataFrame(linhas).to_csv(AMB / "revisoes_huggingface.csv", index=False)
    print(f"  {len(linhas)} revisões salvas")
except Exception as e:
    print(f"  falhou: {e}")

# 3. OLLAMA ───────────────────────────────────────────────────
print("[3/6] Ollama (versão, modelos, memória de vídeo)...")
s = requests.Session()
info = {"versao": s.get(f"{OLLAMA_URL}/api/version", timeout=10).json(),
        "tags": s.get(f"{OLLAMA_URL}/api/tags", timeout=10).json(), "modelos": {}}


def vram_usada_mb():
    out = rodar_cmd(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"])
    try:
        return int(out.strip().splitlines()[0])
    except Exception:
        return None


linhas_vram = []
for m in MODELOS:
    info["modelos"][m] = s.post(f"{OLLAMA_URL}/api/show", json={"model": m}, timeout=60).json()
    s.post(f"{OLLAMA_URL}/api/generate", json={"model": m, "keep_alive": 0}, timeout=60)
    time.sleep(3)
    antes = vram_usada_mb()
    s.post(f"{OLLAMA_URL}/api/generate",
           json={"model": m, "prompt": "Hi", "stream": False, "keep_alive": "5m",
                 "options": {"num_ctx": 4096, "num_predict": 1}}, timeout=300)
    carregado = next((x for x in s.get(f"{OLLAMA_URL}/api/ps", timeout=10).json().get("models", [])
                      if x["name"].startswith(m)), {})
    depois = vram_usada_mb()
    linhas_vram.append({"modelo": m,
                        "tamanho_carregado_gb": round(carregado.get("size", 0) / 1e9, 2),
                        "na_vram_gb": round(carregado.get("size_vram", 0) / 1e9, 2),
                        "vram_gpu_antes_mb": antes, "vram_gpu_depois_mb": depois})
    s.post(f"{OLLAMA_URL}/api/generate", json={"model": m, "keep_alive": 0}, timeout=60)
    print(f"  {m}: {linhas_vram[-1]['na_vram_gb']} GB na VRAM (de {linhas_vram[-1]['tamanho_carregado_gb']} GB)")
(AMB / "ollama_info.json").write_text(json.dumps(info, indent=2, ensure_ascii=False), encoding="utf-8")
pd.DataFrame(linhas_vram).to_csv(AMB / "ollama_vram.csv", index=False)

# 4. TAMANHO DOS CLUSTERS ─────────────────────────────────────
print("[4/6] Tamanho dos clusters...")
linhas = []
for pasta in sorted((RAIZ / "dados" / "clusters").glob("k*")):
    if not (pasta / "rotulos.csv").exists():
        continue
    cont = pd.read_csv(pasta / "rotulos.csv")["cluster"].value_counts().sort_index()
    for c, n in cont.items():
        linhas.append({"K": int(pasta.name[1:]), "cluster": int(c), "n_trechos": int(n),
                       "pct_corpus": round(100 * n / cont.sum(), 2)})
tam = pd.DataFrame(linhas).sort_values(["K", "cluster"])
tam.to_csv(RAIZ / "dados" / "clusters" / "tamanhos_clusters.csv", index=False)
print(tam.groupby("K")["n_trechos"].agg(["min", "median", "max", "std"]).round(0).to_string())

# 5. TEMPO DE CADA ETAPA DA BUSCA ─────────────────────────────
print("[5/6] Tempo de cada etapa da busca...")
import chromadb
from datasets import load_dataset
from sentence_transformers import SentenceTransformer, CrossEncoder

col = chromadb.PersistentClient(path=str(RAIZ / "dados" / "chroma_db")).get_collection("bioasq_corpus")
ids, textos, blocos = [], [], []
for off in range(0, col.count(), 5000):
    r = col.get(limit=5000, offset=off, include=["embeddings", "documents"])
    ids.extend(r["ids"]); textos.extend(r["documents"])
    blocos.append(np.asarray(r["embeddings"], dtype=np.float32))
X = np.vstack(blocos); X /= np.linalg.norm(X, axis=1, keepdims=True)
pos = {i: k for k, i in enumerate(ids)}

pk = RAIZ / "dados" / "clusters" / "k15"
centroides = np.load(pk / "centroides.npy").astype(np.float32)
rot = pd.read_csv(pk / "rotulos.csv", dtype={"id": str})
label = np.empty(len(ids), dtype=np.int32)
label[[pos[i] for i in rot["id"]]] = rot["cluster"].to_numpy()
idx_cl = {c: np.where(label == c)[0] for c in range(len(centroides))}
X_cl = {c: np.ascontiguousarray(X[i]) for c, i in idx_cl.items()}

qa = load_dataset("enelpol/rag-mini-bioasq", "question-answer-passages")
df = pd.concat([qa["train"].to_pandas(), qa["test"].to_pandas()], ignore_index=True)
if args.n_busca:
    df = df.head(args.n_busca)
emb = SentenceTransformer("all-MiniLM-L6-v2", device="cuda")
rr  = CrossEncoder("ncbi/MedCPT-Cross-Encoder", max_length=512, device="cuda")


def top_n(sims, n):
    cand = np.argpartition(-sims, n)[:n]
    return cand[np.argsort(-sims[cand])]


def medir(pergunta):
    t = time.perf_counter
    t0 = t(); q = emb.encode(pergunta, normalize_embeddings=True, convert_to_numpy=True).astype(np.float32)
    t1 = t(); sims = X @ q; top_n(sims, 3)
    t2 = t(); cand = top_n(sims, 20)
    np.asarray(rr.predict([(pergunta, textos[i]) for i in cand], batch_size=20, show_progress_bar=False))
    t3 = t(); esc = np.argsort(-(centroides @ q))[:3]
    t4 = t(); loc = np.concatenate([X_cl[c] @ q for c in esc]); top_n(loc, 3)
    t5 = t()
    return {"t_embedding_ms": (t1 - t0) * 1e3, "t_busca_p2_ms": (t2 - t1) * 1e3,
            "t_rerank_p3_ms": (t3 - t2) * 1e3, "t_rota_p4_ms": (t4 - t3) * 1e3,
            "t_busca_p4_ms": (t5 - t4) * 1e3, "n_comparados_p4": len(loc)}


for p in df["question"].astype(str).head(30):      # aquecimento
    medir(p)
linhas = []
for k, (pid, p) in enumerate(zip(df["id"].astype(str), df["question"].astype(str))):
    linhas.append({"pergunta_id": pid, **medir(p)})
    if (k + 1) % 500 == 0:
        print(f"  {k+1:,}/{len(df):,} perguntas | {time.time()-inicio:.0f}s")
tb = pd.DataFrame(linhas).round(4)
PB = RAIZ / "resultados_v3" / "tempos_busca"; PB.mkdir(exist_ok=True)
tb.to_csv(PB / "tempos_etapas_busca.csv", index=False)
resumo = tb.drop(columns="pergunta_id").describe(percentiles=[.5, .95]).T[["mean", "50%", "95%"]].round(3)
(PB / "resumo.txt").write_text(
    "Tempo por etapa da busca (ms), GPU para embedding e reranker, NumPy (CPU) para as buscas\n\n"
    + resumo.to_string(), encoding="utf-8")
print(resumo.to_string())

# 6. MANIFESTO ────────────────────────────────────────────────
print("[6/6] Manifesto SHA-256...")
linhas = []
for pasta in PASTAS_MAN:
    for arq in sorted((RAIZ / pasta).rglob("*")):
        if arq.is_file():
            linhas.append({"arquivo": str(arq.relative_to(RAIZ)), "bytes": arq.stat().st_size,
                           "sha256": sha256(arq)})
pd.DataFrame(linhas).to_csv(MANIFESTO, index=False)
print(f"  {len(linhas):,} arquivos, {sum(l['bytes'] for l in linhas)/1e9:.2f} GB")
print(f"\nConcluído em {(time.time()-inicio)/60:.1f} min.")