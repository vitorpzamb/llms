"""
13_checar_janela.py
Confere se algum prompt + resposta passou da janela de 4.096 tokens.

Quando o prompt fica perto de 4.096 tokens, o Ollama pode ter cortado o começo do
prompt (onde está a instrução) ou "deslizado" a janela durante a geração.
Este script:
  1. conta, por pipeline e modelo, as respostas com prompt >= 3.800 tokens ou
     prompt + resposta > 4.096;
  2. refaz só essas respostas com janela de 8.192 tokens (resto igual: temperatura 0,
     até 512 tokens), descarregando o modelo antes de cada uma para o cache não
     esconder o tamanho real do prompt;
  3. compara: tamanho real do prompt, resposta idêntica ou não, METEOR antes e depois.

Saída: resultados_v3/checagem_janela.csv e o resumo no terminal.

Como rodar (na raiz do projeto, venv ativada, Ollama aberto):
    python scripts/analise/13_checar_janela.py
"""

from pathlib import Path

import nltk
import pandas as pd
import requests
from nltk.translate.meteor_score import meteor_score

RAIZ   = Path(__file__).resolve().parents[2]
V3     = RAIZ / "resultados_v3"
URL    = "http://127.0.0.1:11434"
JANELA = 4096
LIMITE_PROMPT = 3800
s = requests.Session()


def prompt_contexto(pergunta, trechos):
    ctx = "\n\n".join(f"[{i+1}] {t}" for i, t in enumerate(trechos))
    return (f"You are a biomedical expert. Use the following context passages to answer "
            f"the question accurately, in 1 to 3 sentences.\n\n"
            f"Context:\n{ctx}\n\nQuestion: {pergunta}\n\nAnswer:")


def meteor(ref, resp):
    return meteor_score([nltk.word_tokenize(str(ref).lower())], nltk.word_tokenize(str(resp).lower()))


sel = []
print("Respostas perto do limite da janela:")
for p in ["P2", "P3", "P4", "P5"]:
    d = pd.read_csv(V3 / f"resultados_{p}.csv", dtype={"pergunta_id": str})
    risco = (d["tokens_prompt"] >= LIMITE_PROMPT) | (d["tokens_prompt"] + d["tokens_resposta"] > JANELA)
    for m, g in d[risco].groupby("modelo"):
        print(f"  {p} {m:<9} {len(g)} respostas")
    sel.append(d[risco])
sel = pd.concat(sel, ignore_index=True)
print(f"Total: {len(sel)}")
if sel.empty:
    raise SystemExit("Nenhuma resposta perto do limite. Nada a refazer.")

linhas = []
for i, r in sel.iterrows():
    trechos = str(r["trechos_usados"]).split(" ||| ")
    prompt = prompt_contexto(r["pergunta"], trechos)
    s.post(f"{URL}/api/generate", json={"model": r["modelo"], "keep_alive": 0}, timeout=60)
    out = s.post(f"{URL}/api/generate", json={
        "model": r["modelo"], "prompt": prompt, "stream": False, "keep_alive": "5m",
        "options": {"temperature": 0, "num_predict": 512, "num_ctx": 8192}}, timeout=600).json()
    nova = out.get("response", "").strip()
    linhas.append({
        "pipeline": r["pipeline"], "modelo": r["modelo"], "pergunta_id": r["pergunta_id"],
        "tokens_prompt_rodada": r["tokens_prompt"], "tokens_resposta_rodada": r["tokens_resposta"],
        "tokens_prompt_real": out.get("prompt_eval_count"), "tokens_resposta_nova": out.get("eval_count"),
        "passou_4096": (out.get("prompt_eval_count", 0) + out.get("eval_count", 0)) > JANELA,
        "resposta_identica": nova == str(r["resposta"]).strip(),
        "meteor_rodada": r["meteor"], "meteor_nova": round(meteor(r["ground_truth"], nova), 4),
        "resposta_rodada": r["resposta"], "resposta_nova": nova,
    })
    print(f"  {i+1}/{len(sel)} {r['pipeline']} {r['modelo']} {r['pergunta_id']}: "
          f"prompt real {out.get('prompt_eval_count')} (rodada {r['tokens_prompt']}) | "
          f"idêntica: {linhas[-1]['resposta_identica']}")
for m in sel["modelo"].unique():
    s.post(f"{URL}/api/generate", json={"model": m, "keep_alive": 0}, timeout=60)

t = pd.DataFrame(linhas)
t.to_csv(V3 / "checagem_janela.csv", index=False)
print("\nResumo:")
print(t.groupby(["pipeline", "modelo"]).agg(
    n=("pergunta_id", "size"),
    prompt_real_max=("tokens_prompt_real", "max"),
    passou_4096=("passou_4096", "sum"),
    identicas=("resposta_identica", "sum"),
    meteor_rodada=("meteor_rodada", "mean"),
    meteor_nova=("meteor_nova", "mean")).round(4).to_string())
print(f"\nSalvo em {V3 / 'checagem_janela.csv'}")