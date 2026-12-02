"""
06_teste_cache_ollama.py
Confirma, direto no Ollama, se ele reaproveita prompts já lidos (cache) e
quantos prompts diferentes ele consegue guardar ao mesmo tempo.

Envia prompts longos (~1.000 tokens) e mede o tempo de LEITURA de cada um
(prompt_eval_duration). Se um prompt repetido for lido muito mais rápido,
é cache. Leva menos de 1 minuto.

Como rodar (na raiz do projeto, com a venv ativada e o Ollama aberto):
    python scripts/analise/06_teste_cache_ollama.py
"""

import requests

URL    = "http://127.0.0.1:11434/api/generate"
MODELO = "gemma:2b"
OPCOES = {"temperature": 0, "num_predict": 1, "num_ctx": 4096}   # só lê, quase não gera


def prompt_longo(letra):
    frases = [f"Sentence {i} of document {letra} talks about protein {letra}{i} and gene {i}{letra}."
              for i in range(80)]
    return " ".join(frases) + "\n\nQuestion: summarize.\n\nAnswer:"


A, B, C, D = (prompt_longo(x) for x in "ABCD")


def ler(nome, prompt):
    d = requests.post(URL, json={"model": MODELO, "prompt": prompt, "stream": False,
                                 "options": OPCOES, "keep_alive": "10m"}, timeout=120).json()
    t = d.get("prompt_eval_duration", 0) / 1e9
    print(f"  {nome:<4} tokens={d.get('prompt_eval_count', 0):>5}   leitura={t*1000:8.1f} ms")


print("Aquecendo o modelo...")
ler("X", prompt_longo("X"))

print("\nTeste 1 — o mesmo prompt duas vezes seguidas:")
ler("A", A)
ler("A", A)

print("\nTeste 2 — um prompt diferente no meio (A, B, A):")
ler("A", A)
ler("B", B)
ler("A", A)

print("\nTeste 3 — três prompts diferentes no meio (A, B, C, D, A):")
ler("A", A)
for nome, p in [("B", B), ("C", C), ("D", D)]:
    ler(nome, p)
ler("A", A)

def descarregar():
    """Tira o modelo da GPU (encerra o processo que guarda o cache)."""
    requests.post(URL, json={"model": MODELO, "keep_alive": 0}, timeout=120)


print("\nTeste 4 — descarregando o modelo no meio (A, descarrega, A):")
ler("A", A)
descarregar()
print("  ... modelo descarregado ...")
ler("A", A)

for n in (8, 16):
    print(f"\nTeste 5 — {n} prompts diferentes no meio (A, {n} outros, A):")
    ler("A", A)
    for i in range(n):
        d = requests.post(URL, json={"model": MODELO, "prompt": prompt_longo(f"N{n}_{i}"),
                                     "stream": False, "options": OPCOES, "keep_alive": "10m"},
                          timeout=120)
    print(f"  ... {n} prompts diferentes enviados ...")
    ler("A", A)

print("\nComo ler:")
print("  Teste 1: se o 2º A for muito mais rápido, o Ollama faz cache do prompt.")
print("  Teste 2: se o último A for rápido, ele guarda mais de um prompt ao mesmo tempo")
print("           (é o que acontecia: o P4 reaproveitava o P2, que rodou dois passos antes).")
print("  Teste 3: se o último A ainda for rápido, ele guarda pelo menos 4 prompts.")
print("  Teste 4: se o 2º A for LENTO (~145 ms), descarregar o modelo limpa o cache.")
print("  Teste 5: se o último A ainda for rápido, ele guarda mais de 8 (ou 16) prompts.")