"""
08_conferencia_v3.py
Confere a integridade da rodada v3 e compara com a v2.

Para cada pipeline (P1-P4):
  - linhas por modelo, perguntas faltando, duplicadas, respostas vazias
  - respostas que bateram no teto de 512 tokens (cortadas)
  - maior prompt (precisa caber na janela de 4096 tokens)
Comparação v2 x v3 (mesma pergunta, mesmo modelo):
  - % de respostas idênticas
  - diferença média de METEOR e cosseno

Entrada : resultados_v3/ (e resultados_v2/, se existir)
Saída   : terminal e resultados_v3/conferencia.txt

Como rodar (na raiz do projeto, com a venv ativada):
    python scripts/analise/08_conferencia_v3.py
"""

from pathlib import Path
import pandas as pd

RAIZ      = Path(__file__).resolve().parents[2]
V3, V2    = RAIZ / "resultados_v3", RAIZ / "resultados_v2"
SAIDA     = V3 / "conferencia.txt"
PIPELINES = ["P1", "P2", "P3", "P4"]
MODELOS   = ["llama3", "mistral", "gemma:2b"]
N_PERG    = 4719
TETO_RESP = 512
JANELA    = 4096

linhas = []
def out(txt=""):
    print(txt)
    linhas.append(str(txt))

def ler(pasta, p):
    return pd.read_csv(pasta / f"resultados_{p}.csv", dtype={"pergunta_id": str}, keep_default_na=False)

# ─── 1. INTEGRIDADE DA V3 ────────────────────────────────────
out("=" * 78)
out("1. INTEGRIDADE DA V3")
out("=" * 78)
problemas = 0
v3 = {}
for p in PIPELINES:
    d = ler(V3, p)
    v3[p] = d
    out(f"\n{p}: {len(d):,} linhas")
    for m in MODELOS:
        s = d[d["modelo"] == m]
        dup     = s["pergunta_id"].duplicated().sum()
        falt    = N_PERG - s["pergunta_id"].nunique()
        vazias  = (s["resposta"].str.strip() == "").sum()
        cortad  = (pd.to_numeric(s["tokens_resposta"]) >= TETO_RESP).sum()
        prompt  = pd.to_numeric(s["tokens_prompt"]).max()
        flag = "" if (dup == 0 and falt == 0 and vazias == 0 and prompt < JANELA) else "   <-- verificar"
        problemas += bool(flag)
        out(f"  {m:<9} linhas {len(s):>5} | faltando {falt} | duplicadas {dup} | vazias {vazias} | "
            f"cortadas (>= {TETO_RESP}) {cortad} | maior prompt {prompt}{flag}")

erros = V3 / "erros.csv"
out(f"\nArquivo de erros: {'existe, verificar!' if erros.exists() else 'não existe (nenhum erro)'}")
out(f"Resultado: {'tudo certo' if problemas == 0 and not erros.exists() else 'há pontos para verificar'}")

# ─── 2. COMPARAÇÃO V2 x V3 ───────────────────────────────────
if V2.exists():
    out("\n" + "=" * 78)
    out("2. COMPARAÇÃO V2 x V3 (mesma pergunta, mesmo modelo)")
    out("=" * 78)
    tab = []
    for p in PIPELINES:
        m = ler(V2, p).merge(v3[p], on=["modelo", "pergunta_id"], suffixes=("_v2", "_v3"))
        m["identica"] = m["resposta_v2"] == m["resposta_v3"]
        for mod, s in m.groupby("modelo"):
            tab.append({
                "pipeline": p, "modelo": mod, "pares": len(s),
                "%_resposta_identica": round(100 * s["identica"].mean(), 1),
                "meteor_v2": round(pd.to_numeric(s["meteor_v2"]).mean(), 4),
                "meteor_v3": round(pd.to_numeric(s["meteor_v3"]).mean(), 4),
                "cosseno_v2": round(pd.to_numeric(s["cosseno_v2"]).mean(), 4),
                "cosseno_v3": round(pd.to_numeric(s["cosseno_v3"]).mean(), 4),
            })
    out(pd.DataFrame(tab).to_string(index=False))
    out("\nRespostas não idênticas vêm de pequenas diferenças numéricas de execução;")
    out("o que importa é as médias e o ordenamento dos pipelines se manterem.")

SAIDA.write_text("\n".join(linhas), encoding="utf-8")
print(f"\nSalvo em {SAIDA}")