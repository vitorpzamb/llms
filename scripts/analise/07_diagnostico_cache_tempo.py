"""
07_diagnostico_cache_tempo.py
Investiga por que o P4 tem tempo total menor que o P2.

Hipótese A: o P4 escolhe trechos mais curtos -> prompt menor -> leitura mais rápida (efeito real).
Hipótese B: cache de prompt do Ollama. O P4 roda logo depois do P3 e muitas vezes
            compartilha o início do prompt com ele; o Ollama reaproveita essa parte
            e conta/lê só o resto (efeito da ordem de execução, não do pipeline).

Teste limpo: quando P2 e P4 escolhem OS MESMOS 3 trechos, o prompt é idêntico.
Qualquer diferença de tokens_prompt ou tempo_leitura_s nesses casos só pode vir do cache.

Entrada : resultados_v2/resultados_P1..P4.csv
Saída   : impressa no terminal (e salva em resultados_v2/diagnostico_tempo.txt)

Como rodar (na raiz do projeto, com a venv ativada):
    python scripts/analise/07_diagnostico_cache_tempo.py                            # resultados_v2
    python scripts/analise/07_diagnostico_cache_tempo.py --pasta resultados_v3/teste  # outra pasta
"""

import argparse
from pathlib import Path
import pandas as pd

parser = argparse.ArgumentParser()
parser.add_argument("--pasta", default="resultados_v2",
                    help="pasta com os CSVs, relativa à raiz do projeto (ex.: resultados_v3/teste)")
args = parser.parse_args()

RAIZ  = Path(__file__).resolve().parents[2]
PASTA = RAIZ / args.pasta
SAIDA = PASTA / "diagnostico_tempo.txt"

COLS_TEMPO = ["tempo_retrieval_s", "tempo_carga_s", "tempo_leitura_s",
              "tempo_geracao_s", "tempo_ollama_s", "tempo_total_s"]
COLS_TOK   = ["tokens_prompt", "tokens_resposta"]

linhas_saida = []
def out(txt=""):
    print(txt)
    linhas_saida.append(str(txt))

d = {p: pd.read_csv(PASTA / f"resultados_{p}.csv", dtype={"pergunta_id": str})
     for p in ["P1", "P2", "P3", "P4"]}

# ─── 1. DECOMPOSIÇÃO DO TEMPO POR PIPELINE (medianas) ────────
out("=" * 78)
out("1. DECOMPOSIÇÃO DO TEMPO E TOKENS POR PIPELINE E MODELO (MEDIANAS)")
out("=" * 78)
for p, df in d.items():
    df["sobra_ollama_s"] = df["tempo_ollama_s"] - df[["tempo_carga_s", "tempo_leitura_s", "tempo_geracao_s"]].sum(axis=1)
    if "trechos_usados" in df:
        df["chars_trechos"] = df["trechos_usados"].fillna("").str.len()
tab = pd.concat({p: df.groupby("modelo")[COLS_TEMPO + ["sobra_ollama_s"] + COLS_TOK].median()
                 for p, df in d.items()}, names=["pipeline"]).round(4)
out(tab.to_string())
out("\nsobra_ollama_s = tempo da chamada que não é carga, leitura nem geração (rede/overhead)")

# ─── 2. TAMANHO DOS TRECHOS (P2, P3, P4) ─────────────────────
out("\n" + "=" * 78)
out("2. TAMANHO MÉDIO DO TEXTO DOS 3 TRECHOS (caracteres) — independe de cache")
out("=" * 78)
out(pd.DataFrame({p: d[p].groupby("modelo")["chars_trechos"].mean() for p in ["P2", "P3", "P4"]}).round(0).to_string())

# ─── 3. TESTE LIMPO: P2 vs P4 COM OS MESMOS TRECHOS ──────────
out("\n" + "=" * 78)
out("3. P2 vs P4 PAREADOS (mesma pergunta, mesmo modelo)")
out("=" * 78)
chave = ["modelo", "pergunta_id"]
m = d["P2"].merge(d["P4"], on=chave, suffixes=("_p2", "_p4"))
m["mesmos_trechos"] = m["ids_trechos_p2"] == m["ids_trechos_p4"]
out(f"Pares: {len(m):,}  |  mesmos 3 trechos (prompt idêntico): {m['mesmos_trechos'].mean()*100:.1f}%")

for grupo, sub in m.groupby("mesmos_trechos"):
    nome = "PROMPT IDÊNTICO (mesmos trechos)" if grupo else "TRECHOS DIFERENTES"
    out(f"\n--- {nome}: {len(sub):,} pares ---")
    res = {}
    for c in ["tokens_prompt", "tempo_leitura_s", "tempo_geracao_s", "tokens_resposta",
              "tempo_retrieval_s", "tempo_total_s", "chars_trechos"]:
        res[c] = {
            "mediana_P2": sub[f"{c}_p2"].median(),
            "mediana_P4": sub[f"{c}_p4"].median(),
            "media_dif_P4-P2": (sub[f"{c}_p4"] - sub[f"{c}_p2"]).mean(),
            "%_P4_menor": ((sub[f"{c}_p4"] < sub[f"{c}_p2"]).mean() * 100),
        }
    out(pd.DataFrame(res).T.round(4).to_string())

# ─── 4. O P4 COMPARTILHA O 1º TRECHO COM O P3 (que roda antes)? ─
out("\n" + "=" * 78)
out("4. COMPARTILHAMENTO DO 1º TRECHO COM O PIPELINE QUE RODA ANTES")
out("=" * 78)
def primeiro(s):
    return s.fillna("").str.split("|").str[0]
p3p4 = d["P3"].merge(d["P4"], on=chave, suffixes=("_p3", "_p4"))
p2p3 = d["P2"].merge(d["P3"], on=chave, suffixes=("_p2", "_p3"))
out(f"P4 começa com o mesmo trecho que o P3 (roda logo antes): {(primeiro(p3p4['ids_trechos_p3']) == primeiro(p3p4['ids_trechos_p4'])).mean()*100:.1f}%")
out(f"P3 começa com o mesmo trecho que o P2 (roda logo antes): {(primeiro(p2p3['ids_trechos_p2']) == primeiro(p2p3['ids_trechos_p3'])).mean()*100:.1f}%")
out("P2 roda depois do P1, que não tem trechos: compartilha só o início da instrução.")

# efeito do compartilhamento no P4: leitura com e sem 1º trecho igual ao do P3
p3p4["mesmo_1o"] = primeiro(p3p4["ids_trechos_p3"]) == primeiro(p3p4["ids_trechos_p4"])
out("\nP4 — mediana de tokens_prompt e tempo_leitura_s, conforme o 1º trecho é igual ao do P3:")
out(p3p4.groupby(["modelo", "mesmo_1o"])[["tokens_prompt_p4", "tempo_leitura_s_p4"]].median().round(4).to_string())

SAIDA.write_text("\n".join(linhas_saida), encoding="utf-8")
print(f"\nSalvo em {SAIDA}")