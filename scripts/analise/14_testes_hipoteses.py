"""
14_testes_hipoteses.py
Testes das hipóteses H1-H4, comparando os pipelines par a par (P1 a P4).

Para cada par, modelo e métrica (mesma pergunta respondida pelos dois pipelines):
  - teste de Wilcoxon pareado, bilateral; empates contam meio a meio (zero_method="zsplit")
  - p-valor ajustado por Holm (uma família para qualidade, outra para tempo)
  - tamanho de efeito: correlação rank-bisserial r (de -1 a 1), com empates meio a meio
  - intervalo de confiança de 95% do r e da diferença média, por bootstrap das perguntas
  - % de vitórias, empates e derrotas
  - r sem empates (só informativo): o mesmo r calculado só nas perguntas em que os
    dois pipelines tiveram notas diferentes ("quando diferem, qual ganha?")
Faixas de Cohen para |r|: < 0,1 desprezível | 0,1 pequeno | 0,3 médio | 0,5 grande.

Critérios:
  "A melhor que B" = r > 0 (direção do Wilcoxon) e p ajustado < 0,05
  (a diferença média é mostrada, mas não entra na decisão; a coluna sinais_concordam
   avisa se média e r apontarem para lados opostos)
  H1: P2, P3 e P4 > P1
  H2: P3 > P2
  H3: P4 > P1  e  P4 ≈ P2            (IC 95% do r de P4-P2 inteiro entre -0,1 e 0,1)
      + busca do P4 mais rápida que a do P2 (tempo_retrieval_s)
  H4: P3 > P4 na qualidade  e  tempo de recuperação do P3 > P4 (tempo_retrieval_s)
Complemento (fora do veredito): tempo total P3 - P4, para ver quanto o custo extra
da busca pesa no tempo de resposta.

Entrada: resultados_v3/resultados_P1..P4.csv
Saída  : resultados_v3/testes/testes_pares.csv, resultados_v3/testes/veredito_hipoteses.csv
         e resumo no terminal (cópia em resultados_v3/testes/resumo_testes.txt)

Como rodar (na raiz do projeto, venv com pandas, numpy e scipy):
    pip install scipy
    python scripts/analise/14_testes_hipoteses.py
"""

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata, wilcoxon

pd.set_option("display.width", 220)
pd.set_option("display.max_columns", 30)

RAIZ  = Path(__file__).resolve().parents[2]
V3    = RAIZ / "resultados_v3"
SAIDA = V3 / "testes"
SAIDA.mkdir(exist_ok=True)

MODELOS   = ["gemma:2b", "llama3", "mistral"]
B         = 2000           # reamostragens do bootstrap
SEMENTE   = 42
ALFA      = 0.05
LIM_EQUIV = 0.1            # |r| abaixo disso = efeito desprezível (Cohen)

PARES_QUALIDADE = [        # (A, B): testa A - B
    ("P2", "P1"), ("P3", "P1"), ("P4", "P1"),
    ("P3", "P2"), ("P4", "P2"), ("P3", "P4"),
]
METRICAS = ["meteor", "cosseno"]
PARES_TEMPO = [            # (A, B, coluna, família)
    ("P4", "P2", "tempo_retrieval_s", "tempo"),        # H3: busca do P4 mais rápida
    ("P3", "P4", "tempo_retrieval_s", "tempo"),        # H4: busca do P3 mais lenta
    ("P3", "P4", "tempo_total_s",     "complementar"), # só informativo, fora do veredito
]

linhas_txt = []
def out(t=""):
    print(t)
    linhas_txt.append(str(t))


# ─── FUNÇÕES ─────────────────────────────────────────────────
def rank_bisserial(d):
    """r = (soma dos postos positivos - negativos) / soma total; empates (d = 0) meio a meio."""
    postos = rankdata(np.abs(d))
    total = postos.sum()
    pos = postos[d > 0].sum() + 0.5 * postos[d == 0].sum()
    neg = postos[d < 0].sum() + 0.5 * postos[d == 0].sum()
    return (pos - neg) / total


def faixa(r):
    a = abs(r)
    return "desprezível" if a < 0.1 else "pequeno" if a < 0.3 else "médio" if a < 0.5 else "grande"


def holm(p):
    p = np.asarray(p, dtype=float)
    ordem = np.argsort(p)
    m = len(p)
    aj = np.empty(m)
    acumulado = 0.0
    for i, j in enumerate(ordem):
        acumulado = max(acumulado, (m - i) * p[j])
        aj[j] = min(1.0, acumulado)
    return aj


def testar(a, b, d, rng):
    """d = A - B, uma posição por pergunta."""
    n = len(d)
    p = wilcoxon(d, zero_method="zsplit", alternative="two-sided", method="approx").pvalue
    r = rank_bisserial(d)
    rs, ms = np.empty(B), np.empty(B)
    for k in range(B):
        idx = rng.integers(0, n, n)
        rs[k] = rank_bisserial(d[idx])
        ms[k] = d[idx].mean()
    return {
        "dif_media": d.mean(), "dif_media_ic_inf": np.percentile(ms, 2.5), "dif_media_ic_sup": np.percentile(ms, 97.5),
        "dif_mediana": np.median(d),
        "r": r, "r_ic_inf": np.percentile(rs, 2.5), "r_ic_sup": np.percentile(rs, 97.5), "efeito": faixa(r),
        "A_vence_%": 100 * (d > 0).mean(), "empate_%": 100 * (d == 0).mean(), "B_vence_%": 100 * (d < 0).mean(),
        "r_sem_empates": rank_bisserial(d[d != 0]) if (d != 0).any() else np.nan,
        "sinais_concordam": bool(np.sign(d.mean()) == np.sign(r)),
        "p": p, "n": n,
    }


# ─── DADOS ───────────────────────────────────────────────────
print("Carregando...")
cols = ["modelo", "pergunta_id", "meteor", "cosseno", "tempo_retrieval_s", "tempo_total_s"]
d = {p: pd.read_csv(V3 / f"resultados_{p}.csv", usecols=cols, dtype={"pergunta_id": str})
     for p in ["P1", "P2", "P3", "P4"]}

def diferencas(a, b, col, modelo):
    x = d[a][d[a]["modelo"] == modelo].set_index("pergunta_id")[col]
    y = d[b][d[b]["modelo"] == modelo].set_index("pergunta_id")[col]
    j = pd.concat([x, y], axis=1, keys=["a", "b"], join="inner")
    return (j["a"] - j["b"]).to_numpy(dtype=float)


# ─── TESTES ──────────────────────────────────────────────────
rng = np.random.default_rng(SEMENTE)
res = []
for met in METRICAS:
    for modelo in MODELOS:
        for a, b in PARES_QUALIDADE:
            print(f"  {met} | {modelo} | {a} - {b}")
            res.append({"familia": "qualidade", "variavel": met, "modelo": modelo, "par": f"{a} - {b}",
                        **testar(a, b, diferencas(a, b, met, modelo), rng)})
for a, b, col, fam in PARES_TEMPO:
    for modelo in MODELOS:
        print(f"  {col} | {modelo} | {a} - {b}")
        res.append({"familia": fam, "variavel": col, "modelo": modelo, "par": f"{a} - {b}",
                    **testar(a, b, diferencas(a, b, col, modelo), rng)})

t = pd.DataFrame(res)
t["p_holm"] = np.nan
for fam, g in t.groupby("familia"):
    t.loc[g.index, "p_holm"] = holm(g["p"])
t["significativo"] = t["p_holm"] < ALFA
t.to_csv(SAIDA / "testes_pares.csv", index=False)


# ─── RESUMO ──────────────────────────────────────────────────
mostrar = ["modelo", "par", "dif_media", "dif_media_ic_inf", "dif_media_ic_sup", "r", "r_ic_inf", "r_ic_sup",
           "efeito", "A_vence_%", "empate_%", "B_vence_%", "r_sem_empates", "sinais_concordam", "p_holm"]
fmt = lambda df: df[mostrar].to_string(index=False, float_format=lambda v: f"{v:.4f}")
for met in METRICAS:
    out("\n" + "=" * 110)
    out(f"QUALIDADE: {met.upper()}  (diferença = A - B; r > 0 favorece A)")
    out("=" * 110)
    out(fmt(t[(t["familia"] == "qualidade") & (t["variavel"] == met)]))
out("\n" + "=" * 110)
out("TEMPO (segundos; diferença = A - B; r > 0 = A mais lento)")
out("=" * 110)
out("\ntempo_retrieval_s (H3: P4 - P2 | H4: P3 - P4):")
out(fmt(t[t["familia"] == "tempo"]))
out("\nCOMPLEMENTO, fora do veredito: tempo_total_s (busca + leitura + geração), P3 - P4")
c = t[t["familia"] == "complementar"].copy()
out(fmt(c))
tot = {m: d["P3"][d["P3"]["modelo"] == m]["tempo_total_s"].mean() for m in MODELOS}
out("Diferença média como % do tempo total médio do P3: " +
    ", ".join(f"{r['modelo']} {100 * r['dif_media'] / tot[r['modelo']]:.1f}%" for _, r in c.iterrows()))


# ─── VEREDITO ────────────────────────────────────────────────
def linha(var, modelo, par):
    return t[(t["variavel"] == var) & (t["modelo"] == modelo) & (t["par"] == par)].iloc[0]

def melhor(var, modelo, par):
    l = linha(var, modelo, par)
    return bool(l["significativo"] and l["r"] > 0)

def equivalente(var, modelo, par):
    l = linha(var, modelo, par)
    return bool(l["r_ic_inf"] > -LIM_EQUIV and l["r_ic_sup"] < LIM_EQUIV)

def mais_rapido(col, modelo, par):          # A - B: r < 0 e significativo
    l = linha(col, modelo, par)
    return bool(l["significativo"] and l["r"] < 0)

def mais_lento(col, modelo, par):           # A - B: r > 0 e significativo
    l = linha(col, modelo, par)
    return bool(l["significativo"] and l["r"] > 0)

ver = []
for met in METRICAS:
    for modelo in MODELOS:
        h1 = {p: melhor(met, modelo, f"{p} - P1") for p in ["P2", "P3", "P4"]}
        ver.append({"metrica": met, "modelo": modelo,
                    "H1_P2>P1": h1["P2"], "H1_P3>P1": h1["P3"], "H1_P4>P1": h1["P4"],
                    "H1": all(h1.values()),
                    "H2_P3>P2": melhor(met, modelo, "P3 - P2"),
                    "H3_P4>P1": h1["P4"],
                    "H3_P4≈P2": equivalente(met, modelo, "P4 - P2"),
                    "H3_busca_P4<P2": mais_rapido("tempo_retrieval_s", modelo, "P4 - P2"),
                    "H3": h1["P4"] and equivalente(met, modelo, "P4 - P2")
                          and mais_rapido("tempo_retrieval_s", modelo, "P4 - P2"),
                    "H4_P3>P4": melhor(met, modelo, "P3 - P4"),
                    "H4_busca_P3>P4": mais_lento("tempo_retrieval_s", modelo, "P3 - P4"),
                    "H4": melhor(met, modelo, "P3 - P4") and mais_lento("tempo_retrieval_s", modelo, "P3 - P4")})
v = pd.DataFrame(ver)
v.to_csv(SAIDA / "veredito_hipoteses.csv", index=False)
out("\n" + "=" * 110)
out("VEREDITO (True = condição atendida)")
out(f"Critérios: 'melhor' = r > 0 e p Holm < {ALFA}; '≈' = IC 95% do r inteiro dentro de ±{LIM_EQUIV}")
discord = t[~t["sinais_concordam"] & t["significativo"]]
out(f"Testes significativos em que média e r apontam para lados opostos: {len(discord)}")
if len(discord):
    out(discord[["variavel", "modelo", "par", "dif_media", "r", "p_holm"]].to_string(index=False))
out("=" * 110)
out(v.to_string(index=False))

(SAIDA / "resumo_testes.txt").write_text("\n".join(linhas_txt), encoding="utf-8")
print(f"\nArquivos em {SAIDA}")