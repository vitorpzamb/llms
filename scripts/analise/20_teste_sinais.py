"""
20_teste_sinais.py
Teste dos sinais como complemento ao Wilcoxon e ao teste t.

O teste dos sinais responde: entre as perguntas em que os dois pipelines têm notas
diferentes, um deles vence com mais frequência que o outro? Não usa o tamanho das
diferenças e não exige simetria.

Para cada par, modelo e métrica (as 36 comparações de qualidade):
  - vitórias de A, vitórias de B e empates
  - proporção de vitórias de A entre os não empates, com IC 95% (Wilson)
  - teste binomial bilateral (H0: proporção = 0,5), p ajustado por Holm
  - comparação das conclusões com o Wilcoxon (script 14) e o teste t (script 19)
  - veredito das hipóteses usando o teste dos sinais nas comparações de superioridade

Entrada: resultados_v3/resultados_P1..P4.csv
         resultados_v3/testes/testes_pares.csv e veredito_hipoteses.csv (script 14)
         resultados_v3/sensibilidade/4_5_t_e_empates.csv (script 19, opcional)
Saída  : resultados_v3/sensibilidade/11_teste_sinais.csv, 11_veredito_sinais.csv
         e resumo no terminal (cópia em resultados_v3/sensibilidade/resumo_teste_sinais.txt)

Como rodar (na raiz do projeto, venv com pandas, numpy e scipy):
    python scripts/analise/20_teste_sinais.py
"""

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binomtest

pd.set_option("display.width", 220)
pd.set_option("display.max_columns", 30)

RAIZ = Path(__file__).resolve().parents[2]
V3   = RAIZ / "resultados_v3"
SAI  = V3 / "sensibilidade"
SAI.mkdir(exist_ok=True)

MODELOS  = ["gemma:2b", "llama3", "mistral"]
PARES    = [("P2", "P1"), ("P3", "P1"), ("P4", "P1"), ("P3", "P2"), ("P4", "P2"), ("P3", "P4")]
METRICAS = ["meteor", "cosseno"]
ALFA     = 0.05

linhas_txt = []
def out(t=""):
    print(t); linhas_txt.append(str(t))
def secao(t):
    out("\n" + "=" * 100); out(t); out("=" * 100)

def holm(p):
    p = np.asarray(p, dtype=float)
    ordem, m, aj, acc = np.argsort(p), len(p), np.empty(len(p)), 0.0
    for i, j in enumerate(ordem):
        acc = max(acc, (m - i) * p[j]); aj[j] = min(1.0, acc)
    return aj


# ─── DADOS ───────────────────────────────────────────────────
d = {p: pd.read_csv(V3 / f"resultados_{p}.csv", usecols=["modelo", "pergunta_id", "meteor", "cosseno"],
                    dtype={"pergunta_id": str}) for p in ["P1", "P2", "P3", "P4"]}

def diferencas(a, b, met, modelo):
    x = d[a][d[a]["modelo"] == modelo].set_index("pergunta_id")[met]
    y = d[b][d[b]["modelo"] == modelo].set_index("pergunta_id")[met]
    j = pd.concat([x, y], axis=1, keys=["a", "b"], join="inner")
    return (j["a"] - j["b"]).to_numpy(dtype=float)


# ─── TESTE DOS SINAIS ────────────────────────────────────────
tab = []
for met in METRICAS:
    for m in MODELOS:
        for a, b in PARES:
            dif = diferencas(a, b, met, m)
            va, vb, emp = int((dif > 0).sum()), int((dif < 0).sum()), int((dif == 0).sum())
            res = binomtest(va, va + vb, 0.5, alternative="two-sided")
            ic = res.proportion_ci(confidence_level=0.95, method="wilson")
            tab.append({"metrica": met, "modelo": m, "par": f"{a} - {b}",
                        "vitorias_A": va, "vitorias_B": vb, "empates": emp,
                        "A_vence_%_nao_empates": 100 * va / (va + vb),
                        "ic_inf_%": 100 * ic.low, "ic_sup_%": 100 * ic.high, "p_sinais": res.pvalue})
s = pd.DataFrame(tab)
s["p_sinais_holm"] = holm(s["p_sinais"])
s["sup_sinais"] = (s["p_sinais_holm"] < ALFA) & (s["vitorias_A"] > s["vitorias_B"])
s["inf_sinais"] = (s["p_sinais_holm"] < ALFA) & (s["vitorias_A"] < s["vitorias_B"])

# comparação com Wilcoxon (script 14) e teste t (script 19)
w = pd.read_csv(V3 / "testes" / "testes_pares.csv")
w = w[w["familia"] == "qualidade"].rename(columns={"variavel": "metrica"})
w["sup_wilcoxon"] = (w["p_holm"] < ALFA) & (w["r"] > 0)
s = s.merge(w[["metrica", "modelo", "par", "r", "p_holm", "sup_wilcoxon"]], on=["metrica", "modelo", "par"], how="left")
arq_t = SAI / "4_5_t_e_empates.csv"
if arq_t.exists():
    t = pd.read_csv(arq_t)[["metrica", "modelo", "par", "dif_media", "p_t_holm", "sup_t"]]
    s = s.merge(t, on=["metrica", "modelo", "par"], how="left")
s.to_csv(SAI / "11_teste_sinais.csv", index=False)

secao("TESTE DOS SINAIS (entre as perguntas sem empate)")
out(s[["metrica", "modelo", "par", "vitorias_A", "vitorias_B", "empates", "A_vence_%_nao_empates",
       "ic_inf_%", "ic_sup_%", "p_sinais_holm"]].round(4).to_string(index=False))

secao("CONCLUSÃO 'A > B' POR TESTE")
cols = ["metrica", "modelo", "par", "sup_sinais", "sup_wilcoxon"] + (["sup_t"] if "sup_t" in s else [])
out(s[cols].to_string(index=False))
dif_w = s[s["sup_sinais"] != s["sup_wilcoxon"]]
out(f"\nComparações em que sinais e Wilcoxon discordam: {len(dif_w)}")
if len(dif_w):
    out(dif_w[["metrica", "modelo", "par", "A_vence_%_nao_empates", "p_sinais_holm", "r", "p_holm"]].round(4).to_string(index=False))
if "sup_t" in s:
    dif_t = s[s["sup_sinais"] != s["sup_t"]]
    out(f"Comparações em que sinais e teste t discordam: {len(dif_t)}")
    if len(dif_t):
        out(dif_t[["metrica", "modelo", "par", "A_vence_%_nao_empates", "p_sinais_holm", "dif_media", "p_t_holm"]].round(4).to_string(index=False))


# ─── VEREDITO COM O TESTE DOS SINAIS ─────────────────────────
ver = pd.read_csv(V3 / "testes" / "veredito_hipoteses.csv")   # mantém equivalência e tempo do script 14
def sup(met, m, par):
    return bool(s[(s["metrica"] == met) & (s["modelo"] == m) & (s["par"] == par)]["sup_sinais"].iloc[0])
linhas = []
for _, v in ver.iterrows():
    met, m = v["metrica"], v["modelo"]
    h1 = [sup(met, m, f"{p} - P1") for p in ["P2", "P3", "P4"]]
    linhas.append({"metrica": met, "modelo": m,
                   "H1_P2>P1": h1[0], "H1_P3>P1": h1[1], "H1_P4>P1": h1[2], "H1": all(h1),
                   "H2": sup(met, m, "P3 - P2"),
                   "H3": h1[2] and bool(v["H3_P4≈P2"]) and bool(v["H3_busca_P4<P2"]),
                   "H4": sup(met, m, "P3 - P4") and bool(v["H4_busca_P3>P4"])})
vs = pd.DataFrame(linhas)
vs.to_csv(SAI / "11_veredito_sinais.csv", index=False)

secao("VEREDITO DAS HIPÓTESES: teste dos sinais nas superioridades (equivalência e tempo como no script 14)")
out(vs.to_string(index=False))
out("\nCasos sustentados (de 6):")
resumo = pd.DataFrame({
    "Wilcoxon (original)": [int(ver[h].sum()) for h in ["H1", "H2_P3>P2", "H3", "H4"]],   # nomes do script 14
    "Teste dos sinais":    [int(vs[h].sum()) for h in ["H1", "H2", "H3", "H4"]],
}, index=["H1", "H2", "H3", "H4"])
out(resumo.to_string())

(SAI / "resumo_teste_sinais.txt").write_text("\n".join(linhas_txt), encoding="utf-8")
print(f"\nArquivos em {SAI}")