# Avaliação de Configurações de *Pipeline* RAG em Domínio Biomédico

**Qualidade de Resposta e Eficiência Computacional em Modelos de Linguagem *Open Source***

Trabalho de Conclusão de Curso — Bacharelado em Estatística e Ciência de Dados, Universidade Federal do Paraná (UFPR), 2026.

- **Autor:** Vitor Prado Zambaldi
- **Orientadora:** Prof.ª Deisy Morselli Gysi
- **Banca:** Prof. Wagner Hugo Bonat
- **Texto completo:** [`docs/tcc.pdf`](docs/tcc.pdf) · **Apresentação:** [`docs/apresentacao.pdf`](docs/apresentacao.pdf)

Este repositório contém todo o código, os resultados agregados e o registro do ambiente
usados no TCC. Os resultados brutos (uma linha por pergunta × modelo × *pipeline*) estão
na [*Release* v1.0](https://github.com/vitorpzamb/llms/releases).

---

## Sumário

1. [Resumo do estudo](#1-resumo-do-estudo)
2. [Principais resultados](#2-principais-resultados)
3. [Estrutura do repositório](#3-estrutura-do-repositório)
4. [Como reproduzir](#4-como-reproduzir)
5. [Scripts, um por um](#5-scripts-um-por-um)
6. [Arquivos de resultados, um por um](#6-arquivos-de-resultados-um-por-um)
7. [Dicionário dos CSVs brutos](#7-dicionário-dos-csvs-brutos)
8. [Histórico do projeto e o problema do cache](#8-histórico-do-projeto-e-o-problema-do-cache)
9. [O que não está no repositório](#9-o-que-não-está-no-repositório)

---

## 1. Resumo do estudo

**Pergunta central:** em que medida diferentes estratégias de recuperação e seleção de contexto
influenciam a qualidade das respostas e a eficiência computacional de modelos de linguagem
abertos, executados localmente, em perguntas do domínio biomédico?

### Dados

[`enelpol/rag-mini-bioasq`](https://huggingface.co/datasets/enelpol/rag-mini-bioasq) (Hugging Face):

| | |
|---|---|
| Perguntas, com resposta de referência e passagens relevantes anotadas | 4.719 |
| Passagens de artigos científicos (corpus) | 40.181 |

### Modelos de linguagem (via [Ollama](https://ollama.com), execução local)

| Modelo | Parâmetros | Quantização | VRAM |
|---|---|---|---|
| `gemma:2b` | 2,5 bi | Q4_0 | 1,9 GB |
| `llama3` | 8,0 bi | Q4_0 | 5,0 GB |
| `mistral` | 7,2 bi | Q4_K_M | 5,0 GB |

Geração: temperatura 0, até 512 *tokens* de resposta, janela de contexto de 4.096 *tokens*.
Versão do Ollama e *digests* exatos dos modelos em [`ollama_modelos.txt`](ollama_modelos.txt)
e em `resultados_v3/config_rodada.json`.

### *Pipelines*

| | Estratégia | Detalhe |
|---|---|---|
| **P1** | sem recuperação | só a pergunta |
| **P2** | busca semântica | `all-MiniLM-L6-v2`, cosseno exato, top-3 entre as 40.181 passagens |
| **P3** | busca + reranqueamento | top-20 da busca → `ncbi/MedCPT-Cross-Encoder` → top-3 |
| **P4** | busca por agrupamentos | K-means (K = 15); busca só nos 3 grupos mais próximos (≈21% do corpus) → top-3 |
| **P5** | oráculo (referência) | até 3 passagens relevantes do gabarito; não é uma estratégia comparada |

Além dos *pipelines*, o **teto extrativo** é a melhor frase única das passagens do P5,
escolhida olhando a resposta de referência (sem LLM). É um limite otimista.

Os *pipelines* com contexto (P2–P5) usam o mesmo *prompt*:

```
You are a biomedical expert. Use the following context passages to answer the question
accurately, in 1 to 3 sentences.

Context:
[1] ...
[2] ...
[3] ...

Question: {pergunta}

Answer:
```

O P1 usa a mesma instrução sem o bloco de contexto ("…based on your knowledge, in 1 to 3 sentences").

### Métricas

- **Qualidade da resposta**, contra a resposta de referência: METEOR (lexical, NLTK) e
  similaridade de cosseno entre os *embeddings* (`all-MiniLM-L6-v2`).
- **Recuperação**, contra as passagens do gabarito: Acerto@3 e Precisão@3.
- **Eficiência**: tempo de recuperação, de leitura do *prompt*, de geração e total;
  *tokens* do *prompt* e da resposta.

### Hipóteses

| | Hipótese |
|---|---|
| **H1** | P2, P3 e P4 geram respostas de maior qualidade que P1 |
| **H2** | P3 gera respostas de maior qualidade que P2 |
| **H3** | P4 reduz o espaço de busca e o tempo de recuperação em relação a P2, mantendo qualidade acima de P1 e próxima de P2 |
| **H4** | P3 gera respostas de maior qualidade que P4, porém com maior tempo de recuperação |

### Análise estatística

- Wilcoxon pareado bilateral (empates meio a meio, `zero_method="zsplit"`), correção de Holm
  por família (36 testes de qualidade, 6 de tempo, 3 complementares).
- Tamanho de efeito: correlação rank-bisserial *r*, com IC 95% por *bootstrap* das perguntas
  (2.000 reamostragens).
- Superioridade: *p* ajustado < 0,05 e *r* > 0. Equivalência (H3): IC 95% de *r* inteiro em (−0,1; 0,1).
- Sensibilidade: teste *t*, teste dos sinais, Wilcoxon com `pratt`, Holm em família única,
  margens 0,05 e 0,15, IC 90% e *bootstrap* por grupos de perguntas conectadas.

### Análises complementares

- Comparação entre os modelos (qualidade, velocidade, recusas).
- Escada P1 → P3 → P5 → teto: o limite está na recuperação ou na geração?
- Previsão dos *tokens* de saída antes da geração (XGBoost, `count:poisson`).

---

## 2. Principais resultados

| | gemma METEOR | gemma cosseno | llama3 METEOR | llama3 cosseno | mistral METEOR | mistral cosseno | Total |
|---|:-:|:-:|:-:|:-:|:-:|:-:|:-:|
| **H1** | × | ✓ | × | × | ✓ | ✓ | 3/6 |
| **H2** | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | 6/6 |
| **H3** | × | ✓ | × | × | ✓ | × | 2/6 |
| **H4** | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | 6/6 |

- **Recuperar contexto ajuda:** P2 e P3 superam P1 nas 6 condições; as falhas de H1 vêm do P4.
- **Reranqueamento compensa:** P3 é melhor em 6/6, por ≈0,2 s a mais por pergunta
  (≈10% do tempo total no llama3 e no mistral).
- **Agrupamento não compensa nesta escala:** economiza menos de 1 ms na busca e perde
  25–39% do ganho do RAG no METEOR.
- **O modelo pesa mais que o *pipeline*:** o gemma:2b com P3 fica abaixo de llama3 e
  mistral sem contexto; a maior perda está na geração (teto − P5), não na recuperação (P5 − P3).
- **Previsão de *tokens*:** possível, mas limitada (R² = 0,30 contra 0,20 da média por
  modelo × *pipeline*).

Os números completos estão no [TCC](docs/tcc.pdf) e em `resultados_v3/`.

---

## 3. Estrutura do repositório

```
llms/
├── README.md
├── requirements.txt              # pacotes Python da rodada final (Python 3.12.10)
├── ollama_modelos.txt            # modelos do Ollama usados na rodada
├── manifesto_sha256.csv          # hash SHA-256 de cada arquivo de dados/ e resultados_v3/
├── docs/
│   ├── tcc.pdf
│   └── apresentacao.pdf
├── scripts/
│   ├── 01_embeddings.py          # base vetorial
│   ├── 02_clusterizacao.py       # K-means para vários K
│   ├── 03_teste_busca.py         # escolha de K, k e reranqueador
│   ├── 03b_teste_p4_multicluster.py
│   ├── 04_rodar_pipelines.py     # rodada principal P1–P4
│   └── analise/
│       ├── 05–08                 # diagnóstico do cache e conferência da rodada
│       ├── 09–10                 # oráculo (P5) e teto extrativo
│       ├── 11–13                 # registro da máquina, resumo, janela de contexto
│       ├── 14–20                 # testes de hipótese, figuras e sensibilidade
│       ├── 21                    # modelo de previsão de tokens
│       └── 22                    # figuras finais para o LaTeX
├── dados/
│   ├── indice_info.txt
│   └── clusters/                 # centroides e rótulos para K = 5, 10, 15, 20, 30, 40, 50
└── resultados_v3/
    ├── ambiente/  oraculo/  testes/  sensibilidade/  ml_tokens/
    ├── tabelas/  figuras/  figuras_overleaf/  tempos_busca/
    ├── config_rodada*.json  log_rodada*.txt  conferencia.txt  resumo_geral.txt ...
    └── resultados_P1…P5.csv      # ← baixar da Release (ver seção 4)
```

---

## 4. Como reproduzir

Há dois caminhos. O **caminho curto** refaz todas as análises estatísticas a partir dos
resultados brutos, sem GPU e sem LLM. O **caminho completo** refaz tudo, incluindo as
respostas dos modelos.

### 4.1 Preparar o ambiente

```bash
git clone https://github.com/vitorpzamb/llms.git
cd llms
python -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

Todos os scripts são executados **a partir da raiz do projeto** (`python scripts/...`).

### 4.2 Caminho curto: só as análises

1. Baixe `resultados_brutos_v3.zip` (91 MB) da [*Release* v1.0](https://github.com/vitorpzamb/llms/releases).
2. Descompacte dentro de `resultados_v3/`:
   ```bash
   unzip resultados_brutos_v3.zip -d resultados_v3/
   ```
   Devem aparecer `resultados_v3/resultados_P1.csv` … `resultados_P5.csv`.
3. (Opcional) Confira a integridade com os hashes de `manifesto_sha256.csv`.
4. Rode as análises na ordem:
   ```bash
   python scripts/analise/12_resumo_geral.py
   python scripts/analise/14_testes_hipoteses.py
   python scripts/analise/15_figura_tabela_qualidade.py
   python scripts/analise/16_figuras_tabelas_testes.py
   python scripts/analise/17_eficiencia.py
   python scripts/analise/18_escada_gargalo.py
   python scripts/analise/19_analise_sensibilidade.py
   python scripts/analise/20_teste_sinais.py
   python scripts/analise/21_modelo_tokens.py
   python scripts/analise/22_figuras_overleaf.py
   ```
   Os scripts 18, 19 e 21 baixam o dataset do Hugging Face para obter as passagens relevantes.
   A parte 10 do script 19 (estabilidade da escolha do P4) também precisa da base vetorial
   (`dados/chroma_db/`); sem ela, essa parte é pulada com um aviso.

### 4.3 Caminho completo

Requisitos adicionais: GPU NVIDIA com CUDA (a rodada original usou uma RTX 4060 Ti de 8 GB)
e o [Ollama](https://ollama.com) instalado e aberto.

```bash
ollama pull gemma:2b
ollama pull llama3
ollama pull mistral
```

| Etapa | Comando | Precisa de |
|---|---|---|
| 1. Base vetorial | `python scripts/01_embeddings.py` | internet (dataset e MiniLM) |
| 2. Agrupamentos | `python scripts/02_clusterizacao.py` | base vetorial |
| 3. Seleção das configurações | `python scripts/03_teste_busca.py` e `03b_teste_p4_multicluster.py` | base vetorial, agrupamentos |
| 4. Rodada principal P1–P4 | `python scripts/04_rodar_pipelines.py` | GPU, Ollama |
| 5. Oráculo e teto | `python scripts/analise/09_oraculo_e_teto.py` | base vetorial |
| 6. Rodada P5 | `python scripts/analise/10_rodar_p5_oraculo.py` | GPU, Ollama |
| 7. Conferências | scripts `08`, `13` | resultados da rodada (13: Ollama) |
| 8. Análises | ver 4.2, passo 4 | resultados da rodada |

As rodadas (`04` e `10`) aceitam `--teste N` para rodar só N perguntas (salvas em
`resultados_v3/teste/` ou `teste_p5/`). Se forem interrompidas, basta rodar o mesmo comando
de novo: elas continuam de onde pararam.

> **Atenção:** mesmo com temperatura 0, respostas geradas em outra GPU, outro *driver* ou
> outra versão do Ollama podem não ser idênticas às originais. Os resultados do TCC são os
> da *Release*.

---

## 5. Scripts, um por um

Cada script tem no cabeçalho a descrição completa, as entradas, as saídas e o comando
para rodar. Aqui vai o resumo.

### 5.1 Construção da base e seleção das configurações (`scripts/`)

| Script | O que faz | Entrada | Saída |
|---|---|---|---|
| `01_embeddings.py` | Gera os *embeddings* (`all-MiniLM-L6-v2`, 384 dimensões, normalizados) das 40.181 passagens e cria a coleção `bioasq_corpus` no ChromaDB (distância de cosseno). Recria do zero se já existir. | dataset (`text-corpus`) | `dados/chroma_db/`, `dados/indice_info.txt` |
| `02_clusterizacao.py` | K-means para K ∈ {5, 10, 15, 20, 30, 40, 50}; calcula inércia e silhueta. | `dados/chroma_db/` | `dados/clusters/kXX/`, `resumo_k.csv`, `cotovelo_silhueta.png` |
| `03_teste_busca.py` | Avalia só a busca (sem LLM) e define três escolhas: o K do P4, quantas passagens enviar (k = 3 ou 5) e o reranqueador do P3 (ms-marco × MedCPT). | base vetorial, agrupamentos | `resultados_v2/teste_busca.csv`* |
| `03b_teste_p4_multicluster.py` | Testa o P4 buscando nos 1, 2 ou 3 grupos mais próximos, para todos os K. | base vetorial, agrupamentos | `resultados_v2/teste_busca_p4.csv`* |
| `04_rodar_pipelines.py` | **Rodada principal.** P1–P4 × 3 modelos × 4.719 perguntas. Busca exata em NumPy; blocos de 100 perguntas com ordem dos *pipelines* rotativa; o modelo é descarregado da GPU ao fim de cada *pipeline* em cada bloco, para apagar o cache do Ollama (ver seção 8). Calcula METEOR e cosseno de cada resposta. | base vetorial, `dados/clusters/k15/` | `resultados_v3/resultados_P1…P4.csv`, `log_rodada.txt`, `config_rodada.json` |

\* Estes dois arquivos são gravados em `resultados_v2/` por herança da rodada anterior e não
estão no repositório. Os scripts rodam em poucos minutos, sem LLM. Os números estão no
TCC (seção de seleção das configurações) e em `resultados_v3/resumo_geral.txt`.

### 5.2 Diagnóstico e conferência (`scripts/analise/05–08`)

| Script | O que faz |
|---|---|
| `05_diagnostico_tempo.py` | Investiga por que o P4 parecia mais rápido que o P2 na rodada v2. Compara os casos em que P2 e P4 têm *prompts* idênticos: diferenças de tempo nesses casos só podem vir do cache do Ollama. Lê `resultados_v2/` (não incluído); a saída está em `resultados_v3/diagnostico_tempo.txt`. |
| `06_teste_cache_ollama.py` | Confirma direto no Ollama que ele reaproveita *prompts* já lidos e mede quantos consegue guardar. Leva menos de 1 minuto. Precisa do Ollama. |
| `07_diagnostico_cache_tempo.py` | Versão parametrizada do 05; aceita `--pasta` (ex.: `--pasta resultados_v3/teste`) para checar se o controle de cache da v3 funcionou. |
| `08_conferencia_v3.py` | Integridade da rodada v3: perguntas faltando ou duplicadas, respostas vazias, respostas cortadas em 512 *tokens*, maior *prompt*. Se `resultados_v2/` existir, compara as duas rodadas. Saída: `resultados_v3/conferencia.txt`. |

### 5.3 Oráculo e teto extrativo (`scripts/analise/09–10`)

| Script | O que faz |
|---|---|
| `09_oraculo_e_teto.py` | Para cada pergunta, escolhe as até 3 passagens relevantes do gabarito mais parecidas com a pergunta (entrada do P5). Divide essas passagens em frases e guarda a melhor frase por METEOR e por cosseno: o teto extrativo. Saída: `resultados_v3/oraculo/`. |
| `10_rodar_p5_oraculo.py` | Rodada do P5 com o mesmo protocolo do script 04 (mesmo *prompt*, opções e controle de cache). Saída: `resultados_v3/resultados_P5.csv`, `log_rodada_p5.txt`, `config_rodada_p5.json`. |

> O script 09 de `scripts/analise/` é a versão final. Uma versão anterior (`09_teto_extrativo.py`)
> foi substituída e não faz parte do repositório.

### 5.4 Registro, resumo e janela (`scripts/analise/11–13`)

| Script | O que faz |
|---|---|
| `11_registro_final_maquina.py` | Última coleta na máquina da rodada, antes de ela ser formatada: ambiente (CPU, RAM, GPU, `pip freeze`), *commits* exatos dos modelos e do dataset no Hugging Face, informações do Ollama, tamanho dos grupos, tempo de cada etapa da busca por pergunta e o manifesto SHA-256. Com `--conferir <pasta>`, confere uma cópia contra o manifesto. |
| `12_resumo_geral.py` | Resumo de tudo a partir dos arquivos salvos (sem LLM): configuração, dataset, agrupamento, testes de busca, integridade, recuperação, qualidade, comparações descritivas, acerto × erro, características das respostas e eficiência. Saída: `resultados_v3/resumo_geral.txt`. |
| `13_checar_janela.py` | Encontra respostas cujo *prompt* + resposta chegou perto ou passou de 4.096 *tokens* e as refaz com janela de 8.192 para ver se mudam. Saída: `resultados_v3/checagem_janela.csv`. Precisa do Ollama. |

### 5.5 Testes de hipótese e figuras (`scripts/analise/14–20`)

| Script | O que faz | Saída principal |
|---|---|---|
| `14_testes_hipoteses.py` | Os 42 testes par a par (+3 complementares): Wilcoxon `zsplit`, Holm por família, *r* rank-bisserial com IC *bootstrap*, vitórias/empates/derrotas, *r* sem empates, e o veredito de H1–H4. | `resultados_v3/testes/` |
| `15_figura_tabela_qualidade.py` | Médias de METEOR e cosseno por *pipeline* e modelo, com IC 95%, P5 e teto; tabelas em LaTeX. | `figuras/qualidade_media`, `tabelas/tabela_meteor.tex`, `tabela_cosseno.tex` |
| `16_figuras_tabelas_testes.py` | *Forest plot* dos tamanhos de efeito, tabela de veredito (✓/×) e tabelas completas do apêndice. | `figuras/forest_plot`, `tabelas/tabela_veredito.tex`, `apendice_testes_*.tex` |
| `17_eficiencia.py` | Tempo por etapa e *tokens* por *pipeline* e modelo; figura qualidade × tempo. | `tabelas/tabela_tempo.tex`, `figuras/qualidade_tempo` |
| `18_escada_gargalo.py` | Escada P1 → P3 → P5 → teto com IC por *bootstrap* pareado; qualidade quando a busca acerta × erra. | `figuras/escada`, `tabelas/tabela_escada_*.tex`, `tabela_acerto_erro.tex` |
| `19_analise_sensibilidade.py` | 10 verificações de robustez (detalhe na seção 6). | `resultados_v3/sensibilidade/` |
| `20_teste_sinais.py` | Teste dos sinais (binomial, IC de Wilson) nas 36 comparações de qualidade, e o veredito das hipóteses com esse teste. | `sensibilidade/11_*.csv` |

### 5.6 Modelo de previsão de *tokens* (`scripts/analise/21`)

`21_modelo_tokens.py` prevê os *tokens* de saída antes da geração. Variáveis: modelo,
*pipeline*, número de palavras e primeira palavra da pergunta, *tokens* do *prompt*,
similaridade média das passagens e nota média do reranqueador. XGBoost (`count:poisson`,
hiperparâmetros fixos) com validação cruzada de 5 lotes, agrupada pelos grupos de perguntas
que compartilham passagens relevantes. Compara com duas linhas de base (média geral; média
por modelo × *pipeline*) e interpreta com importância por permutação e SHAP.
Saída: `resultados_v3/ml_tokens/`.

### 5.7 Figuras finais (`scripts/analise/22`)

`22_figuras_overleaf.py` redesenha as 7 figuras do TCC no tamanho exato em que aparecem no
documento (fontes de 10–11 pt), a partir dos CSVs já salvos. Saída: `resultados_v3/figuras_overleaf/`.

---

## 6. Arquivos de resultados, um por um

### `dados/`

| Arquivo | Conteúdo | Gerado por |
|---|---|---|
| `indice_info.txt` | Registro da criação da base vetorial: data, corpus, nº de passagens, modelo de *embedding*, distância, versão do ChromaDB e duração. | 01 |
| `clusters/kXX/centroides.npy` | Centroides normalizados (K × 384). | 02 |
| `clusters/kXX/rotulos.csv` | Grupo de cada passagem. | 02 |
| `clusters/resumo_k.csv` | Inércia e silhueta para cada K. | 02 |
| `clusters/tamanhos_clusters.csv` | Nº de passagens em cada grupo, para todos os K. | 11 |
| `clusters/cotovelo_silhueta.png` | Gráfico de inércia e silhueta. | 02 |

### `resultados_v3/` (raiz)

| Arquivo | Conteúdo | Gerado por |
|---|---|---|
| `resultados_P1…P5.csv` | Resultados brutos (*Release*; ver seção 7). | 04, 10 |
| `config_rodada.json` | Configuração da rodada P1–P4: modelos, *digests*, versão do Ollama, opções, k, K, reranqueador, versões dos pacotes. | 04 |
| `config_rodada_p5.json` | O mesmo para o P5. | 10 |
| `log_rodada.txt`, `log_rodada_p5.txt` | Log de execução das rodadas (progresso, tempos, verificação do cache). | 04, 10 |
| `conferencia.txt` | Conferência de integridade da v3 e comparação com a v2. | 08 |
| `diagnostico_tempo.txt` | Diagnóstico do cache do Ollama na rodada v2. | 05 / 07 |
| `checagem_janela.csv` | Respostas próximas do limite da janela refeitas com 8.192 *tokens*. | 13 |
| `resumo_geral.txt` | Resumo descritivo completo do estudo. | 12 |

### `resultados_v3/ambiente/` (script 11)

| Arquivo | Conteúdo |
|---|---|
| `ambiente.txt` | Python, sistema, CPU, RAM, disco e GPU da máquina da rodada. |
| `nvidia_smi_q.txt` | Saída completa de `nvidia-smi -q`. |
| `pip_freeze.txt` | Versões exatas dos pacotes Python. |
| `ollama_info.json` | Versão do Ollama e `/api/show` de cada modelo (quantização, *template*, parâmetros). |
| `ollama_vram.csv` | Memória de vídeo ocupada por cada modelo. |
| `revisoes_huggingface.csv` | *Commit* exato do MiniLM, do MedCPT e do dataset no Hugging Face. |

### `resultados_v3/oraculo/` (script 09)

| Arquivo | Conteúdo |
|---|---|
| `trechos_oraculo.csv` | Passagens do gabarito escolhidas para o P5 em cada pergunta. |
| `teto_extrativo.csv` | Melhor frase e nota (METEOR e cosseno) de cada pergunta. |
| `teto_resumo.txt` | Médias do teto extrativo. |

### `resultados_v3/tempos_busca/` (script 11)

| Arquivo | Conteúdo |
|---|---|
| `tempos_etapas_busca.csv` | Tempo de cada etapa da busca por pergunta: *embedding*, busca do P2, reranqueamento do P3, rota e busca do P4. |
| `resumo.txt` | Médias e medianas de cada etapa. |

### `resultados_v3/testes/` (script 14)

| Arquivo | Conteúdo |
|---|---|
| `testes_pares.csv` | Uma linha por comparação × modelo × métrica: diferença média, *r*, IC, *p*, *p* Holm, vitórias/empates/derrotas, *r* sem empates. |
| `veredito_hipoteses.csv` | Cada condição de H1–H4 por modelo e métrica. |
| `resumo_testes.txt` | Cópia da saída do terminal. |

### `resultados_v3/tabelas/` (scripts 15–18)

| Arquivo | Conteúdo |
|---|---|
| `tabela_meteor.tex`, `tabela_cosseno.tex`, `qualidade_resumo.csv` | Média (dp) e mediana por *pipeline* e modelo. |
| `tabela_veredito.tex` | Veredito das hipóteses (✓/×). |
| `apendice_testes_meteor.tex`, `_cosseno.tex`, `_tempo.tex` | Todos os testes, para o apêndice. |
| `tabela_tempo.tex`, `eficiencia_resumo.csv` | *Tokens* e tempo por etapa. |
| `tabela_escada_meteor.tex`, `tabela_escada_cosseno.tex`, `escada_resumo.csv` | Escada e distâncias com IC. |
| `tabela_acerto_erro.tex`, `acerto_erro_resumo.csv` | Qualidade quando a busca acerta × erra. |

As tabelas `.tex` usam vírgula decimal; os símbolos ✓ e × precisam do pacote `amssymb`.

### `resultados_v3/sensibilidade/` (scripts 19 e 20)

O número no nome do arquivo corresponde à parte do script 19.

| Arquivo | Verificação |
|---|---|
| `1_integridade.csv` | Pareamento e integridade dos registros. |
| `2_precisao_numerica.csv` | Empates exatos × quase empates; resposta idêntica × nota idêntica. |
| `3_simetria.csv` | Simetria das diferenças pareadas (pressuposto do Wilcoxon). |
| `4_5_t_e_empates.csv` | Teste *t* pareado e tratamentos de empate (`wilcox`, `pratt`, `zsplit`). |
| `6_holm.csv` | Holm com família única × famílias separadas. |
| `7_equivalencia.csv` | H3 com margens 0,05 / 0,10 / 0,15 e IC 90% / 95%. |
| `8_compartilhamento.csv` | Perguntas que compartilham passagens relevantes (3.655 componentes). |
| `9_bootstrap_grupos.csv` | *Bootstrap* por grupos × simples. |
| `10_divisoes_p4.csv` | Escolha da configuração do P4 em 200 divisões aleatórias das perguntas. |
| `11_teste_sinais.csv`, `11_veredito_sinais.csv` | Teste dos sinais e veredito (script 20). |
| `resumo_sensibilidade.txt`, `resumo_teste_sinais.txt` | Cópias da saída do terminal. |

### `resultados_v3/ml_tokens/` (script 21)

| Arquivo | Conteúdo |
|---|---|
| `exploratoria_celulas.csv` | Estatísticas dos *tokens* de saída por modelo × *pipeline*. |
| `metricas_por_dobra.csv` | MAE, RMSE e R² de cada modelo de previsão em cada lote. |
| `mae_por_modelo.csv`, `mae_por_pipeline.csv` | Erro por modelo de linguagem e por *pipeline*. |
| `treino_x_teste.csv` | Erro no treino × teste (verificação de sobreajuste). |
| `importancia.csv` | Importância por permutação e SHAP médio de cada variável. |
| `previsoes_oof.csv` | Previsão de cada observação feita pelo lote em que ela ficou de fora. |
| `tabela_ml_tokens.tex` | Tabela comparativa (LaTeX). |
| `importancia_tokens.*`, `diagnostico_tokens.*` | Figuras de importância e diagnóstico. |
| `resumo_ml_tokens.txt` | Cópia da saída do terminal. |

### `resultados_v3/figuras/` e `figuras_overleaf/`

`figuras/` tem as versões geradas pelos scripts 15–18 (PDF + PNG). `figuras_overleaf/` tem as
versões finais usadas no TCC, geradas pelo script 22 (PDF, com prévias PNG em `previas/`):
`qualidade_media`, `forest_plot`, `qualidade_tempo`, `escada`, `importancia_tokens`,
`diagnostico_tokens` e `cotovelo_silhueta`.

---

## 7. Dicionário dos CSVs brutos

`resultados_P1.csv` … `resultados_P5.csv`: uma linha por **modelo × pergunta** (3 × 4.719 = 14.157 por arquivo).

| Coluna | Descrição |
|---|---|
| `pipeline` | P1 a P5 |
| `modelo` | `gemma:2b`, `llama3` ou `mistral` |
| `pergunta_id` | Identificador da pergunta no dataset |
| `pergunta` | Texto da pergunta |
| `ground_truth` | Resposta de referência |
| `resposta` | Resposta gerada pelo modelo |
| `meteor` | METEOR da resposta contra a referência |
| `cosseno` | Similaridade de cosseno entre os *embeddings* da resposta e da referência |
| `tokens_prompt` | *Tokens* lidos pelo modelo (`prompt_eval_count`) |
| `tokens_resposta` | *Tokens* gerados (`eval_count`) |
| `tokens_total` | Soma dos dois anteriores |
| `tempo_retrieval_s` | Tempo da recuperação (0 no P1) |
| `tempo_carga_s` | Tempo de carga do modelo na GPU, informado pelo Ollama |
| `tempo_leitura_s` | Tempo de leitura do *prompt* (`prompt_eval_duration`) |
| `tempo_geracao_s` | Tempo de geração da resposta (`eval_duration`) |
| `tempo_ollama_s` | Duração total da chamada ao Ollama |
| `tempo_total_s` | Do início ao fim da resposta: recuperação, montagem do *prompt* e chamada ao Ollama (sem o cálculo das métricas) |
| `ids_trechos` | IDs das passagens enviadas ao modelo, separados por `\|` (P2–P5) |
| `trechos_usados` | Texto das passagens enviadas, separados por ` \|\|\| ` (P2–P5) |
| `dist_media_rag` | Distância de cosseno média entre a pergunta e as passagens (P2–P5) |
| `ids_candidatos` | Os 20 candidatos antes do reranqueamento (P3) |
| `score_medio_reranker` | Nota média do MedCPT para as 3 passagens escolhidas (P3) |
| `clusters_escolhidos` | Os 3 grupos em que a busca foi feita (P4) |
| `tamanho_espaco_busca` | Nº de passagens nesses grupos (P4) |
| `n_trechos_corretos` | Nº de passagens do gabarito disponíveis para a pergunta (P5) |
| `timestamp` | Data e hora da resposta |

Colunas específicas de um *pipeline* aparecem só no arquivo dele.

---

## 8. Histórico do projeto e o problema do cache

O projeto passou por três rodadas:

- **v1**: primeira implementação, com scripts separados por *pipeline* e execução dividida
  entre duas máquinas. Está preservada na *tag* [`v1-antigo`](https://github.com/vitorpzamb/llms/tree/v1-antigo).
- **v2**: primeira rodada completa com os scripts atuais. A análise mostrou o P4 com tempo total
  menor que o P2, inclusive quando os dois enviavam *prompts* idênticos (≈73% das perguntas). Os scripts 05–07
  mostraram a causa: o Ollama guarda *prompts* já lidos e pula a leitura quando um se repete.
  Como o P4 rodava logo depois de outro *pipeline* com o mesmo *prompt*, ele aproveitava o
  cache: um efeito da ordem de execução, não do *pipeline*.
- **v3** (a do TCC): rodada refeita em blocos de 100 perguntas, com a ordem dos *pipelines*
  girando a cada bloco e o modelo descarregado da GPU ao fim de cada *pipeline*, o que apaga o
  cache. O script 04 testa esse controle antes de começar.

---

## 9. O que não está no repositório

| Item | Motivo | Como obter |
|---|---|---|
| `resultados_v3/resultados_P1…P5.csv` | ≈270 MB | *Release* v1.0 (zip de 91 MB) |
| `dados/chroma_db/` | ≈580 MB | `python scripts/01_embeddings.py` |
| `resultados_v2/` | Rodada anterior, substituída pela v3 | Não disponível; diagnóstico em `resultados_v3/diagnostico_tempo.txt` |
| `resultados_v3/teste/`, `teste_p5/` | Testes curtos antes das rodadas | `--teste 10` nos scripts 04 e 10 |
| Dataset e modelos | Baixados automaticamente | Hugging Face e `ollama pull` |