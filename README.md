# CinePredict — Sistema Inteligente de Previsão de Sucesso Comercial de Filmes

## Descrição do Projeto

O **CinePredict** é uma aplicação web e um fluxo científico completo de Aprendizagem de Máquina desenvolvido para investigar a pergunta central:

> **Quais características de produção estão associadas ao sucesso comercial de um filme?**

O projeto combina análise exploratória de dados históricos, prevenção rigorosa de vazamento de dados (*data leakage*), treinamento e comparação de quatro algoritmos supervisionados (KNN, Árvore de Decisão, Naive Bayes e SVM) e uma interface web editorial em Flask para consulta do catálogo, exploração de bilheteria e inferência em tempo real.

## Objetivo

Classificar produções cinematográficas em duas categorias comerciais — **Sucesso comercial** e **Baixo retorno comercial** — utilizando exclusivamente atributos que podem ser conhecidos **antes do lançamento** do filme, avaliando os modelos sob critérios científicos equilibrados.

## Base de Dados e Fonte

- **Base utilizada:** TMDB 5000 Movie Dataset
- **Fonte oficial:** [Kaggle — TMDB 5000 Movie Metadata](https://www.kaggle.com/datasets/tmdb/tmdb-movie-metadata)
- **Arquivos locais:** `data/tmdb_5000_movies.csv` (4.803 filmes) e `data/tmdb_5000_credits.csv` (4.803 registros de elenco e equipe técnica).
- Caso precise repor os arquivos manualmente, baixe os dois CSVs no link acima e salve-os dentro de `data/`.

## Variáveis Utilizadas (Sem Vazamento de Dados)

Para simular uma previsão realista antes da estreia, atributos gerados após o lançamento (`revenue`, `popularity`, `vote_average`, `vote_count`, além de `title` e `id`) são excluídos da modelagem.

| Tipo | Atributos de entrada |
|---|---|
| Numéricos (9) | `budget`, `budget_log` (`log1p(budget)`), `runtime`, `release_month`, `release_year`, `genre_count`, `cast_count`, `crew_count`, `production_company_count` |
| Categóricos (3) | `primary_genre`, `original_language`, `production_country` |

## Definição da Variável-Alvo

$$\text{ROI simplificado} = \frac{\text{Receita}}{\text{Orçamento}}$$

- **Sucesso comercial (classe 1):** `ROI >= 2,0`
- **Baixo retorno comercial (classe 0):** `ROI < 2,0`

> **Ressalva importante:** o indicador representa uma razão simplificada entre receita bruta de bilheteria e orçamento de produção, não correspondendo a lucro líquido (custos de divulgação, distribuição e repasse de exibidores não estão disponíveis na base).

Na auditoria de limpeza, dos **4.803** registros brutos foram removidos filmes com orçamento zerado (1.037), receita zerada (1.427) e valores simbólicos abaixo de US$ 1.000 (18), restando **3.211 filmes válidos** (**1.803** sucessos — 56,15% — e **1.408** baixos retornos — 43,85%).

## Pré-processamento e Divisão dos Dados

- Divisão estratificada em **80% treino (2.568 filmes)** e **20% teste (643 filmes)** com `random_state=42`.
- Uso de `Pipeline` e `ColumnTransformer` ajustados exclusivamente no conjunto de treino:
  - Numéricos: `SimpleImputer(strategy="median")` + `StandardScaler` (aplicado a KNN, Naive Bayes e SVM; omitido na Árvore de Decisão para preservar limiares em unidades reais).
  - Categóricos: `SimpleImputer(strategy="most_frequent")` + `OneHotEncoder(handle_unknown="ignore", min_frequency=15)`.
- Seleção de hiperparâmetros conduzida por validação cruzada estratificada (`StratifiedKFold`, 5 folds) apenas nos dados de treino.

## Algoritmos e Métricas

1. **KNN (K-Nearest Neighbors):** testados `K ∈ {3, 5, 7}` e distâncias Euclidiana (`p=2`) e Manhattan (`p=1`). Melhor configuração na CV: `K=7`, Manhattan (`p=1`).
2. **Árvore de Decisão (`criterion='entropy'`):** testadas profundidades `max_depth ∈ {3, 5, 10, None}` e poda `ccp_alpha`. Melhor configuração na CV: `max_depth=5`, `ccp_alpha=0.0` (30 folhas).
3. **Naive Bayes (`GaussianNB`):** baseline probabilístico com atributos numéricos contínuos e variáveis codificadas padronizadas.
4. **SVM — Kernel RBF (Algoritmo Adicional):** baseline inicial `C=1, gamma='scale'` e ajuste em treino para `C=5.0, gamma=0.05` com `probability=True` (2.030 vetores de suporte).

### Resultados Reais no Conjunto de Teste (643 filmes)

| Modelo | Acurácia (Treino) | Acurácia (Teste) | Precisão Macro | Recall Macro | F1-Score Macro | ROC-AUC |
|---|---:|---:|---:|---:|---:|---:|
| KNN | 0,7181 | 0,6128 | 0,6051 | 0,6031 | 0,6035 | 0,6578 |
| Árvore de Decisão | 0,6577 | 0,6454 | 0,6395 | 0,6291 | 0,6291 | 0,6808 |
| Naive Bayes | 0,6203 | 0,6174 | 0,6111 | 0,6108 | 0,6109 | 0,6424 |
| **SVM (Extra)** | **0,7375** | **0,6470** | **0,6403** | **0,6348** | **0,6355** | **0,6925** |

**Melhor modelo pelos critérios científicos (F1-Macro + ROC-AUC + equilíbrio entre classes):** **SVM (Kernel RBF)**.

## Estrutura de Diretórios

```text
cinepredict/
├── app.py
├── config.py
├── train.py
├── requirements.txt
├── README.md
├── data/
│   ├── tmdb_5000_movies.csv
│   └── tmdb_5000_credits.csv
├── docs/
│   └── relatorio.md
├── models/
├── results/
│   ├── charts/
│   ├── metrics/
│   ├── reports/
│   └── movies_clean.csv
├── src/
│   ├── __init__.py
│   ├── data_loader.py
│   ├── preprocessing.py
│   ├── training.py
│   ├── evaluation.py
│   └── prediction.py
├── static/
│   ├── css/style.css
│   └── js/app.js
├── templates/
│   ├── base.html
│   ├── index.html
│   ├── arquivo.html
│   ├── laboratorio.html
│   ├── estudos.html
│   └── pesquisa.html
└── tests/
    ├── __init__.py
    └── test_cinepredict.py
```

## Instalação e Execução Local

```bash
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python train.py
python app.py
```

Após iniciar `app.py`, acesse `http://127.0.0.1:5000` no navegador.

Para executar a suíte de testes automatizados:

```bash
python -m unittest discover -s tests -v
```

## Configuração por Ambiente

Os caminhos e parâmetros de execução podem ser configurados pelas variáveis documentadas em `.env.example`:

- `CINEPREDICT_ENV`
- `CINEPREDICT_HOST`
- `CINEPREDICT_PORT`
- `CINEPREDICT_DEBUG`
- `CINEPREDICT_LOG_LEVEL`
- `CINEPREDICT_DATA_DIR`
- `CINEPREDICT_MODELS_DIR`
- `CINEPREDICT_RESULTS_DIR`

Os valores padrão permitem execução local em `127.0.0.1:5000`. O arquivo `.env` real não é versionado.

## Dependências

As versões principais estão fixadas em `requirements.txt`: Python 3.12, pandas 3.1.2, NumPy 2.5.5, scikit-learn 1.10.0, Matplotlib 3.11.2, Seaborn 0.13.2, Flask 3.1.3 e Joblib 1.6.0.

## Base e artefatos

Os CSV da base TMDB e os modelos `.joblib` não são versionados por serem arquivos grandes/reproduzíveis. Consulte `data/README.md` para obter e localizar os arquivos necessários. Métricas e resultados científicos são preservados em `results/metrics/` e `results/reports/`.

## Limitações

- Previsões estritamente pré-lançamento não capturam fatores decisivos da estreia (qualidade artística, campanha de marketing, concorrência da semana e recepção crítica).
- Orçamentos e receitas do TMDB não estão ajustados pela inflação entre 1916 e 2016.
- O critério `ROI >= 2,0` é uma aproximação simplificada de sucesso comercial.
