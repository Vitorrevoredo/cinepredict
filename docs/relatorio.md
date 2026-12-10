# Relatório Técnico — CinePredict: Sistema Inteligente de Previsão de Sucesso Comercial de Filmes

## 1. Introdução

A indústria cinematográfica envolve investimentos elevados e alto grau de incerteza financeira antes da chegada de uma obra às salas de cinema. Com o amadurecimento de bases públicas sobre produções históricas e técnicas de Aprendizagem de Máquina supervisionada, torna-se possível investigar empiricamente como decisões tomadas na fase de produção e planejamento se relacionam com o retorno comercial observado após a estreia.

O projeto **CinePredict** foi desenvolvido nesse contexto para a disciplina de Sistemas Inteligentes, unindo rigor metodológico de Ciência de Dados e uma aplicação web funcional voltada à análise cinematográfica.

## 2. Problema

O problema investigado pelo sistema é expresso pela pergunta central:

> **Quais características de produção estão associadas ao sucesso comercial de um filme?**

Sob a ótica de Aprendizagem de Máquina, trata-se de um problema de **classificação binária supervisionada**: dado um conjunto de atributos conhecidos antes do lançamento de um filme, prever se a obra pertencerá à classe **Sucesso comercial** ou **Baixo retorno comercial**.

## 3. Objetivos

- Construir um pipeline completo e reproduzível de carregamento, limpeza, análise exploratória, pré-processamento, treinamento e avaliação sobre uma base real de filmes.
- Prevenir vazamento de dados (*data leakage*), restringindo os modelos a atributos pré-lançamento.
- Implementar e comparar os três algoritmos obrigatórios estudados em sala (**KNN**, **Árvore de Decisão** e **Naive Bayes**) e um algoritmo adicional (**SVM**).
- Entregar uma aplicação web em Flask integrada aos modelos treinados, com catálogo histórico paginado, laboratório de previsões, estudos interativos de bilheteria e sala de pesquisa científica.

## 4. Base de Dados

Foi utilizado o **TMDB 5000 Movie Dataset** (fonte pública no Kaggle: `https://www.kaggle.com/datasets/tmdb/tmdb-movie-metadata`), composto originalmente por dois arquivos:

- `tmdb_5000_movies.csv`: **4.803** filmes e **20** colunas originais (`budget`, `genres`, `id`, `original_language`, `production_companies`, `production_countries`, `release_date`, `revenue`, `runtime`, `title`, entre outras).
- `tmdb_5000_credits.csv`: **4.803** registros contendo listas JSON de elenco (`cast`) e equipe técnica (`crew`).

### Auditoria e Limpeza

Durante a inspeção inicial foram identificadas inconsistências relevantes nos dados financeiros:

- **1.037** filmes com `budget == 0`.
- **1.427** filmes com `revenue == 0`.
- **18** filmes com valores positivos simbólicos menores que US$ 1.000 (por exemplo, orçamento ou receita registrados como US$ 1 ou US$ 100), que distorcem artificialmente o ROI para milhões de por cento.
- **0** duplicidades de `id` e **0** registros adicionais removidos por data/duração inválidas após o filtro financeiro.

Após a remoção dos **1.592** registros inválidos, o conjunto final limpo totalizou **3.211 filmes válidos** (período de lançamento de **1916 a 2016**).

### Limitações da Base

- Valores financeiros nominais sem correção inflacionária ao longo das décadas.
- Predominância de produções em inglês (**3.086** filmes) e dos Estados Unidos (**2.238** filmes).
- Ausência de orçamento de marketing (*P&A*), essencial na contabilidade real de estúdios.

## 5. Variável-Alvo

A variável-alvo foi construída a partir do **ROI simplificado**:

$$\text{ROI simplificado} = \frac{\text{Receita}}{\text{Orçamento}}$$

Critério de rotulagem binária:

- **Sucesso comercial (1):** `ROI >= 2,0`
- **Baixo retorno comercial (0):** `ROI < 2,0`

O limiar de 2,0 reflete a regra prática de mercado segundo a qual um filme precisa arrecadar aproximadamente o dobro do orçamento de produção para começar a cobrir a divisão de bilheteria com exibidores e custos mínimos de distribuição. Ainda assim, o indicador representa apenas retorno bruto sobre orçamento de produção, e não lucro líquido.

Na base limpa (**3.211** filmes):

- **Sucesso comercial (1):** 1.803 filmes (**56,15%**).
- **Baixo retorno comercial (0):** 1.408 filmes (**43,85%**).

## 6. Análise Exploratória

A análise exploratória sobre os **3.211** filmes revelou os seguintes padrões objetivos:

- **Orçamento:** média de **US$ 40,86 milhões**, mediana de **US$ 25,00 milhões** e forte assimetria à direita (variação de US$ 7.000 a US$ 380,00 milhões), motivando a inclusão de `budget_log = log1p(budget)`.
- **Receita bruta:** média de **US$ 121,92 milhões** e mediana de **US$ 55,99 milhões** (usada apenas na definição do alvo).
- **Relação orçamento x receita:** correlação de Pearson linear de **0,7046** (e **0,6243** em escala logarítmica), indicando associação positiva em valores absolutos, embora orçamentos maiores não garantam automaticamente ROI $\ge 2,0$.
- **Duração:** média de **110,80 minutos** e mediana de **107 minutos**.
- **Desempenho por gênero principal:** dentre os gêneros mais frequentes, *Horror* apresentou **77,55%** de taxa de sucesso (n=196, orçamento mediano de US$ 10,9M, ROI mediano 3,72x), *Animation* **61,62%** (n=99, ROI mediano 2,64x), *Adventure* **60,63%** (n=287), *Comedy* **57,62%** (n=630), *Drama* **53,04%** (n=741) e *Action* **49,66%** (n=588).
- **Correlações pré-lançamento:** `budget` correlaciona-se positivamente com `crew_count` (`r = 0,3848`), `release_year` (`r = 0,2670`), `cast_count` (`r = 0,2609`) e `genre_count` (`r = 0,2608`).

## 7. Pré-processamento

Para evitar qualquer vazamento de dados, todas as transformações foram encapsuladas em `Pipeline` e `ColumnTransformer` do Scikit-learn, ajustados exclusivamente sobre a partição de treino:

- **Atributos numéricos (9):** `budget`, `budget_log`, `runtime`, `release_month`, `release_year`, `genre_count`, `cast_count`, `crew_count` e `production_company_count`, tratados com `SimpleImputer(strategy="median")` e, para KNN, Naive Bayes e SVM, padronizados com `StandardScaler`.
- **Atributos categóricos (3):** `primary_genre`, `original_language` e `production_country`, tratados com `SimpleImputer(strategy="most_frequent")` e `OneHotEncoder(handle_unknown="ignore", min_frequency=15, sparse_output=False)`. O parâmetro `min_frequency=15` agrupa categorias raras usando apenas frequências observadas no treino.

### Diferenças de Tratamento Entre Algoritmos

- **KNN e SVM:** exigem padronização (`StandardScaler`), pois dependem diretamente de distâncias euclidianas/Manhattan e do kernel RBF; sem escala comum, `budget` (ordem $10^7$) anularia variáveis como `runtime` ou indicadores binários de gênero.
- **Naive Bayes (`GaussianNB`):** também recebeu `StandardScaler` porque `var_smoothing` no Scikit-learn é proporcional à maior variância das colunas; sem padronização, a variância de `budget` ($>10^{15}$) distorceria a suavização das variáveis binárias.
- **Árvore de Decisão:** mantida sem `StandardScaler` nas variáveis numéricas porque árvores baseadas em limiares são invariantes a transformações monotônicas, permitindo interpretar os nós diretamente em dólares, minutos e anos.

## 8. Metodologia

1. **Prevenção de Data Leakage:** exclusão rigorosa de `revenue`, `roi`, `popularity`, `vote_average`, `vote_count`, `title` e `id` do conjunto de entrada.
2. **Divisão 80/20 estratificada (`random_state=42`):** **2.568** filmes para treinamento (56,15% positivos) e **643** filmes para teste (56,14% positivos). Todos os quatro modelos compartilharam exatamente a mesma divisão.
3. **Seleção de hiperparâmetros:** executada apenas no conjunto de treino por meio de `StratifiedKFold` (5 folds), utilizando `f1_macro` e `roc_auc` como referência. O conjunto de teste permaneceu intocado até a avaliação final.

## 9. KNN — K-Nearest Neighbors

O KNN classifica novas instâncias pela votação majoritária dos $K$ vizinhos mais próximos segundo a métrica de Minkowski:

- **Distância Euclidiana ($p=2$):** $d(x, y) = \sqrt{\sum_{i=1}^{n}(x_i - y_i)^2}$
- **Distância Manhattan ($p=1$):** $d(x, y) = \sum_{i=1}^{n}|x_i - y_i|$

Foram avaliadas 6 combinações em validação cruzada no treino:

| K | Distância | Acurácia Treino (CV) | Acurácia Validação (CV) | F1-Macro (CV) | ROC-AUC (CV) |
|---:|---|---:|---:|---:|---:|
| 3 | Euclidiana (`p=2`) | 0,7905 | 0,5779 | 0,5661 | 0,5955 |
| 5 | Euclidiana (`p=2`) | 0,7392 | 0,5966 | 0,5857 | 0,6189 |
| 7 | Euclidiana (`p=2`) | 0,7093 | 0,5962 | 0,5833 | 0,6227 |
| 3 | Manhattan (`p=1`) | 0,7908 | 0,5841 | 0,5751 | 0,6023 |
| 5 | Manhattan (`p=1`) | 0,7448 | 0,5911 | 0,5798 | 0,6253 |
| **7** | **Manhattan (`p=1`)** | **0,7233** | **0,5997** | **0,5875** | **0,6321** |

A configuração escolhida foi **K=7 com distância Manhattan (`p=1`)**, pois reduziu a variância em comparação a $K=3$ e obteve o maior `F1-Macro` (0,5875) e `ROC-AUC` (0,6321) na validação cruzada.

## 10. Árvore de Decisão

A árvore de decisão divide o espaço recursivamente a partir do **nó raiz**, passando por **nós internos** e **ramos** até as **folhas**, usando `criterion='entropy'`:

- **Entropia:** $H(S) = -\sum_{i} p(i)\log_2 p(i)$
- **Ganho de Informação:** $\text{Gain}(S, A) = H(S) - H(S \mid A)$

Comparação das profundidades testadas em validação cruzada no treino:

| `max_depth` | Acurácia Treino (CV) | Acurácia Validação (CV) | Gap Treino–Validação | F1-Macro (CV) | ROC-AUC (CV) |
|---|---:|---:|---:|---:|---:|
| 3 | 0,6118 | 0,5900 | 0,0218 | 0,5368 | 0,6265 |
| **5** | **0,6484** | **0,6157** | **0,0327** | **0,6002** | **0,6552** |
| 10 | 0,7601 | 0,5931 | 0,1671 | 0,5918 | 0,6102 |
| None (ilimitada) | 1,0000 | 0,5611 | 0,4389 | 0,5536 | 0,5539 |

Também foi avaliada a poda por complexidade de custo (`ccp_alpha` em `{0.001, 0.002, 0.005, 0.01}`), cujo melhor resultado (`ccp_alpha=0.002` com `F1-Macro = 0,5770`; `ccp_alpha=0.005` com `F1-Macro = 0,5735`) ficou abaixo de `max_depth=5` (`F1-Macro = 0,6002`). Observa-se claramente o comportamento didático esperado: em `max_depth=None` há **overfitting severo** (100% no treino vs. 56,11% na validação, gap de 43,89 p.p.), enquanto `max_depth=3` tende a **underfitting** (menor capacidade de separar os padrões de gênero/orçamento). A configuração `max_depth=5` (`30` folhas) equilibrou expressividade e generalização.

Principais atributos por importância na árvore treinada: **Tamanho do elenco** (0,2793), **Ano de lançamento** (0,2237), **Orçamento (USD)** (0,1637), **Log(Orçamento)** (0,0779) e **Gênero principal: Horror** (0,0703).

## 11. Naive Bayes

Implementado via `GaussianNB`, fundamentado no Teorema de Bayes:

$$P(A \mid B) = \frac{P(B \mid A) \cdot P(A)}{P(B)}$$

Onde $P(A)$ é a **probabilidade a priori** observada no treino (`Sucesso comercial`: 56,15%; `Baixo retorno`: 43,85%), $P(B \mid A)$ é a **verossimilhança condicional** modelada como distribuição Gaussiana por atributo e $P(A \mid B)$ é a **probabilidade posterior** usada na decisão. O método é chamado de "ingênuo" (*naive*) por supor **independência condicional** entre os atributos dada a classe — hipótese violada entre orçamento, elenco e equipe técnica, o que limita sua acurácia máxima, mas mantém excelente estabilidade (`gap = 0,0029`) e rapidez de inferência.

## 12. SVM — Support Vector Machine (Algoritmo Adicional)

Para atender ao critério de algoritmo adicional, foi implementado o `SVC` com **kernel RBF**, buscando um **hiperplano** de **margem máxima** apoiado nos **vetores de suporte** após projeção não linear dos dados.

- **Parâmetro `C`:** controla o equilíbrio entre margem larga e penalização de erros no treino.
- **Parâmetro `gamma`:** define o raio de influência de cada amostra no kernel RBF.
- **Estimativa de probabilidade:** habilitada com `probability=True` (calibração de Platt) para permitir cálculo de `ROC-AUC`, curvas ROC e probabilidades na interface.

Na validação cruzada do treino, a configuração inicial `C=1, gamma='scale'` alcançou `F1-Macro = 0,6189` e `ROC-AUC = 0,6768`. A busca em grade (`GridSearchCV`) no treino selecionou **`C=5.0` e `gamma=0.05`**, elevando o `F1-Macro` de validação para **`0,6250`** (com **2.030 vetores de suporte**: 986 da classe 0 e 1.044 da classe 1). *(Registra-se o SVM estritamente como algoritmo adicional do projeto, sem reivindicar ineditismo na disciplina sem confirmação docente.)*

## 13. Avaliação

Todos os modelos foram avaliados sobre o mesmo conjunto de teste (**643 filmes**) usando Matriz de Confusão, Acurácia, Precisão Macro, Recall Macro, F1-Score Macro e ROC-AUC:

- $\text{Acurácia} = \frac{TP + TN}{TP + TN + FP + FN}$
- $\text{Precisão} = \frac{TP}{TP + FP}$
- $\text{Recall} = \frac{TP}{TP + FN}$
- $\text{F1} = \frac{2 \times \text{Precisão} \times \text{Recall}}{\text{Precisão} + \text{Recall}}$

## 14. Resultados

### Tabela Comparativa no Conjunto de Teste (643 filmes)

| Modelo | Acurácia Treino | Acurácia Teste | Precisão Macro | Recall Macro | F1-Score Macro | ROC-AUC | Gap (Treino - Teste) |
|---|---:|---:|---:|---:|---:|---:|---:|
| KNN (`K=7, p=1`) | 0,7181 | 0,6128 | 0,6051 | 0,6031 | 0,6035 | 0,6578 | 0,1053 |
| Árvore de Decisão (`max_depth=5`) | 0,6577 | 0,6454 | 0,6395 | 0,6291 | 0,6291 | 0,6808 | 0,0123 |
| Naive Bayes (`GaussianNB`) | 0,6203 | 0,6174 | 0,6111 | 0,6108 | 0,6109 | 0,6424 | 0,0029 |
| **SVM (`RBF, C=5, gamma=0.05`)** | **0,7375** | **0,6470** | **0,6403** | **0,6348** | **0,6355** | **0,6925** | **0,0906** |

### Matrizes de Confusão no Teste (`[TN, FP; FN, TP]`)

- **KNN:** `TN=148, FP=134, FN=115, TP=246` (F1 Sucesso: 0,6640 | F1 Baixo retorno: 0,5431).
- **Árvore de Decisão:** `TN=140, FP=142, FN=86, TP=275` (F1 Sucesso: 0,7069 | F1 Baixo retorno: 0,5512).
- **Naive Bayes:** `TN=157, FP=125, FN=121, TP=240` (F1 Sucesso: 0,6612 | F1 Baixo retorno: 0,5607).
- **SVM:** `TN=151, FP=131, FN=96, TP=265` (F1 Sucesso: 0,7001 | F1 Baixo retorno: 0,5709).

## 15. Discussão

1. **Escolha do melhor modelo:** o **SVM com kernel RBF** obteve o melhor desempenho global nos critérios definidos — maior **F1-Macro (0,6355)**, maior **ROC-AUC (0,6925)**, maior **Recall Macro (0,6348)** e melhor **F1 na classe minoritária (0,5709)**, superando os demais também em acurácia (0,6470).
2. **Desempenho da Árvore de Decisão:** ficou muito próxima do SVM (`F1-Macro = 0,6291`, `ROC-AUC = 0,6808`) com excelente estabilidade entre treino e teste (`gap = 0,0123`) e altíssima interpretabilidade, identificando claramente o peso de tamanho do elenco, ano, orçamento e gênero *Horror*.
3. **Limitação do KNN e do Naive Bayes:** o KNN sofreu maior queda entre treino (0,7181) e teste (0,6128) devido à dispersão em alta dimensão após One-Hot Encoding; o Naive Bayes manteve o menor gap (0,0029), mas perdeu capacidade discriminativa pela suposição de independência condicional entre orçamento, elenco e equipe.
4. **Coerência científica dos valores (~65% de acurácia / ~0,69 AUC):** resultados na faixa de 60%–70% são esperados quando se evita rigorosamente o *data leakage*. Modelos que atingem >85% nessa base quase sempre utilizam `vote_count`, `popularity` ou `revenue`, tornando o sistema inútil antes do lançamento.

## 16. Limitações

- Ausência de dados de marketing, janela de exibição (número de salas), franquia/sequência e poder de bilheteria atualizado dos atores no momento da estreia.
- Valores monetários sem ajuste inflacionário entre 1916 e 2016.
- Simplificação do conceito de sucesso financeiro por meio do `ROI >= 2,0`.

## 17. Conclusão

O **CinePredict** demonstrou ser possível estimar tendências de retorno comercial antes do lançamento a partir de metadados de produção, alcançando **ROC-AUC de 0,6925** e **F1-Macro de 0,6355** com o **SVM (kernel RBF)**, seguido de perto pela **Árvore de Decisão (`max_depth=5`, entropia)** com **ROC-AUC de 0,6808** e excelente capacidade explicativa. A separação entre treinamento (`train.py`) e aplicação web (`app.py`), aliada aos testes automatizados, garante reprodutibilidade acadêmica e uso prático transparente.

## 18. Referências

- Kaggle / TMDB. *TMDB 5000 Movie Metadata*. Disponível em: https://www.kaggle.com/datasets/tmdb/tmdb-movie-metadata
- Pedregosa, F. et al. *Scikit-learn: Machine Learning in Python*. Journal of Machine Learning Research, 12, 2825–2830, 2011.
- Mitchell, T. M. *Machine Learning*. McGraw-Hill, 1997.
- Cortes, C.; Vapnik, V. *Support-Vector Networks*. Machine Learning, 20(3), 273–297, 1995.
