# Gestão de Configuração — CinePredict

## Identificação dos itens de configuração

| Item | Exemplos | Tratamento |
|---|---|---|
| Código-fonte | `app.py`, `src/` | Versionado no Git |
| Treinamento | `train.py`, `src/training.py` | Versionado |
| Algoritmos | KNN, Árvore de Decisão, GaussianNB e SVM | Versionados no código |
| Base de dados | Arquivos TMDB 5000 CSV | Não versionada; instruções em `data/README.md` |
| Modelos treinados | Arquivos `models/*.joblib` | Gerados por `train.py`; não versionados |
| Configuração | `config.py`, `.env.example` | Versionados; `.env` real nunca é versionado |
| Dependências | `requirements.txt` | Versões fixadas |
| Documentação | `README.md`, `docs/` | Versionada |
| Testes | `tests/test_cinepredict.py` | Versionados |
| Interface web | `templates/`, `static/` | Versionada |
| Resultados científicos | Métricas, relatório técnico e gráficos relevantes | Métricas e relatórios versionáveis; gráficos gerados são regeneráveis |

## Controle de versões

O Git é a ferramenta oficial de versionamento. A branch principal é `main`. Alterações devem usar commits semânticos Conventional Commits:

- `feat`: nova funcionalidade
- `fix`: correção
- `docs`: documentação
- `refactor`: reorganização
- `test`: testes
- `chore`: manutenção
- `build`: dependências ou construção

Exemplo: `feat: add SVM hyperparameter search`.

## Controle de mudanças

1. Criar ou atualizar uma alteração em uma branch criada a partir de `main`.
2. Executar testes e verificar a aplicação antes da revisão.
3. Não incluir dados privados, credenciais ou artefatos temporários.
4. Revisar o diff e registrar a alteração no commit.
5. Integrar em `main` somente após validação.
6. Registrar releases relevantes no `CHANGELOG.md`.

## Identificação de versões

O projeto usa Semantic Versioning `MAJOR.MINOR.PATCH`. A versão inicial oficialmente registrada é `0.1.0`, definida em `VERSION`. Tags seguem o padrão `v0.1.0`.

## Organização dos ambientes

O ambiente local usa variáveis do módulo `config.py`, documentadas em `.env.example`. Os diretórios podem ser substituídos pelas variáveis:

- `CINEPREDICT_ENV`
- `CINEPREDICT_HOST`
- `CINEPREDICT_PORT`
- `CINEPREDICT_DEBUG`
- `CINEPREDICT_LOG_LEVEL`
- `CINEPREDICT_DATA_DIR`
- `CINEPREDICT_MODELS_DIR`
- `CINEPREDICT_RESULTS_DIR`

O arquivo `.env` real não é versionado e não deve conter credenciais.

## Dependências

As versões são fixadas em `requirements.txt`. As versões devem ser atualizadas deliberadamente e validadas pela suíte de testes antes de um novo commit ou release.

## Base e modelos

Os CSV da base TMDB e os arquivos `.joblib` não são versionados automaticamente. Os dados devem ser obtidos conforme `data/README.md`, os modelos podem ser regenerados com `python train.py`, e os artefatos persistidos permitem iniciar a interface localmente.

## Integração contínua

O workflow `.github/workflows/ci.yml` é executado em pushes e pull requests para `main`, instala `requirements.txt` e executa os testes automatizados. Treinamentos pesados não são obrigatórios no CI.
