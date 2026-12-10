# Dados do CinePredict

Os arquivos da base TMDB 5000 não são versionados neste repositório por serem dados públicos grandes e para manter o histórico Git enxuto.

## Arquivos necessários

- `tmdb_5000_movies.csv`
- `tmdb_5000_credits.csv`

## Origem

Base pública: [TMDB 5000 Movie Metadata no Kaggle](https://www.kaggle.com/datasets/tmdb/tmdb-movie-metadata).

## Instalação

1. Baixe os dois arquivos no Kaggle.
2. Coloque-os diretamente nesta pasta `data/`, sem renomeá-los.
3. Confirme que o diretório contém os dois nomes listados acima.
4. Execute `python train.py`.

Não inclua os CSVs em commits. O arquivo limpo e os artefatos de execução também são gerados localmente e não precisam ser enviados ao repositório.
