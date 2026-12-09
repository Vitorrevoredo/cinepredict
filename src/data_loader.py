"""Carregamento, validação, limpeza e engenharia de atributos pré-lançamento do TMDB 5000."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from config import (
    CLASS_NAMES,
    CREDITS_CSV,
    KAGGLE_DATASET_URL,
    MIN_VALID_BUDGET,
    MIN_VALID_REVENUE,
    MOVIES_CSV,
    ROI_THRESHOLD,
    TARGET_COLUMN,
)


def _safe_parse_json_list(value: Any) -> list[dict[str, Any]]:
    """Converte strings JSON das colunas do TMDB em listas de dicionários."""
    if not isinstance(value, str) or not value.strip():
        return []
    try:
        parsed = json.loads(value)
        return parsed if isinstance(parsed, list) else []
    except (json.JSONDecodeError, TypeError):
        return []


def _extract_director(crew_list: list[dict[str, Any]]) -> str:
    """Extrai o nome do diretor a partir da lista de equipe técnica."""
    for member in crew_list:
        if member.get("job") == "Director" and member.get("name"):
            return str(member["name"])
    return "Não informado"


def _extract_top_cast(cast_list: list[dict[str, Any]], limit: int = 3) -> str:
    """Extrai os primeiros nomes do elenco principal para exibição no catálogo."""
    names = [str(item["name"]) for item in cast_list[:limit] if item.get("name")]
    return ", ".join(names) if names else "Não informado"


def validate_raw_files(
    movies_path: Path = MOVIES_CSV,
    credits_path: Path = CREDITS_CSV,
) -> None:
    """Verifica a existência dos arquivos CSV reais do TMDB 5000 na pasta data/."""
    missing = [p for p in (movies_path, credits_path) if not p.exists() or p.stat().st_size == 0]
    if missing:
        missing_names = ", ".join(p.name for p in missing)
        raise FileNotFoundError(
            f"Arquivo(s) ausente(s) em data/: {missing_names}. "
            f"Baixe o TMDB 5000 Movie Dataset em {KAGGLE_DATASET_URL} "
            "e coloque tmdb_5000_movies.csv e tmdb_5000_credits.csv na pasta data/."
        )


def load_raw_datasets(
    movies_path: Path = MOVIES_CSV,
    credits_path: Path = CREDITS_CSV,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Carrega os CSVs originais do TMDB 5000."""
    validate_raw_files(movies_path, credits_path)
    movies_df = pd.read_csv(movies_path)
    credits_df = pd.read_csv(credits_path)
    return movies_df, credits_df


def build_clean_dataset(
    movies_path: Path = MOVIES_CSV,
    credits_path: Path = CREDITS_CSV,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """
    Une movies e credits, audita inconsistências, cria a variável-alvo (ROI >= 2)
    e extrai exclusivamente atributos disponíveis antes do lançamento.
    """
    movies_df, credits_df = load_raw_datasets(movies_path, credits_path)

    initial_movies_rows = int(len(movies_df))
    initial_credits_rows = int(len(credits_df))

    # Auditoria inicial de colunas, tipos e valores ausentes na base bruta
    raw_dtypes = {col: str(dtype) for col, dtype in movies_df.dtypes.items()}
    raw_nulls = {col: int(movies_df[col].isnull().sum()) for col in movies_df.columns}
    raw_duplicates_id = int(movies_df.duplicated(subset=["id"]).sum())
    raw_duplicates_credits = int(credits_df.duplicated(subset=["movie_id"]).sum())

    # Remove eventuais duplicidades por id antes da junção
    movies_dedup = movies_df.drop_duplicates(subset=["id"]).copy()
    credits_dedup = credits_df.drop_duplicates(subset=["movie_id"]).rename(
        columns={"movie_id": "id", "title": "credits_title"}
    )

    merged = movies_dedup.merge(credits_dedup[["id", "cast", "crew"]], on="id", how="left")

    # Auditoria detalhada de valores inválidos antes da limpeza
    zero_budget_count = int((merged["budget"].fillna(0) == 0).sum())
    zero_revenue_count = int((merged["revenue"].fillna(0) == 0).sum())
    missing_budget_or_revenue = int(
        (merged["budget"].isnull() | merged["revenue"].isnull()).sum()
    )
    invalid_zero_mask = (merged["budget"] <= 0) | (merged["revenue"] <= 0)
    symbolic_low_mask = (~invalid_zero_mask) & (
        (merged["budget"] < MIN_VALID_BUDGET) | (merged["revenue"] < MIN_VALID_REVENUE)
    )
    symbolic_low_count = int(symbolic_low_mask.sum())

    # Mantém apenas registros com orçamento e receita válidos (>= MIN_VALID_*)
    valid_financial_mask = (
        merged["budget"].notnull()
        & merged["revenue"].notnull()
        & (merged["budget"] >= MIN_VALID_BUDGET)
        & (merged["revenue"] >= MIN_VALID_REVENUE)
    )
    df = merged[valid_financial_mask].copy()
    after_financial_count = int(len(df))

    # Parsing de data de lançamento (para mês e ano pré-lançamento)
    parsed_dates = pd.to_datetime(df["release_date"], errors="coerce")
    invalid_date_count = int(parsed_dates.isnull().sum())
    df["release_date_parsed"] = parsed_dates
    df = df[df["release_date_parsed"].notnull()].copy()
    df["release_year"] = df["release_date_parsed"].dt.year.astype(int)
    df["release_month"] = df["release_date_parsed"].dt.month.astype(int)

    # Verifica duração válida (runtime > 0); se ausente, contabiliza antes de tratar
    missing_runtime_after_fin = int(
        (df["runtime"].isnull() | (df["runtime"] <= 0)).sum()
    )
    # Remove registros sem runtime válido se forem residuais, mantendo auditoria transparente
    df = df[df["runtime"].notnull() & (df["runtime"] > 0)].copy()

    # Extração estruturada das colunas JSON (disponíveis no planejamento/pré-lançamento)
    parsed_genres = df["genres"].apply(_safe_parse_json_list)
    df["genre_count"] = parsed_genres.apply(len).astype(int)
    df["genres_list"] = parsed_genres.apply(
        lambda items: ", ".join(str(g["name"]) for g in items if g.get("name"))
    )
    df["primary_genre"] = parsed_genres.apply(
        lambda items: str(items[0]["name"]) if items and items[0].get("name") else "Sem gênero"
    )
    missing_genre_count = int((df["primary_genre"] == "Sem gênero").sum())

    parsed_countries = df["production_countries"].apply(_safe_parse_json_list)
    df["production_country"] = parsed_countries.apply(
        lambda items: str(items[0]["name"])
        if items and items[0].get("name")
        else "Não informado"
    )

    parsed_companies = df["production_companies"].apply(_safe_parse_json_list)
    df["production_company_count"] = parsed_companies.apply(len).astype(int)
    df["primary_company"] = parsed_companies.apply(
        lambda items: str(items[0]["name"])
        if items and items[0].get("name")
        else "Não informada"
    )

    parsed_cast = df["cast"].apply(_safe_parse_json_list)
    parsed_crew = df["crew"].apply(_safe_parse_json_list)
    df["cast_count"] = parsed_cast.apply(len).astype(int)
    df["crew_count"] = parsed_crew.apply(len).astype(int)
    df["director"] = parsed_crew.apply(_extract_director)
    df["top_cast"] = parsed_cast.apply(_extract_top_cast)

    # Garante preenchimento limpo de idioma original
    df["original_language"] = (
        df["original_language"].fillna("unknown").astype(str).str.strip()
    )

    # Checagem final de duplicidades por título + ano após junção
    duplicate_title_year = int(df.duplicated(subset=["title", "release_year"]).sum())
    if duplicate_title_year > 0:
        df = df.drop_duplicates(subset=["title", "release_year"]).copy()

    # Construção da variável-alvo (somente para rótulo; revenue e roi NÃO entram como features!)
    df["budget"] = df["budget"].astype(float)
    df["revenue"] = df["revenue"].astype(float)
    df["budget_log"] = np.log1p(df["budget"])
    df["roi"] = df["revenue"] / df["budget"]
    df[TARGET_COLUMN] = (df["roi"] >= ROI_THRESHOLD).astype(int)
    df["commercial_label"] = df[TARGET_COLUMN].map(CLASS_NAMES)

    df = df.reset_index(drop=True)

    # Colunas finais preservadas no CSV limpo (catálogo + modelagem)
    keep_columns = [
        "id",
        "title",
        "original_title",
        "overview",
        "tagline",
        "release_date",
        "release_year",
        "release_month",
        "runtime",
        "budget",
        "budget_log",
        "revenue",
        "roi",
        TARGET_COLUMN,
        "commercial_label",
        "primary_genre",
        "genres_list",
        "genre_count",
        "original_language",
        "production_country",
        "primary_company",
        "production_company_count",
        "cast_count",
        "crew_count",
        "director",
        "top_cast",
    ]
    df_clean = df[keep_columns].copy()

    audit_summary = {
        "initial_movies_rows": initial_movies_rows,
        "initial_credits_rows": initial_credits_rows,
        "raw_columns_count": int(movies_df.shape[1]),
        "raw_dtypes": raw_dtypes,
        "raw_nulls": raw_nulls,
        "raw_duplicates_id": raw_duplicates_id,
        "raw_duplicates_credits": raw_duplicates_credits,
        "zero_budget_count": zero_budget_count,
        "zero_revenue_count": zero_revenue_count,
        "missing_budget_or_revenue": missing_budget_or_revenue,
        "symbolic_low_values_removed": symbolic_low_count,
        "min_valid_budget_rule": MIN_VALID_BUDGET,
        "min_valid_revenue_rule": MIN_VALID_REVENUE,
        "rows_after_financial_filter": after_financial_count,
        "invalid_release_date_removed": invalid_date_count,
        "invalid_runtime_removed": missing_runtime_after_fin,
        "duplicate_title_year_removed": duplicate_title_year,
        "missing_genre_after_clean": missing_genre_count,
        "final_rows": int(len(df_clean)),
        "total_removed_rows": int(initial_movies_rows - len(df_clean)),
        "roi_threshold": ROI_THRESHOLD,
    }

    return df_clean, audit_summary
