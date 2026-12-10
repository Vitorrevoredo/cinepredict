"""Análise exploratória, pipelines de pré-processamento e divisão estratificada 80/20."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from config import (
    ALL_MODEL_FEATURES,
    CATEGORICAL_FEATURES,
    CHARTS_DIR,
    CLASS_NAMES,
    NUMERIC_FEATURES,
    RANDOM_STATE,
    ROI_THRESHOLD,
    TARGET_COLUMN,
    TEST_SIZE,
)

# Paleta editorial do CinePredict aplicada aos gráficos
BG_CREAM = "#F7F4EE"
TEXT_DARK = "#24231F"
OLIVE = "#626B45"
WINE = "#743F43"
SAND = "#B8AE9B"
MUTED_BORDER = "#D9D2C5"

FEATURE_LABELS_PT = {
    "budget": "Orçamento (USD)",
    "budget_log": "Log(Orçamento)",
    "runtime": "Duração (min)",
    "release_month": "Mês de lançamento",
    "release_year": "Ano de lançamento",
    "genre_count": "Qtd. de gêneros",
    "cast_count": "Tamanho do elenco",
    "crew_count": "Tamanho da equipe",
    "production_company_count": "Qtd. de produtoras",
    "primary_genre": "Gênero principal",
    "original_language": "Idioma original",
    "production_country": "País de produção",
}


def _apply_editorial_style(ax: plt.Axes) -> None:
    """Padroniza estilo editorial limpo sem excessos visuais."""
    ax.set_facecolor(BG_CREAM)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(MUTED_BORDER)
    ax.spines["bottom"].set_color(MUTED_BORDER)
    ax.tick_params(colors=TEXT_DARK, labelsize=9)
    ax.xaxis.label.set_color(TEXT_DARK)
    ax.yaxis.label.set_color(TEXT_DARK)
    ax.title.set_color(TEXT_DARK)
    ax.grid(axis="y", color=MUTED_BORDER, linestyle="--", linewidth=0.6, alpha=0.7)


def split_features_target(
    df_clean: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Divide os dados em 80% treino e 20% teste com estratificação e random_state=42."""
    X = df_clean[ALL_MODEL_FEATURES].copy()
    y = df_clean[TARGET_COLUMN].astype(int).copy()

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y,
    )
    return X_train, X_test, y_train, y_test


def build_preprocessor(scale_numeric: bool = True) -> ColumnTransformer:
    """
    Constrói o ColumnTransformer ajustado exclusivamente no treino.

    - Numéricos: SimpleImputer(median) + StandardScaler (quando scale_numeric=True).
    - Categóricos: SimpleImputer(most_frequent) + OneHotEncoder(min_frequency=15).
    """
    numeric_steps: list[tuple[str, Any]] = [
        ("imputer", SimpleImputer(strategy="median")),
    ]
    if scale_numeric:
        numeric_steps.append(("scaler", StandardScaler()))

    numeric_pipeline = Pipeline(steps=numeric_steps)

    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            (
                "encoder",
                OneHotEncoder(
                    handle_unknown="ignore",
                    min_frequency=15,
                    sparse_output=False,
                ),
            ),
        ]
    )

    return ColumnTransformer(
        transformers=[
            ("num", numeric_pipeline, NUMERIC_FEATURES),
            ("cat", categorical_pipeline, CATEGORICAL_FEATURES),
        ],
        verbose_feature_names_out=True,
    )


def _format_feature_names(raw_names: list[str]) -> list[str]:
    """Converte nomes técnicos do ColumnTransformer para rótulos legíveis."""
    formatted = []
    for name in raw_names:
        clean = name.replace("num__", "").replace("cat__", "")
        for col_key, col_pt in FEATURE_LABELS_PT.items():
            if clean == col_key:
                clean = col_pt
                break
            if clean.startswith(f"{col_key}_"):
                val = clean[len(col_key) + 1 :]
                clean = f"{col_pt}: {val}"
                break
        formatted.append(clean)
    return formatted


def run_exploratory_analysis(
    df_clean: pd.DataFrame,
    audit_summary: dict[str, Any],
    charts_dir: Path = CHARTS_DIR,
) -> dict[str, Any]:
    """Executa análise exploratória completa e gera gráficos reais na pasta results/charts."""
    charts_dir.mkdir(parents=True, exist_ok=True)
    plt.rcParams["figure.facecolor"] = BG_CREAM
    plt.rcParams["axes.facecolor"] = BG_CREAM

    # Estatísticas descritivas das variáveis numéricas
    stats_cols = NUMERIC_FEATURES + ["revenue", "roi"]
    desc = df_clean[stats_cols].describe().round(4)
    descriptive_stats = {}
    labels_with_targets = {
        **FEATURE_LABELS_PT,
        "revenue": "Receita (USD — apenas alvo)",
        "roi": "ROI simplificado (Receita/Orçamento)",
    }
    for col in stats_cols:
        descriptive_stats[col] = {
            "label": labels_with_targets[col],
            "count": int(desc.loc["count", col]),
            "mean": float(desc.loc["mean", col]),
            "std": float(desc.loc["std", col]),
            "min": float(desc.loc["min", col]),
            "q25": float(desc.loc["25%", col]),
            "median": float(desc.loc["50%", col]),
            "q75": float(desc.loc["75%", col]),
            "max": float(desc.loc["max", col]),
        }

    # Distribuição das classes
    class_counts = df_clean[TARGET_COLUMN].value_counts().sort_index()
    total_rows = len(df_clean)
    class_distribution = {
        CLASS_NAMES[int(k)]: {
            "count": int(v),
            "percentage": round(float(v) / total_rows * 100.0, 2),
        }
        for k, v in class_counts.items()
    }

    # Desempenho por gênero principal
    genre_stats_df = (
        df_clean.groupby("primary_genre")
        .agg(
            count=("id", "count"),
            success_rate=(TARGET_COLUMN, "mean"),
            median_budget=("budget", "median"),
            median_revenue=("revenue", "median"),
            median_roi=("roi", "median"),
        )
        .sort_values("count", ascending=False)
    )
    genre_performance = [
        {
            "genre": str(genre),
            "count": int(row["count"]),
            "success_rate_pct": round(float(row["success_rate"]) * 100.0, 2),
            "median_budget_m": round(float(row["median_budget"]) / 1e6, 2),
            "median_revenue_m": round(float(row["median_revenue"]) / 1e6, 2),
            "median_roi": round(float(row["median_roi"]), 2),
        }
        for genre, row in genre_stats_df.iterrows()
    ]

    # Distribuição anual (últimas décadas / anos com maior volume)
    yearly_df = (
        df_clean.groupby("release_year")
        .agg(
            count=("id", "count"),
            success_rate=(TARGET_COLUMN, "mean"),
            median_budget=("budget", "median"),
            median_revenue=("revenue", "median"),
        )
        .sort_index()
    )
    yearly_summary = [
        {
            "year": int(year),
            "count": int(row["count"]),
            "success_rate_pct": round(float(row["success_rate"]) * 100.0, 2),
            "median_budget_m": round(float(row["median_budget"]) / 1e6, 2),
            "median_revenue_m": round(float(row["median_revenue"]) / 1e6, 2),
        }
        for year, row in yearly_df.iterrows()
    ]

    # Matriz de correlação entre atributos numéricos pré-lançamento
    corr_df = df_clean[NUMERIC_FEATURES].corr().round(4)
    budget_revenue_corr = round(
        float(df_clean["budget"].corr(df_clean["revenue"])), 4
    )
    budget_log_revenue_corr = round(
        float(np.log1p(df_clean["budget"]).corr(np.log1p(df_clean["revenue"]))), 4
    )

    # --- GRÁFICO 1: Distribuição das classes ---
    fig, ax = plt.subplots(figsize=(6.8, 4.2))
    labels = [CLASS_NAMES[0], CLASS_NAMES[1]]
    values = [int(class_counts.get(0, 0)), int(class_counts.get(1, 0))]
    bars = ax.bar(labels, values, color=[WINE, OLIVE], width=0.5, edgecolor=TEXT_DARK, linewidth=0.8)
    _apply_editorial_style(ax)
    ax.set_title("Distribuição das Classes (Critério: ROI >= 2,0)", fontsize=12, fontweight="bold", pad=12)
    ax.set_ylabel("Quantidade de filmes")
    ax.set_ylim(0, max(values) * 1.18)
    for bar, val in zip(bars, values):
        pct = val / total_rows * 100.0
        ax.text(
            bar.get_x() + bar.get_width() / 2.0,
            val + max(values) * 0.02,
            f"{val} ({pct:.1f}%)",
            ha="center",
            va="bottom",
            fontsize=9.5,
            fontweight="bold",
            color=TEXT_DARK,
        )
    fig.tight_layout()
    fig.savefig(charts_dir / "eda_class_distribution.png", dpi=150)
    plt.close(fig)

    # --- GRÁFICO 2: Desempenho por gênero (Top 10 gêneros) ---
    top_genres = genre_stats_df.head(10).iloc[::-1]
    fig, ax = plt.subplots(figsize=(8.2, 5.0))
    y_pos = np.arange(len(top_genres))
    rates = top_genres["success_rate"].values * 100.0
    bars = ax.barh(y_pos, rates, color=OLIVE, height=0.6, edgecolor=TEXT_DARK, linewidth=0.6)
    _apply_editorial_style(ax)
    ax.grid(axis="x", color=MUTED_BORDER, linestyle="--", linewidth=0.6, alpha=0.7)
    ax.grid(axis="y", visible=False)
    ax.set_yticks(y_pos)
    ax.set_yticklabels([f"{g} (n={int(c)})" for g, c in zip(top_genres.index, top_genres["count"])])
    ax.set_xlabel("Taxa de Sucesso Comercial (%)")
    ax.set_xlim(0, 100)
    ax.set_title("Taxa de Sucesso Comercial nos 10 Gêneros Mais Frequentes", fontsize=12, fontweight="bold", pad=12)
    for bar, rate in zip(bars, rates):
        ax.text(
            rate + 1.5,
            bar.get_y() + bar.get_height() / 2.0,
            f"{rate:.1f}%",
            va="center",
            fontsize=8.5,
            color=TEXT_DARK,
        )
    fig.tight_layout()
    fig.savefig(charts_dir / "eda_genre_performance.png", dpi=150)
    plt.close(fig)

    # --- GRÁFICO 3: Distribuição dos orçamentos (escala log10 em milhões USD) ---
    fig, ax = plt.subplots(figsize=(7.6, 4.4))
    for cls_id, label, color in [(0, CLASS_NAMES[0], WINE), (1, CLASS_NAMES[1], OLIVE)]:
        subset = df_clean[df_clean[TARGET_COLUMN] == cls_id]["budget"] / 1e6
        ax.hist(
            np.log10(subset),
            bins=24,
            alpha=0.58,
            label=label,
            color=color,
            edgecolor=BG_CREAM,
        )
    _apply_editorial_style(ax)
    ticks = [-2, -1, 0, 1, 2, 2.5]
    tick_labels = ["$0.01M", "$0.1M", "$1M", "$10M", "$100M", "$316M"]
    ax.set_xticks(ticks)
    ax.set_xticklabels(tick_labels)
    ax.set_title("Distribuição dos Orçamentos de Produção (Escala Logarítmica)", fontsize=12, fontweight="bold", pad=12)
    ax.set_xlabel("Orçamento (USD)")
    ax.set_ylabel("Número de filmes")
    ax.legend(frameon=True, facecolor=BG_CREAM, edgecolor=MUTED_BORDER)
    fig.tight_layout()
    fig.savefig(charts_dir / "eda_budget_distribution.png", dpi=150)
    plt.close(fig)

    # --- GRÁFICO 4: Distribuição das receitas (escala log10) ---
    fig, ax = plt.subplots(figsize=(7.6, 4.4))
    for cls_id, label, color in [(0, CLASS_NAMES[0], WINE), (1, CLASS_NAMES[1], OLIVE)]:
        subset = df_clean[df_clean[TARGET_COLUMN] == cls_id]["revenue"] / 1e6
        ax.hist(
            np.log10(subset),
            bins=26,
            alpha=0.58,
            label=label,
            color=color,
            edgecolor=BG_CREAM,
        )
    _apply_editorial_style(ax)
    ax.set_xticks([-2, -1, 0, 1, 2, 3])
    ax.set_xticklabels(["$0.01M", "$0.1M", "$1M", "$10M", "$100M", "$1B"])
    ax.set_title("Distribuição das Receitas Brutas (Escala Logarítmica)", fontsize=12, fontweight="bold", pad=12)
    ax.set_xlabel("Receita bruta (USD)")
    ax.set_ylabel("Número de filmes")
    ax.legend(frameon=True, facecolor=BG_CREAM, edgecolor=MUTED_BORDER)
    fig.tight_layout()
    fig.savefig(charts_dir / "eda_revenue_distribution.png", dpi=150)
    plt.close(fig)

    # --- GRÁFICO 5: Relação entre Orçamento e Receita com linha ROI = 2.0 ---
    fig, ax = plt.subplots(figsize=(7.6, 5.2))
    for cls_id, label, color in [(0, CLASS_NAMES[0], WINE), (1, CLASS_NAMES[1], OLIVE)]:
        subset = df_clean[df_clean[TARGET_COLUMN] == cls_id]
        ax.scatter(
            subset["budget"] / 1e6,
            subset["revenue"] / 1e6,
            alpha=0.45,
            s=18,
            color=color,
            label=label,
            edgecolors="none",
        )
    x_line = np.logspace(-3, 2.6, 100)
    ax.plot(
        x_line,
        ROI_THRESHOLD * x_line,
        linestyle="--",
        color=TEXT_DARK,
        linewidth=1.3,
        label="Limiar ROI = 2,0x",
    )
    ax.set_xscale("log")
    ax.set_yscale("log")
    _apply_editorial_style(ax)
    ax.set_title("Relação entre Orçamento e Receita (Escala Log-Log)", fontsize=12, fontweight="bold", pad=12)
    ax.set_xlabel("Orçamento (milhões de USD)")
    ax.set_ylabel("Receita bruta (milhões de USD)")
    ax.legend(frameon=True, facecolor=BG_CREAM, edgecolor=MUTED_BORDER)
    fig.tight_layout()
    fig.savefig(charts_dir / "eda_budget_vs_revenue.png", dpi=150)
    plt.close(fig)

    # --- GRÁFICO 6: Evolução temporal (1980 em diante para leitura nítida) ---
    recent_years = yearly_df[yearly_df.index >= 1980]
    fig, ax1 = plt.subplots(figsize=(8.6, 4.4))
    _apply_editorial_style(ax1)
    ax1.bar(
        recent_years.index,
        recent_years["count"],
        color=SAND,
        alpha=0.75,
        label="Qtd. de filmes",
    )
    ax1.set_xlabel("Ano de lançamento")
    ax1.set_ylabel("Quantidade de filmes", color=TEXT_DARK)
    ax2 = ax1.twinx()
    ax2.plot(
        recent_years.index,
        recent_years["success_rate"] * 100.0,
        color=WINE,
        linewidth=2.0,
        marker="o",
        markersize=3,
        label="Taxa de sucesso (%)",
    )
    ax2.set_ylabel("Taxa de sucesso comercial (%)", color=WINE)
    ax2.set_ylim(0, 100)
    ax2.spines["top"].set_visible(False)
    ax1.set_title("Volume de Lançamentos e Taxa de Sucesso por Ano (1980–2016)", fontsize=12, fontweight="bold", pad=12)
    fig.tight_layout()
    fig.savefig(charts_dir / "eda_yearly_trend.png", dpi=150)
    plt.close(fig)

    # --- GRÁFICO 7: Matriz de correlação ---
    fig, ax = plt.subplots(figsize=(8.4, 6.6))
    short_labels = [FEATURE_LABELS_PT[c] for c in NUMERIC_FEATURES]
    cmap = sns.diverging_palette(15, 100, s=45, l=45, as_cmap=True)
    sns.heatmap(
        corr_df,
        annot=True,
        fmt=".2f",
        cmap=cmap,
        center=0,
        vmin=-1,
        vmax=1,
        xticklabels=short_labels,
        yticklabels=short_labels,
        linewidths=0.5,
        ax=ax,
    )
    ax.set_title("Matriz de Correlação dos Atributos Numéricos Pré-Lançamento", fontsize=12, fontweight="bold", pad=12)
    plt.xticks(rotation=30, ha="right", fontsize=8.5)
    plt.yticks(rotation=0, fontsize=8.5)
    fig.tight_layout()
    fig.savefig(charts_dir / "eda_correlation_matrix.png", dpi=150)
    plt.close(fig)

    top_languages = [
        {"language": str(lang), "count": int(cnt)}
        for lang, cnt in df_clean["original_language"].value_counts().head(8).items()
    ]
    top_countries = [
        {"country": str(ctry), "count": int(cnt)}
        for ctry, cnt in df_clean["production_country"].value_counts().head(8).items()
    ]

    return {
        "audit": audit_summary,
        "n_model_features_raw": len(ALL_MODEL_FEATURES),
        "numeric_features": NUMERIC_FEATURES,
        "categorical_features": CATEGORICAL_FEATURES,
        "class_distribution": class_distribution,
        "descriptive_stats": descriptive_stats,
        "genre_performance": genre_performance,
        "yearly_summary": yearly_summary,
        "correlation_matrix": corr_df.to_dict(),
        "budget_revenue_pearson": budget_revenue_corr,
        "budget_log_revenue_pearson": budget_log_revenue_corr,
        "top_languages": top_languages,
        "top_countries": top_countries,
        "charts": {
            "class_distribution": "charts/eda_class_distribution.png",
            "genre_performance": "charts/eda_genre_performance.png",
            "budget_distribution": "charts/eda_budget_distribution.png",
            "revenue_distribution": "charts/eda_revenue_distribution.png",
            "budget_vs_revenue": "charts/eda_budget_vs_revenue.png",
            "yearly_trend": "charts/eda_yearly_trend.png",
            "correlation_matrix": "charts/eda_correlation_matrix.png",
        },
    }


def build_feature_profile(df_clean: pd.DataFrame) -> dict[str, Any]:
    """Constrói metadados dos campos do formulário e estatísticas para perfil comparativo."""
    genres = sorted(df_clean["primary_genre"].unique().tolist())

    lang_counts = df_clean["original_language"].value_counts()
    languages = sorted(lang_counts[lang_counts >= 3].index.tolist())
    if "en" not in languages and "en" in df_clean["original_language"].values:
        languages.insert(0, "en")

    country_counts = df_clean["production_country"].value_counts()
    countries = sorted(country_counts[country_counts >= 3].index.tolist())

    class_medians = {}
    for cls_id, cls_name in CLASS_NAMES.items():
        subset = df_clean[df_clean[TARGET_COLUMN] == cls_id]
        class_medians[str(cls_id)] = {
            "label": cls_name,
            "median_budget": round(float(subset["budget"].median()), 2),
            "median_runtime": round(float(subset["runtime"].median()), 1),
            "median_release_year": int(subset["release_year"].median()),
            "median_genre_count": int(subset["genre_count"].median()),
            "median_cast_count": int(subset["cast_count"].median()),
            "median_crew_count": int(subset["crew_count"].median()),
            "median_company_count": int(subset["production_company_count"].median()),
        }

    overall_quantiles = {}
    for col in ["budget", "runtime", "release_year", "genre_count"]:
        overall_quantiles[col] = {
            "min": float(df_clean[col].min()),
            "q25": float(df_clean[col].quantile(0.25)),
            "median": float(df_clean[col].median()),
            "q75": float(df_clean[col].quantile(0.75)),
            "max": float(df_clean[col].max()),
        }

    return {
        "genres": genres,
        "languages": languages,
        "countries": countries,
        "class_medians": class_medians,
        "overall_quantiles": overall_quantiles,
        "defaults": {
            "genre_count": int(df_clean["genre_count"].median()),
            "cast_count": int(df_clean["cast_count"].median()),
            "crew_count": int(df_clean["crew_count"].median()),
            "production_company_count": int(df_clean["production_company_count"].median()),
        },
    }


def extract_historical_examples(df_clean: pd.DataFrame) -> list[dict[str, Any]]:
    """Seleciona exemplos históricos reais da base (sucesso e baixo retorno) para o formulário."""
    preferred_titles = [
        "Inception",
        "Whiplash",
        "Treasure Planet",
        "The Lone Ranger",
    ]
    selected = []
    used_ids = set()

    for title in preferred_titles:
        match = df_clean[df_clean["title"] == title]
        if not match.empty:
            row = match.iloc[0]
            used_ids.add(int(row["id"]))
            selected.append(row)

    # Garante pelo menos 2 sucessos e 2 baixos retornos mesmo se títulos mudarem
    for cls_id in (1, 0):
        subset = df_clean[df_clean[TARGET_COLUMN] == cls_id]
        for _, row in subset.iterrows():
            if len([r for r in selected if int(r[TARGET_COLUMN]) == cls_id]) >= 2:
                break
            if int(row["id"]) not in used_ids:
                used_ids.add(int(row["id"]))
                selected.append(row)

    examples = []
    for row in selected[:4]:
        examples.append(
            {
                "id": int(row["id"]),
                "title": str(row["title"]),
                "release_year": int(row["release_year"]),
                "release_month": int(row["release_month"]),
                "budget": int(round(float(row["budget"]))),
                "revenue": int(round(float(row["revenue"]))),
                "roi": round(float(row["roi"]), 2),
                "actual_class": int(row[TARGET_COLUMN]),
                "actual_label": str(row["commercial_label"]),
                "primary_genre": str(row["primary_genre"]),
                "runtime": int(round(float(row["runtime"]))),
                "original_language": str(row["original_language"]),
                "production_country": str(row["production_country"]),
                "genre_count": int(row["genre_count"]),
                "cast_count": int(row["cast_count"]),
                "crew_count": int(row["crew_count"]),
                "production_company_count": int(row["production_company_count"]),
            }
        )
    return examples
