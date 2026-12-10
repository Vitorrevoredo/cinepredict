"""Script principal de treinamento, análise exploratória e avaliação do CinePredict."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from config import (
    CHARTS_DIR,
    CLEAN_DATA_PARQUET_OR_CSV,
    EDA_SUMMARY_PATH,
    EXAMPLES_PATH,
    FEATURE_PROFILE_PATH,
    METRICS_DIR,
    METRICS_SUMMARY_PATH,
    MODELS_DIR,
    REPORTS_DIR,
    TECHNICAL_REPORT_JSON,
)
from src.data_loader import build_clean_dataset
from src.evaluation import evaluate_all_models
from src.preprocessing import (
    build_feature_profile,
    extract_historical_examples,
    run_exploratory_analysis,
    split_features_target,
)
from src.training import train_and_save_all_models


def _save_json(data: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


def run_training_pipeline() -> dict[str, Any]:
    """Executa todas as etapas científicas de forma reproduzível e independente da interface web."""
    print("[1/5] Carregando e validando TMDB 5000 Movie Dataset...")
    df_clean, audit_summary = build_clean_dataset()
    CLEAN_DATA_PARQUET_OR_CSV.parent.mkdir(parents=True, exist_ok=True)
    df_clean.to_csv(CLEAN_DATA_PARQUET_OR_CSV, index=False)
    print(
        f"      Registros iniciais: {audit_summary['initial_movies_rows']} | "
        f"Registros após limpeza: {audit_summary['final_rows']}"
    )

    print("[2/5] Executando análise exploratória e gerando gráficos reais...")
    eda_summary = run_exploratory_analysis(df_clean, audit_summary, charts_dir=CHARTS_DIR)
    feature_profile = build_feature_profile(df_clean)
    examples = extract_historical_examples(df_clean)

    _save_json(eda_summary, EDA_SUMMARY_PATH)
    _save_json(feature_profile, FEATURE_PROFILE_PATH)
    _save_json(examples, EXAMPLES_PATH)

    print("[3/5] Dividindo dados em 80% treino / 20% teste (estratificado, random_state=42)...")
    X_train, X_test, y_train, y_test = split_features_target(df_clean)
    print(f"      Treino: {len(X_train)} filmes | Teste: {len(X_test)} filmes")

    print("[4/5] Treinando KNN, Árvore de Decisão, Naive Bayes e SVM (somente no treino)...")
    trained_models, training_summaries = train_and_save_all_models(
        X_train, y_train, models_dir=MODELS_DIR, charts_dir=CHARTS_DIR
    )

    print("[5/5] Avaliando os quatro modelos no conjunto de teste e gerando matrizes/ROC...")
    evaluation_summary = evaluate_all_models(
        trained_models=trained_models,
        training_summaries=training_summaries,
        X_train=X_train,
        X_test=X_test,
        y_train=y_train,
        y_test=y_test,
        charts_dir=CHARTS_DIR,
    )

    METRICS_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    _save_json(evaluation_summary, METRICS_SUMMARY_PATH)
    _save_json(
        {
            "eda": eda_summary,
            "evaluation": evaluation_summary,
        },
        TECHNICAL_REPORT_JSON,
    )

    print("\n=== RESUMO REAL NO CONJUNTO DE TESTE ===")
    for key in ["knn", "decision_tree", "naive_bayes", "svm"]:
        m = evaluation_summary["models"][key]["metrics"]
        name = evaluation_summary["models"][key]["short_name"]
        print(
            f"  {name:18s} | Acc={m['accuracy']:.4f} | Prec(M)={m['precision_macro']:.4f} | "
            f"Rec(M)={m['recall_macro']:.4f} | F1(M)={m['f1_macro']:.4f} | AUC={m['roc_auc']:.4f}"
        )
    best = evaluation_summary["best_model"]
    print(f"\nMelhor modelo segundo os critérios científicos: {best['best_model_name']}")
    return evaluation_summary


if __name__ == "__main__":
    run_training_pipeline()
