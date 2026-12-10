"""Configurações centrais do projeto CinePredict."""

import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent

DATA_DIR = Path(os.getenv("CINEPREDICT_DATA_DIR", BASE_DIR / "data")).expanduser().resolve()
MODELS_DIR = Path(os.getenv("CINEPREDICT_MODELS_DIR", BASE_DIR / "models")).expanduser().resolve()
RESULTS_DIR = Path(os.getenv("CINEPREDICT_RESULTS_DIR", BASE_DIR / "results")).expanduser().resolve()
METRICS_DIR = RESULTS_DIR / "metrics"
CHARTS_DIR = RESULTS_DIR / "charts"
REPORTS_DIR = RESULTS_DIR / "reports"

ENVIRONMENT = os.getenv("CINEPREDICT_ENV", "development").strip().lower()
FLASK_HOST = os.getenv("CINEPREDICT_HOST", "127.0.0.1").strip()
FLASK_PORT = int(os.getenv("CINEPREDICT_PORT", "5000"))
FLASK_DEBUG = os.getenv("CINEPREDICT_DEBUG", "false").strip().lower() in {"1", "true", "yes", "on"}
LOG_LEVEL = os.getenv("CINEPREDICT_LOG_LEVEL", "INFO").strip().upper()

MOVIES_CSV = DATA_DIR / "tmdb_5000_movies.csv"
CREDITS_CSV = DATA_DIR / "tmdb_5000_credits.csv"

CLEAN_DATA_PARQUET_OR_CSV = RESULTS_DIR / "movies_clean.csv"
METRICS_SUMMARY_PATH = METRICS_DIR / "metrics_summary.json"
EDA_SUMMARY_PATH = METRICS_DIR / "eda_summary.json"
FEATURE_PROFILE_PATH = METRICS_DIR / "feature_profile.json"
EXAMPLES_PATH = METRICS_DIR / "historical_examples.json"
TECHNICAL_REPORT_JSON = REPORTS_DIR / "evaluation_report.json"

KAGGLE_DATASET_URL = "https://www.kaggle.com/datasets/tmdb/tmdb-movie-metadata"

RANDOM_STATE = 42
TEST_SIZE = 0.20
CV_FOLDS = 5

# Critério de classificação da variável-alvo: ROI simplificado = Receita / Orçamento
ROI_THRESHOLD = 2.0

# Limite mínimo para descartar registros com valores simbólicos/irrisórios no TMDB (ex.: orçamento = $1)
# Documentado explicitamente no relatório e na auditoria de limpeza.
MIN_VALID_BUDGET = 1000.0
MIN_VALID_REVENUE = 1000.0

TARGET_COLUMN = "commercial_success"
CLASS_NAMES = {
    0: "Baixo retorno comercial",
    1: "Sucesso comercial",
}

# Somente atributos disponíveis ANTES do lançamento (prevenção de data leakage)
NUMERIC_FEATURES = [
    "budget",
    "budget_log",
    "runtime",
    "release_month",
    "release_year",
    "genre_count",
    "cast_count",
    "crew_count",
    "production_company_count",
]

CATEGORICAL_FEATURES = [
    "primary_genre",
    "original_language",
    "production_country",
]

ALL_MODEL_FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES

MODEL_SPECS = {
    "knn": {
        "key": "knn",
        "name": "KNN (K-Nearest Neighbors)",
        "short_name": "KNN",
        "filename": "knn_pipeline.joblib",
        "is_extra": False,
    },
    "decision_tree": {
        "key": "decision_tree",
        "name": "Árvore de Decisão",
        "short_name": "Árvore de Decisão",
        "filename": "decision_tree_pipeline.joblib",
        "is_extra": False,
    },
    "naive_bayes": {
        "key": "naive_bayes",
        "name": "Naive Bayes (GaussianNB)",
        "short_name": "Naive Bayes",
        "filename": "naive_bayes_pipeline.joblib",
        "is_extra": False,
    },
    "svm": {
        "key": "svm",
        "name": "SVM (Support Vector Machine — Kernel RBF)",
        "short_name": "SVM (Extra)",
        "filename": "svm_pipeline.joblib",
        "is_extra": True,
    },
}

MONTH_NAMES_PT = {
    1: "Janeiro",
    2: "Fevereiro",
    3: "Março",
    4: "Abril",
    5: "Maio",
    6: "Junho",
    7: "Julho",
    8: "Agosto",
    9: "Setembro",
    10: "Outubro",
    11: "Novembro",
    12: "Dezembro",
}
