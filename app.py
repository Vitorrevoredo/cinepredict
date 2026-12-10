"""Aplicação web Flask do CinePredict — carrega artefatos e modelos já treinados."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import pandas as pd
from flask import Flask, abort, jsonify, render_template, request, send_from_directory

from config import (
    CLEAN_DATA_PARQUET_OR_CSV,
    EDA_SUMMARY_PATH,
    EXAMPLES_PATH,
    FEATURE_PROFILE_PATH,
    FLASK_DEBUG,
    FLASK_HOST,
    FLASK_PORT,
    METRICS_SUMMARY_PATH,
    MONTH_NAMES_PT,
    RESULTS_DIR,
)
from src.prediction import (
    load_feature_profile,
    load_trained_models,
    predict_with_models,
    validate_prediction_payload,
)


def _load_json(path: Path) -> Any:
    if not path.exists():
        raise FileNotFoundError(
            f"Arquivo de resultados '{path.name}' não encontrado. "
            "Execute 'python train.py' antes de iniciar o servidor."
        )
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def _format_currency(value: float | int) -> str:
    return f"US$ {value:,.0f}".replace(",", ".")


def create_app() -> Flask:
    """Fábrica da aplicação Flask carregando modelos e métricas pré-calculadas."""
    app = Flask(__name__)

    models = load_trained_models()
    metrics_summary = _load_json(METRICS_SUMMARY_PATH)
    eda_summary = _load_json(EDA_SUMMARY_PATH)
    feature_profile = load_feature_profile(FEATURE_PROFILE_PATH)
    historical_examples = _load_json(EXAMPLES_PATH)

    if not CLEAN_DATA_PARQUET_OR_CSV.exists():
        raise FileNotFoundError(
            "Base limpa 'movies_clean.csv' não encontrada. Execute 'python train.py'."
        )
    catalog_df = pd.read_csv(CLEAN_DATA_PARQUET_OR_CSV)

    app.jinja_env.filters["usd"] = _format_currency

    @app.route("/")
    def index():
        return render_template(
            "index.html",
            active_page="index",
            eda=eda_summary,
            metrics=metrics_summary,
        )

    @app.route("/arquivo")
    def arquivo():
        query = request.args.get("q", "").strip()
        genre = request.args.get("genre", "").strip()
        year_from = request.args.get("year_from", "").strip()
        year_to = request.args.get("year_to", "").strip()
        status = request.args.get("status", "").strip()
        sort_by = request.args.get("sort", "revenue_desc").strip()
        try:
            page = max(1, int(request.args.get("page", 1)))
        except ValueError:
            page = 1

        per_page = 18
        filtered = catalog_df

        if query:
            q_lower = query.lower()
            mask = (
                filtered["title"].fillna("").str.lower().str.contains(q_lower, regex=False)
                | filtered["director"].fillna("").str.lower().str.contains(q_lower, regex=False)
                | filtered["top_cast"].fillna("").str.lower().str.contains(q_lower, regex=False)
            )
            filtered = filtered[mask]

        if genre:
            filtered = filtered[
                filtered["genres_list"].fillna("").str.contains(genre, case=False, regex=False)
            ]

        if year_from.isdigit():
            filtered = filtered[filtered["release_year"] >= int(year_from)]

        if year_to.isdigit():
            filtered = filtered[filtered["release_year"] <= int(year_to)]

        if status in ("0", "1"):
            filtered = filtered[filtered["commercial_success"] == int(status)]

        sort_map = {
            "revenue_desc": ("revenue", False),
            "budget_desc": ("budget", False),
            "roi_desc": ("roi", False),
            "year_desc": ("release_year", False),
            "title_asc": ("title", True),
        }
        sort_col, ascending = sort_map.get(sort_by, ("revenue", False))
        filtered = filtered.sort_values(by=sort_col, ascending=ascending)

        total_items = int(len(filtered))
        total_pages = max(1, math.ceil(total_items / per_page))
        page = min(page, total_pages)
        start = (page - 1) * per_page
        end = start + per_page

        movies_page = filtered.iloc[start:end].to_dict(orient="records")

        all_genres = sorted(
            {
                g.strip()
                for g_list in catalog_df["genres_list"].dropna()
                for g in str(g_list).split(",")
                if g.strip()
            }
        )

        return render_template(
            "arquivo.html",
            active_page="arquivo",
            movies=movies_page,
            all_genres=all_genres,
            total_items=total_items,
            page=page,
            total_pages=total_pages,
            filters={
                "q": query,
                "genre": genre,
                "year_from": year_from,
                "year_to": year_to,
                "status": status,
                "sort": sort_by,
            },
            year_bounds={
                "min": int(catalog_df["release_year"].min()),
                "max": int(catalog_df["release_year"].max()),
            },
        )

    @app.route("/laboratorio")
    def laboratorio():
        return render_template(
            "laboratorio.html",
            active_page="laboratorio",
            profile=feature_profile,
            examples=historical_examples,
            months=MONTH_NAMES_PT,
            best_model=metrics_summary["best_model"],
        )

    @app.route("/estudos")
    def estudos():
        return render_template(
            "estudos.html",
            active_page="estudos",
            eda=eda_summary,
            profile=feature_profile,
        )

    @app.route("/pesquisa")
    def pesquisa():
        return render_template(
            "pesquisa.html",
            active_page="pesquisa",
            metrics=metrics_summary,
            eda=eda_summary,
        )

    @app.route("/results/<path:filename>")
    def serve_results(filename: str):
        safe_target = (RESULTS_DIR / filename).resolve()
        if not str(safe_target).startswith(str(RESULTS_DIR.resolve())) or not safe_target.exists():
            abort(404)
        return send_from_directory(RESULTS_DIR, filename)

    @app.route("/api/health", methods=["GET"])
    def api_health():
        return jsonify(
            {
                "status": "ok",
                "models_loaded": sorted(models.keys()),
                "catalog_rows": int(len(catalog_df)),
                "best_model": metrics_summary["best_model"]["best_model_key"],
            }
        )

    @app.route("/api/predict", methods=["POST"])
    def api_predict():
        payload = request.get_json(silent=True)
        if not isinstance(payload, dict):
            return jsonify({"error": "Corpo JSON inválido."}), 400

        selected_model = str(payload.get("model", "compare")).strip()
        allowed_modes = {"compare", "knn", "decision_tree", "naive_bayes", "svm"}
        if selected_model not in allowed_modes:
            return (
                jsonify(
                    {
                        "error": f"Modelo inválido '{selected_model}'. Opções: {sorted(allowed_modes)}."
                    }
                ),
                400,
            )

        clean_input, errors = validate_prediction_payload(
            payload, defaults=feature_profile.get("defaults")
        )
        if errors or clean_input is None:
            return jsonify({"errors": errors}), 400

        result = predict_with_models(
            clean_input=clean_input,
            models=models,
            selected_model=selected_model,
            feature_profile=feature_profile,
        )
        return jsonify(result), 200

    @app.route("/api/boxoffice-stats", methods=["GET"])
    def api_boxoffice_stats():
        genre = request.args.get("genre", "").strip()
        decade = request.args.get("decade", "").strip()
        status = request.args.get("status", "").strip()

        sub = catalog_df
        if genre:
            sub = sub[sub["primary_genre"] == genre]

        if decade.isdigit():
            dec_start = int(decade)
            sub = sub[(sub["release_year"] >= dec_start) & (sub["release_year"] < dec_start + 10)]

        if status in ("0", "1"):
            sub = sub[sub["commercial_success"] == int(status)]

        if sub.empty:
            return jsonify(
                {
                    "count": 0,
                    "success_count": 0,
                    "low_return_count": 0,
                    "success_rate_pct": 0.0,
                    "median_budget": 0.0,
                    "median_revenue": 0.0,
                    "median_roi": 0.0,
                    "median_runtime": 0.0,
                    "top_genres": [],
                    "top_movies": [],
                }
            )

        top_genres_df = (
            sub.groupby("primary_genre")
            .agg(count=("id", "count"), success_rate=("commercial_success", "mean"))
            .sort_values("count", ascending=False)
            .head(6)
        )
        top_genres = [
            {
                "genre": str(g),
                "count": int(r["count"]),
                "success_rate_pct": round(float(r["success_rate"]) * 100.0, 1),
            }
            for g, r in top_genres_df.iterrows()
        ]

        top_movies_df = sub.sort_values("roi", ascending=False).head(5)
        top_movies = [
            {
                "title": str(r["title"]),
                "year": int(r["release_year"]),
                "genre": str(r["primary_genre"]),
                "budget": int(round(float(r["budget"]))),
                "revenue": int(round(float(r["revenue"]))),
                "roi": round(float(r["roi"]), 2),
            }
            for _, r in top_movies_df.iterrows()
        ]

        return jsonify(
            {
                "count": int(len(sub)),
                "success_count": int((sub["commercial_success"] == 1).sum()),
                "low_return_count": int((sub["commercial_success"] == 0).sum()),
                "success_rate_pct": round(float(sub["commercial_success"].mean()) * 100.0, 2),
                "median_budget": round(float(sub["budget"].median()), 2),
                "median_revenue": round(float(sub["revenue"].median()), 2),
                "median_roi": round(float(sub["roi"].median()), 2),
                "median_runtime": round(float(sub["runtime"].median()), 1),
                "top_genres": top_genres,
                "top_movies": top_movies,
            }
        )

    return app


if __name__ == "__main__":
    application = create_app()
    application.run(host=FLASK_HOST, port=FLASK_PORT, debug=FLASK_DEBUG)
