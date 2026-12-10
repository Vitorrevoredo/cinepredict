"""Suíte de testes automatizados cobrindo dados, ML, validação e rotas Flask."""

from __future__ import annotations

import json
import unittest

from app import create_app
from config import (
    ALL_MODEL_FEATURES,
    CHARTS_DIR,
    EDA_SUMMARY_PATH,
    METRICS_SUMMARY_PATH,
    MODEL_SPECS,
    MODELS_DIR,
    MOVIES_CSV,
    CREDITS_CSV,
    CLEAN_DATA_PARQUET_OR_CSV,
    ROI_THRESHOLD,
)
from src.data_loader import build_clean_dataset
from src.prediction import (
    load_trained_models,
    predict_with_models,
    validate_prediction_payload,
)
from src.preprocessing import build_preprocessor, split_features_target


@unittest.skipUnless(MOVIES_CSV.exists() and CREDITS_CSV.exists(), "Base TMDB 5000 não disponível")
class TestCinePredictPipeline(unittest.TestCase):
    """Valida integridade da base, prevenção de vazamento e pré-processamento."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.df_clean, cls.audit = build_clean_dataset()

    def test_dataset_cleaning_and_target_rule(self) -> None:
        self.assertGreater(self.audit["initial_movies_rows"], 4000)
        self.assertGreater(len(self.df_clean), 2500)
        self.assertTrue((self.df_clean["budget"] >= 1000).all())
        self.assertTrue((self.df_clean["revenue"] >= 1000).all())

        expected_target = (self.df_clean["roi"] >= ROI_THRESHOLD).astype(int)
        self.assertTrue((self.df_clean["commercial_success"] == expected_target).all())

    def test_no_data_leakage_in_model_features(self) -> None:
        forbidden = {"revenue", "roi", "commercial_success", "popularity", "vote_average", "vote_count", "title", "id"}
        self.assertTrue(forbidden.isdisjoint(set(ALL_MODEL_FEATURES)))

    def test_stratified_80_20_split_and_preprocessor(self) -> None:
        X_train, X_test, y_train, y_test = split_features_target(self.df_clean)
        total = len(self.df_clean)
        self.assertAlmostEqual(len(X_test) / total, 0.20, delta=0.01)
        self.assertAlmostEqual(len(X_train) / total, 0.80, delta=0.01)
        self.assertAlmostEqual(float(y_train.mean()), float(y_test.mean()), delta=0.01)

        pre = build_preprocessor(scale_numeric=True)
        X_train_t = pre.fit_transform(X_train)
        X_test_t = pre.transform(X_test)
        self.assertEqual(X_train_t.shape[1], X_test_t.shape[1])
        self.assertEqual(X_train_t.shape[0], len(X_train))
        self.assertEqual(X_test_t.shape[0], len(X_test))


@unittest.skipUnless(
    CLEAN_DATA_PARQUET_OR_CSV.exists()
    and METRICS_SUMMARY_PATH.exists()
    and all((MODELS_DIR / spec["filename"]).exists() for spec in MODEL_SPECS.values()),
    "Artefatos treinados não disponíveis",
)
class TestTrainedArtifactsAndPrediction(unittest.TestCase):
    """Valida modelos persistidos, métricas, gráficos e inferência."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.models = load_trained_models()
        cls.sample_payload = {
            "budget": 65000000,
            "primary_genre": "Action",
            "runtime": 124,
            "original_language": "en",
            "production_country": "United States of America",
            "release_month": 7,
            "release_year": 2015,
            "genre_count": 3,
            "cast_count": 25,
            "crew_count": 40,
            "production_company_count": 3,
        }

    def test_persisted_models_and_charts_exist(self) -> None:
        for spec in MODEL_SPECS.values():
            self.assertTrue((MODELS_DIR / spec["filename"]).exists())

        self.assertTrue(METRICS_SUMMARY_PATH.exists())
        self.assertTrue(EDA_SUMMARY_PATH.exists())

        expected_charts = [
            "eda_class_distribution.png",
            "eda_genre_performance.png",
            "eda_budget_distribution.png",
            "eda_revenue_distribution.png",
            "eda_budget_vs_revenue.png",
            "eda_yearly_trend.png",
            "eda_correlation_matrix.png",
            "decision_tree.png",
            "confusion_matrices_panel.png",
            "roc_curves.png",
            "model_comparison.png",
            "knn_experiments.png",
            "decision_tree_depths.png",
        ]
        for chart_name in expected_charts:
            self.assertTrue((CHARTS_DIR / chart_name).exists(), f"Gráfico ausente: {chart_name}")

        with METRICS_SUMMARY_PATH.open("r", encoding="utf-8") as f:
            metrics = json.load(f)
        for key in ("knn", "decision_tree", "naive_bayes", "svm"):
            m = metrics["models"][key]["metrics"]
            for metric_name in ("accuracy", "precision_macro", "recall_macro", "f1_macro", "roc_auc"):
                self.assertGreaterEqual(m[metric_name], 0.0)
                self.assertLessEqual(m[metric_name], 1.0)

    def test_validation_accepts_valid_and_rejects_invalid(self) -> None:
        clean, errors = validate_prediction_payload(self.sample_payload)
        self.assertIsNotNone(clean)
        self.assertEqual(errors, [])

        bad_payload = {
            "budget": -500,
            "primary_genre": "",
            "runtime": 5,
            "original_language": "en",
            "production_country": "",
            "release_month": 15,
            "release_year": 1800,
        }
        clean_bad, bad_errors = validate_prediction_payload(bad_payload)
        self.assertIsNone(clean_bad)
        self.assertGreaterEqual(len(bad_errors), 5)

    def test_individual_and_compare_predictions(self) -> None:
        clean, _ = validate_prediction_payload(self.sample_payload)
        assert clean is not None

        for model_key in ("knn", "decision_tree", "naive_bayes", "svm"):
            res = predict_with_models(clean, self.models, selected_model=model_key)
            self.assertIn(model_key, res["predictions"])
            pred = res["predictions"][model_key]
            self.assertIn(pred["predicted_class"], (0, 1))
            prob_sum = (
                pred["probabilities"]["low_return"]
                + pred["probabilities"]["commercial_success"]
            )
            self.assertAlmostEqual(prob_sum, 100.0, delta=0.1)
            self.assertTrue(len(pred["explanation"]["details"]) >= 1)

        comp = predict_with_models(clean, self.models, selected_model="compare")
        self.assertEqual(len(comp["predictions"]), 4)


@unittest.skipUnless(
    CLEAN_DATA_PARQUET_OR_CSV.exists()
    and METRICS_SUMMARY_PATH.exists()
    and all((MODELS_DIR / spec["filename"]).exists() for spec in MODEL_SPECS.values()),
    "Artefatos treinados não disponíveis",
)
class TestFlaskWebRoutes(unittest.TestCase):
    """Testa rotas HTML e endpoints JSON da aplicação Flask."""

    @classmethod
    def setUpClass(cls) -> None:
        app = create_app()
        app.config["TESTING"] = True
        cls.client = app.test_client()

    def test_pages_return_200(self) -> None:
        routes = [
            ("/", "O que faz um filme alcançar o sucesso?"),
            ("/arquivo", "Arquivo Cinematográfico"),
            ("/arquivo?genre=Drama&status=1&page=1", "Arquivo Cinematográfico"),
            ("/laboratorio", "Laboratório de Previsões"),
            ("/estudos", "Estudos de Bilheteria"),
            ("/pesquisa", "Sala de Pesquisa"),
            ("/results/charts/roc_curves.png", None),
        ]
        for path, expected_text in routes:
            res = self.client.get(path)
            self.assertEqual(res.status_code, 200, f"Falha na rota {path}")
            if expected_text:
                self.assertIn(expected_text, res.get_data(as_text=True))

    def test_homepage_is_institutional_and_links_to_laboratory(self) -> None:
        response = self.client.get("/")
        html = response.get_data(as_text=True)
        self.assertIn('class="home-masthead"', html)
        self.assertIn('href="/laboratorio"', html)
        self.assertNotIn('id="homePredictForm"', html)
        self.assertNotIn('name="budget"', html)

    def test_api_health_and_boxoffice_stats(self) -> None:
        health = self.client.get("/api/health")
        self.assertEqual(health.status_code, 200)
        h_json = health.get_json()
        self.assertEqual(h_json["status"], "ok")
        self.assertEqual(len(h_json["models_loaded"]), 4)

        stats = self.client.get("/api/boxoffice-stats?genre=Action&decade=2010")
        self.assertEqual(stats.status_code, 200)
        s_json = stats.get_json()
        self.assertGreater(s_json["count"], 0)

    def test_api_predict_valid_and_invalid(self) -> None:
        valid_res = self.client.post(
            "/api/predict",
            json={
                "budget": 50000000,
                "primary_genre": "Action",
                "runtime": 120,
                "original_language": "en",
                "production_country": "United States of America",
                "release_month": 6,
                "release_year": 2015,
                "model": "compare",
            },
        )
        self.assertEqual(valid_res.status_code, 200)
        payload = valid_res.get_json()
        self.assertEqual(len(payload["predictions"]), 4)

        invalid_res = self.client.post(
            "/api/predict",
            json={
                "budget": 10,
                "primary_genre": "",
                "runtime": 5,
                "original_language": "en",
                "production_country": "United States of America",
                "release_month": 99,
                "release_year": 2015,
                "model": "compare",
            },
        )
        self.assertEqual(invalid_res.status_code, 400)
        self.assertIn("errors", invalid_res.get_json())

        bad_model = self.client.post(
            "/api/predict",
            json={"model": "random_forest_inexistente"},
        )
        self.assertEqual(bad_model.status_code, 400)


if __name__ == "__main__":
    unittest.main(verbosity=2)
