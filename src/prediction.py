"""Validação de entrada, carregamento dos modelos persistidos e explicabilidade."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from config import (
    ALL_MODEL_FEATURES,
    CLASS_NAMES,
    FEATURE_PROFILE_PATH,
    MODEL_SPECS,
    MODELS_DIR,
)
from src.preprocessing import _format_feature_names


def load_trained_models(models_dir: Path = MODELS_DIR) -> dict[str, Any]:
    """Carrega os quatro pipelines salvos em models/ via Joblib."""
    models = {}
    for key, spec in MODEL_SPECS.items():
        model_path = models_dir / spec["filename"]
        if not model_path.exists():
            raise FileNotFoundError(
                f"Modelo '{model_path.name}' não encontrado em {models_dir}. "
                "Execute 'python train.py' antes de iniciar a aplicação."
            )
        models[key] = joblib.load(model_path)
    return models


def load_feature_profile(profile_path: Path = FEATURE_PROFILE_PATH) -> dict[str, Any]:
    """Carrega estatísticas e listas de categorias geradas durante o treinamento."""
    if not profile_path.exists():
        return {}
    with profile_path.open("r", encoding="utf-8") as f:
        return json.load(f)


def validate_prediction_payload(
    payload: dict[str, Any],
    defaults: dict[str, Any] | None = None,
) -> tuple[dict[str, Any] | None, list[str]]:
    """Valida e normaliza os campos enviados pelo formulário antes da predição."""
    defaults = defaults or {}
    errors: list[str] = []

    def _parse_float(field: str, label: str, min_val: float, max_val: float) -> float | None:
        raw = payload.get(field)
        if raw is None or str(raw).strip() == "":
            errors.append(f"O campo '{label}' é obrigatório.")
            return None
        try:
            val = float(raw)
        except (TypeError, ValueError):
            errors.append(f"O campo '{label}' deve ser numérico.")
            return None
        if not np.isfinite(val) or val < min_val or val > max_val:
            errors.append(f"O campo '{label}' deve estar entre {min_val:g} e {max_val:g}.")
            return None
        return val

    def _parse_int(
        field: str,
        label: str,
        min_val: int,
        max_val: int,
        default_val: int | None = None,
    ) -> int | None:
        raw = payload.get(field)
        if raw is None or str(raw).strip() == "":
            if default_val is not None:
                return int(default_val)
            errors.append(f"O campo '{label}' é obrigatório.")
            return None
        try:
            val = int(float(raw))
        except (TypeError, ValueError):
            errors.append(f"O campo '{label}' deve ser um número inteiro.")
            return None
        if val < min_val or val > max_val:
            errors.append(f"O campo '{label}' deve estar entre {min_val} e {max_val}.")
            return None
        return val

    def _parse_str(field: str, label: str) -> str:
        raw = payload.get(field)
        text = str(raw).strip() if raw is not None else ""
        if not text:
            errors.append(f"O campo '{label}' é obrigatório.")
        return text

    budget = _parse_float("budget", "Orçamento (USD)", 1000.0, 1_000_000_000.0)
    runtime = _parse_float("runtime", "Duração (minutos)", 20.0, 400.0)
    release_month = _parse_int("release_month", "Mês de lançamento", 1, 12)
    release_year = _parse_int("release_year", "Ano de lançamento", 1915, 2035)

    primary_genre = _parse_str("primary_genre", "Gênero principal")
    original_language = _parse_str("original_language", "Idioma original")
    production_country = _parse_str("production_country", "País de produção")

    genre_count = _parse_int(
        "genre_count",
        "Quantidade de gêneros",
        1,
        10,
        default_val=int(defaults.get("genre_count", 2)),
    )
    cast_count = _parse_int(
        "cast_count",
        "Tamanho do elenco",
        1,
        300,
        default_val=int(defaults.get("cast_count", 20)),
    )
    crew_count = _parse_int(
        "crew_count",
        "Tamanho da equipe técnica",
        1,
        500,
        default_val=int(defaults.get("crew_count", 25)),
    )
    production_company_count = _parse_int(
        "production_company_count",
        "Quantidade de produtoras",
        1,
        30,
        default_val=int(defaults.get("production_company_count", 3)),
    )

    if errors:
        return None, errors

    clean_row = {
        "budget": float(budget),
        "budget_log": float(np.log1p(budget)),
        "runtime": float(runtime),
        "release_month": int(release_month),
        "release_year": int(release_year),
        "genre_count": int(genre_count),
        "cast_count": int(cast_count),
        "crew_count": int(crew_count),
        "production_company_count": int(production_company_count),
        "primary_genre": primary_genre,
        "original_language": original_language,
        "production_country": production_country,
    }
    return clean_row, []


def _explain_decision_tree(pipeline: Any, sample_df: pd.DataFrame) -> dict[str, Any]:
    """Extrai o caminho real percorrido nos nós da Árvore de Decisão."""
    preprocessor = pipeline.named_steps["preprocessor"]
    tree_clf = pipeline.named_steps["classifier"]
    X_trans = preprocessor.transform(sample_df)
    feature_names = _format_feature_names(list(preprocessor.get_feature_names_out()))

    tree = tree_clf.tree_
    node_indicator = tree_clf.decision_path(X_trans)
    leaf_id = int(tree_clf.apply(X_trans)[0])
    node_index = node_indicator.indices[
        node_indicator.indptr[0] : node_indicator.indptr[1]
    ]

    steps = []
    for node_id in node_index:
        nid = int(node_id)
        if nid == leaf_id:
            counts = tree.value[nid][0]
            total = float(np.sum(counts))
            steps.append(
                f"Nó folha #{nid}: {int(round(counts[1] * total)) if total <= 1.01 else int(counts[1])} "
                f"sucessos vs {int(round(counts[0] * total)) if total <= 1.01 else int(counts[0])} baixos retornos "
                f"(amostras no nó: {int(tree.n_node_samples[nid])})."
            )
            continue

        feat_idx = int(tree.feature[nid])
        feat_name = feature_names[feat_idx]
        threshold = float(tree.threshold[nid])
        sample_val = float(X_trans[0, feat_idx])
        if sample_val <= threshold:
            relation = "<="
            direction = "ramo esquerdo"
        else:
            relation = ">"
            direction = "ramo direito"

        if "Orçamento (USD)" in feat_name:
            val_fmt = f"US$ {sample_val:,.0f}"
            thr_fmt = f"US$ {threshold:,.0f}"
        else:
            val_fmt = f"{sample_val:.2f}"
            thr_fmt = f"{threshold:.2f}"

        steps.append(f"{feat_name} = {val_fmt} ({relation} {thr_fmt}) -> segue pelo {direction}")

    return {
        "mechanism": "Caminho de decisão percorrido na árvore (critério: entropia)",
        "summary": f"A amostra percorreu {max(len(steps) - 1, 1)} divisão(ões) até atingir a folha final #{leaf_id}.",
        "details": steps,
    }


def _explain_knn(pipeline: Any, sample_df: pd.DataFrame) -> dict[str, Any]:
    """Explica a votação dos K vizinhos mais próximos no espaço padronizado."""
    preprocessor = pipeline.named_steps["preprocessor"]
    knn = pipeline.named_steps["classifier"]
    X_trans = preprocessor.transform(sample_df)
    distances, indices = knn.kneighbors(X_trans)

    dist_arr = distances[0]
    idx_arr = indices[0]
    neighbor_labels = knn._y[idx_arr]
    votes_success = int(np.sum(neighbor_labels == 1))
    votes_low = int(np.sum(neighbor_labels == 0))
    metric_name = "Euclidiana (p=2)" if knn.p == 2 else "Manhattan (p=1)"

    return {
        "mechanism": f"Votação dos {knn.n_neighbors} vizinhos mais próximos ({metric_name})",
        "summary": (
            f"Entre os {knn.n_neighbors} filmes de treino mais semelhantes no espaço padronizado, "
            f"{votes_success} foram 'Sucesso comercial' e {votes_low} foram 'Baixo retorno comercial'."
        ),
        "details": [
            f"Distância até o vizinho mais próximo: {float(dist_arr[0]):.3f}",
            f"Distância média aos {knn.n_neighbors} vizinhos: {float(np.mean(dist_arr)):.3f}",
            f"Votos: Sucesso comercial = {votes_success} | Baixo retorno = {votes_low}",
        ],
    }


def _explain_naive_bayes(
    pipeline: Any, sample_df: pd.DataFrame, probs: np.ndarray
) -> dict[str, Any]:
    """Explica a inferência probabilística do GaussianNB."""
    preprocessor = pipeline.named_steps["preprocessor"]
    nb = pipeline.named_steps["classifier"]
    X_trans = preprocessor.transform(sample_df)
    jll = nb._joint_log_likelihood(X_trans)[0]

    return {
        "mechanism": "Teorema de Bayes com verossimilhança Gaussiana (GaussianNB)",
        "summary": (
            f"Combinando a probabilidade a priori da base (Sucesso: {nb.class_prior_[1]*100:.1f}%, "
            f"Baixo retorno: {nb.class_prior_[0]*100:.1f}%) com as densidades Gaussianas dos atributos, "
            f"a probabilidade posterior estimada foi de {probs[1]*100:.1f}% para Sucesso comercial."
        ),
        "details": [
            f"Log-verossimilhança conjunta (Baixo retorno): {float(jll[0]):.2f}",
            f"Log-verossimilhança conjunta (Sucesso comercial): {float(jll[1]):.2f}",
            "Observação: o modelo assume independência condicional entre atributos após o pré-processamento.",
        ],
    }


def _explain_svm(
    pipeline: Any, sample_df: pd.DataFrame, probs: np.ndarray
) -> dict[str, Any]:
    """Explica a distância ao hiperplano de separação no espaço do kernel RBF."""
    preprocessor = pipeline.named_steps["preprocessor"]
    svc = pipeline.named_steps["classifier"]
    X_trans = preprocessor.transform(sample_df)
    margin = float(svc.decision_function(X_trans)[0])

    side = "lado positivo (Sucesso comercial)" if margin >= 0 else "lado negativo (Baixo retorno)"
    confidence_note = (
        "região próxima à fronteira de decisão (maior incerteza)"
        if abs(margin) < 0.35
        else "região bem afastada da margem de separação"
    )

    return {
        "mechanism": f"Separação não linear por Kernel RBF (C={svc.C}, gamma={svc.gamma})",
        "summary": (
            f"A projeção da amostra no espaço do kernel RBF resultou em distância de decisão {margin:+.3f} "
            f"({side}), situando-se em uma {confidence_note}."
        ),
        "details": [
            f"Escore da função de decisão (margem): {margin:+.4f}",
            f"Probabilidade calibrada (Platt scaling): Sucesso = {probs[1]*100:.1f}% | Baixo retorno = {probs[0]*100:.1f}%",
            f"Vetores de suporte aprendidos no treino: {int(sum(svc.n_support_))} filmes de fronteira.",
        ],
    }


def _build_production_profile(
    clean_input: dict[str, Any],
    feature_profile: dict[str, Any],
) -> list[dict[str, str]]:
    """Compara o filme informado com os padrões históricos observados na base."""
    if not feature_profile:
        return []

    quantiles = feature_profile.get("overall_quantiles", {})
    class_medians = feature_profile.get("class_medians", {})
    success_med = class_medians.get("1", {})
    low_med = class_medians.get("0", {})

    comparisons = []

    budget = clean_input["budget"]
    b_q = quantiles.get("budget", {})
    if b_q:
        if budget >= b_q.get("q75", budget):
            pos = "acima do 3º quartil (faixa dos maiores orçamentos da base)"
        elif budget >= b_q.get("median", budget):
            pos = "entre a mediana e o 3º quartil da base"
        elif budget >= b_q.get("q25", budget):
            pos = "entre o 1º quartil e a mediana da base"
        else:
            pos = "no 1º quartil (faixa de baixo orçamento na base)"
        comparisons.append(
            {
                "attribute": "Orçamento de produção",
                "user_value": f"US$ {budget:,.0f}",
                "reference": (
                    f"Mediana histórica: Sucesso US$ {success_med.get('median_budget', 0):,.0f} | "
                    f"Baixo retorno US$ {low_med.get('median_budget', 0):,.0f}"
                ),
                "position": f"Posição na base: {pos}.",
            }
        )

    runtime = clean_input["runtime"]
    comparisons.append(
        {
            "attribute": "Duração",
            "user_value": f"{runtime:.0f} min",
            "reference": (
                f"Mediana histórica: Sucesso {success_med.get('median_runtime', 0):.0f} min | "
                f"Baixo retorno {low_med.get('median_runtime', 0):.0f} min"
            ),
            "position": "Longa-metragem padrão" if 85 <= runtime <= 140 else ("Duração estendida" if runtime > 140 else "Duração enxuta"),
        }
    )

    comparisons.append(
        {
            "attribute": "Ano de lançamento",
            "user_value": str(clean_input["release_year"]),
            "reference": f"Intervalo histórico da base: {int(quantiles.get('release_year', {}).get('min', 1916))}–{int(quantiles.get('release_year', {}).get('max', 2016))}",
            "position": "Cenário contemporâneo/recente" if clean_input["release_year"] >= 2005 else "Referência histórica clássica",
        }
    )

    return comparisons


def predict_with_models(
    clean_input: dict[str, Any],
    models: dict[str, Any],
    selected_model: str = "compare",
    feature_profile: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Executa predição real no backend para um modelo específico ou comparando os quatro."""
    sample_df = pd.DataFrame([clean_input], columns=ALL_MODEL_FEATURES)

    keys_to_run = (
        ["knn", "decision_tree", "naive_bayes", "svm"]
        if selected_model == "compare"
        else [selected_model]
    )

    predictions = {}
    for key in keys_to_run:
        pipeline = models[key]
        pred_class = int(pipeline.predict(sample_df)[0])
        probs = pipeline.predict_proba(sample_df)[0]

        if key == "decision_tree":
            explanation = _explain_decision_tree(pipeline, sample_df)
        elif key == "knn":
            explanation = _explain_knn(pipeline, sample_df)
        elif key == "naive_bayes":
            explanation = _explain_naive_bayes(pipeline, sample_df, probs)
        else:
            explanation = _explain_svm(pipeline, sample_df, probs)

        predictions[key] = {
            "model_key": key,
            "model_name": MODEL_SPECS[key]["name"],
            "short_name": MODEL_SPECS[key]["short_name"],
            "is_extra": MODEL_SPECS[key]["is_extra"],
            "predicted_class": pred_class,
            "predicted_label": CLASS_NAMES[pred_class],
            "probabilities": {
                "low_return": round(float(probs[0]) * 100.0, 2),
                "commercial_success": round(float(probs[1]) * 100.0, 2),
            },
            "explanation": explanation,
        }

    # Resumo de consenso quando mais de um modelo é executado
    success_votes = [
        p["short_name"] for p in predictions.values() if p["predicted_class"] == 1
    ]
    low_votes = [
        p["short_name"] for p in predictions.values() if p["predicted_class"] == 0
    ]

    if len(predictions) > 1:
        if len(success_votes) == len(predictions):
            consensus_text = "Consenso unânime: todos os 4 algoritmos classificam como Sucesso comercial."
            consensus_status = "unanimous_success"
        elif len(low_votes) == len(predictions):
            consensus_text = "Consenso unânime: todos os 4 algoritmos classificam como Baixo retorno comercial."
            consensus_status = "unanimous_low"
        else:
            consensus_text = (
                f"Divergência entre modelos: {len(success_votes)} apontam Sucesso comercial "
                f"({', '.join(success_votes)}) e {len(low_votes)} apontam Baixo retorno comercial "
                f"({', '.join(low_votes)})."
            )
            consensus_status = "divergent"
    else:
        only_pred = next(iter(predictions.values()))
        consensus_text = f"Classificação individual via {only_pred['model_name']}: {only_pred['predicted_label']}."
        consensus_status = "single"

    return {
        "input": clean_input,
        "mode": selected_model,
        "predictions": predictions,
        "consensus": {
            "status": consensus_status,
            "summary": consensus_text,
            "success_count": len(success_votes),
            "low_count": len(low_votes),
        },
        "production_profile": _build_production_profile(clean_input, feature_profile or {}),
    }
