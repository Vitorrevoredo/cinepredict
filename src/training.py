"""Treinamento e seleção de hiperparâmetros (exclusivamente no conjunto de treino)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_validate
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier, plot_tree

from config import CHARTS_DIR, CLASS_NAMES, CV_FOLDS, MODEL_SPECS, MODELS_DIR, RANDOM_STATE
from src.preprocessing import BG_CREAM, TEXT_DARK, _format_feature_names, build_preprocessor


def _get_cv() -> StratifiedKFold:
    return StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)


def train_knn(X_train: pd.DataFrame, y_train: pd.Series) -> tuple[Pipeline, dict[str, Any]]:
    """Testa K in {3, 5, 7} com p=2 (Euclidiana) e p=1 (Manhattan) via validação cruzada."""
    cv = _get_cv()
    k_values = [3, 5, 7]
    distances = [(2, "Euclidiana (p=2)"), (1, "Manhattan (p=1)")]

    experiments = []
    best_score = (-1.0, -1.0)
    best_cfg = {"k": 5, "p": 2, "distance_label": "Euclidiana (p=2)"}

    for p_val, dist_label in distances:
        for k in k_values:
            pipe = Pipeline(
                steps=[
                    ("preprocessor", build_preprocessor(scale_numeric=True)),
                    (
                        "classifier",
                        KNeighborsClassifier(n_neighbors=k, p=p_val, metric="minkowski"),
                    ),
                ]
            )
            cv_res = cross_validate(
                pipe,
                X_train,
                y_train,
                cv=cv,
                scoring={
                    "accuracy": "accuracy",
                    "f1": "f1",
                    "f1_macro": "f1_macro",
                    "roc_auc": "roc_auc",
                },
                return_train_score=True,
                n_jobs=1,
            )

            row = {
                "k": k,
                "p": p_val,
                "distance_label": dist_label,
                "train_accuracy_mean": round(float(np.mean(cv_res["train_accuracy"])), 4),
                "cv_accuracy_mean": round(float(np.mean(cv_res["test_accuracy"])), 4),
                "cv_accuracy_std": round(float(np.std(cv_res["test_accuracy"])), 4),
                "cv_f1_mean": round(float(np.mean(cv_res["test_f1"])), 4),
                "cv_f1_macro_mean": round(float(np.mean(cv_res["test_f1_macro"])), 4),
                "cv_roc_auc_mean": round(float(np.mean(cv_res["test_roc_auc"])), 4),
            }
            experiments.append(row)

            # Critério de seleção equilibrado: F1-macro e ROC-AUC na validação cruzada
            score_key = (row["cv_f1_macro_mean"], row["cv_roc_auc_mean"])
            if score_key > best_score:
                best_score = score_key
                best_cfg = {"k": k, "p": p_val, "distance_label": dist_label}

    best_pipeline = Pipeline(
        steps=[
            ("preprocessor", build_preprocessor(scale_numeric=True)),
            (
                "classifier",
                KNeighborsClassifier(
                    n_neighbors=best_cfg["k"],
                    p=best_cfg["p"],
                    metric="minkowski",
                ),
            ),
        ]
    )
    best_pipeline.fit(X_train, y_train)

    summary = {
        "best_params": best_cfg,
        "uses_scaler": True,
        "experiments": experiments,
    }
    return best_pipeline, summary


def train_decision_tree(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    charts_dir: Path = CHARTS_DIR,
) -> tuple[Pipeline, dict[str, Any]]:
    """
    Testa DecisionTreeClassifier(criterion='entropy') para max_depth={3, 5, 10, None}
    e avalia poda por complexidade de custo (ccp_alpha) exclusivamente no treino.
    """
    cv = _get_cv()
    depths: list[int | None] = [3, 5, 10, None]
    experiments = []

    best_score = (-1.0, -1.0)
    best_depth: int | None = 5
    best_ccp_alpha = 0.0

    for depth in depths:
        pipe = Pipeline(
            steps=[
                ("preprocessor", build_preprocessor(scale_numeric=False)),
                (
                    "classifier",
                    DecisionTreeClassifier(
                        criterion="entropy",
                        max_depth=depth,
                        random_state=RANDOM_STATE,
                    ),
                ),
            ]
        )
        cv_res = cross_validate(
            pipe,
            X_train,
            y_train,
            cv=cv,
            scoring={
                "accuracy": "accuracy",
                "f1": "f1",
                "f1_macro": "f1_macro",
                "roc_auc": "roc_auc",
            },
            return_train_score=True,
            n_jobs=1,
        )

        train_acc = float(np.mean(cv_res["train_accuracy"]))
        cv_acc = float(np.mean(cv_res["test_accuracy"]))
        cv_f1_macro = float(np.mean(cv_res["test_f1_macro"]))
        cv_auc = float(np.mean(cv_res["test_roc_auc"]))

        row = {
            "max_depth": "None (ilimitada)" if depth is None else str(depth),
            "max_depth_value": depth,
            "ccp_alpha": 0.0,
            "train_accuracy_mean": round(train_acc, 4),
            "cv_accuracy_mean": round(cv_acc, 4),
            "cv_accuracy_std": round(float(np.std(cv_res["test_accuracy"])), 4),
            "cv_f1_mean": round(float(np.mean(cv_res["test_f1"])), 4),
            "cv_f1_macro_mean": round(cv_f1_macro, 4),
            "cv_roc_auc_mean": round(cv_auc, 4),
            "train_val_gap": round(train_acc - cv_acc, 4),
        }
        experiments.append(row)

        score_key = (row["cv_f1_macro_mean"], row["cv_roc_auc_mean"])
        if score_key > best_score:
            best_score = score_key
            best_depth = depth

    # Avalia poda por complexidade de custo (ccp_alpha) sobre a árvore sem limite prévio
    pruning_candidates = [0.001, 0.002, 0.005, 0.01]
    pruning_experiments = []
    for alpha in pruning_candidates:
        pipe = Pipeline(
            steps=[
                ("preprocessor", build_preprocessor(scale_numeric=False)),
                (
                    "classifier",
                    DecisionTreeClassifier(
                        criterion="entropy",
                        max_depth=None,
                        ccp_alpha=alpha,
                        random_state=RANDOM_STATE,
                    ),
                ),
            ]
        )
        cv_res = cross_validate(
            pipe,
            X_train,
            y_train,
            cv=cv,
            scoring={"accuracy": "accuracy", "f1_macro": "f1_macro", "roc_auc": "roc_auc"},
            return_train_score=True,
            n_jobs=1,
        )
        pruning_row = {
            "ccp_alpha": alpha,
            "train_accuracy_mean": round(float(np.mean(cv_res["train_accuracy"])), 4),
            "cv_accuracy_mean": round(float(np.mean(cv_res["test_accuracy"])), 4),
            "cv_f1_macro_mean": round(float(np.mean(cv_res["test_f1_macro"])), 4),
            "cv_roc_auc_mean": round(float(np.mean(cv_res["test_roc_auc"])), 4),
        }
        pruning_experiments.append(pruning_row)
        score_key = (pruning_row["cv_f1_macro_mean"], pruning_row["cv_roc_auc_mean"])
        if score_key > best_score:
            best_score = score_key
            best_depth = None
            best_ccp_alpha = alpha

    best_pipeline = Pipeline(
        steps=[
            ("preprocessor", build_preprocessor(scale_numeric=False)),
            (
                "classifier",
                DecisionTreeClassifier(
                    criterion="entropy",
                    max_depth=best_depth,
                    ccp_alpha=best_ccp_alpha,
                    random_state=RANDOM_STATE,
                ),
            ),
        ]
    )
    best_pipeline.fit(X_train, y_train)

    fitted_pre = best_pipeline.named_steps["preprocessor"]
    fitted_tree: DecisionTreeClassifier = best_pipeline.named_steps["classifier"]
    raw_names = list(fitted_pre.get_feature_names_out())
    readable_names = _format_feature_names(raw_names)

    # Top importâncias de atributos
    importances = [
        {"feature": name, "importance": round(float(imp), 4)}
        for name, imp in zip(readable_names, fitted_tree.feature_importances_)
        if imp > 0
    ]
    importances.sort(key=lambda item: item["importance"], reverse=True)

    # Gera representação gráfica real da árvore (limitada visualmente a 3 níveis caso muito profunda)
    charts_dir.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(18, 9))
    fig.patch.set_facecolor(BG_CREAM)
    ax.set_facecolor(BG_CREAM)
    visual_max_depth = min(int(fitted_tree.get_depth()), 3)
    plot_tree(
        fitted_tree,
        max_depth=visual_max_depth,
        feature_names=readable_names,
        class_names=[CLASS_NAMES[0], CLASS_NAMES[1]],
        filled=True,
        rounded=True,
        impurity=True,
        fontsize=8,
        ax=ax,
    )
    depth_text = "None" if best_depth is None else str(best_depth)
    ax.set_title(
        f"Árvore de Decisão (Entropia | max_depth={depth_text} | ccp_alpha={best_ccp_alpha} | exibição até nível {visual_max_depth})",
        fontsize=12,
        fontweight="bold",
        color=TEXT_DARK,
        pad=12,
    )
    fig.tight_layout()
    fig.savefig(charts_dir / "decision_tree.png", dpi=150)
    plt.close(fig)

    summary = {
        "best_params": {
            "criterion": "entropy",
            "max_depth": best_depth,
            "max_depth_label": "None (ilimitada)" if best_depth is None else str(best_depth),
            "ccp_alpha": best_ccp_alpha,
        },
        "actual_tree_depth": int(fitted_tree.get_depth()),
        "n_leaves": int(fitted_tree.get_n_leaves()),
        "uses_scaler": False,
        "experiments": experiments,
        "pruning_experiments": pruning_experiments,
        "feature_importances": importances[:12],
        "tree_chart": "charts/decision_tree.png",
    }
    return best_pipeline, summary


def train_naive_bayes(
    X_train: pd.DataFrame, y_train: pd.Series
) -> tuple[Pipeline, dict[str, Any]]:
    """
    Treina GaussianNB com pré-processamento padronizado nos dados de treino
    para evitar que a escala de orçamento (10^15 em variância) distorça var_smoothing.
    """
    cv = _get_cv()
    pipeline = Pipeline(
        steps=[
            ("preprocessor", build_preprocessor(scale_numeric=True)),
            ("classifier", GaussianNB()),
        ]
    )
    cv_res = cross_validate(
        pipeline,
        X_train,
        y_train,
        cv=cv,
        scoring={"accuracy": "accuracy", "f1": "f1", "f1_macro": "f1_macro", "roc_auc": "roc_auc"},
        return_train_score=True,
        n_jobs=1,
    )
    pipeline.fit(X_train, y_train)

    nb_model: GaussianNB = pipeline.named_steps["classifier"]
    summary = {
        "best_params": {
            "variant": "GaussianNB",
            "var_smoothing": float(nb_model.var_smoothing),
        },
        "uses_scaler": True,
        "class_priors": {
            CLASS_NAMES[int(cls)]: round(float(prior), 4)
            for cls, prior in zip(nb_model.classes_, nb_model.class_prior_)
        },
        "train_accuracy_mean": round(float(np.mean(cv_res["train_accuracy"])), 4),
        "cv_accuracy_mean": round(float(np.mean(cv_res["test_accuracy"])), 4),
        "cv_accuracy_std": round(float(np.std(cv_res["test_accuracy"])), 4),
        "cv_f1_mean": round(float(np.mean(cv_res["test_f1"])), 4),
        "cv_f1_macro_mean": round(float(np.mean(cv_res["test_f1_macro"])), 4),
        "cv_roc_auc_mean": round(float(np.mean(cv_res["test_roc_auc"])), 4),
    }
    return pipeline, summary


def train_svm(X_train: pd.DataFrame, y_train: pd.Series) -> tuple[Pipeline, dict[str, Any]]:
    """
    Treina SVM (algoritmo extra) com kernel='rbf' e probability=True,
    avaliando a configuração inicial (C=1, gamma='scale') e ajustando hiperparâmetros via CV no treino.
    """
    cv = _get_cv()

    # Baseline solicitado: kernel='rbf', C=1, gamma='scale'
    baseline_pipe = Pipeline(
        steps=[
            ("preprocessor", build_preprocessor(scale_numeric=True)),
            (
                "classifier",
                SVC(kernel="rbf", C=1.0, gamma="scale", probability=True, random_state=RANDOM_STATE),
            ),
        ]
    )
    baseline_cv = cross_validate(
        baseline_pipe,
        X_train,
        y_train,
        cv=cv,
        scoring={"accuracy": "accuracy", "f1_macro": "f1_macro", "roc_auc": "roc_auc"},
        return_train_score=True,
        n_jobs=1,
    )

    # Busca de hiperparâmetros exclusivamente nos dados de treinamento
    # (probability=False durante a grade evita 5x calibrações internas por candidato;
    # o melhor modelo é reajustado ao final com probability=True para ROC/probabilidades)
    grid_pipe = Pipeline(
        steps=[
            ("preprocessor", build_preprocessor(scale_numeric=True)),
            ("classifier", SVC(kernel="rbf", probability=False, random_state=RANDOM_STATE)),
        ]
    )
    param_grid = {
        "classifier__C": [0.5, 1.0, 2.0, 5.0, 10.0],
        "classifier__gamma": ["scale", "auto", 0.01, 0.05, 0.1],
    }

    grid = GridSearchCV(
        estimator=grid_pipe,
        param_grid=param_grid,
        cv=cv,
        scoring={"f1_macro": "f1_macro", "roc_auc": "roc_auc", "accuracy": "accuracy"},
        refit="f1_macro",
        return_train_score=True,
        n_jobs=1,
    )
    grid.fit(X_train, y_train)

    best_idx = int(grid.best_index_)
    cv_results = grid.cv_results_
    best_c = grid.best_params_["classifier__C"]
    best_gamma = grid.best_params_["classifier__gamma"]

    best_pipeline = Pipeline(
        steps=[
            ("preprocessor", build_preprocessor(scale_numeric=True)),
            (
                "classifier",
                SVC(
                    kernel="rbf",
                    C=best_c,
                    gamma=best_gamma,
                    probability=True,
                    random_state=RANDOM_STATE,
                ),
            ),
        ]
    )
    best_pipeline.fit(X_train, y_train)

    ranked = np.argsort(cv_results["rank_test_f1_macro"])[:6]
    top_candidates = []
    for idx in ranked:
        i = int(idx)
        top_candidates.append(
            {
                "C": cv_results["params"][i]["classifier__C"],
                "gamma": cv_results["params"][i]["classifier__gamma"],
                "train_accuracy_mean": round(float(cv_results["mean_train_accuracy"][i]), 4),
                "cv_accuracy_mean": round(float(cv_results["mean_accuracy"][i]) if "mean_accuracy" in cv_results else float(cv_results["mean_test_accuracy"][i]), 4),
                "cv_f1_macro_mean": round(float(cv_results["mean_test_f1_macro"][i]), 4),
                "cv_roc_auc_mean": round(float(cv_results["mean_test_roc_auc"][i]), 4),
            }
        )

    best_svc: SVC = best_pipeline.named_steps["classifier"]
    summary = {
        "baseline_params": {"kernel": "rbf", "C": 1.0, "gamma": "scale", "probability": True},
        "baseline_cv": {
            "cv_accuracy_mean": round(float(np.mean(baseline_cv["test_accuracy"])), 4),
            "cv_f1_macro_mean": round(float(np.mean(baseline_cv["test_f1_macro"])), 4),
            "cv_roc_auc_mean": round(float(np.mean(baseline_cv["test_roc_auc"])), 4),
        },
        "best_params": {
            "kernel": "rbf",
            "C": grid.best_params_["classifier__C"],
            "gamma": grid.best_params_["classifier__gamma"],
            "probability": True,
        },
        "cv_accuracy_mean": round(float(cv_results["mean_test_accuracy"][best_idx]), 4),
        "cv_f1_macro_mean": round(float(cv_results["mean_test_f1_macro"][best_idx]), 4),
        "cv_roc_auc_mean": round(float(cv_results["mean_test_roc_auc"][best_idx]), 4),
        "train_accuracy_mean": round(float(cv_results["mean_train_accuracy"][best_idx]), 4),
        "n_support_vectors": [int(n) for n in best_svc.n_support_],
        "total_support_vectors": int(sum(best_svc.n_support_)),
        "top_candidates": top_candidates,
        "uses_scaler": True,
    }
    return best_pipeline, summary


def train_and_save_all_models(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    models_dir: Path = MODELS_DIR,
    charts_dir: Path = CHARTS_DIR,
) -> tuple[dict[str, Pipeline], dict[str, Any]]:
    """Treina os quatro pipelines e persiste em models/ usando Joblib."""
    models_dir.mkdir(parents=True, exist_ok=True)

    knn_pipe, knn_summary = train_knn(X_train, y_train)
    dt_pipe, dt_summary = train_decision_tree(X_train, y_train, charts_dir=charts_dir)
    nb_pipe, nb_summary = train_naive_bayes(X_train, y_train)
    svm_pipe, svm_summary = train_svm(X_train, y_train)

    trained_models = {
        "knn": knn_pipe,
        "decision_tree": dt_pipe,
        "naive_bayes": nb_pipe,
        "svm": svm_pipe,
    }
    training_summaries = {
        "knn": knn_summary,
        "decision_tree": dt_summary,
        "naive_bayes": nb_summary,
        "svm": svm_summary,
    }

    for key, pipeline in trained_models.items():
        path = models_dir / MODEL_SPECS[key]["filename"]
        joblib.dump(pipeline, path)

    return trained_models, training_summaries
