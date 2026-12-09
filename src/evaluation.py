"""Avaliação científica, matrizes de confusão, curvas ROC e comparação dos modelos."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)

from config import CHARTS_DIR, CLASS_NAMES, MODEL_SPECS
from src.preprocessing import BG_CREAM, MUTED_BORDER, OLIVE, SAND, TEXT_DARK, WINE, _apply_editorial_style


def _plot_single_confusion_matrix(
    cm: np.ndarray,
    model_name: str,
    out_path: Path,
) -> None:
    """Salva uma matriz de confusão individual com estética editorial."""
    fig, ax = plt.subplots(figsize=(5.2, 4.4))
    fig.patch.set_facecolor(BG_CREAM)
    labels = ["Baixo retorno\n(0)", "Sucesso\n(1)"]
    cmap = sns.light_palette(OLIVE, as_cmap=True)
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap=cmap,
        cbar=False,
        xticklabels=labels,
        yticklabels=labels,
        linewidths=0.8,
        linecolor=BG_CREAM,
        annot_kws={"size": 12, "weight": "bold", "color": TEXT_DARK},
        ax=ax,
    )
    ax.set_title(f"Matriz de Confusão — {model_name}", fontsize=11, fontweight="bold", color=TEXT_DARK, pad=10)
    ax.set_xlabel("Classe prevista", color=TEXT_DARK)
    ax.set_ylabel("Classe real", color=TEXT_DARK)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def evaluate_all_models(
    trained_models: dict[str, Any],
    training_summaries: dict[str, Any],
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    y_train: pd.Series,
    y_test: pd.Series,
    charts_dir: Path = CHARTS_DIR,
) -> dict[str, Any]:
    """Avalia os quatro modelos no mesmo conjunto de teste e gera gráficos reais."""
    charts_dir.mkdir(parents=True, exist_ok=True)
    plt.rcParams["figure.facecolor"] = BG_CREAM
    plt.rcParams["axes.facecolor"] = BG_CREAM

    model_results: dict[str, Any] = {}
    roc_data: dict[str, tuple[np.ndarray, np.ndarray, float]] = {}
    cms: dict[str, np.ndarray] = {}

    for key, pipeline in trained_models.items():
        spec = MODEL_SPECS[key]
        y_train_pred = pipeline.predict(X_train)
        y_pred = pipeline.predict(X_test)
        y_prob = pipeline.predict_proba(X_test)[:, 1]

        train_acc = float(accuracy_score(y_train, y_train_pred))
        train_f1_macro = float(f1_score(y_train, y_train_pred, average="macro", zero_division=0))

        acc = float(accuracy_score(y_test, y_pred))
        prec_macro = float(precision_score(y_test, y_pred, average="macro", zero_division=0))
        rec_macro = float(recall_score(y_test, y_pred, average="macro", zero_division=0))
        f1_macro = float(f1_score(y_test, y_pred, average="macro", zero_division=0))

        prec_weighted = float(precision_score(y_test, y_pred, average="weighted", zero_division=0))
        rec_weighted = float(recall_score(y_test, y_pred, average="weighted", zero_division=0))
        f1_weighted = float(f1_score(y_test, y_pred, average="weighted", zero_division=0))

        # Métricas específicas da classe positiva (1 = Sucesso comercial)
        prec_pos = float(precision_score(y_test, y_pred, pos_label=1, zero_division=0))
        rec_pos = float(recall_score(y_test, y_pred, pos_label=1, zero_division=0))
        f1_pos = float(f1_score(y_test, y_pred, pos_label=1, zero_division=0))

        auc_val = float(roc_auc_score(y_test, y_prob))
        fpr, tpr, _ = roc_curve(y_test, y_prob)
        roc_data[key] = (fpr, tpr, auc_val)

        cm = confusion_matrix(y_test, y_pred, labels=[0, 1])
        cms[key] = cm
        tn, fp, fn, tp = [int(x) for x in cm.ravel()]

        cm_filename = f"cm_{key}.png"
        _plot_single_confusion_matrix(cm, spec["short_name"], charts_dir / cm_filename)

        report_dict = classification_report(
            y_test,
            y_pred,
            labels=[0, 1],
            target_names=[CLASS_NAMES[0], CLASS_NAMES[1]],
            output_dict=True,
            zero_division=0,
        )

        # Arredonda o relatório por classe para serialização limpa
        formatted_report = {}
        for cls_label in [CLASS_NAMES[0], CLASS_NAMES[1]]:
            formatted_report[cls_label] = {
                "precision": round(float(report_dict[cls_label]["precision"]), 4),
                "recall": round(float(report_dict[cls_label]["recall"]), 4),
                "f1_score": round(float(report_dict[cls_label]["f1-score"]), 4),
                "support": int(report_dict[cls_label]["support"]),
            }

        model_results[key] = {
            "key": key,
            "name": spec["name"],
            "short_name": spec["short_name"],
            "is_extra": spec["is_extra"],
            "training_summary": training_summaries[key],
            "metrics": {
                "train_accuracy": round(train_acc, 4),
                "train_f1_macro": round(train_f1_macro, 4),
                "accuracy": round(acc, 4),
                "precision_macro": round(prec_macro, 4),
                "recall_macro": round(rec_macro, 4),
                "f1_macro": round(f1_macro, 4),
                "precision_weighted": round(prec_weighted, 4),
                "recall_weighted": round(rec_weighted, 4),
                "f1_weighted": round(f1_weighted, 4),
                "precision_positive": round(prec_pos, 4),
                "recall_positive": round(rec_pos, 4),
                "f1_positive": round(f1_pos, 4),
                "roc_auc": round(auc_val, 4),
                "generalization_gap": round(train_acc - acc, 4),
            },
            "confusion_matrix": {
                "matrix": cm.tolist(),
                "tn": tn,
                "fp": fp,
                "fn": fn,
                "tp": tp,
                "chart": f"charts/{cm_filename}",
            },
            "classification_report": formatted_report,
        }

    # --- GRÁFICO 1: Painel 2x2 de matrizes de confusão ---
    fig, axes = plt.subplots(2, 2, figsize=(10.5, 8.6))
    fig.patch.set_facecolor(BG_CREAM)
    cmap = sns.light_palette(OLIVE, as_cmap=True)
    for ax, key in zip(axes.flat, ["knn", "decision_tree", "naive_bayes", "svm"]):
        res = model_results[key]
        sns.heatmap(
            cms[key],
            annot=True,
            fmt="d",
            cmap=cmap,
            cbar=False,
            xticklabels=["Baixo retorno", "Sucesso"],
            yticklabels=["Baixo retorno", "Sucesso"],
            linewidths=0.8,
            linecolor=BG_CREAM,
            annot_kws={"size": 12, "weight": "bold", "color": TEXT_DARK},
            ax=ax,
        )
        ax.set_title(
            f"{res['short_name']} (F1-Macro: {res['metrics']['f1_macro']:.3f})",
            fontsize=11,
            fontweight="bold",
            color=TEXT_DARK,
        )
        ax.set_xlabel("Previsto")
        ax.set_ylabel("Real")
    fig.suptitle("Matrizes de Confusão no Conjunto de Teste (20%)", fontsize=13, fontweight="bold", color=TEXT_DARK)
    fig.tight_layout()
    fig.savefig(charts_dir / "confusion_matrices_panel.png", dpi=150)
    plt.close(fig)

    # --- GRÁFICO 2: Curvas ROC comparativas ---
    fig, ax = plt.subplots(figsize=(7.6, 5.4))
    _apply_editorial_style(ax)
    roc_colors = {
        "knn": "#4A5859",
        "decision_tree": "#B8860B",
        "naive_bayes": WINE,
        "svm": OLIVE,
    }
    for key in ["knn", "decision_tree", "naive_bayes", "svm"]:
        fpr, tpr, auc_val = roc_data[key]
        label = f"{model_results[key]['short_name']} (AUC = {auc_val:.4f})"
        ax.plot(fpr, tpr, linewidth=2.1, color=roc_colors[key], label=label)
    ax.plot([0, 1], [0, 1], linestyle="--", color=TEXT_DARK, linewidth=1.0, alpha=0.6, label="Aleatório (AUC = 0.50)")
    ax.set_title("Curvas ROC no Conjunto de Teste (Classificação Binária)", fontsize=12, fontweight="bold", pad=12)
    ax.set_xlabel("Taxa de Falsos Positivos (FPR)")
    ax.set_ylabel("Taxa de Verdadeiros Positivos (TPR / Recall)")
    ax.legend(loc="lower right", frameon=True, facecolor=BG_CREAM, edgecolor=MUTED_BORDER)
    fig.tight_layout()
    fig.savefig(charts_dir / "roc_curves.png", dpi=150)
    plt.close(fig)

    # --- GRÁFICO 3: Comparação das métricas principais no teste ---
    fig, ax = plt.subplots(figsize=(9.0, 4.8))
    _apply_editorial_style(ax)
    model_keys = ["knn", "decision_tree", "naive_bayes", "svm"]
    x = np.arange(len(model_keys))
    width = 0.18
    metric_specs = [
        ("accuracy", "Acurácia", SAND),
        ("precision_macro", "Precisão Macro", "#8D8778"),
        ("recall_macro", "Recall Macro", WINE),
        ("f1_macro", "F1-Macro", OLIVE),
        ("roc_auc", "ROC-AUC", TEXT_DARK),
    ]
    for offset_idx, (m_key, m_label, color) in enumerate(metric_specs):
        vals = [model_results[k]["metrics"][m_key] for k in model_keys]
        offset = (offset_idx - 2) * width
        bars = ax.bar(x + offset, vals, width, label=m_label, color=color, edgecolor=BG_CREAM)
        for bar, val in zip(bars, vals):
            ax.text(
                bar.get_x() + bar.get_width() / 2.0,
                val + 0.012,
                f"{val:.2f}",
                ha="center",
                va="bottom",
                fontsize=7.2,
                color=TEXT_DARK,
                rotation=90,
            )
    ax.set_xticks(x)
    ax.set_xticklabels([model_results[k]["short_name"] for k in model_keys], fontsize=10, fontweight="bold")
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Pontuação (0 a 1)")
    ax.set_title("Comparação Científica dos Quatro Modelos no Conjunto de Teste", fontsize=12, fontweight="bold", pad=12)
    ax.legend(loc="upper right", ncol=3, frameon=True, facecolor=BG_CREAM, edgecolor=MUTED_BORDER, fontsize=8.5)
    fig.tight_layout()
    fig.savefig(charts_dir / "model_comparison.png", dpi=150)
    plt.close(fig)

    # --- GRÁFICO 4: Experimentos de K e distância do KNN ---
    knn_exps = training_summaries["knn"]["experiments"]
    fig, ax = plt.subplots(figsize=(7.4, 4.4))
    _apply_editorial_style(ax)
    for p_val, label, color, marker in [
        (2, "Euclidiana (p=2)", OLIVE, "o"),
        (1, "Manhattan (p=1)", WINE, "s"),
    ]:
        sub = [e for e in knn_exps if e["p"] == p_val]
        ks = [e["k"] for e in sub]
        scores = [e["cv_f1_macro_mean"] for e in sub]
        ax.plot(ks, scores, marker=marker, linewidth=2.0, color=color, label=label)
        for k_val, sc in zip(ks, scores):
            ax.text(k_val, sc + 0.004, f"{sc:.3f}", ha="center", fontsize=8.5, color=TEXT_DARK)
    ax.set_xticks([3, 5, 7])
    ax.set_xlabel("Número de vizinhos (K)")
    ax.set_ylabel("F1-Macro médio (Validação Cruzada)")
    ax.set_title("KNN: Comparação de K e Métrica de Distância (Treino CV)", fontsize=11.5, fontweight="bold", pad=12)
    ax.legend(frameon=True, facecolor=BG_CREAM, edgecolor=MUTED_BORDER)
    fig.tight_layout()
    fig.savefig(charts_dir / "knn_experiments.png", dpi=150)
    plt.close(fig)

    # --- GRÁFICO 5: Profundidade da Árvore de Decisão (Treino vs Validação Cruzada) ---
    dt_exps = training_summaries["decision_tree"]["experiments"]
    fig, ax = plt.subplots(figsize=(7.6, 4.5))
    _apply_editorial_style(ax)
    labels_dt = [e["max_depth"] for e in dt_exps]
    x_dt = np.arange(len(labels_dt))
    train_accs = [e["train_accuracy_mean"] for e in dt_exps]
    cv_accs = [e["cv_accuracy_mean"] for e in dt_exps]
    ax.plot(x_dt, train_accs, marker="o", linewidth=2.0, color=WINE, label="Acurácia no Treino (CV)")
    ax.plot(x_dt, cv_accs, marker="s", linewidth=2.0, color=OLIVE, label="Acurácia na Validação (CV)")
    for xi, tr, cv_v in zip(x_dt, train_accs, cv_accs):
        ax.text(xi, tr + 0.012, f"{tr:.3f}", ha="center", fontsize=8.5, color=WINE)
        ax.text(xi, cv_v - 0.028, f"{cv_v:.3f}", ha="center", fontsize=8.5, color=OLIVE)
    ax.set_xticks(x_dt)
    ax.set_xticklabels(labels_dt)
    ax.set_ylim(0.5, 1.06)
    ax.set_xlabel("Profundidade máxima (max_depth)")
    ax.set_ylabel("Acurácia")
    ax.set_title("Árvore de Decisão: Diagnóstico de Overfitting por Profundidade", fontsize=11.5, fontweight="bold", pad=12)
    ax.legend(frameon=True, facecolor=BG_CREAM, edgecolor=MUTED_BORDER)
    fig.tight_layout()
    fig.savefig(charts_dir / "decision_tree_depths.png", dpi=150)
    plt.close(fig)

    # Seleção científica do melhor modelo: prioriza F1-Macro, depois ROC-AUC, depois menor gap de generalização
    best_key = max(
        model_keys,
        key=lambda k: (
            model_results[k]["metrics"]["f1_macro"],
            model_results[k]["metrics"]["roc_auc"],
            -abs(model_results[k]["metrics"]["generalization_gap"]),
        ),
    )

    best_model_info = {
        "best_model_key": best_key,
        "best_model_name": model_results[best_key]["name"],
        "selection_criteria": (
            "Equilíbrio entre F1-Macro, ROC-AUC, equilíbrio entre classes e menor gap de "
            "generalização entre treino e teste (sem usar apenas acurácia isolada)."
        ),
        "metrics": model_results[best_key]["metrics"],
    }

    return {
        "split_info": {
            "train_size": int(len(X_train)),
            "test_size": int(len(X_test)),
            "train_positive_pct": round(float(y_train.mean()) * 100.0, 2),
            "test_positive_pct": round(float(y_test.mean()) * 100.0, 2),
        },
        "models": model_results,
        "best_model": best_model_info,
        "charts": {
            "confusion_matrices_panel": "charts/confusion_matrices_panel.png",
            "roc_curves": "charts/roc_curves.png",
            "model_comparison": "charts/model_comparison.png",
            "knn_experiments": "charts/knn_experiments.png",
            "decision_tree_depths": "charts/decision_tree_depths.png",
        },
    }
