# -*- coding: utf-8 -*-
"""
task4_experiments.py — Task 4: Parameter Studies and Model Comparisons
======================================================================

Dedicated script for Task 4 (4.1–4.4) following Lab_Manual.md Section 6:
    4.1 Random Forest parameter study (vary max_depth; fixed SMOTE)
    4.2 SMOTE parameter study (vary sampling_strategy; fixed RF from 4.1)
    4.3 Classifier comparison on the untouched test set
        (selected RandomForestScratch vs LogisticRegression vs RBF-SVM)
    4.4 Data generation comparison on the untouched test set
        (SMOTE vs TabularVAE, TabularGAN, and TabularDDPM with the same RF)

Validation protocol:
    - Stratified 75/25 train/test split (seed=42), identical to student_template.py.
    - For 4.1 and 4.2, a stratified 80/20 fit/validation split is made inside the
      original training set BEFORE scaling or oversampling.
    - Standardization and SMOTE are fitted on the fitting subset only during tuning.
    - Settings are selected by validation F1; the test set is touched only in 4.3 & 4.4.

Run from the code/ directory:
    python task4_experiments.py
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC

from smote import SMOTE
from generators import TabularVAE, TabularGAN, TabularDDPM
from student_template import (
    DROP_COLUMNS,
    RANDOM_STATE,
    TARGET_COLUMN,
    RandomForestScratch,
)
from utils import evaluate_model, print_metrics_table, plot_metrics_comparison


# ======================================================================
# Helpers: leak-free preprocessing, reporting, and plotting
# ======================================================================
def class_counts(y) -> dict[int, int]:
    """Return class counts as a clean {class_label: count} dictionary."""
    classes, counts = np.unique(y, return_counts=True)
    return {int(c): int(n) for c, n in zip(classes, counts)}


def load_raw_train_test_split(csv_path: str = "loan.csv"):
    """Load and clean loan.csv and apply the 75/25 stratified split BEFORE scaling."""
    df = pd.read_csv(csv_path)
    df = df.drop(columns=[c for c in DROP_COLUMNS if c in df.columns])
    df["Experience"] = df["Experience"].abs()

    y = df[TARGET_COLUMN].values
    X = df.drop(columns=[TARGET_COLUMN]).values.astype(float)
    feature_names = df.drop(columns=[TARGET_COLUMN]).columns.tolist()

    X_train_raw, X_test_raw, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=RANDOM_STATE, stratify=y
    )
    return X_train_raw, X_test_raw, y_train, y_test, feature_names


def standardize_fit_transform(X_fit: np.ndarray, X_eval: np.ndarray):
    """Fit standardization parameters on X_fit only, then transform X_fit and X_eval."""
    mean = X_fit.mean(axis=0)
    std = X_fit.std(axis=0)
    std[std == 0] = 1.0
    return (X_fit - mean) / std, (X_eval - mean) / std


def evaluate_with_campaign_counts(y_true, y_pred, y_prob, model_name: str,
                                  training_data: str, classifier_name: str) -> dict:
    """Compute classification metrics plus confusion-matrix campaign counts (FP/FN)."""
    res = evaluate_model(y_true, y_pred, y_prob, model_name)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
    res["training_data"] = training_data
    res["classifier"] = classifier_name
    res["tp"] = int(tp)
    res["fp"] = int(fp)  # unnecessary marketing contacts
    res["fn"] = int(fn)  # missed loan acceptors
    res["tn"] = int(tn)
    return res


def plot_validation_curve(param_values, results, param_name: str, best_value,
                          title: str, save_path: str):
    """Plot validation F1, Precision, and Recall against a tuned hyperparameter."""
    f1s = [r["f1"] for r in results]
    precs = [r["precision"] for r in results]
    recs = [r["recall"] for r in results]

    fig, ax = plt.subplots(figsize=(7.5, 4.8))
    ax.plot(param_values, f1s, marker="o", linewidth=2.4, color="#1f77b4", label="Validation F1")
    ax.plot(param_values, precs, marker="s", linestyle="--", alpha=0.85, color="#ff7f0e",
            label="Validation Precision")
    ax.plot(param_values, recs, marker="^", linestyle=":", alpha=0.85, color="#2ca02c",
            label="Validation Recall")

    for x_val, f1_val in zip(param_values, f1s):
        ax.annotate(
            f"{f1_val:.3f}",
            (x_val, f1_val),
            textcoords="offset points",
            xytext=(0, -15),
            ha="center",
            fontsize=8.5,
            color="#1f77b4",
            fontweight="bold",
        )

    best_idx = param_values.index(best_value)
    ax.axvline(best_value, color="#d62728", linestyle="-.", alpha=0.65)
    ax.scatter(
        [best_value],
        [f1s[best_idx]],
        color="#d62728",
        s=100,
        zorder=5,
        label=f"Selected ({param_name}={best_value}, F1={f1s[best_idx]:.3f})",
    )

    ax.set_xticks(param_values)
    ax.set_xlabel(param_name)
    ax.set_ylabel("Validation Score")
    y_min = max(0.0, min(min(f1s), min(precs), min(recs)) - 0.08)
    ax.set_ylim(y_min, 1.03)
    ax.set_title(title)
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)


def print_report_table(rows: list[dict]):
    """Print a Markdown summary table matching Lab_Report_Template.md Section 5.4,
    plus campaign-impact error counts (FP = unnecessary contacts, FN = missed customers)."""
    print("\nMarkdown Table (for Lab Report Section 5.4):")
    print("| Training data | Classifier | Accuracy | Precision | Recall | F1 | ROC AUC | FP (Unnecessary) | FN (Missed) |")
    print("|---|---|---:|---:|---:|---:|---:|---:|---:|")
    for r in rows:
        print(
            f"| {r['training_data']} | {r['classifier']} | "
            f"{r['accuracy']:.3f} | {r['precision']:.3f} | {r['recall']:.3f} | "
            f"{r['f1']:.3f} | {r['auc']:.3f} | {r['fp']} | {r['fn']} |"
        )


# ======================================================================
# Task 4.1: Random Forest Parameter Study
# ======================================================================
def run_task4_1_rf_study(X_fit, y_fit, X_val, y_val,
                         n_estimators: int = 50,
                         max_depth_values=(4, 6, 8, 10, 12)):
    """Keep SMOTE fixed and vary max_depth in RandomForestScratch."""
    print("\n" + "-" * 72)
    print(f"Task 4.1: Random Forest Study — max_depth in {list(max_depth_values)}")
    print(f"Fixed settings: n_estimators={n_estimators}, max_features='sqrt', "
          f"SMOTE(k_neighbors=5, sampling_strategy='auto')")
    print("-" * 72)

    smote = SMOTE(k_neighbors=5, sampling_strategy="auto", random_state=RANDOM_STATE)
    X_fit_smote, y_fit_smote = smote.fit_resample(X_fit, y_fit)
    print(f"Fit set class counts before SMOTE: {class_counts(y_fit)}")
    print(f"Fit set class counts after SMOTE:  {class_counts(y_fit_smote)}")

    results = []
    for depth in max_depth_values:
        rf = RandomForestScratch(
            n_estimators=n_estimators,
            max_depth=depth,
            max_features="sqrt",
            random_state=RANDOM_STATE,
        )
        rf.fit(X_fit_smote, y_fit_smote)
        proba = rf.predict_proba(X_val)[:, 1]
        pred = rf.predict(X_val)
        results.append(evaluate_model(y_val, pred, proba, f"RF (max_depth={depth})"))

    print_metrics_table(results)
    best_idx = int(np.argmax([r["f1"] for r in results]))
    best_depth = list(max_depth_values)[best_idx]
    print(
        f"--> Selected max_depth = {best_depth} "
        f"(Val Precision={results[best_idx]['precision']:.3f}, "
        f"Recall={results[best_idx]['recall']:.3f}, F1={results[best_idx]['f1']:.3f})"
    )

    plot_validation_curve(
        list(max_depth_values),
        results,
        param_name="max_depth",
        best_value=best_depth,
        title="Task 4.1: Random Forest Validation Curve (max_depth)",
        save_path="task4_1_rf_validation.png",
    )
    print("Saved validation curve: task4_1_rf_validation.png")
    return best_depth, results


# ======================================================================
# Task 4.2: SMOTE Parameter Study
# ======================================================================
def run_task4_2_smote_study(X_fit, y_fit, X_val, y_val,
                            best_max_depth: int,
                            n_estimators: int = 50,
                            k_neighbors: int = 5,
                            strategy_values=(0.2, 0.3, 0.5, 0.75, 1.0)):
    """Fix the selected RF from 4.1 and vary SMOTE sampling_strategy."""
    print("\n" + "-" * 72)
    print(f"Task 4.2: SMOTE Study — sampling_strategy in {list(strategy_values)}")
    print(f"Fixed settings: RF(n_estimators={n_estimators}, max_depth={best_max_depth}, "
          f"max_features='sqrt'), k_neighbors={k_neighbors}")
    print("-" * 72)

    results = []
    for strat in strategy_values:
        smote = SMOTE(
            k_neighbors=k_neighbors,
            sampling_strategy=strat,
            random_state=RANDOM_STATE,
        )
        X_fit_res, y_fit_res = smote.fit_resample(X_fit, y_fit)
        print(f"  sampling_strategy={strat:<4} -> fit class counts: {class_counts(y_fit_res)}")

        rf = RandomForestScratch(
            n_estimators=n_estimators,
            max_depth=best_max_depth,
            max_features="sqrt",
            random_state=RANDOM_STATE,
        )
        rf.fit(X_fit_res, y_fit_res)
        proba = rf.predict_proba(X_val)[:, 1]
        pred = rf.predict(X_val)
        results.append(evaluate_model(y_val, pred, proba, f"SMOTE (strategy={strat})"))

    print_metrics_table(results)
    best_idx = int(np.argmax([r["f1"] for r in results]))
    best_strategy = list(strategy_values)[best_idx]
    print(
        f"--> Selected sampling_strategy = {best_strategy} "
        f"(Val Precision={results[best_idx]['precision']:.3f}, "
        f"Recall={results[best_idx]['recall']:.3f}, F1={results[best_idx]['f1']:.3f})"
    )

    plot_validation_curve(
        list(strategy_values),
        results,
        param_name="sampling_strategy",
        best_value=best_strategy,
        title="Task 4.2: SMOTE Validation Curve (sampling_strategy)",
        save_path="task4_2_smote_validation.png",
    )
    print("Saved validation curve: task4_2_smote_validation.png")
    return best_strategy, results


# ======================================================================
# Task 4.3: Classifier Comparison (Untouched Test Set)
# ======================================================================
def run_task4_3_classifier_comparison(X_train_smote, y_train_smote, X_test, y_test,
                                      best_max_depth: int, n_estimators: int = 50):
    """Compare selected RandomForestScratch against LogisticRegression and RBF-SVM
    trained on the exact same SMOTE-augmented full training set."""
    print("\n" + "-" * 72)
    print("Task 4.3: Classifier Comparison on Untouched Test Set (SMOTE Training Data)")
    print("-" * 72)

    # 1) Selected hand-written Random Forest (reused as baseline row in Task 4.4)
    rf = RandomForestScratch(
        n_estimators=n_estimators,
        max_depth=best_max_depth,
        max_features="sqrt",
        random_state=RANDOM_STATE,
    )
    rf.fit(X_train_smote, y_train_smote)
    rf_row = evaluate_with_campaign_counts(
        y_test,
        rf.predict(X_test),
        rf.predict_proba(X_test)[:, 1],
        model_name="SMOTE + Scratch RF",
        training_data="SMOTE",
        classifier_name=f"RandomForestScratch (depth={best_max_depth})",
    )

    # 2) Logistic Regression (probabilities for ROC AUC)
    lr = LogisticRegression(max_iter=1000, random_state=RANDOM_STATE)
    lr.fit(X_train_smote, y_train_smote)
    lr_row = evaluate_with_campaign_counts(
        y_test,
        lr.predict(X_test),
        lr.predict_proba(X_test)[:, 1],
        model_name="SMOTE + LogisticReg",
        training_data="SMOTE",
        classifier_name="LogisticRegression",
    )

    # 3) RBF-SVM (decision_function scores for ROC AUC)
    svm = SVC(kernel="rbf", C=1.0, random_state=RANDOM_STATE)
    svm.fit(X_train_smote, y_train_smote)
    svm_row = evaluate_with_campaign_counts(
        y_test,
        svm.predict(X_test),
        svm.decision_function(X_test),
        model_name="SMOTE + RBF-SVM",
        training_data="SMOTE",
        classifier_name="SVC (RBF)",
    )

    rows = [rf_row, lr_row, svm_row]
    print_metrics_table(rows)
    return rf_row, rows


# ======================================================================
# Task 4.4: Data Generation Comparison (Untouched Test Set)
# ======================================================================
def run_task4_4_generator_comparison(X_train, y_train, X_test, y_test,
                                     smote_rf_row: dict,
                                     best_max_depth: int,
                                     best_strategy: float,
                                     n_estimators: int = 50):
    """Compare SMOTE against TabularVAE, TabularGAN, and TabularDDPM using the
    exact same target class ratio from 4.2 and the exact same RandomForestScratch."""
    print("\n" + "-" * 72)
    print(f"Task 4.4: Data Generation Comparison on Untouched Test Set "
          f"(target sampling_strategy={best_strategy})")
    print("-" * 72)

    generators = [
        (
            "TabularVAE",
            TabularVAE(
                latent_dim=8,
                hidden_dim=64,
                epochs=40,
                batch_size=64,
                lr=1e-3,
                sampling_strategy=best_strategy,
                random_state=RANDOM_STATE,
            ),
        ),
        (
            "TabularGAN",
            TabularGAN(
                latent_dim=16,
                hidden_dim=64,
                epochs=60,
                batch_size=64,
                lr=1e-3,
                sampling_strategy=best_strategy,
                random_state=RANDOM_STATE,
            ),
        ),
        (
            "TabularDDPM",
            TabularDDPM(
                timesteps=50,
                hidden_dim=128,
                epochs=50,
                batch_size=64,
                lr=1e-3,
                sampling_strategy=best_strategy,
                random_state=RANDOM_STATE,
            ),
        ),
    ]

    rows = [smote_rf_row]
    for gen_name, generator in generators:
        X_aug, y_aug = generator.fit_resample(X_train, y_train)
        print(f"  {gen_name:<12} class counts after oversampling: {class_counts(y_aug)}")

        rf = RandomForestScratch(
            n_estimators=n_estimators,
            max_depth=best_max_depth,
            max_features="sqrt",
            random_state=RANDOM_STATE,
        )
        rf.fit(X_aug, y_aug)
        rows.append(
            evaluate_with_campaign_counts(
                y_test,
                rf.predict(X_test),
                rf.predict_proba(X_test)[:, 1],
                model_name=f"{gen_name} + Scratch RF",
                training_data=gen_name,
                classifier_name=f"RandomForestScratch (depth={best_max_depth})",
            )
        )

    print_metrics_table(rows)
    return rows


# ======================================================================
# Main entry point
# ======================================================================
def main():
    print("=" * 72)
    print("TASK 4: PARAMETER STUDIES AND MODEL COMPARISONS")
    print("=" * 72)

    # 1. Load unscaled 75/25 stratified split (test set stays untouched until 4.3 & 4.4)
    X_train_raw, X_test_raw, y_train, y_test, _ = load_raw_train_test_split("loan.csv")

    # 2. Inner stratified 80/20 fit/validation split BEFORE scaling or SMOTE
    X_fit_raw, X_val_raw, y_fit, y_val = train_test_split(
        X_train_raw, y_train, test_size=0.20, random_state=RANDOM_STATE, stratify=y_train
    )
    X_fit, X_val = standardize_fit_transform(X_fit_raw, X_val_raw)

    print(f"Seed: {RANDOM_STATE} | Outer split: 75/25 stratified | Inner split: 80/20 stratified")
    print(f"  Fit set:  {X_fit.shape}, class counts = {class_counts(y_fit)}")
    print(f"  Val set:  {X_val.shape}, class counts = {class_counts(y_val)}")
    print(f"  Test set: {X_test_raw.shape}, class counts = {class_counts(y_test)} (held out)")

    # Task 4.1: Random Forest study
    n_estimators = 50
    best_max_depth, _ = run_task4_1_rf_study(
        X_fit, y_fit, X_val, y_val,
        n_estimators=n_estimators,
        max_depth_values=(4, 6, 8, 10, 12),
    )

    # Task 4.2: SMOTE study
    k_neighbors = 5
    best_strategy, _ = run_task4_2_smote_study(
        X_fit, y_fit, X_val, y_val,
        best_max_depth=best_max_depth,
        n_estimators=n_estimators,
        k_neighbors=k_neighbors,
        strategy_values=(0.2, 0.3, 0.5, 0.75, 1.0),
    )

    # Refit preprocessing & selected SMOTE on full training set for 4.3 & 4.4
    X_train_full, X_test_full = standardize_fit_transform(X_train_raw, X_test_raw)
    print("\n" + "=" * 72)
    print("Refitting Preprocessing & Augmentation on Full Training Set (Tasks 4.3 & 4.4)")
    print("=" * 72)
    print(f"Full train class counts before augmentation: {class_counts(y_train)}")

    smote_selected = SMOTE(
        k_neighbors=k_neighbors,
        sampling_strategy=best_strategy,
        random_state=RANDOM_STATE,
    )
    X_train_smote, y_train_smote = smote_selected.fit_resample(X_train_full, y_train)
    print(
        f"Full train class counts after SMOTE (k={k_neighbors}, "
        f"strategy={best_strategy}): {class_counts(y_train_smote)}"
    )

    # Task 4.3: Classifier comparison
    smote_rf_row, clf_rows = run_task4_3_classifier_comparison(
        X_train_smote, y_train_smote, X_test_full, y_test,
        best_max_depth=best_max_depth,
        n_estimators=n_estimators,
    )

    # Task 4.4: Generator comparison (reusing smote_rf_row)
    gen_rows = run_task4_4_generator_comparison(
        X_train_full, y_train, X_test_full, y_test,
        smote_rf_row=smote_rf_row,
        best_max_depth=best_max_depth,
        best_strategy=best_strategy,
        n_estimators=n_estimators,
    )

    # Combined test-set summary (deduplicating the shared SMOTE + Scratch RF row)
    all_test_rows = clf_rows + gen_rows[1:]
    print("\n" + "=" * 72)
    print("Combined Task 4.3 & 4.4 Test-Set Summary (Same Untouched 1,250-Sample Test Set)")
    print("=" * 72)
    print_metrics_table(all_test_rows)
    print_report_table(all_test_rows)

    fig = plot_metrics_comparison(all_test_rows, save_path=None)
    ax = fig.axes[0]
    ax.set_title("Task 4.3 & 4.4: Untouched Test-Set Performance Comparison", pad=32)
    ax.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, 1.13),
        ncol=3,
        frameon=True,
        fontsize=8.5,
    )
    fig.tight_layout()
    fig.savefig("task4_test_comparison.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("\nSaved test comparison chart: task4_test_comparison.png")


if __name__ == "__main__":
    main()
