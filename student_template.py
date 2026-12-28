# -*- coding: utf-8 -*-
"""
student_template.py — Student lab main script template
======================================================

Complete two core tasks in this file (locations marked 【TODO】):
    Task 1: Call the provided SMOTE source (smote.py) to oversample the training set;
    Task 2: Using the provided decision-tree code (decision_tree.py) as the base learner,
            hand-write a RandomForestScratch class.

Task 4 is required. Add both parameter studies and both model comparisons here
or in a separate script. See Lab_Manual.md for the validation protocol.

For Task 3, the remaining parts (data loading, preprocessing, evaluation, plotting) are already provided
and can be run directly to help you understand the full workflow. After finishing the
TODOs, run this file:

    python student_template.py

After running, the terminal will print a comparison table for 4 setups:
    1. Original data + single decision tree
    2. Original data + random forest
    3. SMOTE data + single decision tree
    4. SMOTE data + random forest
and show/save a comparison bar chart metrics_comparison.png.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC

from smote import SMOTE
from decision_tree import DecisionTreeClassifier
from generators import TabularVAE
from utils import evaluate_model, print_metrics_table, plot_metrics_comparison

RANDOM_STATE = 42


# ======================================================================
# Part 1: Data loading and preprocessing (provided — do not modify)
# ======================================================================
TARGET_COLUMN = "Personal Loan"  # Target: whether the customer accepted the personal loan offer (1=yes, 0=no)
DROP_COLUMNS = ["ID", "ZIP Code"]  # ID has no predictive value; ZIP Code is high-cardinality geo code — dropped for this lab


def load_and_preprocess_data(csv_path="loan.csv"):
    """Load loan.csv, apply basic cleaning, and split train/test.

    See Lab Manual Section 4 for field descriptions. Only two cleaning steps here:
        1. Drop ID and ZIP Code, which do not help prediction directly;
        2. Correct a few negative Experience values (data-entry errors in the raw data).
    Other fields (Family, Education, etc.) are small-range integer encodings and can be
    used directly as numeric features for threshold-based trees/forests — no one-hot needed.
    """
    df = pd.read_csv(csv_path)

    df = df.drop(columns=[c for c in DROP_COLUMNS if c in df.columns])
    df["Experience"] = df["Experience"].abs()

    y = df[TARGET_COLUMN].values
    X = df.drop(columns=[TARGET_COLUMN]).values
    feature_names = df.drop(columns=[TARGET_COLUMN]).columns.tolist()

    X = X.astype(float)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=RANDOM_STATE, stratify=y
    )

    # Simple standardization (not required for tree models, but good practice; does not change tree results)
    mean, std = X_train.mean(axis=0), X_train.std(axis=0)
    std[std == 0] = 1.0
    X_train = (X_train - mean) / std
    X_test = (X_test - mean) / std

    return X_train, X_test, y_train, y_test, feature_names


# ======================================================================
# Part 2 【Task 1 TODO】: Call provided SMOTE to oversample the training set
# ======================================================================
def apply_smote(X_train, y_train, k_neighbors=5, sampling_strategy="auto",
                random_state=RANDOM_STATE):
    """
    TODO (Task 1):
        1. Instantiate the SMOTE class from smote.py
           (Hint: start with k_neighbors=5, sampling_strategy='auto',
            then try adjusting sampling_strategy and observe changes)
        2. Call fit_resample to oversample (X_train, y_train)
        3. Print class distributions before and after oversampling to verify
        4. Return the oversampled (X_train_smote, y_train_smote)

    Note:
        - Apply SMOTE only to the training set; the test set must keep the original
          distribution, otherwise evaluation will be distorted!
    """
    # ------------------------ Implement below ------------------------
    before_dist = {int(k): int(v) for k, v in zip(*np.unique(y_train, return_counts=True))}
    print("Class distribution before SMOTE:", before_dist)

    smote = SMOTE(
        k_neighbors=k_neighbors,
        sampling_strategy=sampling_strategy,
        random_state=random_state,
    )
    X_train_smote, y_train_smote = smote.fit_resample(X_train, y_train)

    after_dist = {int(k): int(v) for k, v in zip(*np.unique(y_train_smote, return_counts=True))}
    print("Class distribution after SMOTE: ", after_dist)
    return X_train_smote, y_train_smote
    # -----------------------------------------------------------------


# ======================================================================
# Part 3 【Task 2 TODO】: Hand-write Random Forest
# ======================================================================
class RandomForestScratch:
    """Random Forest (Bagging + decision trees + majority voting); base learner reused from decision_tree.py.

    Implement __init__ / fit / predict / predict_proba.
    """

    def __init__(self, n_estimators=50, max_depth=6, max_features="sqrt",
                 random_state=None):
        """
        Parameters:
            n_estimators : number of trees
            max_depth    : max depth of each tree (passed to DecisionTreeClassifier)
            max_features : number of features randomly selected at each split; can be:
                             - 'sqrt': use sqrt(n_features) (common RF setting)
                             - int: specify the feature count directly
            random_state : random seed for reproducibility
        """
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.max_features = max_features
        self.random_state = random_state

        self.trees_ = []          # TODO: store each trained tree
        self.classes_ = None

    def _resolve_max_features(self, n_features):
        """Compute the actual number of features (int) from self.max_features."""
        if self.max_features == "sqrt":
            return max(1, int(np.sqrt(n_features)))
        if isinstance(self.max_features, int):
            return min(self.max_features, n_features)
        return n_features

    def fit(self, X, y):
        """
        TODO (Task 2 core step 1/2):
            For each of self.n_estimators trees:
                a) 【Sample randomness】Bootstrap: draw with replacement from the
                   training set a subset of the same size for this tree.
                   Hint: use np.random.choice(n_samples, size=n_samples,
                         replace=True) to get sample indices.
                b) Train a DecisionTreeClassifier from decision_tree.py:
                   - Set max_depth to self.max_depth
                   - Set max_features to the result of self._resolve_max_features(...)
                     (each node split then automatically uses "feature randomness";
                      see _best_split in decision_tree.py)
                   - Prefer a different random_state per tree (e.g.
                     self.random_state + i) so each tree has distinct randomness
                c) Append the trained tree to self.trees_
            Finally set self.classes_ (e.g. via np.unique on y).
        """
        X = np.asarray(X, dtype=float)
        y = np.asarray(y)
        # ------------------------ Implement below ------------------------
        n_samples, n_features = X.shape
        self.classes_ = np.unique(y)
        self.trees_ = []

        rng = np.random.RandomState(self.random_state)
        max_feat = self._resolve_max_features(n_features)

        for i in range(self.n_estimators):
            # a) Sample randomness (Bootstrap: draw with replacement)
            indices = rng.choice(n_samples, size=n_samples, replace=True)
            X_boot, y_boot = X[indices], y[indices]
            while len(np.unique(y_boot)) < 2:
                indices = rng.choice(n_samples, size=n_samples, replace=True)
                X_boot, y_boot = X[indices], y[indices]

            # b) Feature randomness via max_features + distinct seed per tree
            tree_seed = None if self.random_state is None else self.random_state + i
            tree = DecisionTreeClassifier(
                max_depth=self.max_depth,
                max_features=max_feat,
                random_state=tree_seed,
            )
            tree.fit(X_boot, y_boot)

            # c) Save trained tree
            self.trees_.append(tree)

        return self
        # -----------------------------------------------------------------

    def predict_proba(self, X):
        """
        TODO (Task 2 core step 2/2):
            Call predict_proba(X) on each tree in self.trees_,
            【average】all trees' probability outputs as the forest's final output.
            Return an array of shape (n_samples, 2).
        """
        X = np.asarray(X, dtype=float)
        # ------------------------ Implement below ------------------------
        if not self.trees_:
            raise RuntimeError("RandomForestScratch must be fitted before calling predict_proba.")
        all_probas = np.array([tree.predict_proba(X) for tree in self.trees_])
        return np.mean(all_probas, axis=0)
        # -----------------------------------------------------------------

    def predict(self, X):
        """
        Hint: majority voting is equivalent to averaging probabilities then taking
        the class with max probability, so this method can be based on predict_proba
        without rewriting voting logic.
        """
        proba = self.predict_proba(X)
        pred_idx = np.argmax(proba, axis=1)
        return self.classes_[pred_idx]

    def score(self, X, y):
        y = np.asarray(y)
        return np.mean(self.predict(X) == y)


# ======================================================================
# Part 4: Train + evaluate + compare (provided — do not modify)
# ======================================================================
def run_experiment():
    print("=" * 70)
    print("Step 1: Load and preprocess loan.csv")
    X_train, X_test, y_train, y_test, feature_names = load_and_preprocess_data()
    print(f"Train set size: {X_train.shape}, Test set size: {X_test.shape}")
    print("Train set class distribution:", dict(zip(*np.unique(y_train, return_counts=True))))

    print("\nStep 2: Call SMOTE to oversample the training set (Task 1)")
    X_train_smote, y_train_smote = apply_smote(X_train, y_train)

    results = []

    print("\nStep 3: Train [Original data + single decision tree]")
    tree_raw = DecisionTreeClassifier(max_depth=6, random_state=RANDOM_STATE)
    tree_raw.fit(X_train, y_train)
    proba = tree_raw.predict_proba(X_test)[:, 1]
    pred = tree_raw.predict(X_test)
    results.append(evaluate_model(y_test, pred, proba, "Decision Tree (raw)"))

    print("Step 4: Train [Original data + random forest] (Task 2)")
    rf_raw = RandomForestScratch(n_estimators=50, max_depth=6,
                                  max_features="sqrt", random_state=RANDOM_STATE)
    rf_raw.fit(X_train, y_train)
    proba = rf_raw.predict_proba(X_test)[:, 1]
    pred = rf_raw.predict(X_test)
    results.append(evaluate_model(y_test, pred, proba, "Random Forest (raw)"))

    print("Step 5: Train [SMOTE data + single decision tree]")
    tree_smote = DecisionTreeClassifier(max_depth=6, random_state=RANDOM_STATE)
    tree_smote.fit(X_train_smote, y_train_smote)
    proba = tree_smote.predict_proba(X_test)[:, 1]
    pred = tree_smote.predict(X_test)
    results.append(evaluate_model(y_test, pred, proba, "Decision Tree (SMOTE)"))

    print("Step 6: Train [SMOTE data + random forest]")
    rf_smote = RandomForestScratch(n_estimators=50, max_depth=6,
                                    max_features="sqrt", random_state=RANDOM_STATE)
    rf_smote.fit(X_train_smote, y_train_smote)
    proba = rf_smote.predict_proba(X_test)[:, 1]
    pred = rf_smote.predict(X_test)
    results.append(evaluate_model(y_test, pred, proba, "Random Forest (SMOTE)"))

    print("\n" + "=" * 70)
    print("Four-way experiment comparison:")
    print_metrics_table(results)

    fig = plot_metrics_comparison(results, save_path="metrics_comparison.png")
    print("\nComparison bar chart saved as metrics_comparison.png")

    return results


# ======================================================================
# Part 5 (Task 4): Parameter Studies and Model Comparisons
# ======================================================================
def _class_counts(y):
    """Return class distribution as a clean {int: int} dictionary."""
    return {int(k): int(v) for k, v in zip(*np.unique(y, return_counts=True))}


def _load_raw_train_test_split(csv_path="loan.csv"):
    """Load loan.csv, apply basic cleaning, and perform the 75/25 stratified split
    WITHOUT scaling, so validation preprocessing fits on the fitting subset only."""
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


def _standardize_fit_transform(X_fit, X_eval):
    """Fit z-score standardization on X_fit only, then transform X_fit and X_eval."""
    mean = X_fit.mean(axis=0)
    std = X_fit.std(axis=0)
    std[std == 0] = 1.0
    return (X_fit - mean) / std, (X_eval - mean) / std


def _plot_validation_curve(param_values, results, param_name, best_value, title, save_path):
    """Plot validation F1 (with Precision and Recall) against a hyperparameter."""
    f1s = [r["f1"] for r in results]
    precs = [r["precision"] for r in results]
    recs = [r["recall"] for r in results]

    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.plot(param_values, f1s, marker="o", linewidth=2.2, label="Validation F1")
    ax.plot(param_values, precs, marker="s", linestyle="--", alpha=0.8, label="Validation Precision")
    ax.plot(param_values, recs, marker="^", linestyle=":", alpha=0.8, label="Validation Recall")

    best_idx = param_values.index(best_value)
    ax.axvline(best_value, color="red", linestyle="-.", alpha=0.6)
    ax.scatter([best_value], [f1s[best_idx]], color="red", s=90, zorder=5,
               label=f"Selected ({param_name}={best_value}, F1={f1s[best_idx]:.3f})")

    ax.set_xticks(param_values)
    ax.set_xlabel(param_name)
    ax.set_ylabel("Validation Score")
    ax.set_ylim(0.5, 1.03)
    ax.set_title(title)
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)


def run_task4(csv_path="loan.csv"):
    """Execute Task 4.1–4.4 following the Lab Manual validation protocol."""
    print("\n" + "=" * 70)
    print("TASK 4: PARAMETER STUDIES AND MODEL COMPARISONS")
    print("=" * 70)

    # Load unscaled 75/25 train/test split; keep test set untouched until 4.3 & 4.4
    X_train_raw, X_test_raw, y_train, y_test, _ = _load_raw_train_test_split(csv_path)

    # Stratified 80/20 fit/validation split inside the original training set BEFORE scaling/SMOTE
    X_fit_raw, X_val_raw, y_fit, y_val = train_test_split(
        X_train_raw, y_train, test_size=0.20, random_state=RANDOM_STATE, stratify=y_train
    )
    X_fit, X_val = _standardize_fit_transform(X_fit_raw, X_val_raw)

    print(f"Protocol: seed={RANDOM_STATE}, train/test=75/25, inner fit/val=80/20 (stratified)")
    print(f"Fit set: {X_fit.shape}, class counts={_class_counts(y_fit)}")
    print(f"Val set: {X_val.shape}, class counts={_class_counts(y_val)}")
    print(f"Test set (held out): {X_test_raw.shape}, class counts={_class_counts(y_test)}")

    # ------------------------------------------------------------------
    # Task 4.1: Random Forest parameter study (vary max_depth, SMOTE fixed)
    # ------------------------------------------------------------------
    print("\n" + "-" * 70)
    print("Task 4.1: Random Forest Parameter Study (max_depth; fixed SMOTE k=5, strategy='auto')")
    print("-" * 70)
    smote_fixed = SMOTE(k_neighbors=5, sampling_strategy="auto", random_state=RANDOM_STATE)
    X_fit_smote_41, y_fit_smote_41 = smote_fixed.fit_resample(X_fit, y_fit)
    print(f"Fit set after fixed SMOTE: {_class_counts(y_fit_smote_41)}")

    n_estimators_fixed = 50
    max_depth_candidates = [4, 6, 8, 10]
    rf_val_results = []
    for depth in max_depth_candidates:
        rf = RandomForestScratch(
            n_estimators=n_estimators_fixed,
            max_depth=depth,
            max_features="sqrt",
            random_state=RANDOM_STATE,
        )
        rf.fit(X_fit_smote_41, y_fit_smote_41)
        val_proba = rf.predict_proba(X_val)[:, 1]
        val_pred = rf.predict(X_val)
        rf_val_results.append(
            evaluate_model(y_val, val_pred, val_proba, f"RF (max_depth={depth})")
        )

    print_metrics_table(rf_val_results)
    best_rf_idx = int(np.argmax([r["f1"] for r in rf_val_results]))
    best_max_depth = max_depth_candidates[best_rf_idx]
    print(
        f"Selected from 4.1: max_depth={best_max_depth} "
        f"(n_estimators={n_estimators_fixed}, val F1={rf_val_results[best_rf_idx]['f1']:.3f})"
    )
    _plot_validation_curve(
        max_depth_candidates,
        rf_val_results,
        param_name="max_depth",
        best_value=best_max_depth,
        title="Task 4.1: Random Forest Validation Curve (max_depth)",
        save_path="task4_1_rf_validation.png",
    )
    print("Validation curve saved as task4_1_rf_validation.png")

    # ------------------------------------------------------------------
    # Task 4.2: SMOTE parameter study (vary sampling_strategy, RF fixed)
    # ------------------------------------------------------------------
    print("\n" + "-" * 70)
    print(
        f"Task 4.2: SMOTE Parameter Study (sampling_strategy; fixed RF "
        f"n_estimators={n_estimators_fixed}, max_depth={best_max_depth})"
    )
    print("-" * 70)
    k_neighbors_fixed = 5
    strategy_candidates = [0.25, 0.5, 0.75, 1.0]
    smote_val_results = []
    for strat in strategy_candidates:
        smote = SMOTE(
            k_neighbors=k_neighbors_fixed,
            sampling_strategy=strat,
            random_state=RANDOM_STATE,
        )
        X_fit_res, y_fit_res = smote.fit_resample(X_fit, y_fit)
        print(f"  sampling_strategy={strat:<4} -> fit class counts: {_class_counts(y_fit_res)}")

        rf = RandomForestScratch(
            n_estimators=n_estimators_fixed,
            max_depth=best_max_depth,
            max_features="sqrt",
            random_state=RANDOM_STATE,
        )
        rf.fit(X_fit_res, y_fit_res)
        val_proba = rf.predict_proba(X_val)[:, 1]
        val_pred = rf.predict(X_val)
        smote_val_results.append(
            evaluate_model(y_val, val_pred, val_proba, f"SMOTE (strategy={strat})")
        )

    print_metrics_table(smote_val_results)
    best_smote_idx = int(np.argmax([r["f1"] for r in smote_val_results]))
    best_sampling_strategy = strategy_candidates[best_smote_idx]
    print(
        f"Selected from 4.2: sampling_strategy={best_sampling_strategy} "
        f"(k_neighbors={k_neighbors_fixed}, val F1={smote_val_results[best_smote_idx]['f1']:.3f})"
    )
    _plot_validation_curve(
        strategy_candidates,
        smote_val_results,
        param_name="sampling_strategy",
        best_value=best_sampling_strategy,
        title="Task 4.2: SMOTE Validation Curve (sampling_strategy)",
        save_path="task4_2_smote_validation.png",
    )
    print("Validation curve saved as task4_2_smote_validation.png")

    # ------------------------------------------------------------------
    # Task 4.3: Classifier comparison on untouched test set
    # ------------------------------------------------------------------
    print("\n" + "-" * 70)
    print("Task 4.3: Classifier Comparison on Untouched Test Set")
    print("-" * 70)
    # Refit preprocessing and selected SMOTE on the FULL training set
    X_train_full, X_test_full = _standardize_fit_transform(X_train_raw, X_test_raw)
    print(f"Full train class counts before augmentation: {_class_counts(y_train)}")

    smote_selected = SMOTE(
        k_neighbors=k_neighbors_fixed,
        sampling_strategy=best_sampling_strategy,
        random_state=RANDOM_STATE,
    )
    X_train_smote, y_train_smote = smote_selected.fit_resample(X_train_full, y_train)
    print(
        f"Full train class counts after SMOTE (k={k_neighbors_fixed}, "
        f"strategy={best_sampling_strategy}): {_class_counts(y_train_smote)}"
    )

    # 1) Selected scratch Random Forest on SMOTE data (reused in 4.4)
    rf_selected = RandomForestScratch(
        n_estimators=n_estimators_fixed,
        max_depth=best_max_depth,
        max_features="sqrt",
        random_state=RANDOM_STATE,
    )
    rf_selected.fit(X_train_smote, y_train_smote)
    rf_smote_result = evaluate_model(
        y_test,
        rf_selected.predict(X_test_full),
        rf_selected.predict_proba(X_test_full)[:, 1],
        "SMOTE + Scratch RF",
    )

    # 2) Logistic Regression on the same SMOTE data
    lr_clf = LogisticRegression(max_iter=1000, random_state=RANDOM_STATE)
    lr_clf.fit(X_train_smote, y_train_smote)
    lr_result = evaluate_model(
        y_test,
        lr_clf.predict(X_test_full),
        lr_clf.predict_proba(X_test_full)[:, 1],
        "SMOTE + LogisticReg",
    )

    # 3) RBF-SVM on the same SMOTE data (decision scores for ROC AUC)
    svm_clf = SVC(kernel="rbf", C=1.0, random_state=RANDOM_STATE)
    svm_clf.fit(X_train_smote, y_train_smote)
    svm_result = evaluate_model(
        y_test,
        svm_clf.predict(X_test_full),
        svm_clf.decision_function(X_test_full),
        "SMOTE + RBF-SVM",
    )

    clf_comparison = [rf_smote_result, lr_result, svm_result]
    print_metrics_table(clf_comparison)

    # ------------------------------------------------------------------
    # Task 4.4: Data generation comparison (TabularVAE vs SMOTE) on test set
    # ------------------------------------------------------------------
    print("\n" + "-" * 70)
    print("Task 4.4: Data Generation Comparison (TabularVAE vs SMOTE) on Untouched Test Set")
    print("-" * 70)
    vae = TabularVAE(
        latent_dim=8,
        hidden_dim=64,
        epochs=40,
        batch_size=64,
        lr=1e-3,
        sampling_strategy=best_sampling_strategy,
        random_state=RANDOM_STATE,
    )
    X_train_vae, y_train_vae = vae.fit_resample(X_train_full, y_train)
    print(
        f"Full train class counts after TabularVAE (epochs=40, "
        f"strategy={best_sampling_strategy}): {_class_counts(y_train_vae)}"
    )

    rf_vae = RandomForestScratch(
        n_estimators=n_estimators_fixed,
        max_depth=best_max_depth,
        max_features="sqrt",
        random_state=RANDOM_STATE,
    )
    rf_vae.fit(X_train_vae, y_train_vae)
    vae_rf_result = evaluate_model(
        y_test,
        rf_vae.predict(X_test_full),
        rf_vae.predict_proba(X_test_full)[:, 1],
        "TabularVAE + Scratch RF",
    )

    gen_comparison = [rf_smote_result, vae_rf_result]
    print_metrics_table(gen_comparison)

    print("\n" + "=" * 70)
    print("Task 4.3 & 4.4 Combined Test-Set Summary (same untouched test split):")
    combined_results = [rf_smote_result, lr_result, svm_result, vae_rf_result]
    print_metrics_table(combined_results)

    return {
        "best_max_depth": best_max_depth,
        "best_sampling_strategy": best_sampling_strategy,
        "rf_val_results": rf_val_results,
        "smote_val_results": smote_val_results,
        "clf_comparison": clf_comparison,
        "gen_comparison": gen_comparison,
    }


if __name__ == "__main__":
    run_experiment()
    run_task4()
