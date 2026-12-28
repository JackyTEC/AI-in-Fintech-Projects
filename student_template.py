# -*- coding: utf-8 -*-
"""
student_template.py — Student lab main script template
======================================================

Complete two core tasks in this file (locations marked 【TODO】):
    Task 1: Call the provided SMOTE source (smote.py) to oversample the training set;
    Task 2: Using the provided decision-tree code (decision_tree.py) as the base learner,
            hand-write a RandomForestScratch class.

Task 4 is implemented separately in task4_experiments.py (run: python task4_experiments.py).
See Lab_Manual.md for the full validation protocol.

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
from sklearn.model_selection import train_test_split

from smote import SMOTE
from decision_tree import DecisionTreeClassifier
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


if __name__ == "__main__":
    run_experiment()
