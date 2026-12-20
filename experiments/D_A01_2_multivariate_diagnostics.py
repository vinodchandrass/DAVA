from pathlib import Path
import json
import numpy as np
import pandas as pd

from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler, PolynomialFeatures
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.base import clone
from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    precision_recall_curve,
)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


ROOT = Path.cwd()
SOURCE = (
    ROOT / "results" / "D-A01-1"
    / "diagnostic_grid.csv"
)
OUT = ROOT / "results" / "D-A01-2"
FIG = ROOT / "figures" / "D-A01-2"

OUT.mkdir(parents=True, exist_ok=True)
FIG.mkdir(parents=True, exist_ok=True)

SEED = 20261213

print("=" * 70)
print("DAVA V1 - D-A01.2 MULTIVARIATE DIAGNOSTICS")
print("=" * 70)

df = pd.read_csv(SOURCE)

# Exclude horizon one in this controlled model.
df = df[df["horizon"] >= 2].reset_index(drop=True)

group_columns = [
    "source_accuracy",
    "observations",
    "prior_shared_probability",
    "matched_probe_accuracy",
    "independent_evidence_accuracy",
    "dependent_evidence_accuracy",
    "false_acceptance_loss",
    "abstention_loss",
]

groups = df.groupby(
    group_columns,
    sort=True,
    dropna=False,
).ngroup().to_numpy()

feature_columns = [
    "posterior_ancestry",
    "ancestry_entropy",
    "reliability_gap",
    "reliability_variance",
    "structural_probe_accuracy",
    "decision_boundary_distance",
    "truth_ancestry_mi",
    "acquisition_horizon",
]

X = df[feature_columns].to_numpy(dtype=float)

y = df[
    "positive_structural_gain"
].to_numpy(dtype=int)

gain = df[
    "optimal_structural_gain"
].to_numpy(dtype=float)

assert np.isfinite(X).all()
assert len(df) == 1152
assert len(np.unique(groups)) == 576
assert y.sum() == 31

models = {
    "M03_logistic": Pipeline([
        ("scale", StandardScaler()),
        ("model", LogisticRegression(
            C=1.0,
            class_weight="balanced",
            max_iter=3000,
            random_state=SEED,
        )),
    ]),

    "M04_interaction_logistic": Pipeline([
        ("poly", PolynomialFeatures(
            degree=2,
            include_bias=False,
        )),
        ("scale", StandardScaler()),
        ("model", LogisticRegression(
            C=0.1,
            class_weight="balanced",
            max_iter=3000,
            random_state=SEED,
        )),
    ]),

    "M05_shallow_tree": DecisionTreeClassifier(
        max_depth=3,
        min_samples_leaf=20,
        class_weight="balanced",
        random_state=SEED,
    ),

    "M06_random_forest": RandomForestClassifier(
        n_estimators=400,
        max_depth=5,
        min_samples_leaf=10,
        class_weight="balanced",
        random_state=SEED,
        n_jobs=-1,
    ),
}

predictions = {
    "M01_inverse_ancestry":
        1.0 - df["posterior_ancestry"].to_numpy(),

    "M02_boundary":
        -df["decision_boundary_distance"].to_numpy(),
}

for name in models:
    predictions[name] = np.full(len(df), np.nan)

cv = StratifiedGroupKFold(
    n_splits=5,
    shuffle=True,
    random_state=SEED,
)

fold_ids = np.full(len(df), -1, dtype=int)
fold_records = []
importance_records = []

for fold, (train, test) in enumerate(
    cv.split(X, y, groups),
    start=1,
):

    assert not (
        set(groups[train]) & set(groups[test])
    )

    assert len(np.unique(y[train])) == 2
    assert len(np.unique(y[test])) == 2

    fold_ids[test] = fold

    print(
        f"Fold {fold}: "
        f"train={len(train)}, "
        f"test={len(test)}, "
        f"train_positive={y[train].sum()}, "
        f"test_positive={y[test].sum()}"
    )

    for name, template in models.items():

        model = clone(template)
        model.fit(X[train], y[train])

        scores = model.predict_proba(
            X[test]
        )[:, 1]

        predictions[name][test] = scores

        if hasattr(model, "feature_importances_"):

            for feature, importance in zip(
                feature_columns,
                model.feature_importances_,
            ):
                importance_records.append({
                    "fold": fold,
                    "model": name,
                    "feature": feature,
                    "importance": float(importance),
                })

        if name == "M03_logistic":

            coefficients = (
                model.named_steps["model"].coef_[0]
            )

            for feature, coefficient in zip(
                feature_columns,
                coefficients,
            ):
                importance_records.append({
                    "fold": fold,
                    "model": name,
                    "feature": feature,
                    "importance": float(coefficient),
                })

    for name, scores in predictions.items():

        fold_records.append({
            "fold": fold,
            "model": name,
            "test_size": len(test),
            "test_positives": int(y[test].sum()),
            "roc_auc": float(
                roc_auc_score(y[test], scores[test])
            ),
            "average_precision": float(
                average_precision_score(
                    y[test], scores[test]
                )
            ),
        })

assert np.all(fold_ids >= 1)

for name, scores in predictions.items():
    assert np.isfinite(scores).all(), name

records = []
screening_records = []

# Out-of-fold ranking performance.
for name, scores in predictions.items():

    records.append({
        "model": name,
        "roc_auc": float(roc_auc_score(y, scores)),
        "average_precision": float(
            average_precision_score(y, scores)
        ),
        "positive_prevalence": float(y.mean()),
    })

    # Select a fixed fraction within each held-out fold.
    # This is a batch-ranking diagnostic, not an
    # operational online acquisition policy.
    for fraction in [0.05, 0.10, 0.20, 0.30, 0.50]:

        selected = np.zeros(len(df), dtype=bool)

        for fold in range(1, 6):

            idx = np.flatnonzero(fold_ids == fold)

            k = max(
                1,
                int(np.ceil(fraction * len(idx))),
            )

            # Seeded tie breaking avoids dependence
            # on the original dataset ordering.
            rng = np.random.default_rng(SEED + fold)
            tie_break = rng.random(len(idx))

            order = np.lexsort((
                tie_break,
                -scores[idx],
            ))

            selected[idx[order[:k]]] = True

        tp = int(y[selected].sum())
        count = int(selected.sum())

        screening_records.append({
            "model": name,
            "target_screening_fraction": fraction,
            "actual_screening_fraction":
                float(selected.mean()),
            "selected_cases": count,
            "positive_cases_recovered": tp,
            "recall": float(tp / y.sum()),
            "precision": float(tp / count),
            "oracle_gain_coverage": float(
                gain[selected].sum() / gain.sum()
            ),
        })

performance = pd.DataFrame(records).sort_values(
    "average_precision",
    ascending=False,
)

fold_performance = pd.DataFrame(fold_records)

fold_summary = (
    fold_performance.groupby("model")
    .agg(
        mean_fold_auc=("roc_auc", "mean"),
        sd_fold_auc=("roc_auc", "std"),
        mean_fold_ap=("average_precision", "mean"),
        sd_fold_ap=("average_precision", "std"),
    )
    .reset_index()
)

performance = performance.merge(
    fold_summary,
    on="model",
)

screening = pd.DataFrame(screening_records)

oof = df.copy()
oof["group_id"] = groups
oof["fold"] = fold_ids

for name, scores in predictions.items():
    oof[name] = scores

performance.to_csv(
    OUT / "model_performance.csv",
    index=False,
)

fold_performance.to_csv(
    OUT / "fold_performance.csv",
    index=False,
)

screening.to_csv(
    OUT / "screening_performance.csv",
    index=False,
)

oof.to_csv(
    OUT / "out_of_fold_predictions.csv",
    index=False,
)

pd.DataFrame(importance_records).to_csv(
    OUT / "feature_importance.csv",
    index=False,
)

# Precision-recall curves.
fig, ax = plt.subplots(figsize=(8, 5.5))

for name, scores in predictions.items():

    precision, recall, _ = precision_recall_curve(
        y, scores
    )

    ap = average_precision_score(y, scores)

    ax.plot(
        recall,
        precision,
        label=f"{name} (AP={ap:.3f})",
    )

ax.axhline(
    y.mean(),
    linestyle="--",
    label="Prevalence",
)

ax.set_xlabel("Recall")
ax.set_ylabel("Precision")
ax.set_xlim(0, 1)
ax.set_ylim(0, 1.02)
ax.legend(fontsize=7)
ax.grid(alpha=0.2)

fig.tight_layout()
fig.savefig(
    FIG / "precision_recall_curves.png",
    dpi=600,
    bbox_inches="tight",
)
plt.close(fig)

# Oracle-gain screening coverage.
fig, ax = plt.subplots(figsize=(8, 5.5))

for name, subset in screening.groupby("model"):

    ax.plot(
        subset["actual_screening_fraction"],
        subset["oracle_gain_coverage"],
        marker="o",
        label=name,
    )

ax.plot(
    [0, 0.5],
    [0, 0.5],
    linestyle="--",
    label="Uniform screening expectation",
)

ax.set_xlabel("Fraction of configurations screened")
ax.set_ylabel("Fraction of oracle gain covered")
ax.legend(fontsize=7)
ax.grid(alpha=0.2)

fig.tight_layout()
fig.savefig(
    FIG / "screening_gain_coverage.png",
    dpi=600,
    bbox_inches="tight",
)
plt.close(fig)

summary = {
    "experiment": "D-A01.2",
    "status": "PASS",
    "configurations": int(len(df)),
    "unique_groups": int(len(np.unique(groups))),
    "positive_cases": int(y.sum()),
    "positive_prevalence": float(y.mean()),
    "models": len(predictions),
    "folds": 5,
    "group_leakage": False,
    "external_validation": False,
    "analysis_type": "exploratory_grouped_cv",
    "best_oof_ap_model":
        str(performance.iloc[0]["model"]),
    "best_oof_ap":
        float(performance.iloc[0]["average_precision"]),
}

with open(OUT / "summary.json", "w") as f:
    json.dump(summary, f, indent=2)

print("\nSUMMARY")
print(json.dumps(summary, indent=2))

print("\nMODEL PERFORMANCE")
print(performance.to_string(index=False))

print("\nSCREENING PERFORMANCE")
print(
    screening[
        screening["target_screening_fraction"]
        .isin([0.10, 0.20, 0.30])
    ].to_string(index=False)
)

print("\nResults:", OUT)
print("Figures:", FIG)
print("\nD-A01.2: PASS")
