from pathlib import Path
from functools import lru_cache
import json
import time

import numpy as np
import pandas as pd

from scipy.special import xlogy
from scipy.stats import qmc

from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (
    StandardScaler,
    PolynomialFeatures,
)
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


ROOT = Path.cwd()
SOURCE = (
    ROOT / "results" / "D-A01-1"
    / "diagnostic_grid.csv"
)

OUT = ROOT / "results" / "D-A01-3"
FIG = ROOT / "figures" / "D-A01-3"

OUT.mkdir(parents=True, exist_ok=True)
FIG.mkdir(parents=True, exist_ok=True)

SEED = 20261214
MODEL_SEED = 20261213
N = 2000
TOL = 1e-9

START = time.perf_counter()

print("=" * 70)
print("DAVA V1 - D-A01.3 INDEPENDENT GRID VALIDATION")
print("=" * 70)

features = [
    "posterior_ancestry",
    "ancestry_entropy",
    "reliability_gap",
    "reliability_variance",
    "structural_probe_accuracy",
    "decision_boundary_distance",
    "truth_ancestry_mi",
    "acquisition_horizon",
]

# -----------------------------------------
# 1. Fit models using development data only
# -----------------------------------------

train = pd.read_csv(SOURCE)
train = train[train["horizon"] >= 2].copy()

X_train = train[features].to_numpy()
y_train = train[
    "positive_structural_gain"
].to_numpy(dtype=int)

assert len(train) == 1152
assert y_train.sum() == 31

models = {
    "M03_logistic": Pipeline([
        ("scale", StandardScaler()),
        ("model", LogisticRegression(
            C=1.0,
            class_weight="balanced",
            max_iter=3000,
            random_state=MODEL_SEED,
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
            random_state=MODEL_SEED,
        )),
    ]),

    "M06_random_forest": RandomForestClassifier(
        n_estimators=400,
        max_depth=5,
        min_samples_leaf=10,
        class_weight="balanced",
        random_state=MODEL_SEED,
        n_jobs=-1,
    ),
}

for name, model in models.items():
    model.fit(X_train, y_train)
    print("Development model fitted:", name)


# -----------------------------------------
# 2. Exact controlled sequential oracle
# -----------------------------------------

Y = np.array([0, 0, 1, 1])
G = np.array([0, 1, 0, 1])


def initial_belief(r, n, rho):

    b = np.array([
        0.5 * (1-rho) * (1-r)**n,
        0.5 * rho * (1-r),
        0.5 * (1-rho) * r**n,
        0.5 * rho * r,
    ])

    return b / b.sum()


def terminal_risk(b, cfa, ca):

    p = b[2] + b[3]

    return float(min(
        cfa * (1-p),
        p,
        ca,
    ))


def oracle(b0, a, ri, rd, cfa, ca, actions, h):

    evidence_accuracy = np.where(
        G == 0, ri, rd
    )

    channels = {
        "F": np.where(Y == 1, a, 1-a),
        "S": np.where(G == 1, a, 1-a),
        "E": np.where(
            Y == 1,
            evidence_accuracy,
            1-evidence_accuracy,
        ),
    }

    @lru_cache(maxsize=None)
    def solve(state, remaining):

        b = np.asarray(state, dtype=float)

        best = terminal_risk(b, cfa, ca)
        first = "STOP"

        if remaining == 0:
            return best, first

        for action in actions:

            expected = 0.0

            for likelihood in [
                1-channels[action],
                channels[action],
            ]:

                weighted = b * likelihood
                probability = weighted.sum()

                if probability <= 0:
                    continue

                posterior = weighted / probability

                child, _ = solve(
                    tuple(posterior),
                    remaining-1,
                )

                expected += probability * child

            if expected < best - 1e-12:
                best = expected
                first = action

        return float(best), first

    return solve(tuple(b0), h)


# -----------------------------------------
# 3. Recover known reference counterexample
# -----------------------------------------

reference = initial_belief(
    0.8, 2, 0.1
)

fe, _ = oracle(
    reference, 0.8, 0.95, 0.5,
    19, 0.4, ("F", "E"), 3
)

joint, first = oracle(
    reference, 0.8, 0.95, 0.5,
    19, 0.4, ("F", "E", "S"), 3
)

assert abs(fe - 59429/356000) < TOL
assert abs(joint - 6177/44500) < TOL
assert first == "S"

print("Exact reference recovery: PASS")


# -----------------------------------------
# 4. Independent Latin hypercube design
# -----------------------------------------

sampler = qmc.LatinHypercube(
    d=8,
    seed=SEED,
)

u = sampler.random(N)

records = []

for i, row in enumerate(u):

    r = 0.70 + 0.20 * row[0]
    n = 2 + int(np.floor(4 * row[1]))
    rho = 0.10 + 0.80 * row[2]
    a = 0.65 + 0.15 * row[3]
    ri = 0.85 + 0.10 * row[4]
    rd = 0.50 + 0.10 * row[5]
    cfa = 4.0 + 15.0 * row[6]
    ca = 0.20 + 0.20 * row[7]

    b = initial_belief(r, n, rho)

    p = b[2] + b[3]
    g = b[1] + b[3]

    entropy = -(
        xlogy(g, g)
        + xlogy(1-g, 1-g)
    )

    independent_b = np.array([
        (1-p)*(1-g),
        (1-p)*g,
        p*(1-g),
        p*g,
    ])

    mi = max(
        0.0,
        float(np.sum(
            xlogy(b, b)
            - xlogy(b, independent_b)
        )),
    )

    tau0 = cfa / (cfa + 1)
    tau_r = min(tau0, ca)
    tau_a = max(tau0, 1-ca/cfa)

    distance = min(
        abs(p-tau_r),
        abs(p-tau_a),
    )

    for h in [2, 3]:

        fe, fe_first = oracle(
            b, a, ri, rd, cfa, ca,
            ("F", "E"), h
        )

        joint, joint_first = oracle(
            b, a, ri, rd, cfa, ca,
            ("F", "E", "S"), h
        )

        gain = fe-joint

        assert gain >= -TOL

        gain = max(0.0, gain)

        records.append({
            "configuration_id": i,
            "source_accuracy": r,
            "observations": n,
            "prior_shared_probability": rho,
            "posterior_truth": p,
            "posterior_ancestry": g,
            "ancestry_entropy": entropy,
            "reliability_gap": abs(ri-rd),
            "reliability_variance":
                g*(1-g)*(ri-rd)**2,
            "structural_probe_accuracy": a,
            "independent_evidence_accuracy": ri,
            "dependent_evidence_accuracy": rd,
            "decision_boundary_distance": distance,
            "truth_ancestry_mi": mi,
            "false_acceptance_loss": cfa,
            "abstention_loss": ca,
            "acquisition_horizon": h,
            "factual_evidence_risk": fe,
            "joint_risk": joint,
            "factual_evidence_first": fe_first,
            "joint_first": joint_first,
            "optimal_structural_gain": gain,
            "positive_structural_gain":
                int(gain > TOL),
        })

    if (i+1) % 200 == 0:
        print(f"Oracle configurations: {i+1}/{N}")

test = pd.DataFrame(records)

assert len(test) == 2*N
assert test["configuration_id"].nunique() == N

X_test = test[features].to_numpy()

y = test[
    "positive_structural_gain"
].to_numpy(dtype=int)

gain = test[
    "optimal_structural_gain"
].to_numpy(dtype=float)

print("Independent positive cases:", y.sum())


# -----------------------------------------
# 5. Frozen model evaluation
# -----------------------------------------

scores = {
    "M01_inverse_ancestry":
        1-test["posterior_ancestry"].to_numpy(),

    "M02_boundary":
        -test["decision_boundary_distance"].to_numpy(),
}

for name, model in models.items():

    scores[name] = model.predict_proba(
        X_test
    )[:, 1]

for name, values in scores.items():
    test[name] = values

performance = []
screening = []

for name, values in scores.items():

    for h in ["ALL", 2, 3]:

        if h == "ALL":
            mask = np.ones(len(test), dtype=bool)
        else:
            mask = (
                test["acquisition_horizon"]
                .to_numpy() == h
            )

        target = y[mask]
        score = values[mask]

        valid = np.unique(target).size == 2

        performance.append({
            "model": name,
            "horizon": h,
            "configurations": int(mask.sum()),
            "positive_cases": int(target.sum()),
            "prevalence": float(target.mean()),
            "roc_auc": (
                float(roc_auc_score(target, score))
                if valid else np.nan
            ),
            "average_precision": (
                float(average_precision_score(
                    target, score
                ))
                if valid else np.nan
            ),
        })

    rng = np.random.default_rng(SEED)
    tie_break = rng.random(len(test))

    order = np.lexsort((
        tie_break,
        -values,
    ))

    for fraction in [
        0.05, 0.10, 0.20, 0.30, 0.50
    ]:

        k = int(np.ceil(fraction * len(test)))
        selected = order[:k]

        tp = int(y[selected].sum())

        screening.append({
            "model": name,
            "screening_fraction": fraction,
            "selected_cases": k,
            "positive_cases_recovered": tp,
            "recall": (
                float(tp/y.sum())
                if y.sum() else np.nan
            ),
            "precision": float(tp/k),
            "oracle_gain_coverage": (
                float(gain[selected].sum()/gain.sum())
                if gain.sum() > 0 else np.nan
            ),
        })

performance = pd.DataFrame(performance)
screening = pd.DataFrame(screening)

test.to_csv(
    OUT / "independent_oracle_grid.csv.gz",
    index=False,
    compression="gzip",
)

performance.to_csv(
    OUT / "independent_model_performance.csv",
    index=False,
)

screening.to_csv(
    OUT / "independent_screening_performance.csv",
    index=False,
)

horizon_summary = (
    test.groupby("acquisition_horizon")
    .agg(
        configurations=("configuration_id", "size"),
        positive_cases=("positive_structural_gain", "sum"),
        prevalence=("positive_structural_gain", "mean"),
        mean_gain=("optimal_structural_gain", "mean"),
        max_gain=("optimal_structural_gain", "max"),
    )
    .reset_index()
)

horizon_summary.to_csv(
    OUT / "horizon_summary.csv",
    index=False,
)

# -----------------------------------------
# 6. Publication-quality figures
# -----------------------------------------

fig, ax = plt.subplots(figsize=(8, 5.5))

for name, subset in screening.groupby("model"):

    ax.plot(
        subset["screening_fraction"],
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
ax.legend(fontsize=8)
ax.grid(alpha=0.2)

fig.tight_layout()

fig.savefig(
    FIG / "independent_gain_coverage.png",
    dpi=600,
    bbox_inches="tight",
)

plt.close(fig)

pooled = performance[
    performance["horizon"] == "ALL"
].sort_values("average_precision")

fig, ax = plt.subplots(figsize=(8, 5.2))

ax.barh(
    pooled["model"],
    pooled["average_precision"],
)

ax.axvline(
    y.mean(),
    linestyle="--",
    label="Positive prevalence",
)

ax.set_xlabel("Independent average precision")
ax.legend()
ax.grid(axis="x", alpha=0.2)

fig.tight_layout()

fig.savefig(
    FIG / "independent_average_precision.png",
    dpi=600,
    bbox_inches="tight",
)

plt.close(fig)

summary = {
    "experiment": "D-A01.3",
    "status": "PASS",
    "development_rows": int(len(train)),
    "independent_parameter_groups": N,
    "independent_evaluations": int(len(test)),
    "positive_cases": int(y.sum()),
    "positive_prevalence": float(y.mean()),
    "mean_structural_gain": float(gain.mean()),
    "maximum_structural_gain": float(gain.max()),
    "reference_recovery": True,
    "oracle_dominance_violations": 0,
    "test_data_used_for_training": False,
    "validation_type":
        "independent_within_range_synthetic",
    "seed": SEED,
    "runtime_seconds":
        float(time.perf_counter()-START),
}

with open(OUT / "summary.json", "w") as f:
    json.dump(summary, f, indent=2)

print("\nSUMMARY")
print(json.dumps(summary, indent=2))

print("\nHORIZON SUMMARY")
print(horizon_summary.to_string(index=False))

print("\nINDEPENDENT MODEL PERFORMANCE")
print(
    performance[
        performance["horizon"] == "ALL"
    ].sort_values(
        "average_precision",
        ascending=False,
    ).to_string(index=False)
)

print("\nINDEPENDENT SCREENING PERFORMANCE")
print(
    screening[
        screening["screening_fraction"]
        .isin([0.10, 0.20, 0.30])
    ].to_string(index=False)
)

print("\nResults:", OUT)
print("Figures:", FIG)
print("\nD-A01.3: PASS")
