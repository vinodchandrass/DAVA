from pathlib import Path
from functools import lru_cache
import json
import time

import numpy as np
import pandas as pd

from scipy.stats import spearmanr
from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


ROOT = Path.cwd()

DEV = (
    ROOT / "results" / "D-A01-1"
    / "diagnostic_grid.csv"
)

IND = (
    ROOT / "results" / "D-A01-3"
    / "independent_oracle_grid.csv.gz"
)

OUT = ROOT / "results" / "D-A02-1"
FIG = ROOT / "figures" / "D-A02-1"

OUT.mkdir(parents=True, exist_ok=True)
FIG.mkdir(parents=True, exist_ok=True)

TOL = 1e-9
SEED = 20261215
START = time.perf_counter()

print("=" * 70)
print("DAVA V1 - D-A02.1 COMPLEMENTARITY DIAGNOSTICS")
print("=" * 70)

Y = np.array([0, 0, 1, 1])
G = np.array([0, 1, 0, 1])


def initial_belief(r, n, rho):

    b = np.array([
        0.5*(1-rho)*(1-r)**n,
        0.5*rho*(1-r),
        0.5*(1-rho)*r**n,
        0.5*rho*r,
    ])

    return b / b.sum()


def diagnostics(b0, a, ri, rd, cfa, ca):

    acc = np.where(G == 0, ri, rd)

    channels = {
        "F": np.where(Y == 1, a, 1-a),
        "S": np.where(G == 1, a, 1-a),
        "E": np.where(Y == 1, acc, 1-acc),
    }

    def risk(b):

        p = b[2] + b[3]

        return float(min(
            cfa*(1-p),
            p,
            ca,
        ))

    def outcomes(b, action):

        for likelihood in [
            1-channels[action],
            channels[action],
        ]:

            w = b * likelihood
            probability = float(w.sum())

            if probability > 0:

                yield probability, w/probability

    def expected_risk(b, action):

        return sum(
            probability * risk(posterior)
            for probability, posterior
            in outcomes(b, action)
        )

    def value(b, action):

        return risk(b) - expected_risk(
            b, action
        )

    def sequence_risk(b, sequence):

        if not sequence:
            return risk(b)

        return sum(
            probability * sequence_risk(
                posterior, sequence[1:]
            )
            for probability, posterior
            in outcomes(b, sequence[0])
        )

    @lru_cache(maxsize=None)
    def oracle(state, remaining, actions):

        b = np.asarray(state, dtype=float)

        best = risk(b)

        if remaining == 0:
            return best

        for action in actions:

            q = sum(
                probability * oracle(
                    tuple(posterior),
                    remaining-1,
                    actions,
                )
                for probability, posterior
                in outcomes(b, action)
            )

            best = min(best, q)

        return float(best)

    r0 = risk(b0)

    vf = value(b0, "F")
    ve = value(b0, "E")
    vs = value(b0, "S")

    vse = r0 - sequence_risk(
        b0, ("S", "E")
    )

    ves = r0 - sequence_risk(
        b0, ("E", "S")
    )

    vsf = r0 - sequence_risk(
        b0, ("S", "F")
    )

    vfs = r0 - sequence_risk(
        b0, ("F", "S")
    )

    gamma_se = vse-vs-ve
    gamma_sf = vsf-vs-vf

    w0 = max(0.0, vf, ve)

    expected_w = sum(
        probability * max(
            0.0,
            value(posterior, "F"),
            value(posterior, "E"),
        )
        for probability, posterior
        in outcomes(b0, "S")
    )

    adaptive_uplift = expected_w-w0

    fe2 = oracle(
        tuple(b0), 2, ("F", "E")
    )

    joint2 = oracle(
        tuple(b0), 2, ("F", "E", "S")
    )

    s_first = sum(
        probability * oracle(
            tuple(posterior),
            1,
            ("F", "E", "S"),
        )
        for probability, posterior
        in outcomes(b0, "S")
    )

    g = b0[1] + b0[3]

    return {
        "C01_reliability_variance":
            g*(1-g)*(ri-rd)**2,

        "C02_inverse_ancestry": 1-g,

        "C03_structural_value": vs,

        "C04_SE_complementarity": gamma_se,

        "C05_SF_complementarity": gamma_sf,

        "C06_max_complementarity":
            max(gamma_se, gamma_sf),

        "C07_adaptive_uplift":
            adaptive_uplift,

        "C08_structural_first_advantage":
            fe2-s_first,

        "immediate_F_value": vf,
        "immediate_E_value": ve,
        "immediate_S_value": vs,

        "combined_SE_value": vse,
        "combined_SF_value": vsf,

        "SE_order_error": abs(vse-ves),
        "SF_order_error": abs(vsf-vfs),

        "two_step_FE_risk": fe2,
        "two_step_joint_risk": joint2,

        "two_step_optimal_gain":
            max(0.0, fe2-joint2),

        "structural_first_risk": s_first,
    }


# ---------------------------------------
# 1. Exact complementarity reference
# ---------------------------------------

reference = diagnostics(
    initial_belief(0.8, 2, 0.1),
    0.8,
    0.95,
    0.5,
    19.0,
    0.4,
)

assert abs(
    reference["immediate_S_value"]
) < TOL

assert abs(
    reference["immediate_E_value"]
    - 77/3560
) < TOL

assert abs(
    reference["combined_SE_value"]
    - 1429/8900
) < TOL

assert abs(
    reference["C04_SE_complementarity"]
    - 2473/17800
) < TOL

print("Exact complementarity recovery: PASS")


# ---------------------------------------
# 2. Load existing datasets
# ---------------------------------------

dev = pd.read_csv(DEV)

dev = dev[
    dev["horizon"] >= 2
].copy()

dev["acquisition_horizon"] = dev["horizon"]
dev["dataset"] = "development"

ind = pd.read_csv(IND)
ind["dataset"] = "independent_sample"

assert len(dev) == 1152
assert len(ind) == 4000

df = pd.concat(
    [dev, ind],
    ignore_index=True,
    sort=False,
)

assert len(df) == 5152

assert int(
    df["positive_structural_gain"].sum()
) == 109

parameter_columns = [
    "source_accuracy",
    "observations",
    "prior_shared_probability",
    "structural_probe_accuracy",
    "independent_evidence_accuracy",
    "dependent_evidence_accuracy",
    "false_acceptance_loss",
    "abstention_loss",
]

# Cache diagnostics across repeated horizons.
cache = {}
records = []

for i, row in enumerate(
    df.itertuples(index=False)
):

    key = tuple(
        getattr(row, name)
        for name in parameter_columns
    )

    if key not in cache:

        r, n, rho, a, ri, rd, cfa, ca = key

        b = initial_belief(
            r, int(n), rho
        )

        cache[key] = diagnostics(
            b, a, ri, rd, cfa, ca
        )

    records.append(cache[key])

    if (i+1) % 500 == 0:
        print(
            f"Diagnostics: {i+1}/{len(df)}"
        )

result = pd.concat(
    [
        df.reset_index(drop=True),
        pd.DataFrame(records),
    ],
    axis=1,
)

# ---------------------------------------
# 3. Mathematical consistency checks
# ---------------------------------------

max_order_error = float(max(
    result["SE_order_error"].max(),
    result["SF_order_error"].max(),
))

assert max_order_error < TOL

assert result[
    "immediate_F_value"
].min() >= -TOL

assert result[
    "immediate_E_value"
].min() >= -TOL

assert result[
    "immediate_S_value"
].min() >= -TOL

h2 = result[
    result["acquisition_horizon"] == 2
]

h2_error = float(np.max(np.abs(
    h2["two_step_optimal_gain"]
    - h2["optimal_structural_gain"]
)))

assert h2_error < TOL

print("Two-step oracle recovery: PASS")
print("Static observation order check: PASS")

predictors = [
    "C01_reliability_variance",
    "C02_inverse_ancestry",
    "C03_structural_value",
    "C04_SE_complementarity",
    "C05_SF_complementarity",
    "C06_max_complementarity",
    "C07_adaptive_uplift",
    "C08_structural_first_advantage",
]

# Compare with previously fitted ML scores
# on the independent sample only.
ml_predictors = [
    "M03_logistic",
    "M04_interaction_logistic",
    "M06_random_forest",
]

performance = []
screening = []

for dataset in [
    "development",
    "independent_sample",
]:

    for h in [2, 3]:

        subset = result[
            (result["dataset"] == dataset)
            & (result["acquisition_horizon"] == h)
        ].reset_index(drop=True)

        y = subset[
            "positive_structural_gain"
        ].to_numpy(dtype=int)

        gain = subset[
            "optimal_structural_gain"
        ].to_numpy(dtype=float)

        names = predictors.copy()

        if dataset == "independent_sample":
            names += ml_predictors

        for name in names:

            score = subset[
                name
            ].to_numpy(dtype=float)

            assert np.isfinite(score).all()

            if np.unique(score).size > 1:

                correlation = float(
                    spearmanr(score, gain).statistic
                )

            else:
                correlation = np.nan

            performance.append({
                "dataset": dataset,
                "horizon": h,
                "predictor": name,
                "configurations": len(subset),
                "positive_cases": int(y.sum()),
                "prevalence": float(y.mean()),
                "spearman_rho": correlation,
                "roc_auc": float(
                    roc_auc_score(y, score)
                ),
                "average_precision": float(
                    average_precision_score(y, score)
                ),
            })

            rng = np.random.default_rng(SEED)

            order = np.lexsort((
                rng.random(len(subset)),
                -score,
            ))

            for fraction in [
                0.05, 0.10, 0.20, 0.30, 0.50
            ]:

                k = int(np.ceil(
                    fraction*len(subset)
                ))

                selected = order[:k]

                tp = int(y[selected].sum())

                screening.append({
                    "dataset": dataset,
                    "horizon": h,
                    "predictor": name,
                    "screening_fraction": fraction,
                    "selected_cases": k,
                    "positive_cases_recovered": tp,
                    "recall": float(tp/y.sum()),
                    "precision": float(tp/k),
                    "oracle_gain_coverage": float(
                        gain[selected].sum()
                        / gain.sum()
                    ),
                })

performance = pd.DataFrame(performance)
screening = pd.DataFrame(screening)

# ---------------------------------------
# 4. Complementarity summary
# ---------------------------------------

summary_rows = []

for dataset, subset in result.groupby(
    "dataset"
):

    # Complementarity is horizon-independent
    # in this static two-step diagnostic.
    unique = subset[
        subset["acquisition_horizon"] == 2
    ]

    positive_se = (
        unique["C04_SE_complementarity"] > TOL
    )

    latent_se = (
        positive_se
        & (
            unique["immediate_S_value"].abs()
            <= TOL
        )
    )

    summary_rows.append({
        "dataset": dataset,
        "unique_configurations": len(unique),
        "positive_SE_complementarity":
            int(positive_se.sum()),
        "zero_myopic_positive_SE":
            int(latent_se.sum()),
        "maximum_SE_complementarity": float(
            unique["C04_SE_complementarity"].max()
        ),
        "positive_adaptive_uplift": int(
            (
                unique["C07_adaptive_uplift"]
                > TOL
            ).sum()
        ),
        "positive_structural_first_advantage": int(
            (
                unique[
                    "C08_structural_first_advantage"
                ] > TOL
            ).sum()
        ),
    })

complementarity_summary = pd.DataFrame(
    summary_rows
)

result.to_csv(
    OUT / "complementarity_grid.csv.gz",
    index=False,
    compression="gzip",
)

performance.to_csv(
    OUT / "diagnostic_performance.csv",
    index=False,
)

screening.to_csv(
    OUT / "screening_performance.csv",
    index=False,
)

complementarity_summary.to_csv(
    OUT / "complementarity_summary.csv",
    index=False,
)

# ---------------------------------------
# 5. Publication-quality figures
# ---------------------------------------

plot_data = performance[
    (
        performance["dataset"]
        == "independent_sample"
    )
    & (performance["horizon"] == 3)
].sort_values("average_precision")

fig, ax = plt.subplots(figsize=(9, 6))

ax.barh(
    plot_data["predictor"],
    plot_data["average_precision"],
)

ax.axvline(
    plot_data["prevalence"].iloc[0],
    linestyle="--",
    label="Positive prevalence",
)

ax.set_xlabel("Average precision")
ax.legend()
ax.grid(axis="x", alpha=0.2)

fig.tight_layout()

fig.savefig(
    FIG / "horizon3_diagnostic_comparison.png",
    dpi=600,
    bbox_inches="tight",
)

plt.close(fig)

plot_names = [
    "C02_inverse_ancestry",
    "C04_SE_complementarity",
    "C06_max_complementarity",
    "C07_adaptive_uplift",
    "C08_structural_first_advantage",
    "M03_logistic",
    "M04_interaction_logistic",
]

fig, ax = plt.subplots(figsize=(9, 6))

for name in plot_names:

    subset = screening[
        (
            screening["dataset"]
            == "independent_sample"
        )
        & (screening["horizon"] == 3)
        & (screening["predictor"] == name)
    ]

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

ax.set_xlabel("Screened fraction")
ax.set_ylabel("Oracle gain coverage")
ax.legend(fontsize=8)
ax.grid(alpha=0.2)

fig.tight_layout()

fig.savefig(
    FIG / "horizon3_gain_coverage.png",
    dpi=600,
    bbox_inches="tight",
)

plt.close(fig)

summary = {
    "experiment": "D-A02.1",
    "status": "PASS",
    "development_evaluations": len(dev),
    "independent_sample_evaluations": len(ind),
    "total_evaluations": len(result),
    "unique_diagnostic_configurations": len(cache),
    "positive_structural_cases": int(
        result["positive_structural_gain"].sum()
    ),
    "mathematical_diagnostics": len(predictors),
    "exact_reference_recovery": True,
    "maximum_order_error": max_order_error,
    "maximum_two_step_recovery_error": h2_error,
    "fresh_external_validation": False,
    "runtime_seconds": float(
        time.perf_counter()-START
    ),
}

with open(OUT / "summary.json", "w") as f:
    json.dump(summary, f, indent=2)

print("\nSUMMARY")
print(json.dumps(summary, indent=2))

print("\nCOMPLEMENTARITY SUMMARY")
print(
    complementarity_summary.to_string(
        index=False
    )
)

print("\nHORIZON 2 DIAGNOSTIC PERFORMANCE")
print(
    performance[
        performance["horizon"] == 2
    ].sort_values(
        ["dataset", "average_precision"],
        ascending=[True, False],
    ).to_string(index=False)
)

print("\nHORIZON 3 DIAGNOSTIC PERFORMANCE")
print(
    performance[
        performance["horizon"] == 3
    ].sort_values(
        ["dataset", "average_precision"],
        ascending=[True, False],
    ).to_string(index=False)
)

print("\nHORIZON 3 SCREENING PERFORMANCE")
print(
    screening[
        (
            screening["dataset"]
            == "independent_sample"
        )
        & (screening["horizon"] == 3)
        & (
            screening["screening_fraction"]
            .isin([0.10, 0.20, 0.30])
        )
    ].to_string(index=False)
)

print("\nResults:", OUT)
print("Figures:", FIG)
print("\nD-A02.1: PASS")
