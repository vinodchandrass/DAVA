from pathlib import Path
from functools import lru_cache
import json
import time

import numpy as np
import pandas as pd

from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


ROOT = Path.cwd()

SOURCE = (
    ROOT / "results" / "D-A02-1"
    / "complementarity_grid.csv.gz"
)

OUT = ROOT / "results" / "D-A03-1"
FIG = ROOT / "figures" / "D-A03-1"

OUT.mkdir(parents=True, exist_ok=True)
FIG.mkdir(parents=True, exist_ok=True)

TOL = 1e-9
SEED = 20261216
START = time.perf_counter()

print("=" * 70)
print("DAVA V1 - D-A03.1 EXTENDED HORIZON VALIDATION")
print("=" * 70)

Y = np.array([0, 0, 1, 1])
G = np.array([0, 1, 0, 1])

PREDICTORS = [
    "C01_reliability_variance",
    "C02_inverse_ancestry",
    "C03_structural_value",
    "C04_SE_complementarity",
    "C05_SF_complementarity",
    "C06_max_complementarity",
    "C07_adaptive_uplift",
    "C08_structural_first_advantage",
]

PARAMETERS = [
    "source_accuracy",
    "observations",
    "prior_shared_probability",
    "structural_probe_accuracy",
    "independent_evidence_accuracy",
    "dependent_evidence_accuracy",
    "false_acceptance_loss",
    "abstention_loss",
]


def initial_belief(r, n, rho):

    b = np.array([
        0.5*(1-rho)*(1-r)**n,
        0.5*rho*(1-r),
        0.5*(1-rho)*r**n,
        0.5*rho*r,
    ])

    return b / b.sum()


def evaluate(r, n, rho, a, ri, rd, cfa, ca):

    b0 = initial_belief(r, int(n), rho)

    acc = np.where(G == 0, ri, rd)

    channels = {
        "F": np.where(Y == 1, a, 1-a),
        "E": np.where(Y == 1, acc, 1-acc),
        "S": np.where(G == 1, a, 1-a),
    }

    def terminal_risk(b):

        p = b[2] + b[3]

        return float(min(
            cfa*(1-p),
            p,
            ca,
        ))

    @lru_cache(maxsize=None)
    def outcomes(state, action):

        b = np.asarray(state)

        output = []

        for likelihood in [
            1-channels[action],
            channels[action],
        ]:

            weighted = b*likelihood
            probability = float(weighted.sum())

            if probability > 0:

                posterior = tuple(
                    weighted/probability
                )

                output.append((
                    probability,
                    posterior,
                ))

        return tuple(output)

    @lru_cache(maxsize=None)
    def solve(state, h, actions):

        best = terminal_risk(
            np.asarray(state)
        )

        first = "STOP"

        if h == 0:
            return best, first

        for action in actions:

            expected = sum(
                probability * solve(
                    posterior,
                    h-1,
                    actions,
                )[0]

                for probability, posterior
                in outcomes(state, action)
            )

            if expected < best-1e-12:

                best = expected
                first = action

        return float(best), first

    state = tuple(b0)

    records = []

    for h in range(1, 6):

        fe, fe_first = solve(
            state, h, ("F", "E")
        )

        joint, joint_first = solve(
            state, h, ("F", "E", "S")
        )

        gain = fe-joint

        assert gain >= -TOL

        gain = max(0.0, gain)

        s_first_risk = sum(
            probability * solve(
                posterior,
                h-1,
                ("F", "E", "S"),
            )[0]

            for probability, posterior
            in outcomes(state, "S")
        )

        records.append({
            "horizon": h,
            "stop_risk": terminal_risk(b0),
            "FE_oracle_risk": fe,
            "FSE_oracle_risk": joint,
            "optimal_structural_gain": gain,
            "positive_structural_gain":
                int(gain > TOL),
            "FE_first_action": fe_first,
            "FSE_first_action": joint_first,
            "structural_first_risk":
                s_first_risk,
            "structural_first_advantage":
                fe-s_first_risk,
        })

    return records


# ----------------------------------------
# 1. Recover exact reference counterexample
# ----------------------------------------

reference = evaluate(
    0.8, 2, 0.1, 0.8,
    0.95, 0.5, 19.0, 0.4,
)

ref3 = reference[2]

assert abs(
    ref3["FE_oracle_risk"]
    - 59429/356000
) < TOL

assert abs(
    ref3["FSE_oracle_risk"]
    - 6177/44500
) < TOL

assert ref3["FSE_first_action"] == "S"

print("Exact reference recovery: PASS")


# ----------------------------------------
# 2. Load previous diagnostic configurations
# ----------------------------------------

source = pd.read_csv(SOURCE)

assert len(source) == 5152

base = source[
    source["acquisition_horizon"] == 2
].copy().reset_index(drop=True)

assert len(base) == 2576

assert not base.duplicated(
    ["dataset"] + PARAMETERS
).any()

reference_map = {}

for row in source.itertuples(index=False):

    key = (
        row.dataset,
        *[
            getattr(row, name)
            for name in PARAMETERS
        ],
        int(row.acquisition_horizon),
    )

    reference_map[key] = float(
        row.optimal_structural_gain
    )

records = []
recovery_errors = []

for i, row in enumerate(
    base.itertuples(index=False)
):

    parameters = tuple(
        getattr(row, name)
        for name in PARAMETERS
    )

    values = evaluate(*parameters)

    for result in values:

        h = result["horizon"]

        record = {
            "configuration_id": i,
            "dataset": row.dataset,
        }

        record.update(dict(
            zip(PARAMETERS, parameters)
        ))

        for name in PREDICTORS:

            record[name] = getattr(
                row, name
            )

        record.update(result)

        if h in [2, 3]:

            key = (
                row.dataset,
                *parameters,
                h,
            )

            error = abs(
                result["optimal_structural_gain"]
                - reference_map[key]
            )

            recovery_errors.append(error)

        records.append(record)

    if (i+1) % 200 == 0:

        print(
            f"Configurations: {i+1}/{len(base)}"
        )

grid = pd.DataFrame(records)

assert len(grid) == 12880
assert len(recovery_errors) == 5152

max_recovery_error = float(
    max(recovery_errors)
)

assert max_recovery_error < TOL

print("Previous oracle recovery: PASS")


# ----------------------------------------
# 3. Mathematical consistency checks
# ----------------------------------------

dominance_violations = int((
    grid["FSE_oracle_risk"]
    > grid["FE_oracle_risk"] + TOL
).sum())

assert dominance_violations == 0

h1 = grid[grid["horizon"] == 1]

assert (
    h1["positive_structural_gain"].sum()
    == 0
)

ordered = grid.sort_values([
    "configuration_id",
    "horizon",
]).copy()

monotonicity_violations = 0

for column in [
    "FE_oracle_risk",
    "FSE_oracle_risk",
]:

    changes = ordered.groupby(
        "configuration_id"
    )[column].diff()

    monotonicity_violations += int(
        (changes > TOL).sum()
    )

assert monotonicity_violations == 0

print("Oracle dominance: PASS")
print("Horizon risk monotonicity: PASS")


# ----------------------------------------
# 4. Horizon transition analysis
# ----------------------------------------

transition_records = []

for config_id, subset in ordered.groupby(
    "configuration_id"
):

    subset = subset.sort_values("horizon")

    rows = list(
        subset.itertuples(index=False)
    )

    for previous, current in zip(
        rows[:-1],
        rows[1:],
    ):

        before = int(
            previous.positive_structural_gain
        )

        after = int(
            current.positive_structural_gain
        )

        transition = {
            (0, 0): "ZERO_TO_ZERO",
            (0, 1): "ZERO_TO_POSITIVE",
            (1, 1): "POSITIVE_TO_POSITIVE",
            (1, 0): "POSITIVE_TO_ZERO",
        }[(before, after)]

        change = (
            current.optimal_structural_gain
            - previous.optimal_structural_gain
        )

        transition_records.append({
            "configuration_id": config_id,
            "dataset": current.dataset,
            "from_horizon": previous.horizon,
            "to_horizon": current.horizon,
            "transition": transition,
            "previous_gain":
                previous.optimal_structural_gain,
            "current_gain":
                current.optimal_structural_gain,
            "gain_change": change,
            "gain_decreased":
                int(change < -TOL),
        })

transitions = pd.DataFrame(
    transition_records
)

assert len(transitions) == 10304

transition_summary = (
    transitions.groupby([
        "dataset",
        "from_horizon",
        "to_horizon",
        "transition",
    ])
    .size()
    .reset_index(name="count")
)

transition_risk_summary = (
    transitions.groupby([
        "dataset",
        "from_horizon",
        "to_horizon",
    ])
    .agg(
        configurations=(
            "configuration_id", "size"
        ),
        decreasing_gain_cases=(
            "gain_decreased", "sum"
        ),
        mean_gain_change=(
            "gain_change", "mean"
        ),
        minimum_gain_change=(
            "gain_change", "min"
        ),
        maximum_gain_change=(
            "gain_change", "max"
        ),
    )
    .reset_index()
)


# ----------------------------------------
# 5. Horizon-specific diagnostic evaluation
# ----------------------------------------

performance = []
screening = []

for (dataset, h), subset in grid.groupby(
    ["dataset", "horizon"]
):

    subset = subset.reset_index(drop=True)

    y = subset[
        "positive_structural_gain"
    ].to_numpy(dtype=int)

    gain = subset[
        "optimal_structural_gain"
    ].to_numpy(dtype=float)

    if np.unique(y).size < 2:
        continue

    for name in PREDICTORS:

        score = subset[
            name
        ].to_numpy(dtype=float)

        assert np.isfinite(score).all()

        performance.append({
            "dataset": dataset,
            "horizon": int(h),
            "predictor": name,
            "configurations": len(subset),
            "positive_cases": int(y.sum()),
            "prevalence": float(y.mean()),
            "roc_auc": float(
                roc_auc_score(y, score)
            ),
            "average_precision": float(
                average_precision_score(
                    y, score
                )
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
                "horizon": int(h),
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

grid["structural_first"] = (
    grid["FSE_first_action"] == "S"
).astype(int)

horizon_summary = (
    grid.groupby(["dataset", "horizon"])
    .agg(
        configurations=(
            "configuration_id", "size"
        ),
        positive_cases=(
            "positive_structural_gain", "sum"
        ),
        prevalence=(
            "positive_structural_gain", "mean"
        ),
        mean_FE_risk=(
            "FE_oracle_risk", "mean"
        ),
        mean_FSE_risk=(
            "FSE_oracle_risk", "mean"
        ),
        mean_gain=(
            "optimal_structural_gain", "mean"
        ),
        maximum_gain=(
            "optimal_structural_gain", "max"
        ),
        structural_first_cases=(
            "structural_first", "sum"
        ),
    )
    .reset_index()
)

first_actions = (
    grid.groupby([
        "dataset",
        "horizon",
        "FSE_first_action",
    ])
    .size()
    .reset_index(name="count")
)


# ----------------------------------------
# 6. Save results
# ----------------------------------------

grid.to_csv(
    OUT / "extended_oracle_grid.csv.gz",
    index=False,
    compression="gzip",
)

horizon_summary.to_csv(
    OUT / "horizon_summary.csv",
    index=False,
)

performance.to_csv(
    OUT / "diagnostic_performance.csv",
    index=False,
)

screening.to_csv(
    OUT / "screening_performance.csv",
    index=False,
)

transitions.to_csv(
    OUT / "horizon_transitions.csv",
    index=False,
)

transition_summary.to_csv(
    OUT / "transition_summary.csv",
    index=False,
)

transition_risk_summary.to_csv(
    OUT / "transition_risk_summary.csv",
    index=False,
)

first_actions.to_csv(
    OUT / "first_action_distribution.csv",
    index=False,
)


# ----------------------------------------
# 7. Figures
# ----------------------------------------

fig, ax = plt.subplots(figsize=(8, 5.2))

for dataset, subset in horizon_summary.groupby(
    "dataset"
):

    ax.plot(
        subset["horizon"],
        100*subset["prevalence"],
        marker="o",
        label=dataset,
    )

ax.set_xlabel("Acquisition horizon")
ax.set_ylabel("Positive structural benefit (%)")
ax.set_xticks(range(1, 6))
ax.legend()
ax.grid(alpha=0.2)

fig.tight_layout()

fig.savefig(
    FIG / "structural_benefit_prevalence.png",
    dpi=600,
    bbox_inches="tight",
)

plt.close(fig)

plot_names = [
    "C02_inverse_ancestry",
    "C03_structural_value",
    "C04_SE_complementarity",
    "C07_adaptive_uplift",
    "C08_structural_first_advantage",
]

fig, ax = plt.subplots(figsize=(9, 5.5))

for name in plot_names:

    subset = performance[
        (
            performance["dataset"]
            == "independent_sample"
        )
        & (performance["predictor"] == name)
    ]

    ax.plot(
        subset["horizon"],
        subset["roc_auc"],
        marker="o",
        label=name,
    )

ax.axhline(
    0.5,
    linestyle="--",
    label="Random ranking",
)

ax.set_xlabel("Acquisition horizon")
ax.set_ylabel("ROC-AUC")
ax.set_xticks([2, 3, 4, 5])
ax.set_ylim(0, 1.02)
ax.legend(fontsize=8)
ax.grid(alpha=0.2)

fig.tight_layout()

fig.savefig(
    FIG / "horizon_diagnostic_reversal.png",
    dpi=600,
    bbox_inches="tight",
)

plt.close(fig)

fig, ax = plt.subplots(figsize=(9, 5.5))

for name in plot_names:

    subset = screening[
        (
            screening["dataset"]
            == "independent_sample"
        )
        & (screening["predictor"] == name)
        & (
            screening["screening_fraction"]
            == 0.20
        )
    ]

    ax.plot(
        subset["horizon"],
        subset["oracle_gain_coverage"],
        marker="o",
        label=name,
    )

ax.set_xlabel("Acquisition horizon")
ax.set_ylabel("Oracle gain coverage at 20% screening")
ax.set_xticks([2, 3, 4, 5])
ax.set_ylim(0, 1.02)
ax.legend(fontsize=8)
ax.grid(alpha=0.2)

fig.tight_layout()

fig.savefig(
    FIG / "horizon_screening_coverage.png",
    dpi=600,
    bbox_inches="tight",
)

plt.close(fig)

summary = {
    "experiment": "D-A03.1",
    "status": "PASS",
    "unique_configurations": len(base),
    "total_evaluations": len(grid),
    "horizons": [1, 2, 3, 4, 5],
    "previous_evaluations_recovered":
        len(recovery_errors),
    "maximum_recovery_error":
        max_recovery_error,
    "oracle_dominance_violations":
        dominance_violations,
    "oracle_monotonicity_violations":
        monotonicity_violations,
    "horizon_one_positive_cases":
        int(h1["positive_structural_gain"].sum()),
    "positive_structural_cases":
        int(grid["positive_structural_gain"].sum()),
    "maximum_structural_gain":
        float(grid["optimal_structural_gain"].max()),
    "total_horizon_transitions":
        len(transitions),
    "positive_to_zero_transitions":
        int((
            transitions["transition"]
            == "POSITIVE_TO_ZERO"
        ).sum()),
    "decreasing_gain_transitions":
        int(transitions["gain_decreased"].sum()),
    "fresh_external_validation": False,
    "runtime_seconds":
        float(time.perf_counter()-START),
}

with open(OUT / "summary.json", "w") as f:
    json.dump(summary, f, indent=2)

print("\nSUMMARY")
print(json.dumps(summary, indent=2))

print("\nHORIZON SUMMARY")
print(horizon_summary.to_string(index=False))

print("\nTRANSITION SUMMARY")
print(transition_summary.to_string(index=False))

print("\nTRANSITION RISK SUMMARY")
print(
    transition_risk_summary.to_string(index=False)
)

print("\nDIAGNOSTIC PERFORMANCE")
print(
    performance[
        performance["dataset"]
        == "independent_sample"
    ].sort_values(
        ["horizon", "average_precision"],
        ascending=[True, False],
    ).to_string(index=False)
)

print("\nSCREENING AT 20 PERCENT")
print(
    screening[
        (
            screening["dataset"]
            == "independent_sample"
        )
        & (
            screening["screening_fraction"]
            == 0.20
        )
    ].sort_values(
        ["horizon", "oracle_gain_coverage"],
        ascending=[True, False],
    ).to_string(index=False)
)

print("\nResults:", OUT)
print("Figures:", FIG)
print("\nD-A03.1: PASS")
