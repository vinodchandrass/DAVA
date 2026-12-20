from pathlib import Path
import json
import time

import numpy as np
import pandas as pd

from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


ROOT = Path.cwd()

SOURCE = (
    ROOT / "results" / "D-A03-1"
    / "extended_oracle_grid.csv.gz"
)

OUT = ROOT / "results" / "D-A03-2"
FIG = ROOT / "figures" / "D-A03-2"

OUT.mkdir(parents=True, exist_ok=True)
FIG.mkdir(parents=True, exist_ok=True)

SEED = 20261217
TOL = 1e-9
START = time.perf_counter()

FRACTIONS = [
    0.05, 0.10, 0.15, 0.20,
    0.25, 0.30, 0.40, 0.50,
]

HORIZONS = [2, 3, 4, 5]

RANDOM_REPEATS = 100

print("=" * 70)
print("DAVA V1 - D-A03.2 HORIZON-CONDITIONED SCREENING")
print("=" * 70)

grid = pd.read_csv(SOURCE)

assert len(grid) == 12880

assert grid["configuration_id"].nunique() == 2576

assert int(
    grid["positive_structural_gain"].sum()
) == 452

assert (
    grid.loc[
        grid["horizon"] == 1,
        "positive_structural_gain",
    ].sum() == 0
)

df = grid[
    grid["horizon"] >= 2
].copy().reset_index(drop=True)

assert len(df) == 10304

assert (
    df["FE_oracle_risk"]
    >= df["FSE_oracle_risk"]-TOL
).all()

FEATURES = [
    "C01_reliability_variance",
    "C02_inverse_ancestry",
    "C03_structural_value",
    "C04_SE_complementarity",
    "C05_SF_complementarity",
    "C06_max_complementarity",
    "C07_adaptive_uplift",
    "C08_structural_first_advantage",
]

# Exclude C08 from the learned screening
# model because it directly evaluates a
# two-step candidate policy.

ML_FEATURES = FEATURES[:-1]

STRATEGIES = [
    "HCCS-01_inverse_ancestry",
    "HCCS-02_complementarity",
    "HCCS-03_horizon_conditioned",
    "HCCS-04_low_cost_H5",
    "HCCS-05_logistic",
    "HCCS-06_random",
]

RULE_03 = {
    2: "C03_structural_value",
    3: "C04_SE_complementarity",
    4: "C02_inverse_ancestry",
    5: "C04_SE_complementarity",
}

RULE_04 = {
    2: "C03_structural_value",
    3: "C04_SE_complementarity",
    4: "C02_inverse_ancestry",
    5: "C02_inverse_ancestry",
}

# ----------------------------------------
# 1. Construct mathematical scores
# ----------------------------------------

df[STRATEGIES[0]] = df[
    "C02_inverse_ancestry"
]

df[STRATEGIES[1]] = df[
    "C04_SE_complementarity"
]

df[STRATEGIES[2]] = np.nan
df[STRATEGIES[3]] = np.nan
df[STRATEGIES[4]] = np.nan

for h in HORIZONS:

    mask = df["horizon"] == h

    df.loc[mask, STRATEGIES[2]] = df.loc[
        mask, RULE_03[h]
    ]

    df.loc[mask, STRATEGIES[3]] = df.loc[
        mask, RULE_04[h]
    ]

print("Mathematical screening rules: READY")


# ----------------------------------------
# 2. Horizon-specific logistic models
# ----------------------------------------

def new_model():

    return make_pipeline(
        StandardScaler(),
        LogisticRegression(
            C=1.0,
            class_weight="balanced",
            max_iter=3000,
            random_state=SEED,
        ),
    )


model_records = []

for h in HORIZONS:

    dev_mask = (
        (df["dataset"] == "development")
        & (df["horizon"] == h)
    )

    test_mask = (
        (df["dataset"] == "independent_sample")
        & (df["horizon"] == h)
    )

    dev = df.loc[dev_mask]
    test = df.loc[test_mask]

    X = dev[ML_FEATURES].to_numpy()
    y = dev[
        "positive_structural_gain"
    ].to_numpy(dtype=int)

    assert len(dev) == 576
    assert len(test) == 2000

    # Within each horizon there is exactly
    # one row per parameter configuration.

    assert dev[
        "configuration_id"
    ].is_unique

    cv = StratifiedKFold(
        n_splits=5,
        shuffle=True,
        random_state=SEED+h,
    )

    oof = np.full(len(dev), np.nan)

    for train, validation in cv.split(X, y):

        model = new_model()

        model.fit(
            X[train], y[train]
        )

        oof[validation] = (
            model.decision_function(
                X[validation]
            )
        )

    assert np.isfinite(oof).all()

    df.loc[
        dev_mask, STRATEGIES[4]
    ] = oof

    final_model = new_model()

    final_model.fit(X, y)

    test_scores = (
        final_model.decision_function(
            test[ML_FEATURES].to_numpy()
        )
    )

    df.loc[
        test_mask, STRATEGIES[4]
    ] = test_scores

    for dataset, labels, scores in [
        ("development", y, oof),
        (
            "independent_sample",
            test[
                "positive_structural_gain"
            ].to_numpy(dtype=int),
            test_scores,
        ),
    ]:

        model_records.append({
            "dataset": dataset,
            "horizon": h,
            "roc_auc": float(
                roc_auc_score(labels, scores)
            ),
            "average_precision": float(
                average_precision_score(
                    labels, scores
                )
            ),
            "positive_cases": int(
                labels.sum()
            ),
        })

    print(
        f"Horizon {h} logistic model: READY"
    )

assert np.isfinite(
    df[STRATEGIES[:5]].to_numpy()
).all()


# ----------------------------------------
# 3. Screening evaluation
# ----------------------------------------

def evaluate_selection(subset, selected):

    gain = subset[
        "optimal_structural_gain"
    ].to_numpy(dtype=float)

    y = subset[
        "positive_structural_gain"
    ].to_numpy(dtype=int)

    fe = subset[
        "FE_oracle_risk"
    ].to_numpy(dtype=float)

    joint = subset[
        "FSE_oracle_risk"
    ].to_numpy(dtype=float)

    screened = fe.copy()
    screened[selected] = joint[selected]

    total_gain = float(gain.sum())

    recovered_gain = float(
        gain[selected].sum()
    )

    tp = int(y[selected].sum())

    # Exact-oracle screening cannot be worse
    # than the restricted oracle.

    assert screened.mean() <= (
        fe.mean()+TOL
    )

    assert screened.mean() >= (
        joint.mean()-TOL
    )

    return {
        "configurations": len(subset),
        "selected_cases": len(selected),
        "positive_cases": int(y.sum()),
        "positive_cases_recovered": tp,
        "recall": float(tp/y.sum()),
        "precision": float(
            tp/len(selected)
        ),
        "total_oracle_gain": total_gain,
        "recovered_oracle_gain":
            recovered_gain,
        "oracle_gain_coverage":
            recovered_gain/total_gain,
        "missed_gain_fraction":
            1-recovered_gain/total_gain,
        "FE_mean_risk": float(fe.mean()),
        "FSE_mean_risk": float(joint.mean()),
        "screened_mean_risk":
            float(screened.mean()),
        "mean_oracle_regret":
            float(
                screened.mean()-joint.mean()
            ),
    }


records = []
random_records = []

for dataset in [
    "development",
    "independent_sample",
]:

    for h in HORIZONS:

        subset = df[
            (df["dataset"] == dataset)
            & (df["horizon"] == h)
        ].reset_index(drop=True)

        n = len(subset)

        rng = np.random.default_rng(
            SEED+h
        )

        tie_breaker = rng.random(n)

        for strategy in STRATEGIES[:5]:

            score = subset[
                strategy
            ].to_numpy(dtype=float)

            order = np.lexsort((
                tie_breaker,
                -score,
            ))

            for fraction in FRACTIONS:

                k = int(np.ceil(
                    fraction*n
                ))

                selected = order[:k]

                result = evaluate_selection(
                    subset, selected
                )

                result.update({
                    "dataset": dataset,
                    "horizon": h,
                    "strategy": strategy,
                    "screening_fraction":
                        fraction,
                    "random_repeats": 0,
                })

                records.append(result)

        # Random screening: use repeated
        # permutations and nested budgets.

        for repeat in range(RANDOM_REPEATS):

            rng = np.random.default_rng(
                SEED+1000*h+repeat
            )

            order = rng.permutation(n)

            for fraction in FRACTIONS:

                k = int(np.ceil(
                    fraction*n
                ))

                result = evaluate_selection(
                    subset, order[:k]
                )

                result.update({
                    "dataset": dataset,
                    "horizon": h,
                    "strategy": STRATEGIES[5],
                    "screening_fraction":
                        fraction,
                    "repeat": repeat,
                })

                random_records.append(result)

        print(
            f"Screening: {dataset}, H{h}: PASS"
        )

deterministic = pd.DataFrame(records)

random_df = pd.DataFrame(random_records)

group_columns = [
    "dataset",
    "horizon",
    "strategy",
    "screening_fraction",
]

random_mean = (
    random_df.drop(columns="repeat")
    .groupby(group_columns)
    .mean(numeric_only=True)
    .reset_index()
)

random_mean["random_repeats"] = (
    RANDOM_REPEATS
)

screening = pd.concat(
    [deterministic, random_mean],
    ignore_index=True,
)

assert len(screening) == 384

assert len(random_df) == 6400


# ----------------------------------------
# 4. Aggregate horizon-specific results
# ----------------------------------------

aggregate_records = []

for keys, subset in screening.groupby([
    "dataset",
    "strategy",
    "screening_fraction",
]):

    dataset, strategy, fraction = keys

    n = subset["configurations"].sum()

    selected = subset[
        "selected_cases"
    ].sum()

    total_gain = subset[
        "total_oracle_gain"
    ].sum()

    recovered = subset[
        "recovered_oracle_gain"
    ].sum()

    positive = subset[
        "positive_cases"
    ].sum()

    recovered_positive = subset[
        "positive_cases_recovered"
    ].sum()

    weights = subset[
        "configurations"
    ].to_numpy()

    aggregate_records.append({
        "dataset": dataset,
        "strategy": strategy,
        "screening_fraction": fraction,
        "configurations": int(n),
        "selected_cases": float(selected),
        "positive_cases": int(positive),
        "positive_cases_recovered":
            float(recovered_positive),
        "recall":
            float(recovered_positive/positive),
        "precision":
            float(recovered_positive/selected),
        "total_oracle_gain":
            float(total_gain),
        "recovered_oracle_gain":
            float(recovered),
        "oracle_gain_coverage":
            float(recovered/total_gain),
        "missed_gain_fraction":
            float(1-recovered/total_gain),
        "screened_mean_risk":
            float(np.average(
                subset["screened_mean_risk"],
                weights=weights,
            )),
        "mean_oracle_regret":
            float(np.average(
                subset["mean_oracle_regret"],
                weights=weights,
            )),
    })

aggregate = pd.DataFrame(
    aggregate_records
)

assert len(aggregate) == 96


# ----------------------------------------
# 5. Diagnostic computational proxy
# ----------------------------------------

# This counts nominal diagnostic observation
# branches, not measured runtime or actual
# planner states.
#
# C02: posterior statistic, zero branches.
# C03: two structural outcome branches.
# C04: S and E single-step evaluations plus
#      the four leaves of the S-E sequence.
# Logistic: requires the complete feature
#           vector; no simplistic cost
#           estimate is assigned.

proxy_records = []

for h in HORIZONS:

    for strategy in STRATEGIES:

        if strategy == STRATEGIES[0]:
            cost = 0

        elif strategy == STRATEGIES[1]:
            cost = 8

        elif strategy == STRATEGIES[2]:

            cost = {
                2: 2,
                3: 8,
                4: 0,
                5: 8,
            }[h]

        elif strategy == STRATEGIES[3]:

            cost = {
                2: 2,
                3: 8,
                4: 0,
                5: 0,
            }[h]

        elif strategy == STRATEGIES[4]:
            cost = np.nan

        else:
            cost = 0

        proxy_records.append({
            "strategy": strategy,
            "horizon": h,
            "nominal_diagnostic_branches":
                cost,
        })

proxy = pd.DataFrame(proxy_records)


# ----------------------------------------
# 6. Random screening variability
# ----------------------------------------

random_aggregate = (
    random_df.groupby([
        "dataset",
        "screening_fraction",
        "repeat",
    ])
    .agg(
        total_gain=(
            "total_oracle_gain", "sum"
        ),
        recovered_gain=(
            "recovered_oracle_gain", "sum"
        ),
    )
    .reset_index()
)

random_aggregate["gain_coverage"] = (
    random_aggregate["recovered_gain"]
    / random_aggregate["total_gain"]
)

random_variability = (
    random_aggregate.groupby([
        "dataset",
        "screening_fraction",
    ])["gain_coverage"]
    .agg(
        mean="mean",
        standard_deviation="std",
        minimum="min",
        maximum="max",
    )
    .reset_index()
)


# ----------------------------------------
# 7. Save results
# ----------------------------------------

df.to_csv(
    OUT / "screening_scores.csv.gz",
    index=False,
    compression="gzip",
)

pd.DataFrame(model_records).to_csv(
    OUT / "logistic_model_performance.csv",
    index=False,
)

screening.to_csv(
    OUT / "horizon_screening_results.csv",
    index=False,
)

aggregate.to_csv(
    OUT / "aggregate_screening_results.csv",
    index=False,
)

random_df.to_csv(
    OUT / "random_screening_replicates.csv.gz",
    index=False,
    compression="gzip",
)

random_variability.to_csv(
    OUT / "random_screening_variability.csv",
    index=False,
)

proxy.to_csv(
    OUT / "diagnostic_cost_proxy.csv",
    index=False,
)


# ----------------------------------------
# 8. Publication-quality figures
# ----------------------------------------

labels = {
    STRATEGIES[0]: "Inverse ancestry",
    STRATEGIES[1]: "Complementarity",
    STRATEGIES[2]: "HCCS-03",
    STRATEGIES[3]: "HCCS-04",
    STRATEGIES[4]: "Horizon logistic",
    STRATEGIES[5]: "Random screening",
}

sample = aggregate[
    aggregate["dataset"]
    == "independent_sample"
]

fig, ax = plt.subplots(figsize=(9, 5.5))

for strategy in STRATEGIES:

    subset = sample[
        sample["strategy"] == strategy
    ].sort_values("screening_fraction")

    ax.plot(
        100*subset["screening_fraction"],
        100*subset["oracle_gain_coverage"],
        marker="o",
        label=labels[strategy],
    )

ax.set_xlabel("Screened configurations (%)")
ax.set_ylabel("Oracle gain coverage (%)")
ax.set_ylim(0, 102)
ax.legend(fontsize=8)
ax.grid(alpha=0.2)

fig.tight_layout()

fig.savefig(
    FIG / "aggregate_gain_coverage.png",
    dpi=600,
    bbox_inches="tight",
)

plt.close(fig)

fig, ax = plt.subplots(figsize=(9, 5.5))

for strategy in STRATEGIES:

    subset = sample[
        sample["strategy"] == strategy
    ].sort_values("screening_fraction")

    ax.plot(
        100*subset["screening_fraction"],
        subset["mean_oracle_regret"],
        marker="o",
        label=labels[strategy],
    )

ax.set_xlabel("Screened configurations (%)")
ax.set_ylabel("Mean regret relative to FSE oracle")
ax.legend(fontsize=8)
ax.grid(alpha=0.2)

fig.tight_layout()

fig.savefig(
    FIG / "screening_oracle_regret.png",
    dpi=600,
    bbox_inches="tight",
)

plt.close(fig)

fig, ax = plt.subplots(figsize=(9, 5.5))

for strategy in [
    STRATEGIES[0],
    STRATEGIES[1],
    STRATEGIES[2],
    STRATEGIES[3],
    STRATEGIES[4],
]:

    subset = screening[
        (
            screening["dataset"]
            == "independent_sample"
        )
        & (
            screening["strategy"]
            == strategy
        )
        & (
            screening["screening_fraction"]
            == 0.20
        )
    ].sort_values("horizon")

    ax.plot(
        subset["horizon"],
        100*subset["oracle_gain_coverage"],
        marker="o",
        label=labels[strategy],
    )

ax.set_xlabel("Acquisition horizon")
ax.set_ylabel("Gain coverage at 20% screening (%)")
ax.set_xticks(HORIZONS)
ax.set_ylim(0, 102)
ax.legend(fontsize=8)
ax.grid(alpha=0.2)

fig.tight_layout()

fig.savefig(
    FIG / "horizon_conditioned_screening.png",
    dpi=600,
    bbox_inches="tight",
)

plt.close(fig)


# ----------------------------------------
# 9. Final summary
# ----------------------------------------

at20 = sample[
    sample["screening_fraction"] == 0.20
].sort_values(
    "oracle_gain_coverage",
    ascending=False,
)

at10 = sample[
    sample["screening_fraction"] == 0.10
].sort_values(
    "oracle_gain_coverage",
    ascending=False,
)

best20 = at20.iloc[0]

summary = {
    "experiment": "D-A03.2",
    "status": "PASS",
    "input_evaluations": len(grid),
    "eligible_evaluations": len(df),
    "eligible_horizons": HORIZONS,
    "positive_structural_cases": int(
        df["positive_structural_gain"].sum()
    ),
    "screening_strategies": len(STRATEGIES),
    "screening_budgets": len(FRACTIONS),
    "horizon_screening_results":
        len(screening),
    "aggregate_screening_results":
        len(aggregate),
    "random_repeats": RANDOM_REPEATS,
    "random_evaluations": len(random_df),
    "best_strategy_at_20_percent":
        str(best20["strategy"]),
    "best_gain_coverage_at_20_percent":
        float(best20["oracle_gain_coverage"]),
    "fresh_external_validation": False,
    "actual_planning_runtime_measured": False,
    "operational_policy_evaluated": False,
    "runtime_seconds":
        time.perf_counter()-START,
}

with open(OUT / "summary.json", "w") as f:
    json.dump(summary, f, indent=2)

display_columns = [
    "strategy",
    "screening_fraction",
    "selected_cases",
    "positive_cases_recovered",
    "recall",
    "oracle_gain_coverage",
    "mean_oracle_regret",
]

print("\nSUMMARY")
print(json.dumps(summary, indent=2))

print("\nLOGISTIC MODEL PERFORMANCE")
print(
    pd.DataFrame(model_records)
    .to_string(index=False)
)

print("\nAGGREGATE SCREENING AT 10 PERCENT")
print(
    at10[display_columns]
    .to_string(index=False)
)

print("\nAGGREGATE SCREENING AT 20 PERCENT")
print(
    at20[display_columns]
    .to_string(index=False)
)

print("\nAGGREGATE SCREENING AT 30 PERCENT")
print(
    sample[
        sample["screening_fraction"] == 0.30
    ].sort_values(
        "oracle_gain_coverage",
        ascending=False,
    )[display_columns].to_string(index=False)
)

print("\nHORIZON-SPECIFIC RESULTS AT 20 PERCENT")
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
    ][["horizon"]+display_columns]
    .sort_values(
        ["horizon", "oracle_gain_coverage"],
        ascending=[True, False],
    ).to_string(index=False)
)

print("\nRANDOM SCREENING VARIABILITY")
print(
    random_variability.to_string(index=False)
)

print("\nResults:", OUT)
print("Figures:", FIG)
print("\nD-A03.2: PASS")
