from pathlib import Path
from functools import lru_cache
import json
import time
import hashlib

import numpy as np
import pandas as pd
import joblib

from scipy.stats import qmc
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path.cwd()

SOURCE = (
    ROOT / "results" / "D-A03-2"
    / "screening_scores.csv.gz"
)

OUT = ROOT / "results" / "D-A03-3"
FIG = ROOT / "figures" / "D-A03-3"

OUT.mkdir(parents=True, exist_ok=True)
FIG.mkdir(parents=True, exist_ok=True)

SEED = 20261218
MODEL_SEED = 20261217
N = 2000
TOL = 1e-9

HORIZONS = [2, 3, 4, 5]
FRACTIONS = [0.10, 0.20, 0.30]

START = time.perf_counter()

print("=" * 70)
print("DAVA V1 - D-A03.3 FIXED-THRESHOLD VALIDATION")
print("=" * 70)

FEATURES = [
    "C01_reliability_variance",
    "C02_inverse_ancestry",
    "C03_structural_value",
    "C04_SE_complementarity",
    "C05_SF_complementarity",
    "C06_max_complementarity",
    "C07_adaptive_uplift",
]

STRATEGIES = [
    "HCCS-01",
    "HCCS-03",
    "HCCS-04",
    "HCCS-05",
]

RULE03 = {
    2: FEATURES[2],
    3: FEATURES[3],
    4: FEATURES[1],
    5: FEATURES[3],
}

RULE04 = {
    2: FEATURES[2],
    3: FEATURES[3],
    4: FEATURES[1],
    5: FEATURES[1],
}

data = pd.read_csv(SOURCE)

assert len(data) == 10304

models = {}
thresholds = {}
threshold_records = []

# ----------------------------------------
# 1. Train and calibrate before testing
# ----------------------------------------

for h in HORIZONS:

    train = data[
        (data["dataset"] == "development")
        & (data["horizon"] == h)
    ].copy()

    calibration = data[
        (data["dataset"] == "independent_sample")
        & (data["horizon"] == h)
    ].copy()

    assert len(train) == 576
    assert len(calibration) == 2000

    model = make_pipeline(
        StandardScaler(),
        LogisticRegression(
            C=1.0,
            class_weight="balanced",
            max_iter=3000,
            random_state=MODEL_SEED,
        ),
    )

    model.fit(
        train[FEATURES].to_numpy(),
        train["positive_structural_gain"]
        .to_numpy(dtype=int),
    )

    models[h] = model

    scores = {
        "HCCS-01":
            calibration[FEATURES[1]].to_numpy(),

        "HCCS-03":
            calibration[RULE03[h]].to_numpy(),

        "HCCS-04":
            calibration[RULE04[h]].to_numpy(),

        "HCCS-05":
            model.decision_function(
                calibration[FEATURES].to_numpy()
            ),
    }

    for strategy, values in scores.items():

        for fraction in FRACTIONS:

            # Deterministic threshold.
            # Ties may change the actual rate.

            k = int(np.ceil(
                fraction*len(values)
            ))

            ordered = np.sort(values)[::-1]

            threshold = float(ordered[k-1])

            thresholds[
                (strategy, h, fraction)
            ] = threshold

            threshold_records.append({
                "strategy": strategy,
                "horizon": h,
                "target_rate": fraction,
                "threshold": threshold,
                "calibration_rate": float(
                    np.mean(values >= threshold)
                ),
                "threshold_ties": int(
                    np.sum(values == threshold)
                ),
            })

    print(f"Horizon {h}: TRAINED AND CALIBRATED")

threshold_df = pd.DataFrame(
    threshold_records
)

assert len(threshold_df) == 48

threshold_df.to_csv(
    OUT / "frozen_thresholds.csv",
    index=False,
)

joblib.dump(
    models,
    OUT / "frozen_models.joblib",
)

joblib.dump(
    thresholds,
    OUT / "frozen_thresholds.joblib",
)

def digest(path):

    return hashlib.sha256(
        path.read_bytes()
    ).hexdigest()

frozen_hashes = {
    name: digest(OUT / name)
    for name in [
        "frozen_thresholds.csv",
        "frozen_models.joblib",
        "frozen_thresholds.joblib",
    ]
}

with open(
    OUT / "frozen_manifest.json", "w"
) as f:

    json.dump(frozen_hashes, f, indent=2)

print("Models and thresholds frozen: PASS")

# ----------------------------------------
# 2. Exact finite-state evaluation
# ----------------------------------------

def evaluate(parameters):

    r, n, rho, a, ri, rd, cfa, ca = (
        parameters
    )

    n = int(n)

    b = np.array([
        0.5*(1-rho)*(1-r)**n,
        0.5*rho*(1-r),
        0.5*(1-rho)*r**n,
        0.5*rho*r,
    ], dtype=float)

    b /= b.sum()

    channels = {
        "F": np.array([
            1-a, 1-a, a, a
        ]),

        "S": np.array([
            1-a, a, 1-a, a
        ]),

        "E": np.array([
            1-ri, 1-rd, ri, rd
        ]),
    }

    def risk(belief):

        p = belief[2]+belief[3]

        return min(
            cfa*(1-p),
            p,
            ca,
        )

    def outcomes(belief, action):

        result = []

        for o in [0, 1]:

            likelihood = (
                channels[action]
                if o
                else 1-channels[action]
            )

            w = belief*likelihood

            z = float(w.sum())

            if z > 0:

                result.append(
                    (z, w/z)
                )

        return result

    def sequence_risk(belief, sequence):

        if not sequence:
            return risk(belief)

        return sum(
            probability*sequence_risk(
                posterior,
                sequence[1:],
            )

            for probability, posterior
            in outcomes(
                belief, sequence[0]
            )
        )

    # Compute all seven diagnostics.
    diagnostic_start = time.perf_counter()

    base = risk(b)

    g = b[1]+b[3]

    vf = base-sequence_risk(b, ("F",))
    ve = base-sequence_risk(b, ("E",))
    vs = base-sequence_risk(b, ("S",))

    vse = base-sequence_risk(
        b, ("S", "E")
    )

    vsf = base-sequence_risk(
        b, ("S", "F")
    )

    gamma_se = vse-vs-ve
    gamma_sf = vsf-vs-vf

    uplift = 0.0

    for probability, posterior in outcomes(
        b, "S"
    ):

        local_risk = risk(posterior)

        local_f = (
            local_risk
            - sequence_risk(
                posterior, ("F",)
            )
        )

        local_e = (
            local_risk
            - sequence_risk(
                posterior, ("E",)
            )
        )

        uplift += probability*max(
            0.0, local_f, local_e
        )

    uplift -= max(0.0, vf, ve)

    features = np.array([
        g*(1-g)*(ri-rd)**2,
        1-g,
        vs,
        gamma_se,
        gamma_sf,
        max(gamma_se, gamma_sf),
        uplift,
    ])

    diagnostic_seconds = (
        time.perf_counter()
        - diagnostic_start
    )

    assert np.isfinite(features).all()

    # Exact exhaustive Bellman recursion
    # evaluated in floating-point arithmetic.
    #
    # State is represented by observation
    # counts to avoid duplicate histories.

    actions = ("F", "E", "S")

    likelihoods = np.stack([
        channels[action]
        for action in actions
    ])

    @lru_cache(maxsize=None)
    def posterior(counts):

        w = b.copy()

        for j in range(3):

            w *= (
                likelihoods[j]
                ** counts[2*j+1]
            )

            w *= (
                (1-likelihoods[j])
                ** counts[2*j]
            )

        return w/w.sum()

    @lru_cache(maxsize=None)
    def solve(counts, h, expanded):

        belief = posterior(counts)

        best = risk(belief)

        first = "STOP"

        if h == 0:
            return best, first

        allowed = 3 if expanded else 2

        for j in range(allowed):

            p1 = float(
                belief @ likelihoods[j]
            )

            c0 = list(counts)
            c1 = list(counts)

            c0[2*j] += 1
            c1[2*j+1] += 1

            expected = (
                (1-p1)*solve(
                    tuple(c0),
                    h-1,
                    expanded,
                )[0]
                + p1*solve(
                    tuple(c1),
                    h-1,
                    expanded,
                )[0]
            )

            if expected < best-1e-12:

                best = expected
                first = actions[j]

        return best, first

    zero = (0, 0, 0, 0, 0, 0)

    oracle_start = time.perf_counter()

    results = []

    for h in HORIZONS:

        fe, fe_first = solve(
            zero, h, False
        )

        joint, joint_first = solve(
            zero, h, True
        )

        assert fe-joint >= -TOL

        results.append({
            "horizon": h,
            "FE_oracle_risk": fe,
            "FSE_oracle_risk": joint,
            "optimal_structural_gain":
                max(0.0, fe-joint),
            "positive_structural_gain":
                int(fe-joint > TOL),
            "FE_first": fe_first,
            "FSE_first": joint_first,
        })

    oracle_seconds = (
        time.perf_counter()
        - oracle_start
    )

    solve.cache_clear()
    posterior.cache_clear()

    return (
        features,
        results,
        diagnostic_seconds,
        oracle_seconds,
    )

# ----------------------------------------
# 3. Mandatory reference recovery
# ----------------------------------------

features, reference, _, _ = evaluate(
    (0.8, 2, 0.1, 0.8, 0.95, 0.5, 19, 0.4)
)

ref = next(
    x for x in reference
    if x["horizon"] == 3
)

assert abs(
    ref["FE_oracle_risk"]
    - 59429/356000
) < TOL

assert abs(
    ref["FSE_oracle_risk"]
    - 6177/44500
) < TOL

assert ref["FSE_first"] == "S"

assert abs(
    features[3]-2473/17800
) < TOL

print("Exact reference recovery: PASS")

# ----------------------------------------
# 4. Fresh Latin hypercube sample
# ----------------------------------------

sampler = qmc.LatinHypercube(
    d=8,
    seed=SEED,
)

u = sampler.random(N)

parameters = np.column_stack([
    0.70+0.20*u[:, 0],
    2+np.floor(4*u[:, 1]),
    0.10+0.80*u[:, 2],
    0.65+0.15*u[:, 3],
    0.85+0.10*u[:, 4],
    0.50+0.10*u[:, 5],
    4.0+15.0*u[:, 6],
    0.20+0.20*u[:, 7],
])

PARAMETER_NAMES = [
    "source_accuracy",
    "observations",
    "prior_shared_probability",
    "structural_probe_accuracy",
    "independent_evidence_accuracy",
    "dependent_evidence_accuracy",
    "false_acceptance_loss",
    "abstention_loss",
]

assert len(np.unique(
    parameters, axis=0
)) == N

existing = set(
    map(tuple,
        data[PARAMETER_NAMES]
        .drop_duplicates()
        .round(12)
        .to_numpy()
    )
)

fresh = set(
    map(tuple, np.round(parameters, 12))
)

assert not existing.intersection(fresh)

records = []
timing_records = []

for i, params in enumerate(parameters):

    features, results, dt, ot = evaluate(
        params
    )

    feature_dict = dict(
        zip(FEATURES, features)
    )

    timing_records.append({
        "configuration_id": i,
        "diagnostic_seconds": dt,
        "oracle_seconds": ot,
    })

    for result in results:

        h = result["horizon"]

        inference_start = time.perf_counter()

        logistic_score = float(
            models[h].decision_function(
                features.reshape(1, -1)
            )[0]
        )

        inference_seconds = (
            time.perf_counter()
            - inference_start
        )

        record = {
            "configuration_id": i,
            **dict(zip(
                PARAMETER_NAMES, params
            )),
            **feature_dict,
            **result,
            "HCCS-01": feature_dict[
                FEATURES[1]
            ],
            "HCCS-03": feature_dict[
                RULE03[h]
            ],
            "HCCS-04": feature_dict[
                RULE04[h]
            ],
            "HCCS-05": logistic_score,
            "inference_seconds":
                inference_seconds,
        }

        records.append(record)

    if (i+1) % 100 == 0:

        print(
            f"Fresh oracle evaluations: "
            f"{i+1}/{N} configurations"
        )

test = pd.DataFrame(records)
timing = pd.DataFrame(timing_records)

assert len(test) == 8000

assert test[
    "configuration_id"
].nunique() == 2000

# ----------------------------------------
# 5. Apply frozen thresholds individually
# ----------------------------------------

evaluation_records = []
discrimination_records = []

for h in HORIZONS:

    subset = test[
        test["horizon"] == h
    ]

    gains = subset[
        "optimal_structural_gain"
    ].to_numpy()

    labels = subset[
        "positive_structural_gain"
    ].to_numpy(dtype=int)

    total_gain = gains.sum()

    for strategy in STRATEGIES:

        scores = subset[
            strategy
        ].to_numpy()

        if len(np.unique(labels)) == 2:

            discrimination_records.append({
                "horizon": h,
                "strategy": strategy,
                "roc_auc": roc_auc_score(
                    labels, scores
                ),
                "average_precision":
                    average_precision_score(
                        labels, scores
                    ),
                "prevalence":
                    labels.mean(),
            })

        for fraction in FRACTIONS:

            threshold = thresholds[
                (strategy, h, fraction)
            ]

            selected = scores >= threshold

            recovered = gains[
                selected
            ].sum()

            evaluation_records.append({
                "horizon": h,
                "strategy": strategy,
                "target_rate": fraction,
                "threshold": threshold,
                "configurations": len(subset),
                "selected": int(selected.sum()),
                "actual_rate": selected.mean(),
                "positive_cases": labels.sum(),
                "recovered_positive":
                    labels[selected].sum(),
                "total_gain": total_gain,
                "recovered_gain": recovered,
                "gain_coverage":
                    recovered/total_gain
                    if total_gain > 0
                    else np.nan,
                "mean_oracle_regret":
                    (total_gain-recovered)
                    / len(subset),
            })

evaluation = pd.DataFrame(
    evaluation_records
)

assert len(evaluation) == 48

aggregate_records = []

for keys, group in evaluation.groupby([
    "strategy",
    "target_rate",
]):

    strategy, fraction = keys

    n = group["configurations"].sum()

    selected = group["selected"].sum()

    total = group["total_gain"].sum()

    recovered = group["recovered_gain"].sum()

    positives = group["positive_cases"].sum()

    recovered_positives = group[
        "recovered_positive"
    ].sum()

    aggregate_records.append({
        "strategy": strategy,
        "target_rate": fraction,
        "actual_rate": selected/n,
        "selected": selected,
        "positive_cases": positives,
        "recovered_positive":
            recovered_positives,
        "recall":
            recovered_positives/positives
            if positives else np.nan,
        "precision":
            recovered_positives/selected
            if selected else np.nan,
        "gain_coverage":
            recovered/total
            if total else np.nan,
        "mean_oracle_regret":
            (total-recovered)/n,
    })

aggregate = pd.DataFrame(
    aggregate_records
)

# ----------------------------------------
# 6. Verify frozen artifacts unchanged
# ----------------------------------------

for name, expected_hash in frozen_hashes.items():

    assert digest(
        OUT / name
    ) == expected_hash

print("Frozen artifact integrity: PASS")

# ----------------------------------------
# 7. Save reproducible outputs
# ----------------------------------------

test.to_csv(
    OUT / "fresh_test_grid.csv.gz",
    index=False,
    compression="gzip",
)

timing.to_csv(
    OUT / "diagnostic_timing.csv",
    index=False,
)

evaluation.to_csv(
    OUT / "horizon_threshold_results.csv",
    index=False,
)

aggregate.to_csv(
    OUT / "aggregate_threshold_results.csv",
    index=False,
)

pd.DataFrame(
    discrimination_records
).to_csv(
    OUT / "fresh_discrimination.csv",
    index=False,
)

# ----------------------------------------
# 8. Figures
# ----------------------------------------

fig, ax = plt.subplots(figsize=(8, 5))

for strategy in STRATEGIES:

    subset = aggregate[
        aggregate["strategy"] == strategy
    ].sort_values("actual_rate")

    ax.plot(
        100*subset["actual_rate"],
        100*subset["gain_coverage"],
        marker="o",
        label=strategy,
    )

ax.set_xlabel("Actual expansion rate (%)")
ax.set_ylabel("Oracle gain coverage (%)")
ax.set_ylim(0, 102)
ax.legend()
ax.grid(alpha=0.2)

fig.tight_layout()

fig.savefig(
    FIG / "fresh_threshold_gain_coverage.png",
    dpi=600,
    bbox_inches="tight",
)

plt.close(fig)

fig, ax = plt.subplots(figsize=(8, 5))

for strategy in STRATEGIES:

    subset = aggregate[
        aggregate["strategy"] == strategy
    ].sort_values("target_rate")

    ax.plot(
        100*subset["target_rate"],
        100*subset["actual_rate"],
        marker="o",
        label=strategy,
    )

ax.plot(
    [10, 30], [10, 30],
    linestyle="--",
    label="Target rate",
)

ax.set_xlabel("Target expansion rate (%)")
ax.set_ylabel("Actual expansion rate (%)")
ax.legend()
ax.grid(alpha=0.2)

fig.tight_layout()

fig.savefig(
    FIG / "expansion_rate_calibration.png",
    dpi=600,
    bbox_inches="tight",
)

plt.close(fig)

# ----------------------------------------
# 9. Final validation summary
# ----------------------------------------

primary = aggregate[
    aggregate["strategy"] == "HCCS-05"
].sort_values("target_rate")

summary = {
    "experiment": "D-A03.3",
    "status": "PASS",
    "training_configurations": 576,
    "calibration_configurations": 2000,
    "fresh_test_configurations": N,
    "fresh_oracle_evaluations": len(test),
    "fresh_positive_cases": int(
        test["positive_structural_gain"].sum()
    ),
    "frozen_thresholds": len(threshold_df),
    "frozen_artifact_integrity": True,
    "test_parameter_overlap": 0,
    "test_training": False,
    "test_threshold_adjustment": False,
    "mean_available_structural_gain": float(
        test["optimal_structural_gain"].mean()
    ),
    "maximum_structural_gain": float(
        test["optimal_structural_gain"].max()
    ),
    "mean_full_diagnostic_ms": float(
        1000*timing["diagnostic_seconds"].mean()
    ),
    "mean_logistic_inference_ms": float(
        1000*test["inference_seconds"].mean()
    ),
    "mean_oracle_ms_per_configuration": float(
        1000*timing["oracle_seconds"].mean()
    ),
    "runtime_seconds":
        time.perf_counter()-START,
}

with open(OUT / "summary.json", "w") as f:

    json.dump(summary, f, indent=2)

print("\nSUMMARY")
print(json.dumps(summary, indent=2))

print("\nFROZEN THRESHOLDS")
print(threshold_df.to_string(index=False))

print("\nFRESH TEST PREVALENCE")
print(
    test.groupby("horizon")[
        "positive_structural_gain"
    ].agg(["sum", "mean"]).to_string()
)

print("\nFRESH DISCRIMINATION")
print(
    pd.DataFrame(discrimination_records)
    .to_string(index=False)
)

print("\nAGGREGATE THRESHOLD RESULTS")
print(aggregate.to_string(index=False))

print("\nPRIMARY HCCS-05 RESULTS")
print(primary.to_string(index=False))

print("\nHORIZON-SPECIFIC RESULTS")
print(evaluation.to_string(index=False))

print("\nResults:", OUT)
print("Figures:", FIG)
print("\nD-A03.3: PASS")

