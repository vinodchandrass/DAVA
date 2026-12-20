
from pathlib import Path
from functools import lru_cache
import hashlib
import json
import time

import numpy as np
import pandas as pd
import joblib

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path.cwd()
SOURCE = ROOT / "results" / "D-A03-3"
OUT = ROOT / "results" / "D-A03-4"
FIG = ROOT / "figures" / "D-A03-4"

OUT.mkdir(parents=True, exist_ok=True)
FIG.mkdir(parents=True, exist_ok=True)

START = time.perf_counter()
TOL = 1e-9
PLAN_TOL = 1e-12

print("=" * 70)
print("DAVA V1 - D-A03.4 ADAPTIVE SEQUENTIAL PLANNING")
print("=" * 70)

# -----------------------------------------
# 1. Load and verify frozen artifacts
# -----------------------------------------

with open(SOURCE / "frozen_manifest.json") as f:
    manifest = json.load(f)

for name, expected in manifest.items():
    actual = hashlib.sha256(
        (SOURCE / name).read_bytes()
    ).hexdigest()

    assert actual == expected, name

models = joblib.load(
    SOURCE / "frozen_models.joblib"
)

thresholds = joblib.load(
    SOURCE / "frozen_thresholds.joblib"
)

data = pd.read_csv(
    SOURCE / "fresh_test_grid.csv.gz"
)

assert len(data) == 8000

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

FEATURES = [
    "C01_reliability_variance",
    "C02_inverse_ancestry",
    "C03_structural_value",
    "C04_SE_complementarity",
    "C05_SF_complementarity",
    "C06_max_complementarity",
    "C07_adaptive_uplift",
]

configs = data[
    data["horizon"] == 2
].copy()

assert len(configs) == 2000

reference = data.set_index(
    ["configuration_id", "horizon"]
)

print("Frozen artifact verification: PASS")

POLICIES = {
    "P01_STOP": (0, False, None),
    "P02_G_FE": (1, False, None),
    "P03_L2_FE": (2, False, None),
    "P04_L2_FSE": (2, True, None),
    "P05_L3_FE": (3, False, None),
    "P06_L3_FSE": (3, True, None),
    "P07_DAVA20_L2": (2, False, 0.20),
    "P08_DAVA20_L3": (3, False, 0.20),
    "P09_DAVA30_L3": (3, False, 0.30),
    "P10_O_FE": (99, False, None),
    "P11_O_FSE": (99, True, None),
}

ACTIONS = ("F", "E", "S")
ZERO = (0, 0, 0, 0, 0, 0)


# -----------------------------------------
# 2. Finite-state environment
# -----------------------------------------

class Environment:

    def __init__(self, parameters):

        r, n, rho, a, ri, rd, cfa, ca = (
            parameters
        )

        n = int(n)

        self.ri = ri
        self.rd = rd
        self.cfa = cfa
        self.ca = ca

        b = np.array([
            0.5*(1-rho)*(1-r)**n,
            0.5*rho*(1-r),
            0.5*(1-rho)*r**n,
            0.5*rho*r,
        ])

        self.initial = b/b.sum()

        self.likelihood = np.array([
            [1-a, 1-a, a, a],
            [1-ri, 1-rd, ri, rd],
            [1-a, a, 1-a, a],
        ])

    def risk(self, belief):

        p = belief[2]+belief[3]

        return min(
            self.cfa*(1-p),
            p,
            self.ca,
        )

    def posterior(self, counts):

        w = self.initial.copy()

        for j in range(3):

            w *= (
                self.likelihood[j]
                ** counts[2*j+1]
            )

            w *= (
                (1-self.likelihood[j])
                ** counts[2*j]
            )

        return w/w.sum()

    def outcomes(self, belief, action):

        for o in (0, 1):

            likelihood = (
                self.likelihood[action]
                if o else
                1-self.likelihood[action]
            )

            w = belief*likelihood
            z = float(w.sum())

            if z > 0:
                yield z, w/z

    def sequence_risk(self, belief, sequence):

        if not sequence:
            return self.risk(belief)

        return sum(
            probability*self.sequence_risk(
                posterior, sequence[1:]
            )
            for probability, posterior
            in self.outcomes(
                belief, sequence[0]
            )
        )

    def diagnostics(self, belief):

        base = self.risk(belief)
        g = belief[1]+belief[3]

        vf = base-self.sequence_risk(
            belief, (0,)
        )

        ve = base-self.sequence_risk(
            belief, (1,)
        )

        vs = base-self.sequence_risk(
            belief, (2,)
        )

        vse = base-self.sequence_risk(
            belief, (2, 1)
        )

        vsf = base-self.sequence_risk(
            belief, (2, 0)
        )

        gamma_se = vse-vs-ve
        gamma_sf = vsf-vs-vf

        uplift = 0.0

        for probability, posterior in (
            self.outcomes(belief, 2)
        ):

            local = self.risk(posterior)

            lf = local-self.sequence_risk(
                posterior, (0,)
            )

            le = local-self.sequence_risk(
                posterior, (1,)
            )

            uplift += probability*max(
                0.0, lf, le
            )

        uplift -= max(0.0, vf, ve)

        return np.array([
            g*(1-g)*(self.ri-self.rd)**2,
            1-g,
            vs,
            gamma_se,
            gamma_sf,
            max(gamma_se, gamma_sf),
            uplift,
        ])


# -----------------------------------------
# 3. Adaptive sequential policy evaluator
# -----------------------------------------

def evaluate_policy(env, horizon, spec):

    depth, unrestricted, fraction = spec

    start = time.perf_counter()

    counters = {
        "planning_states": 0,
        "rollout_states": 0,
        "screening_calls": 0,
        "screening_seconds": 0.0,
    }

    @lru_cache(maxsize=None)
    def posterior(counts):
        return env.posterior(counts)

    def branches(counts, action):

        b = posterior(counts)

        p1 = float(
            b @ env.likelihood[action]
        )

        for o, probability in (
            (0, 1-p1),
            (1, p1),
        ):

            child = list(counts)
            child[2*action+o] += 1

            yield probability, tuple(child)

    @lru_cache(maxsize=None)
    def plan(counts, remaining, expanded):

        counters["planning_states"] += 1

        best = env.risk(
            posterior(counts)
        )

        action = -1

        if remaining == 0:
            return best, action

        allowed = (
            range(3)
            if expanded
            else range(2)
        )

        for j in allowed:

            value = sum(
                probability*plan(
                    child,
                    remaining-1,
                    expanded,
                )[0]
                for probability, child
                in branches(counts, j)
            )

            if value < best-PLAN_TOL:

                best = value
                action = j

        return best, action

    @lru_cache(maxsize=None)
    def gate(counts, remaining):

        if fraction is None:
            return unrestricted

        # At H1, factual probes dominate
        # matched-accuracy structural probes
        # in the present four-state model.

        if remaining < 2:
            return False

        t = time.perf_counter()

        features = env.diagnostics(
            posterior(counts)
        )

        score = float(
            models[remaining]
            .decision_function(
                features.reshape(1, -1)
            )[0]
        )

        threshold = thresholds[
            ("HCCS-05", remaining, fraction)
        ]

        counters["screening_calls"] += 1

        counters["screening_seconds"] += (
            time.perf_counter()-t
        )

        return bool(score >= threshold)

    @lru_cache(maxsize=None)
    def rollout(counts, remaining):

        counters["rollout_states"] += 1

        b = posterior(counts)

        terminal = env.risk(b)

        # risk, calls, structural calls,
        # gate opportunities, expansions,
        # first action

        if remaining == 0 or depth == 0:

            return (
                terminal, 0.0, 0.0,
                0.0, 0.0, "STOP"
            )

        expanded = gate(counts, remaining)

        opportunity = float(
            fraction is not None
            and remaining >= 2
        )

        expansion = (
            opportunity*float(expanded)
        )

        _, action = plan(
            counts,
            min(depth, remaining),
            expanded,
        )

        if action == -1:

            return (
                terminal, 0.0, 0.0,
                opportunity, expansion,
                "STOP"
            )

        risk = 0.0
        calls = 1.0
        structural = float(action == 2)
        opportunities = opportunity
        expansions = expansion

        for probability, child in branches(
            counts, action
        ):

            result = rollout(
                child, remaining-1
            )

            risk += probability*result[0]
            calls += probability*result[1]
            structural += probability*result[2]

            opportunities += (
                probability*result[3]
            )

            expansions += (
                probability*result[4]
            )

        return (
            risk, calls, structural,
            opportunities, expansions,
            ACTIONS[action],
        )

    result = rollout(ZERO, horizon)

    elapsed = time.perf_counter()-start

    assert result[1] <= horizon+TOL
    assert result[2] <= result[1]+TOL
    assert result[4] <= result[3]+TOL

    record = {
        "risk": result[0],
        "expected_calls": result[1],
        "expected_structural_calls": result[2],
        "expected_gate_opportunities": result[3],
        "expected_expansions": result[4],
        "first_action": result[5],
        **counters,
        "runtime_seconds": elapsed,
    }

    plan.cache_clear()
    rollout.cache_clear()
    posterior.cache_clear()
    gate.cache_clear()

    return record


# -----------------------------------------
# 4. Mandatory exact reference check
# -----------------------------------------

env = Environment(
    (0.8, 2, 0.1, 0.8, 0.95, 0.5, 19, 0.4)
)

fe = evaluate_policy(
    env, 3, POLICIES["P10_O_FE"]
)

joint = evaluate_policy(
    env, 3, POLICIES["P11_O_FSE"]
)

assert abs(
    fe["risk"]-59429/356000
) < TOL

assert abs(
    joint["risk"]-6177/44500
) < TOL

assert joint["first_action"] == "S"

assert abs(
    env.diagnostics(env.initial)[3]
    -2473/17800
) < TOL

print("Exact reference recovery: PASS")


# -----------------------------------------
# 5. Evaluate all configurations
# -----------------------------------------

records = []

max_feature_error = 0.0
max_oracle_error = 0.0

for i, row in enumerate(
    configs.itertuples(index=False)
):

    cid = int(row.configuration_id)

    parameters = tuple(
        getattr(row, name)
        for name in PARAMETERS
    )

    env = Environment(parameters)

    observed = env.diagnostics(
        env.initial
    )

    expected = np.array([
        getattr(row, name)
        for name in FEATURES
    ])

    feature_error = float(
        np.max(np.abs(
            observed-expected
        ))
    )

    max_feature_error = max(
        max_feature_error,
        feature_error,
    )

    assert feature_error < TOL

    for h in (2, 3, 4, 5):

        ref = reference.loc[(cid, h)]

        local = {}

        for policy, spec in POLICIES.items():

            result = evaluate_policy(
                env, h, spec
            )

            local[policy] = result

        fe = local["P10_O_FE"]["risk"]
        joint = local["P11_O_FSE"]["risk"]

        error = max(
            abs(fe-ref["FE_oracle_risk"]),
            abs(joint-ref["FSE_oracle_risk"]),
        )

        max_oracle_error = max(
            max_oracle_error, error
        )

        assert error < TOL
        assert joint <= fe+TOL

        for policy, result in local.items():

            assert result["risk"] >= joint-TOL

            records.append({
                "configuration_id": cid,
                "horizon": h,
                "policy": policy,
                **result,
                "joint_oracle_regret":
                    max(
                        0.0,
                        result["risk"]-joint
                    ),
                "FE_oracle_risk": fe,
                "FSE_oracle_risk": joint,
            })

    if (i+1) % 50 == 0:

        print(
            f"Configurations: {i+1}/2000 | "
            f"Policy evaluations: {len(records)}"
        )

results = pd.DataFrame(records)

assert len(results) == 88000

assert not results.duplicated([
    "configuration_id",
    "horizon",
    "policy",
]).any()

print("Policy evaluation: PASS")


# -----------------------------------------
# 6. Matched baseline comparison
# -----------------------------------------

keys = ["configuration_id", "horizon"]

wide = results.pivot(
    index=keys,
    columns="policy",
    values="risk",
)

comparisons = [
    ("P04_L2_FSE", "P03_L2_FE"),
    ("P06_L3_FSE", "P05_L3_FE"),
    ("P07_DAVA20_L2", "P03_L2_FE"),
    ("P08_DAVA20_L3", "P05_L3_FE"),
    ("P09_DAVA30_L3", "P05_L3_FE"),
]

comparison_records = []

for candidate, baseline in comparisons:

    gain = wide[baseline]-wide[candidate]

    for (cid, h), value in gain.items():

        comparison_records.append({
            "configuration_id": cid,
            "horizon": h,
            "candidate": candidate,
            "baseline": baseline,
            "risk_gain": value,
            "improvement": int(value > TOL),
            "degradation": int(value < -TOL),
            "tie": int(abs(value) <= TOL),
            "harm": max(0.0, -value),
        })

comparison = pd.DataFrame(
    comparison_records
)

assert len(comparison) == 40000

comparison_summary = (
    comparison.groupby([
        "candidate", "baseline", "horizon"
    ])
    .agg(
        mean_gain=("risk_gain", "mean"),
        improved=("improvement", "sum"),
        degraded=("degradation", "sum"),
        tied=("tie", "sum"),
        maximum_harm=("harm", "max"),
    )
    .reset_index()
)

aggregate_comparison = (
    comparison.groupby([
        "candidate", "baseline"
    ])
    .agg(
        mean_gain=("risk_gain", "mean"),
        improved=("improvement", "sum"),
        degraded=("degradation", "sum"),
        tied=("tie", "sum"),
        maximum_harm=("harm", "max"),
    )
    .reset_index()
)


# -----------------------------------------
# 7. Policy performance summary
# -----------------------------------------

summary_table = (
    results.groupby(["horizon", "policy"])
    .agg(
        mean_risk=("risk", "mean"),
        mean_calls=("expected_calls", "mean"),
        mean_structural_calls=(
            "expected_structural_calls", "mean"
        ),
        mean_gate_opportunities=(
            "expected_gate_opportunities", "mean"
        ),
        mean_expansions=(
            "expected_expansions", "mean"
        ),
        mean_regret=(
            "joint_oracle_regret", "mean"
        ),
        mean_planning_states=(
            "planning_states", "mean"
        ),
        mean_rollout_states=(
            "rollout_states", "mean"
        ),
        mean_runtime_seconds=(
            "runtime_seconds", "mean"
        ),
        mean_screening_seconds=(
            "screening_seconds", "mean"
        ),
    )
    .reset_index()
)

summary_table["expansion_rate"] = (
    summary_table["mean_expansions"]
    / summary_table[
        "mean_gate_opportunities"
    ].replace(0, np.nan)
)

summary_table["mean_runtime_ms"] = (
    1000*summary_table[
        "mean_runtime_seconds"
    ]
)

first_actions = (
    results.groupby([
        "horizon", "policy", "first_action"
    ])
    .size()
    .reset_index(name="count")
)

aggregate_policy = (
    results.groupby("policy")
    .agg(
        mean_risk=("risk", "mean"),
        mean_calls=("expected_calls", "mean"),
        mean_structural_calls=(
            "expected_structural_calls", "mean"
        ),
        mean_regret=(
            "joint_oracle_regret", "mean"
        ),
        mean_planning_states=(
            "planning_states", "mean"
        ),
        mean_runtime_seconds=(
            "runtime_seconds", "mean"
        ),
    )
    .reset_index()
)


# -----------------------------------------
# 8. Save all outputs
# -----------------------------------------

results.to_csv(
    OUT / "adaptive_policy_grid.csv.gz",
    index=False,
    compression="gzip",
)

comparison.to_csv(
    OUT / "matched_comparisons.csv.gz",
    index=False,
    compression="gzip",
)

summary_table.to_csv(
    OUT / "horizon_policy_summary.csv",
    index=False,
)

aggregate_policy.to_csv(
    OUT / "aggregate_policy_summary.csv",
    index=False,
)

comparison_summary.to_csv(
    OUT / "horizon_comparison_summary.csv",
    index=False,
)

aggregate_comparison.to_csv(
    OUT / "aggregate_comparison_summary.csv",
    index=False,
)

first_actions.to_csv(
    OUT / "first_action_distribution.csv",
    index=False,
)

comparison[
    comparison["degradation"] == 1
].to_csv(
    OUT / "baseline_degradation_cases.csv",
    index=False,
)


# -----------------------------------------
# 9. Publication-quality figures
# -----------------------------------------

selected = [
    "P03_L2_FE",
    "P04_L2_FSE",
    "P05_L3_FE",
    "P06_L3_FSE",
    "P07_DAVA20_L2",
    "P08_DAVA20_L3",
    "P09_DAVA30_L3",
    "P11_O_FSE",
]

for metric, ylabel, filename in [
    (
        "mean_risk",
        "Expected terminal decision risk",
        "adaptive_policy_risk.png",
    ),
    (
        "mean_planning_states",
        "Mean planning states",
        "adaptive_planning_complexity.png",
    ),
    (
        "mean_runtime_ms",
        "Mean evaluation runtime (ms)",
        "adaptive_runtime.png",
    ),
]:

    fig, ax = plt.subplots(figsize=(9, 5))

    for policy in selected:

        subset = summary_table[
            summary_table["policy"] == policy
        ]

        ax.plot(
            subset["horizon"],
            subset[metric],
            marker="o",
            label=policy,
        )

    ax.set_xlabel("Acquisition horizon")
    ax.set_ylabel(ylabel)
    ax.set_xticks([2, 3, 4, 5])
    ax.legend(fontsize=7, ncol=2)
    ax.grid(alpha=0.2)

    fig.tight_layout()

    fig.savefig(
        FIG / filename,
        dpi=600,
        bbox_inches="tight",
    )

    plt.close(fig)

fig, ax = plt.subplots(figsize=(9, 5))

for policy in [
    "P07_DAVA20_L2",
    "P08_DAVA20_L3",
    "P09_DAVA30_L3",
]:

    subset = summary_table[
        summary_table["policy"] == policy
    ]

    ax.plot(
        subset["horizon"],
        100*subset["expansion_rate"],
        marker="o",
        label=policy,
    )

ax.set_xlabel("Initial acquisition horizon")
ax.set_ylabel("Expected adaptive expansion rate (%)")
ax.set_xticks([2, 3, 4, 5])
ax.legend()
ax.grid(alpha=0.2)

fig.tight_layout()

fig.savefig(
    FIG / "adaptive_expansion_rate.png",
    dpi=600,
    bbox_inches="tight",
)

plt.close(fig)


# -----------------------------------------
# 10. Final integrity checks
# -----------------------------------------

for name, expected in manifest.items():

    actual = hashlib.sha256(
        (SOURCE / name).read_bytes()
    ).hexdigest()

    assert actual == expected

summary = {
    "experiment": "D-A03.4",
    "status": "PASS",
    "configurations": 2000,
    "horizons": [2, 3, 4, 5],
    "policies": len(POLICIES),
    "policy_evaluations": len(results),
    "matched_comparisons": len(comparison),
    "maximum_feature_recovery_error":
        max_feature_error,
    "maximum_oracle_recovery_error":
        max_oracle_error,
    "frozen_artifact_integrity": True,
    "test_time_training": False,
    "test_time_threshold_adjustment": False,
    "adaptive_posterior_updates": True,
    "exact_policy_expectation": True,
    "baseline_protection_enabled": False,
    "fresh_external_validation": False,
    "runtime_seconds":
        time.perf_counter()-START,
}

with open(OUT / "summary.json", "w") as f:
    json.dump(summary, f, indent=2)

print("\nSUMMARY")
print(json.dumps(summary, indent=2))

print("\nAGGREGATE POLICY PERFORMANCE")
print(aggregate_policy.to_string(index=False))

print("\nHORIZON POLICY PERFORMANCE")
print(summary_table.to_string(index=False))

print("\nMATCHED BASELINE COMPARISON")
print(
    aggregate_comparison.to_string(index=False)
)

print("\nHORIZON BASELINE COMPARISON")
print(
    comparison_summary.to_string(index=False)
)

print("\nFIRST ACTION DISTRIBUTION")
print(first_actions.to_string(index=False))

print("\nResults:", OUT)
print("Figures:", FIG)
print("\nD-A03.4: PASS")
