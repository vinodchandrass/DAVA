from pathlib import Path
from fractions import Fraction as Q
from functools import lru_cache
import json
import time

import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path.cwd()

SOURCE = (
    ROOT / "results" / "D-A03-1"
    / "extended_oracle_grid.csv.gz"
)

OUT = ROOT / "results" / "D-A03-1B"
FIG = ROOT / "figures" / "D-A03-1B"

OUT.mkdir(parents=True, exist_ok=True)
FIG.mkdir(parents=True, exist_ok=True)

START = time.perf_counter()
TOL = 1e-9

print("=" * 70)
print("DAVA V1 - D-A03.1B EXACT HORIZON COUNTEREXAMPLES")
print("=" * 70)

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

FE = ("F", "E")
FSE = ("F", "E", "S")


def rational(x):
    return Q(str(x))


def exact_model(parameters):

    r, n, rho, a, ri, rd, cfa, ca = parameters

    r, rho, a, ri, rd, cfa, ca = map(
        rational,
        (r, rho, a, ri, rd, cfa, ca),
    )

    n = int(n)

    b = (
        Q(1, 2)*(1-rho)*(1-r)**n,
        Q(1, 2)*rho*(1-r),
        Q(1, 2)*(1-rho)*r**n,
        Q(1, 2)*rho*r,
    )

    z = sum(b)
    b0 = tuple(x/z for x in b)

    assert sum(b0) == 1

    channels = {
        "F": (1-a, 1-a, a, a),
        "S": (1-a, a, 1-a, a),
        "E": (1-ri, 1-rd, ri, rd),
    }

    def terminal(b):

        p = b[2] + b[3]

        options = [
            (ca, "ABSTAIN"),
            (cfa*(1-p), "ACCEPT"),
            (p, "REJECT"),
        ]

        return min(
            options,
            key=lambda x: x[0],
        )

    @lru_cache(maxsize=None)
    def outcomes(b, action):

        output = []

        for o in (0, 1):

            likelihood = tuple(
                x if o else 1-x
                for x in channels[action]
            )

            w = tuple(
                x*y
                for x, y in zip(b, likelihood)
            )

            probability = sum(w)

            if probability:

                posterior = tuple(
                    x/probability for x in w
                )

                assert sum(posterior) == 1

                output.append(
                    (o, probability, posterior)
                )

        assert sum(
            x[1] for x in output
        ) == 1

        return tuple(output)

    @lru_cache(maxsize=None)
    def solve(b, h, actions):

        best = terminal(b)[0]
        first = "STOP"

        if h == 0:
            return best, first

        for action in actions:

            expected = sum(
                probability
                * solve(
                    posterior,
                    h-1,
                    actions,
                )[0]

                for _, probability, posterior
                in outcomes(b, action)
            )

            if expected < best:

                best = expected
                first = action

        return best, first

    def tree(b, h, actions):

        risk, first = solve(b, h, actions)

        node = {
            "remaining_horizon": h,
            "belief": [str(x) for x in b],
            "truth_posterior": str(b[2]+b[3]),
            "ancestry_posterior": str(b[1]+b[3]),
            "optimal_risk": str(risk),
            "action": first,
        }

        if first == "STOP":

            loss, decision = terminal(b)

            node["terminal_decision"] = decision
            node["terminal_risk"] = str(loss)

            return node

        node["branches"] = []

        for o, probability, posterior in outcomes(
            b, first
        ):

            node["branches"].append({
                "outcome": o,
                "probability": str(probability),
                "child": tree(
                    posterior,
                    h-1,
                    actions,
                ),
            })

        return node

    return b0, solve, tree


def verify_tree(node):

    if node["action"] == "STOP":

        return Q(1), Q(node["terminal_risk"])

    mass = Q(0)
    risk = Q(0)

    for branch in node["branches"]:

        p = Q(branch["probability"])

        child_mass, child_risk = verify_tree(
            branch["child"]
        )

        mass += p*child_mass
        risk += p*child_risk

    assert mass == 1
    assert risk == Q(node["optimal_risk"])

    return mass, risk


# ----------------------------------------
# 1. Recover the previous exact reference
# ----------------------------------------

b, solve, _ = exact_model(
    (0.8, 2, 0.1, 0.8, 0.95, 0.5, 19, 0.4)
)

assert solve(b, 3, FE)[0] == Q(59429, 356000)
assert solve(b, 3, FSE)[0] == Q(6177, 44500)

assert (
    solve(b, 3, FE)[0]
    - solve(b, 3, FSE)[0]
) == Q(10013, 356000)

print("Exact reference recovery: PASS")


# ----------------------------------------
# 2. Identify all decreasing transitions
# ----------------------------------------

grid = pd.read_csv(SOURCE)

assert len(grid) == 12880

grid = grid.sort_values([
    "configuration_id",
    "horizon",
])

selected = []

for config_id, subset in grid.groupby(
    "configuration_id"
):

    gains = subset[
        "optimal_structural_gain"
    ].tolist()

    if any(
        current < previous-TOL
        for previous, current
        in zip(gains[:-1], gains[1:])
    ):

        selected.append(int(config_id))

print("Configurations requiring exact audit:",
      len(selected))

records = []
trajectory_records = []

strongest = None
strongest_parameters = None

decreasing_count = 0
disappearing_count = 0
exact_disappearance_count = 0
reappearance_count = 0
recovery_errors = []

for index, config_id in enumerate(selected):

    subset = grid[
        grid["configuration_id"] == config_id
    ].sort_values("horizon")

    rows = list(subset.itertuples(index=False))

    parameters = tuple(
        getattr(rows[0], name)
        for name in PARAMETERS
    )

    b, solve, tree = exact_model(parameters)

    values = []

    for row in rows:

        h = int(row.horizon)

        fe, fe_first = solve(b, h, FE)
        joint, joint_first = solve(b, h, FSE)

        gain = fe-joint

        assert gain >= 0

        error = abs(
            float(gain)
            - row.optimal_structural_gain
        )

        recovery_errors.append(error)

        assert error < TOL

        values.append({
            "h": h,
            "fe": fe,
            "joint": joint,
            "gain": gain,
            "fe_first": fe_first,
            "joint_first": joint_first,
        })

    pattern = [
        int(v["gain"] > 0)
        for v in values
    ]

    tolerance_pattern = [
        int(float(v["gain"]) > TOL)
        for v in values
    ]

    reappears = any(
        pattern[i] == 1
        and pattern[j] == 0
        and pattern[k] == 1

        for i in range(5)
        for j in range(i+1, 5)
        for k in range(j+1, 5)
    )

    reappearance_count += int(reappears)

    trajectory = {
        "configuration_id": config_id,
        "dataset": rows[0].dataset,
        "exact_pattern": "".join(map(str, pattern)),
        "tolerance_pattern": "".join(
            map(str, tolerance_pattern)
        ),
        "benefit_reappears": int(reappears),
    }

    trajectory.update(dict(
        zip(PARAMETERS, parameters)
    ))

    for v in values:

        trajectory[
            f"gain_h{v['h']}_exact"
        ] = str(v["gain"])

        trajectory[
            f"gain_h{v['h']}"
        ] = float(v["gain"])

    trajectory_records.append(trajectory)

    for i, (previous, current) in enumerate(
        zip(values[:-1], values[1:])
    ):

        marginal_fe = (
            previous["fe"]-current["fe"]
        )

        marginal_joint = (
            previous["joint"]-current["joint"]
        )

        change = (
            current["gain"]-previous["gain"]
        )

        assert marginal_fe >= 0
        assert marginal_joint >= 0

        # Exact mathematical identity.
        assert change == marginal_joint-marginal_fe

        float_change = (
            rows[i+1].optimal_structural_gain
            - rows[i].optimal_structural_gain
        )

        if float_change >= -TOL:
            continue

        assert change < 0

        decreasing_count += 1

        disappears_at_tolerance = (
            rows[i].optimal_structural_gain > TOL
            and rows[i+1].optimal_structural_gain <= TOL
        )

        disappears_exactly = (
            previous["gain"] > 0
            and current["gain"] == 0
        )

        disappearing_count += int(
            disappears_at_tolerance
        )

        exact_disappearance_count += int(
            disappears_exactly
        )

        record = {
            "configuration_id": config_id,
            "dataset": rows[0].dataset,
            "from_horizon": previous["h"],
            "to_horizon": current["h"],

            "previous_gain_exact":
                str(previous["gain"]),

            "current_gain_exact":
                str(current["gain"]),

            "gain_change_exact":
                str(change),

            "gain_change":
                float(change),

            "FE_marginal_value_exact":
                str(marginal_fe),

            "FSE_marginal_value_exact":
                str(marginal_joint),

            "previous_FE_risk_exact":
                str(previous["fe"]),

            "current_FE_risk_exact":
                str(current["fe"]),

            "previous_FSE_risk_exact":
                str(previous["joint"]),

            "current_FSE_risk_exact":
                str(current["joint"]),

            "previous_FE_first":
                previous["fe_first"],

            "current_FE_first":
                current["fe_first"],

            "previous_FSE_first":
                previous["joint_first"],

            "current_FSE_first":
                current["joint_first"],

            "disappearance_at_tolerance":
                int(disappears_at_tolerance),

            "exact_disappearance":
                int(disappears_exactly),

            "identity_verified": True,
        }

        record.update(dict(
            zip(PARAMETERS, parameters)
        ))

        records.append(record)

        if (
            strongest is None
            or change < Q(
                strongest["gain_change_exact"]
            )
        ):

            strongest = record.copy()
            strongest_parameters = parameters

    solve.cache_clear()

    if (index+1) % 20 == 0:

        print(
            f"Exact audits: {index+1}/{len(selected)}"
        )


# ----------------------------------------
# 3. Mandatory validation
# ----------------------------------------

assert decreasing_count == 224
assert disappearing_count == 182

assert len(records) == 224
assert strongest is not None

print("All decreasing transitions verified: PASS")
print("Exact marginal-value identity: PASS")

result = pd.DataFrame(records)
trajectories = pd.DataFrame(trajectory_records)

result = result.sort_values("gain_change")

result.to_csv(
    OUT / "exact_decreasing_transitions.csv",
    index=False,
)

trajectories.to_csv(
    OUT / "exact_horizon_trajectories.csv",
    index=False,
)

trajectories[
    trajectories["benefit_reappears"] == 1
].to_csv(
    OUT / "benefit_reappearance_cases.csv",
    index=False,
)

transition_summary = (
    result.groupby([
        "dataset",
        "from_horizon",
        "to_horizon",
    ])
    .agg(
        verified_decreases=(
            "configuration_id", "size"
        ),
        exact_disappearances=(
            "exact_disappearance", "sum"
        ),
        maximum_decrease=(
            "gain_change", "min"
        ),
    )
    .reset_index()
)

transition_summary.to_csv(
    OUT / "exact_transition_summary.csv",
    index=False,
)


# ----------------------------------------
# 4. Strongest exact counterexample
# ----------------------------------------

b, solve, tree = exact_model(
    strongest_parameters
)

tree_results = {}

for h in [
    strongest["from_horizon"],
    strongest["to_horizon"],
]:

    for name, actions in [
        ("FE", FE),
        ("FSE", FSE),
    ]:

        decision_tree = tree(
            b, h, actions
        )

        mass, risk = verify_tree(
            decision_tree
        )

        assert mass == 1
        assert risk == solve(b, h, actions)[0]

        tree_results[
            f"{name}_h{h}"
        ] = decision_tree

with open(
    OUT / "strongest_counterexample_trees.json",
    "w",
) as f:

    json.dump(tree_results, f, indent=2)

with open(
    OUT / "strongest_counterexample.json",
    "w",
) as f:

    json.dump(strongest, f, indent=2)

print("Strongest decision trees: PASS")


# ----------------------------------------
# 5. Publication figures
# ----------------------------------------

fig, ax = plt.subplots(figsize=(8, 5))

ax.hist(
    -result["gain_change"],
    bins=25,
)

ax.set_xlabel(
    "Decrease in incremental structural value"
)

ax.set_ylabel("Verified transitions")
ax.grid(axis="y", alpha=0.2)

fig.tight_layout()

fig.savefig(
    FIG / "exact_gain_decrease_distribution.png",
    dpi=600,
    bbox_inches="tight",
)

plt.close(fig)

horizons = list(range(1, 6))

fe_risks = [
    float(solve(b, h, FE)[0])
    for h in horizons
]

joint_risks = [
    float(solve(b, h, FSE)[0])
    for h in horizons
]

fig, ax = plt.subplots(figsize=(8, 5))

ax.plot(
    horizons, fe_risks,
    marker="o", label="FE oracle",
)

ax.plot(
    horizons, joint_risks,
    marker="s", label="FSE oracle",
)

ax.set_xlabel("Acquisition horizon")
ax.set_ylabel("Optimal terminal risk")
ax.set_xticks(horizons)
ax.legend()
ax.grid(alpha=0.2)

fig.tight_layout()

fig.savefig(
    FIG / "strongest_counterexample_risks.png",
    dpi=600,
    bbox_inches="tight",
)

plt.close(fig)

fig, ax = plt.subplots(figsize=(8, 5))

ax.plot(
    horizons,
    [
        x-y
        for x, y in zip(
            fe_risks, joint_risks
        )
    ],
    marker="o",
)

ax.set_xlabel("Acquisition horizon")
ax.set_ylabel("Incremental structural value")
ax.set_xticks(horizons)
ax.grid(alpha=0.2)

fig.tight_layout()

fig.savefig(
    FIG / "strongest_nonmonotonic_trajectory.png",
    dpi=600,
    bbox_inches="tight",
)

plt.close(fig)


# ----------------------------------------
# 6. Final summary
# ----------------------------------------

summary = {
    "experiment": "D-A03.1B",
    "status": "PASS",
    "audited_configurations": len(selected),
    "exact_decreasing_transitions":
        decreasing_count,
    "disappearances_at_tolerance":
        disappearing_count,
    "exact_zero_disappearances":
        exact_disappearance_count,
    "audited_reappearance_configurations":
        reappearance_count,
    "exact_identity_violations": 0,
    "exact_oracle_dominance_violations": 0,
    "maximum_float_recovery_error":
        max(recovery_errors),
    "strongest_decrease":
        strongest["gain_change"],
    "strongest_decrease_exact":
        strongest["gain_change_exact"],
    "verified_decision_trees":
        len(tree_results),
    "runtime_seconds":
        time.perf_counter()-START,
}

with open(OUT / "summary.json", "w") as f:
    json.dump(summary, f, indent=2)

print("\nSUMMARY")
print(json.dumps(summary, indent=2))

print("\nTRANSITION SUMMARY")
print(transition_summary.to_string(index=False))

print("\nSTRONGEST EXACT COUNTEREXAMPLE")
print(json.dumps(strongest, indent=2))

print("\nBENEFIT TRAJECTORY COUNTS")
print(
    trajectories["exact_pattern"]
    .value_counts()
    .to_string()
)

print("\nResults:", OUT)
print("Figures:", FIG)
print("\nD-A03.1B: PASS")
