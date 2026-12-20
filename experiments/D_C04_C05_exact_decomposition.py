from pathlib import Path
from fractions import Fraction as Q
from functools import lru_cache
import json

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "D-C04-C05"
OUT.mkdir(parents=True, exist_ok=True)

ZERO = Q(0)
ONE = Q(1)

Y = (0, 0, 1, 1)
G = (0, 1, 0, 1)

FE = ("F", "E")
JOINT = ("F", "E", "S")

source = pd.read_csv(
    ROOT / "results" / "D-P05"
    / "greedy_comparison.csv"
)

assert len(source) == 1728

settings = source[
    source.horizon == 1
].copy()

assert len(settings) == 576


def rational(x):

    return Q(str(x)).limit_denominator(10000)


def make_model(row):

    r = rational(row.source_accuracy)
    rho = rational(row.prior_shared_probability)
    a = rational(row.matched_probe_accuracy)

    ri = rational(
        row.independent_evidence_accuracy
    )

    rd = rational(
        row.dependent_evidence_accuracy
    )

    n = int(row.observations)

    cfa = rational(row.false_acceptance_loss)
    ca = rational(row.abstention_loss)

    weights = []

    for y, g in zip(Y, G):

        prior = Q(1, 2) * (
            rho if g == 1 else 1-rho
        )

        likelihood = r if y == 1 else 1-r

        if g == 0:
            likelihood = likelihood**n

        weights.append(prior*likelihood)

    total = sum(weights)

    b = tuple(w/total for w in weights)

    assert sum(b) == ONE

    channels = {
        "F": tuple(
            a if y == 1 else 1-a
            for y in Y
        ),

        "S": tuple(
            a if g == 1 else 1-a
            for g in G
        ),

        "E": tuple(
            (ri if g == 0 else rd)
            if y == 1
            else 1-(ri if g == 0 else rd)
            for y, g in zip(Y, G)
        )
    }

    return b, channels, cfa, ca


def evaluate_model(
    b0, channels, cfa, ca
):

    def risk(b):

        p = b[2]+b[3]

        return min(
            cfa*(1-p),
            p,
            ca
        )

    @lru_cache(maxsize=None)
    def branches(b, action):

        result = []

        for outcome in (0, 1):

            weights = tuple(
                p*(q if outcome else 1-q)
                for p, q in zip(
                    b, channels[action]
                )
            )

            probability = sum(weights)

            if probability == ZERO:
                continue

            posterior = tuple(
                w/probability for w in weights
            )

            assert sum(posterior) == ONE

            result.append(
                (probability, posterior)
            )

        return tuple(result)

    @lru_cache(maxsize=None)
    def one_step(b, action):

        return sum(
            probability*risk(post)
            for probability, post
            in branches(b, action)
        )

    @lru_cache(maxsize=None)
    def oracle(b, h, allowed):

        best = risk(b)
        choice = "STOP"

        if h == 0:
            return best, choice

        for action in allowed:

            value = sum(
                probability*oracle(
                    post, h-1, allowed
                )[0]
                for probability, post
                in branches(b, action)
            )

            if value < best:

                best = value
                choice = action

        return best, choice

    @lru_cache(maxsize=None)
    def greedy(b, h, allowed, forced):

        base = risk(b)

        if h == 0:

            return base, "STOP", ZERO

        values = {
            action: one_step(b, action)
            for action in allowed
        }

        action = min(
            values,
            key=values.get
        )

        if not forced and values[action] >= base:

            return base, "STOP", ONE

        expected_risk = ZERO
        early_stop_probability = ZERO

        for probability, post in branches(
            b, action
        ):

            value, _, stopped = greedy(
                post, h-1, allowed, forced
            )

            expected_risk += probability*value

            early_stop_probability += (
                probability*stopped
            )

        return (
            expected_risk,
            action,
            early_stop_probability
        )

    @lru_cache(maxsize=None)
    def sequence_risk(b, sequence):

        if not sequence:
            return risk(b)

        return sum(
            probability*sequence_risk(
                post, sequence[1:]
            )
            for probability, post
            in branches(b, sequence[0])
        )

    base = risk(b0)

    value_s = base-one_step(b0, "S")
    value_e = base-one_step(b0, "E")

    risk_se = sequence_risk(
        b0, ("S", "E")
    )

    risk_es = sequence_risk(
        b0, ("E", "S")
    )

    assert risk_se == risk_es

    value_se = base-risk_se

    complementarity = (
        value_se-value_s-value_e
    )

    assert value_s >= ZERO
    assert value_e >= ZERO
    assert value_se >= value_s
    assert value_se >= value_e

    complement = {
        "structural_evsi_exact": str(value_s),
        "evidence_evsi_exact": str(value_e),
        "sequence_evsi_exact": str(value_se),
        "complementarity_exact":
            str(complementarity),
        "complementarity":
            float(complementarity),
        "positive_complementarity":
            complementarity > ZERO,
        "zero_myopic_positive_complementarity":
            value_s == ZERO
            and complementarity > ZERO
    }

    records = []

    for h in (1, 2, 3):

        for label, allowed in [
            ("FE", FE),
            ("JOINT", JOINT)
        ]:

            ro, first_o = oracle(
                b0, h, allowed
            )

            gs, first_gs, stop_prob = greedy(
                b0, h, allowed, False
            )

            gf, first_gf, _ = greedy(
                b0, h, allowed, True
            )

            assert ro <= gs
            assert ro <= gf

            # Free additional observations cannot
            # worsen optimal terminal Bayes risk.

            assert gf <= gs

            total_regret = gs-ro

            stopping_component = gs-gf

            selection_component = gf-ro

            assert total_regret == (
                stopping_component
                + selection_component
            )

            assert stopping_component >= ZERO
            assert selection_component >= ZERO

            if total_regret == ZERO:

                failure_type = "NONE"

            elif selection_component == ZERO:

                failure_type = "STOPPING_ONLY"

            elif stopping_component == ZERO:

                failure_type = "SELECTION_ONLY"

            else:

                failure_type = "MIXED"

            records.append({
                "horizon": h,
                "action_space": label,
                "oracle_risk_exact": str(ro),
                "greedy_stop_risk_exact": str(gs),
                "greedy_forced_risk_exact": str(gf),
                "total_regret_exact":
                    str(total_regret),
                "stopping_component_exact":
                    str(stopping_component),
                "selection_component_exact":
                    str(selection_component),
                "oracle_risk": float(ro),
                "greedy_stop_risk": float(gs),
                "greedy_forced_risk": float(gf),
                "total_regret": float(total_regret),
                "stopping_component":
                    float(stopping_component),
                "selection_component":
                    float(selection_component),
                "early_stop_probability":
                    float(stop_prob),
                "failure_type": failure_type,
                "oracle_first": first_o,
                "greedy_stop_first": first_gs,
                "greedy_forced_first": first_gf
            })

    return complement, records


rows = []
complements = []

keys = [
    "source_accuracy",
    "observations",
    "prior_shared_probability",
    "matched_probe_accuracy",
    "independent_evidence_accuracy",
    "dependent_evidence_accuracy",
    "false_acceptance_loss",
    "abstention_loss"
]

for index, row in enumerate(
    settings.itertuples(index=False), 1
):

    b, channels, cfa, ca = make_model(row)

    complement, records = evaluate_model(
        b, channels, cfa, ca
    )

    parameters = {
        key: getattr(row, key)
        for key in keys
    }

    complements.append({
        **parameters,
        **complement
    })

    for record in records:

        rows.append({
            **parameters,
            **record
        })

    if index % 100 == 0:

        print(
            f"Completed {index}/576 settings",
            flush=True
        )


df = pd.DataFrame(rows)
comp = pd.DataFrame(complements)

assert len(df) == 3456
assert len(comp) == 576

joint = df[
    df.action_space == "JOINT"
].copy()

assert len(joint) == 1728

# Cross-check earlier floating-point results.

check = joint.merge(
    source,
    on=keys+["horizon"],
    validate="one_to_one"
)

assert len(check) == 1728

oracle_matches = (
    (
        check.oracle_risk
        - check.joint_risk
    ).abs() < 1e-9
)

greedy_matches = (
    (
        check.greedy_stop_risk
        - check.greedy_joint_risk
    ).abs() < 1e-9
)

assert oracle_matches.all()

# Save exact results.

df.to_csv(
    OUT / "exact_greedy_decomposition.csv",
    index=False
)

comp.to_csv(
    OUT / "exact_complementarity.csv",
    index=False
)

positive = comp[
    comp.positive_complementarity
]

latent = comp[
    comp.zero_myopic_positive_complementarity
]

positive.to_csv(
    OUT / "positive_complementarity.csv",
    index=False
)

latent.to_csv(
    OUT / "latent_structural_value.csv",
    index=False
)

summary = df.groupby(
    ["action_space", "horizon"]
).agg(
    configurations=("total_regret", "size"),
    mean_total_regret=("total_regret", "mean"),
    mean_stopping_component=(
        "stopping_component", "mean"
    ),
    mean_selection_component=(
        "selection_component", "mean"
    ),
    maximum_regret=("total_regret", "max"),
    mean_early_stop_probability=(
        "early_stop_probability", "mean"
    )
)

summary.to_csv(
    OUT / "decomposition_summary.csv"
)

counts = pd.crosstab(
    [df.action_space, df.horizon],
    df.failure_type
)

counts.to_csv(
    OUT / "failure_type_counts.csv"
)

failures = joint[
    joint.failure_type != "NONE"
]

total = joint.total_regret.sum()

stopping_share = (
    joint.stopping_component.sum()/total
    if total > 0 else 0
)

selection_share = (
    joint.selection_component.sum()/total
    if total > 0 else 0
)

report = {
    "arithmetic": "exact rational",
    "unique_settings": len(comp),
    "policy_configurations": len(df),
    "joint_configurations": len(joint),
    "exact_joint_greedy_failures": len(failures),
    "stopping_only_cases": int(
        (
            joint.failure_type
            == "STOPPING_ONLY"
        ).sum()
    ),
    "selection_only_cases": int(
        (
            joint.failure_type
            == "SELECTION_ONLY"
        ).sum()
    ),
    "mixed_failure_cases": int(
        (
            joint.failure_type
            == "MIXED"
        ).sum()
    ),
    "aggregate_stopping_share":
        float(stopping_share),
    "aggregate_selection_share":
        float(selection_share),
    "positive_complementarity_cases":
        len(positive),
    "zero_myopic_positive_complementarity":
        len(latent),
    "maximum_complementarity":
        float(comp.complementarity.max()),
    "oracle_numerical_matches":
        int(oracle_matches.sum()),
    "greedy_numerical_matches":
        int(greedy_matches.sum()),
    "greedy_numerical_mismatches":
        int((~greedy_matches).sum())
}

with open(OUT / "summary.json", "w") as f:

    json.dump(report, f, indent=2)


print("\nD-C04 AND D-C05: EXACT MATHEMATICAL VERIFICATION")
print("=" * 65)
print("Mathematical assertions: PASS")

for key, value in report.items():

    print(f"{key}: {value}")

print("\nFailure decomposition:")

print(summary.round(9).to_string())

print("\nFailure type counts:")

print(counts.to_string())

print("\nStrongest latent structural value cases:")

columns = keys + [
    "structural_evsi_exact",
    "evidence_evsi_exact",
    "sequence_evsi_exact",
    "complementarity_exact",
    "complementarity"
]

print(
    latent.nlargest(
        5, "complementarity"
    )[columns].to_string(index=False)
)

print("\nStrongest greedy failure cases:")

columns = [
    "horizon",
    "total_regret_exact",
    "stopping_component_exact",
    "selection_component_exact",
    "failure_type",
    "oracle_first",
    "greedy_stop_first",
    "greedy_forced_first"
]

print(
    failures.nlargest(
        10, "total_regret"
    )[columns].to_string(index=False)
)

print(f"\nResults: {OUT}")
print("\nD-C04 AND D-C05 COMPLETED")
