from pathlib import Path
import json

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "D-P03B"
OUT.mkdir(parents=True, exist_ok=True)

SEED = 20261212
N = 100000
rng = np.random.default_rng(SEED)

# Random conditional ancestry probabilities
g0 = rng.uniform(0, 1, N)
g1 = rng.uniform(0, 1, N)

# Matched symmetric probe accuracy
a = rng.uniform(0.500001, 1, N)

s0 = (1-a) + (2*a-1)*g0
s1 = (1-a) + (2*a-1)*g1

u = 1-a + a*g0 - (1-a)*g1
v = 1-a + a*g1 - (1-a)*g0

KF = np.zeros((N, 2, 2))
KS = np.zeros((N, 2, 2))
T = np.zeros((N, 2, 2))

KF[:, 0, 0] = a
KF[:, 0, 1] = 1-a
KF[:, 1, 0] = 1-a
KF[:, 1, 1] = a

KS[:, 0, 0] = 1-s0
KS[:, 0, 1] = s0
KS[:, 1, 0] = 1-s1
KS[:, 1, 1] = s1

T[:, 0, 0] = 1-u
T[:, 0, 1] = u
T[:, 1, 0] = 1-v
T[:, 1, 1] = v

# Verify stochastic transformation
assert np.all(T >= -1e-12)
assert np.all(T <= 1+1e-12)
assert np.allclose(T.sum(axis=2), 1)

reconstructed = KF @ T

errors = np.max(
    np.abs(KS-reconstructed),
    axis=(1, 2)
)

assert errors.max() < 1e-12

# Random prior probabilities
p = rng.uniform(0.001, 0.999, N)

prior = np.column_stack([1-p, p])

# Random loss matrices:
# 2 truth states and 5 terminal decisions
loss = rng.uniform(0, 20, (N, 2, 5))

def expected_risk(channel):
    joint = prior[:, :, None] * channel

    weighted_loss = np.einsum(
        "nyo,nyd->nod",
        joint,
        loss
    )

    return weighted_loss.min(axis=2).sum(axis=1)

risk_f = expected_risk(KF)
risk_s = expected_risk(KS)

gap = risk_s-risk_f

violations = int(np.sum(gap < -1e-10))
strict_factual = int(np.sum(gap > 1e-10))
ties = int(np.sum(np.abs(gap) <= 1e-10))

assert violations == 0

# Boundary checks, including perfect probes
boundary_cases = 0

for acc in [0.5, 0.75, 1.0]:
    for x in [0.0, 0.5, 1.0]:
        for y in [0.0, 0.5, 1.0]:

            f = np.array([
                [acc, 1-acc],
                [1-acc, acc]
            ])

            z0 = 1-acc + (2*acc-1)*x
            z1 = 1-acc + (2*acc-1)*y

            s = np.array([
                [1-z0, z0],
                [1-z1, z1]
            ])

            t0 = 1-acc + acc*x - (1-acc)*y
            t1 = 1-acc + acc*y - (1-acc)*x

            t = np.array([
                [1-t0, t0],
                [1-t1, t1]
            ])

            assert np.all(t >= -1e-12)
            assert np.allclose(t.sum(axis=1), 1)
            assert np.allclose(f @ t, s)

            boundary_cases += 1

df = pd.DataFrame({
    "accuracy": a,
    "prior_truth": p,
    "g0": g0,
    "g1": g1,
    "transformation_u": u,
    "transformation_v": v,
    "factorisation_error": errors,
    "factual_risk": risk_f,
    "structural_risk": risk_s,
    "risk_gap": gap
})

df.to_csv(
    OUT / "dominance_verification.csv.gz",
    index=False,
    compression="gzip"
)

summary = {
    "seed": SEED,
    "random_configurations": N,
    "boundary_cases": boundary_cases,
    "maximum_factorisation_error":
        float(errors.max()),
    "minimum_transformation_entry":
        float(T.min()),
    "dominance_violations": violations,
    "strict_factual_advantage": strict_factual,
    "risk_ties": ties,
    "maximum_factual_advantage":
        float(gap.max()),
    "mean_factual_advantage":
        float(gap.mean())
}

with open(OUT / "summary.json", "w") as f:
    json.dump(summary, f, indent=2)

print("\nD-P03B: BLACKWELL DOMINANCE VERIFICATION")
print("=" * 60)
print("Mathematical assertions: PASS")

for key, value in summary.items():
    print(f"{key}: {value}")

print(f"\nResults: {OUT}")
print("\nD-P03B COMPLETED")
