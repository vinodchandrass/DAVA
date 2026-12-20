import csv
import json
from pathlib import Path
from collections import Counter, defaultdict

ROOT = Path(r"D:\DAVA")
SOURCE = ROOT / "results" / "D-A07-2B"
OUT = ROOT / "results" / "D-A07-2C-2D"

OUT.mkdir(parents=True, exist_ok=True)

def read_csv(path):
    with path.open(
        encoding="utf-8-sig", newline=""
    ) as f:
        return list(csv.DictReader(f))

def norm(value):
    return " ".join(
        str(value).casefold().split()
    )

pairs = read_csv(
    SOURCE / "evidence_pairs.csv"
)

candidates = read_csv(
    SOURCE / "near_duplicate_candidates.csv"
)

by_partition_id = defaultdict(list)
by_global_id = defaultdict(list)
by_partition_text = defaultdict(list)
by_global_text = defaultdict(list)

for row in pairs:

    p = row["partition"]
    cid = row["claim_id"].strip()
    txt = norm(row["claim"])

    by_partition_id[(p, cid)].append(row)
    by_global_id[cid].append(row)
    by_partition_text[(p, txt)].append(row)
    by_global_text[txt].append(row)

print("=" * 70)
print("DAVA D-A07.2C.2D")
print("CLAIM IDENTIFIER RECONCILIATION")
print("=" * 70)

# 1. Examine identifier namespaces

print("\nV01: CLAIM IDENTIFIER EXAMPLES")

for partition in [
    "calibration",
    "development",
    "heldout"
]:
    rows = [
        r for r in pairs
        if r["partition"] == partition
    ]

    claim_ids = sorted({
        r["claim_id"] for r in rows
    })

    print("\nPartition:", partition)
    print("Unique claims:", len(claim_ids))
    print("Example claim IDs:", claim_ids[:10])

    print("Example pair IDs:", [
        r["pair_id"] for r in rows[:5]
    ])

print("\nV02: CANDIDATE IDENTIFIER EXAMPLES")

for row in candidates[:10]:
    print(
        row["partition_a"],
        row["id_a"],
        "|",
        row["partition_b"],
        row["id_b"]
    )

# 2. Reconcile each candidate endpoint

records = []

for index, row in enumerate(
    candidates, start=1
):
    for side in ["a", "b"]:

        partition = row[f"partition_{side}"]
        cid = row[f"id_{side}"].strip()
        claim = row[f"claim_{side}"]
        txt = norm(claim)

        exact = by_partition_id.get(
            (partition, cid), []
        )

        global_id = by_global_id.get(
            cid, []
        )

        local_text = by_partition_text.get(
            (partition, txt), []
        )

        global_text = by_global_text.get(
            txt, []
        )

        exact_text = [
            r for r in exact
            if norm(r["claim"]) == txt
        ]

        if exact_text:
            status = "EXACT_ID_AND_TEXT"

        elif exact:
            status = "ID_TEXT_CONFLICT"

        elif local_text:
            status = "LOCAL_TEXT_MATCH"

        elif global_id:
            status = "GLOBAL_ID_ONLY"

        elif global_text:
            status = "GLOBAL_TEXT_ONLY"

        else:
            status = "NO_CORPUS_MATCH"

        matched = (
            exact_text or exact or
            local_text or global_id or
            global_text
        )

        records.append({
            "candidate_number": index,
            "side": side,
            "expected_partition": partition,
            "candidate_id": cid,
            "candidate_claim": claim,
            "similarity": row["similarity"],
            "status": status,
            "matched_partitions": ";".join(
                sorted({
                    r["partition"]
                    for r in matched
                })
            ),
            "matched_claim_ids": ";".join(
                sorted({
                    r["claim_id"]
                    for r in matched
                })
            ),
            "matched_pair_count": len(matched)
        })

# 3. Summarise reconciliation

counts = Counter(
    r["status"] for r in records
)

print("\nV03: ENDPOINT RECONCILIATION")

for key, value in sorted(counts.items()):
    print(key, ":", value)

unresolved = [
    r for r in records
    if r["status"] != "EXACT_ID_AND_TEXT"
]

print("\nV04: NONEXACT ENDPOINTS")
print("Total:", len(unresolved))

for row in unresolved[:20]:
    print(
        row["expected_partition"],
        row["candidate_id"],
        row["status"],
        "Matched IDs:",
        row["matched_claim_ids"]
    )

# 4. Full-corpus partition overlap

print("\nV05: FULL CORPUS CLAIM OVERLAP")

partitions = [
    "calibration",
    "development",
    "heldout"
]

for i, p in enumerate(partitions):
    for q in partitions[i+1:]:

        p_ids = {
            r["claim_id"] for r in pairs
            if r["partition"] == p
        }

        q_ids = {
            r["claim_id"] for r in pairs
            if r["partition"] == q
        }

        p_text = {
            norm(r["claim"]) for r in pairs
            if r["partition"] == p
        }

        q_text = {
            norm(r["claim"]) for r in pairs
            if r["partition"] == q
        }

        print(
            p, q,
            "ID overlap:", len(p_ids & q_ids),
            "Text overlap:", len(p_text & q_text)
        )

# 5. Save reconciliation records

def save_csv(path, rows):
    with path.open(
        "w", encoding="utf-8-sig", newline=""
    ) as f:
        writer = csv.DictWriter(
            f, fieldnames=list(records[0])
        )
        writer.writeheader()
        writer.writerows(rows)

save_csv(
    OUT / "endpoint_reconciliation.csv",
    records
)

save_csv(
    OUT / "nonexact_endpoints.csv",
    unresolved
)

summary = {
    "experiment": "D-A07.2C.2D",
    "candidate_records": len(candidates),
    "candidate_endpoints": len(records),
    "endpoint_status": dict(counts),
    "nonexact_endpoints": len(unresolved),
    "original_files_modified": False,
    "automatic_reassignment": False,
    "semantic_leakage_validated": False
}

with (OUT / "summary.json").open(
    "w", encoding="utf-8"
) as f:
    json.dump(summary, f, indent=2)

print("\nFINAL SUMMARY")
print(json.dumps(summary, indent=2))

print("\nOUTPUT:", OUT)
print("AUDIT EXECUTION COMPLETED")
