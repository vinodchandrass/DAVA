import csv
import json
import hashlib
from pathlib import Path
from collections import Counter, defaultdict

ROOT = Path(r"D:\DAVA")
SOURCE = ROOT / "results" / "D-A07-2B"
OUT = ROOT / "results" / "D-A07-2C-2C"

OUT.mkdir(parents=True, exist_ok=True)

PARTITIONS = [
    "calibration",
    "development",
    "heldout"
]

def read_csv(path):
    with path.open(
        encoding="utf-8-sig", newline=""
    ) as f:
        return list(csv.DictReader(f))

def write_csv(path, rows, fields):
    with path.open(
        "w", encoding="utf-8-sig", newline=""
    ) as f:
        writer = csv.DictWriter(
            f, fieldnames=fields
        )
        writer.writeheader()
        writer.writerows(rows)

def sha256(path):
    return hashlib.sha256(
        path.read_bytes()
    ).hexdigest()

def normalize(text):
    return " ".join(
        str(text).casefold().split()
    )

def canonical_id(value):
    return str(value).strip()

print("=" * 70)
print("DAVA D-A07.2C.2C")
print("CROSS-PARTITION LEAKAGE CANDIDATE AUDIT")
print("=" * 70)

# ------------------------------------------------
# 1. Load original artifacts
# ------------------------------------------------

pair_file = SOURCE / "evidence_pairs.csv"
duplicate_file = SOURCE / "near_duplicate_candidates.csv"

pairs = read_csv(pair_file)
duplicates = read_csv(duplicate_file)

samples = {
    p: read_csv(
        SOURCE / f"{p}_reviewer_A.csv"
    )
    for p in PARTITIONS
}

# ------------------------------------------------
# 2. Build corpus and sample claim indices
# ------------------------------------------------

corpus_index = defaultdict(list)
sample_index = defaultdict(list)
sample_text_index = defaultdict(set)

for row in pairs:
    key = (
        row["partition"],
        canonical_id(row["claim_id"])
    )
    corpus_index[key].append(row)

for partition, rows in samples.items():
    for row in rows:
        key = (
            partition,
            canonical_id(row["claim_id"])
        )
        sample_index[key].append(
            row["pair_id"]
        )

        text_key = (
            partition,
            normalize(row["claim"])
        )

        sample_text_index[text_key].add(
            row["pair_id"]
        )

# ------------------------------------------------
# 3. Examine near-duplicate candidates
# ------------------------------------------------

audit_rows = []

for row in duplicates:

    pa = row["partition_a"]
    pb = row["partition_b"]

    ka = (
        pa,
        canonical_id(row["id_a"])
    )

    kb = (
        pb,
        canonical_id(row["id_b"])
    )

    score = float(row["similarity"])

    sample_a = set(
        sample_index.get(ka, [])
    )

    sample_b = set(
        sample_index.get(kb, [])
    )

    sample_a.update(
        sample_text_index.get(
            (pa, normalize(row["claim_a"])),
            set()
        )
    )

    sample_b.update(
        sample_text_index.get(
            (pb, normalize(row["claim_b"])),
            set()
        )
    )

    heldout_involved = (
        "heldout" in {pa, pb}
    )

    heldout_sample_affected = (
        (pa == "heldout" and bool(sample_a))
        or
        (pb == "heldout" and bool(sample_b))
    )

    if score >= 0.99:
        priority = "VERY_HIGH"
    elif score >= 0.95:
        priority = "HIGH"
    elif score >= 0.90:
        priority = "MEDIUM"
    else:
        priority = "STANDARD"

    audit_rows.append({
        **row,
        "priority": priority,
        "corpus_id_a_found": ka in corpus_index,
        "corpus_id_b_found": kb in corpus_index,
        "sample_a_affected": bool(sample_a),
        "sample_b_affected": bool(sample_b),
        "sample_pair_ids_a": ";".join(
            sorted(sample_a)
        ),
        "sample_pair_ids_b": ";".join(
            sorted(sample_b)
        ),
        "heldout_involved": heldout_involved,
        "heldout_sample_affected":
            heldout_sample_affected,
        "semantic_equivalence": "UNREVIEWED",
        "leakage_decision": "UNREVIEWED",
        "review_notes": ""
    })

audit_rows.sort(
    key=lambda r: (
        not r["heldout_sample_affected"],
        not r["heldout_involved"],
        -float(r["similarity"])
    )
)

fields = list(audit_rows[0].keys())

# ------------------------------------------------
# 4. Generate focused audit files
# ------------------------------------------------

heldout_rows = [
    r for r in audit_rows
    if r["heldout_involved"]
]

affected_rows = [
    r for r in audit_rows
    if r["heldout_sample_affected"]
]

high_similarity = [
    r for r in audit_rows
    if float(r["similarity"]) >= 0.95
]

write_csv(
    OUT / "all_leakage_candidates.csv",
    audit_rows,
    fields
)

write_csv(
    OUT / "heldout_leakage_candidates.csv",
    heldout_rows,
    fields
)

write_csv(
    OUT / "heldout_sample_affected.csv",
    affected_rows,
    fields
)

write_csv(
    OUT / "high_similarity_candidates.csv",
    high_similarity,
    fields
)

# ------------------------------------------------
# 5. Count affected sampled evidence pairs
# ------------------------------------------------

affected_pairs = defaultdict(set)

for row in audit_rows:
    for side in ["a", "b"]:

        partition = row[f"partition_{side}"]

        pair_ids = row[
            f"sample_pair_ids_{side}"
        ].split(";")

        affected_pairs[partition].update(
            x for x in pair_ids if x
        )

unmatched = sum(
    not r["corpus_id_a_found"]
    or not r["corpus_id_b_found"]
    for r in audit_rows
)

summary = {
    "experiment": "D-A07.2C.2C",
    "status": "CANDIDATE_AUDIT_COMPLETE",
    "candidate_count": len(audit_rows),
    "heldout_candidates": len(heldout_rows),
    "heldout_sample_candidate_count":
        len(affected_rows),
    "high_similarity_candidates":
        len(high_similarity),
    "unmatched_candidate_records": unmatched,
    "priority_distribution": dict(
        Counter(
            r["priority"] for r in audit_rows
        )
    ),
    "affected_sample_pairs": {
        p: len(affected_pairs[p])
        for p in PARTITIONS
    },
    "semantic_leakage_validated": False,
    "original_files_modified": False,
    "input_sha256": {
        pair_file.name: sha256(pair_file),
        duplicate_file.name:
            sha256(duplicate_file),
        **{
            f"{p}_reviewer_A.csv": sha256(
                SOURCE / f"{p}_reviewer_A.csv"
            )
            for p in PARTITIONS
        }
    }
}

with (OUT / "summary.json").open(
    "w", encoding="utf-8"
) as f:
    json.dump(summary, f, indent=2)

print(json.dumps(summary, indent=2))

# ------------------------------------------------
# 6. Display held-out sample candidates
# ------------------------------------------------

print("\n" + "=" * 70)
print("HELD-OUT SAMPLE CANDIDATES")
print("=" * 70)

for i, row in enumerate(
    affected_rows, start=1
):
    print(
        f"\nCandidate {i}: "
        f"similarity={float(row['similarity']):.6f}"
    )
    print(
        row["partition_a"],
        "vs",
        row["partition_b"]
    )
    print("Claim A:", row["claim_a"])
    print("Claim B:", row["claim_b"])
    print(
        "Sample IDs A:",
        row["sample_pair_ids_a"]
    )
    print(
        "Sample IDs B:",
        row["sample_pair_ids_b"]
    )

print("\nOUTPUT DIRECTORY:", OUT)
print("Original candidate files preserved.")
print("No automatic leakage exclusions applied.")
print("AUDIT COMPLETED")
