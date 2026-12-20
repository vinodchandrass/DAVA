"""Restore exact archived numerical outputs locally, without running experiments."""
import csv
import hashlib
from pathlib import Path
from zipfile import ZipFile

root = Path(__file__).resolve().parents[1]
expected = {r["path_under_results"]: r["sha256"] for r in csv.DictReader((root/"audit/archived_result_inventory.csv").open(encoding="utf-8"))}
count = 0
for archive in sorted((root/"archived_results").rglob("*.zip")):
    with ZipFile(archive) as z:
        for item in z.infolist():
            if not item.filename.startswith("results/"):
                raise ValueError(item.filename)
            key = item.filename.removeprefix("results/")
            target = (root/item.filename).resolve()
            if root/"results" not in target.parents or key not in expected:
                raise ValueError(item.filename)
            data = z.read(item)
            if hashlib.sha256(data).hexdigest() != expected[key]:
                raise ValueError(f"Corrupt archived bytes: {key}")
            if target.exists() and target.read_bytes() != data:
                raise ValueError(f"Refusing to replace modified output: {target}")
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(data)
            count += 1
print(f"Restored {count} exact archived numerical outputs; no experiment executed.")
