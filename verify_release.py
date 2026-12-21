"""Check the distributed artifact without empirical model or policy execution."""
import argparse
import hashlib
import json
import subprocess
import sys
from fractions import Fraction
from pathlib import Path

ROOT = Path(__file__).resolve().parent

def verify(witness=False):
    manifest = json.loads((ROOT / "manifest.json").read_text(encoding="utf-8"))
    files = manifest["files"]
    for name, expected in files.items():
        path = (ROOT / name).resolve()
        if ROOT not in path.parents or not path.is_file():
            raise ValueError(f"Missing or invalid path: {name}")
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if digest != expected:
            raise ValueError(f"SHA-256 mismatch: {name}")
    saved = json.loads((ROOT / "proof/DAVA_M03_exact_results.json").read_text(encoding="utf-8"))
    forced = saved["forced_first_h3"]
    margin = min(Fraction(forced["F"]), Fraction(forced["E"]), Fraction(2, 5)) - Fraction(forced["S"])
    if margin != Fraction(8833, 445000) or margin / 3 != Fraction(8833, 1335000):
        raise ValueError("Archived positive-cost bound mismatch")
    result = {
        "status": "PASS",
        "artifact_version": manifest["artifact_version"],
        "files_verified": len(files),
        "strict_sufficient_positive_cost_bound": str(margin / 3),
        "exact_witness_rechecked": False,
        "exact_extension_rechecked": False,
        "empirical_experiments_rerun": False,
    }
    if witness:
        stdout = subprocess.check_output(
            [sys.executable, str(ROOT / "proof/DAVA_M03_exact_verification.py")],
            text=True, cwd=ROOT,
        )
        if json.loads(stdout) != saved:
            raise ValueError("Exact witness differs from archived result")
        result["exact_witness_rechecked"] = True
        subprocess.check_output([sys.executable, str(ROOT / "diagnostics/V1.3/review_diagnostics.py"), "--check-exact"], text=True, cwd=ROOT)
        result["exact_extension_rechecked"] = True
    exact = json.loads((ROOT / "diagnostics/V1.3/exact_extension.json").read_text(encoding="utf-8"))
    aggregate = json.loads((ROOT / "diagnostics/V1.3/review_diagnostics.json").read_text(encoding="utf-8"))
    if len(exact["local_grid"]) != 20 or any(aggregate.get(key) != value for key, value in exact.items()):
        raise ValueError("V1.3 diagnostic output mismatch")
    result["local_sensitivity_points"] = len(exact["local_grid"])
    return result

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--witness", action="store_true", help="Also run the original exact arithmetic checker")
    args = parser.parse_args()
    print(json.dumps(verify(args.witness), indent=2))
