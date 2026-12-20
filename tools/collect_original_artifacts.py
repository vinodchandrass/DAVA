"""Collect original DAVA experiment artefacts without executing any experiment.

The resulting ZIP is PRIVATE. It may contain source evidence, reviewer material,
and cached model responses. Do not upload it to a public repository.
"""
import argparse
import datetime as dt
import hashlib
import importlib.metadata
import json
import platform
import re
import subprocess
import sys
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED

def command(args):
    try:
        out = subprocess.run(args, capture_output=True, text=True, timeout=30, check=True)
        return out.stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return None

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(r"D:\DAVA"))
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()
    root = args.root.resolve()
    if not (root / "results").is_dir():
        raise SystemExit(f"Not a DAVA project: {root}")
    output = (args.output or root.parent / "DAVA_Original_Artifacts_PRIVATE.zip").resolve()
    if output.exists() or root in output.parents:
        raise SystemExit("Use a new output ZIP outside the DAVA project.")
    paths = set()
    for base in (root, root / "experiments"):
        if base.is_dir():
            for p in base.glob("*.py"):
                if re.match(r"D_[ACP]\d", p.name, re.I):
                    paths.add(p)
    for folder in sorted((root / "results").iterdir()):
        if folder.is_dir() and re.match(r"D-[ACP]\d", folder.name, re.I):
            for p in folder.rglob("*"):
                if p.is_file() and not any(part.startswith(".") or part == "__pycache__" for part in p.relative_to(root).parts):
                    # Never collect environment/credential files, even inside a results folder.
                    if p.suffix.lower() not in {".pem", ".key", ".pfx", ".p12", ".env"} and not re.search(r"(credential|secret|token|password)", p.name, re.I):
                        paths.add(p)
    dataset = root / "data" / "external" / "AVeriTeC"
    for name in ("train.json", "dev.json"):
        p = dataset / "data" / name
        if p.is_file():
            paths.add(p)
    for base in (root, root / "experiments"):
        for name in ("requirements.txt", "requirements.lock", "environment.yml", "environment.yaml", "conda-lock.yml", "pyproject.toml", "Pipfile.lock"):
            p = base / name
            if p.is_file():
                paths.add(p)
    # Capture current runtime only; it is not presumed to match the historical runtime.
    packages = sorted({(d.metadata.get("Name", ""), d.version) for d in importlib.metadata.distributions()})
    environment = {
        "capture_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "purpose": "current environment snapshot; historical equivalence not established",
        "python": platform.python_version(),
        "platform": platform.platform(),
        "packages": [{"name": n, "version": v} for n, v in packages],
        "ollama_version": command(["ollama", "--version"]),
        "ollama_list": command(["ollama", "list"]),
        "averitec_git_revision": command(["git", "-C", str(dataset), "rev-parse", "HEAD"]) if dataset.is_dir() else None
    }
    records = []
    with ZipFile(output, "x", ZIP_DEFLATED, compresslevel=6, allowZip64=True) as archive:
        for p in sorted(paths):
            if p.is_symlink() or not p.is_file() or root not in p.resolve().parents or p.resolve() != p.absolute():
                continue
            relative = p.relative_to(root).as_posix()
            h = hashlib.sha256()
            with p.open("rb") as source, archive.open(relative, "w", force_zip64=True) as target:
                for chunk in iter(lambda: source.read(1024 * 1024), b""):
                    h.update(chunk)
                    target.write(chunk)
            records.append({"path": relative, "bytes": p.stat().st_size, "sha256": h.hexdigest()})
        archive.writestr("_recovery/environment_current.json", json.dumps(environment, indent=2))
        archive.writestr("_recovery/manifest.json", json.dumps({
            "status": "PRIVATE_RECOVERY_ONLY",
            "files": records,
            "note": "Original file bytes copied; no experiment was executed. Do not publish the archive."
        }, indent=2))
    with ZipFile(output) as archive:
        bad = archive.testzip()
        if bad is not None:
            raise SystemExit(f"ZIP verification failed: {bad}")
    print(f"Private archive: {output}")
    print(f"Files: {len(records)} | Size: {output.stat().st_size:,} bytes")
    print("CRC verification passed. No original files changed. No experiments rerun.")

if __name__ == "__main__":
    main()
