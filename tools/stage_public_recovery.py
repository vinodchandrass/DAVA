"""Stage only explicitly approved controlled/synthetic artefacts and optionally push.
Uses the recovered PRIVATE archive as a read-only source; never copies the archive,
third-party claims, external stance caches or reviewer materials to GitHub.
"""
from __future__ import annotations
import argparse, hashlib, importlib.metadata, json, os, platform, subprocess, sys, zipfile
from pathlib import Path
REPO="https://github.com/vinodchandrass/DAVA.git"
ALLOWED_PREFIXES=("results/D-P","results/D-C","results/D-A01-","results/D-A02-","results/D-A03-","results/D-A04/","results/D-A05-","results/D-A06-")
def sha(b):return hashlib.sha256(b).hexdigest()
def git(root,*args,capture=False):
    return subprocess.check_output(["git","-C",str(root),*args],text=True).strip() if capture else subprocess.run(["git","-C",str(root),*args],check=True)
def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--archive",type=Path,required=True)
    ap.add_argument("--checkout",type=Path,default=Path(r"D:\DAVA_Public_Reproducibility"))
    ap.add_argument("--publish",action="store_true",help="Commit and push to author repository (never force).")
    args=ap.parse_args(); root=args.checkout.resolve();source=args.archive.resolve()
    if root==source.parent or root in source.parents:raise SystemExit("Checkout must be separate from the private ZIP and original project.")
    if not root.exists():
        subprocess.run(["git","clone","-c","core.autocrlf=false","--branch","main","--single-branch",REPO,str(root)],check=True)
    else:
        if git(root,"remote","get-url","origin",capture=True).rstrip("/") not in (REPO,REPO.removesuffix(".git")):
            raise SystemExit("Existing checkout is not the approved DAVA repository.")
        if git(root,"status","--porcelain",capture=True):raise SystemExit("Checkout contains uncommitted changes; use a separate new checkout.")
    if git(root,"branch","--show-current",capture=True)!="main":raise SystemExit("Checkout must be on main.")
    allow=json.loads((root/"audit/public_recovery_allowlist.json").read_text(encoding="utf8"))
    if sha(source.read_bytes())!=allow["archive_sha256"]:raise SystemExit("Private archive hash differs from the verified original.")
    paths=[]
    with zipfile.ZipFile(source) as z:
        for row in allow["files"]:
            n=row["path"]
            if not n.startswith(ALLOWED_PREFIXES) or any(t in n.lower() for t in ("reviewer","/cache/","/checkpoints/")) or ".." in Path(n).parts:
                raise SystemExit("Disallowed path in public staging list.")
            b=z.read(n);target=(root/n).resolve()
            if root not in target.parents or sha(b)!=row["sha256"] or len(b)!=row["bytes"]:raise SystemExit("Source verification failed: "+n)
            if target.exists() and target.read_bytes()!=b:raise SystemExit("Refusing to overwrite changed content: "+n)
            target.parent.mkdir(parents=True,exist_ok=True)
            target.write_bytes(b);paths.append(n)
    # Capture only relevant contemporary dependency versions; never export credentials or paths.
    dependency_names=("numpy","pandas","scipy","scikit-learn","joblib","matplotlib","Pillow","threadpoolctl","python-dateutil","pytz","tzdata","contourpy","cycler","fonttools","kiwisolver","packaging","pyparsing","six")
    versions={}
    for name in dependency_names:
        try: versions[name]=importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError: versions[name]=None
    model_root=Path(os.environ.get("OLLAMA_MODELS",str(Path.home()/".ollama"/"models")))
    model_refs=[("qwen3","4b","359d7dd4bcdab3d86b87d73ac27966f4dbb9f5efdfcc75d34a8764a09474fae7"),("llama3.2","3b","a80c4f17acd55265feec403c7aef86be0c25983ab279d83f3bcd3abbcb5b8b72")]
    model_evidence={}
    for model,tag,expected in model_refs:
        p=model_root/"manifests"/"registry.ollama.ai"/"library"/model/tag
        observed=sha(p.read_bytes()) if p.is_file() else None
        model_evidence[model+":"+tag]={"historical_digest":expected,"current_manifest_sha256":observed,"manifest_match":observed==expected,"model_blobs_verified":False}
    runtime_path="audit/current_dava_runtime.json"
    runtime={"status":"CURRENT_ENVIRONMENT_NOT_HISTORICAL_LOCK","expected_conda_environment_active":os.environ.get("CONDA_DEFAULT_ENV")=="dava","python":platform.python_version(),"platform":platform.system(),"dependencies":versions,"ollama_model_manifest_evidence":model_evidence}
    (root/runtime_path).write_text(json.dumps(runtime,indent=2)+"\n",encoding="utf8")
    mf=root/"manifest.json";m=json.loads(mf.read_text(encoding="utf8"))
    m["files"][runtime_path]=sha((root/runtime_path).read_bytes())
    m["status"]="expanded_controlled_recovery_public_deposit"
    m["artifact_version"]="1.3.0"
    m["recovered_controlled_result_files"]=len(paths)
    m["full_empirical_reproduction_verified"]=False
    m["public_controlled_payload_present"]=True
    for n in paths:m["files"][n]=sha((root/n).read_bytes())
    for name in ["README.md","CITATION.cff","DATA_LICENSE.md"]:
        p=root/name;t=p.read_text(encoding="utf8")
        t=t.replace("1.2.0","1.3.0").replace("recovered controlled payload pending publication","recovered controlled payload included")
        p.write_text(t,encoding="utf8")
        m["files"][name]=sha(p.read_bytes())
    mf.write_text(json.dumps(m,indent=2)+"\n",encoding="utf8")
    # Only stage precisely enumerated safe data + metadata. Some historical data extensions are ignored by default.
    allowed_changes=set(paths)|{runtime_path,"manifest.json","README.md","CITATION.cff","DATA_LICENSE.md"}
    subprocess.run([sys.executable,str(root/"verify_release.py"),"--witness"],cwd=root,check=True)
    git(root,"add","-f","--",*sorted(allowed_changes))
    staged=set(git(root,"diff","--cached","--name-only",capture=True).splitlines())
    if not staged<=allowed_changes:raise SystemExit("Unexpected staged paths; refusing commit.")
    print(f"PUBLIC PAYLOAD: {len(paths)} allowlisted files, {sum(r['bytes'] for r in allow['files']):,} bytes; no restricted files copied.")
    if not args.publish:
        print("Staged for local inspection only; no upload performed.")
        return
    if staged:
        git(root,"commit","-m","Deposit recovered controlled experimental data and frozen artefacts")
    try:
        git(root,"push","origin","main")
    except subprocess.CalledProcessError:
        print(f"Local commit retained. Resolve GitHub authentication or branch conflict, then push from {root}. No force push attempted.")
        raise
    sha_local=git(root,"rev-parse","HEAD",capture=True)
    sha_remote=git(root,"ls-remote","origin","refs/heads/main",capture=True).split()[0]
    if sha_local!=sha_remote:raise SystemExit("Remote HEAD differs from local commit; inspect before retrying.")
    print("PUBLIC RECOVERY PUSH VERIFIED:",sha_local)
    print("No historical experiment was rerun.")
if __name__=="__main__":main()
