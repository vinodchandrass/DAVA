"""D-A07.4A: controlled document copying over real AVeriTeC Q/A.
Not natural ancestry; no inference calls; no policy evaluation.
Place in DAVA/experiments. Run from any directory.
"""
import argparse, hashlib, json, random
from pathlib import Path
from collections import Counter

ROOT = Path(__file__).resolve().parents[1]
SEED = 20261219
SPLITS = ('development','calibration','heldout')
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def write(p, rows):
    with p.open('w', encoding='utf-8') as f:
        for row in rows: f.write(json.dumps(row, ensure_ascii=False)+'\n')
def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--per-split',type=int,default=100); a=ap.parse_args()
    if a.per_split<1: raise ValueError('positive sample size required')
    src=ROOT/'results/D-A07-2A'; out=ROOT/'results/D-A07-4A'
    if out.exists(): raise FileExistsError(f'{out} already exists; preserve it')
    manifest=json.loads((src/'manifest.json').read_text(encoding='utf-8-sig'))
    rng=random.Random(SEED); counts={}; files={}; allids=set(); prepared={}
    for split in SPLITS:
        p=src/f'{split}.jsonl'; assert sha(p)==manifest['output_hashes'][split]
        eligible=[]
        for line in p.read_text(encoding='utf-8-sig').splitlines():
            if not line.strip(): continue
            r=json.loads(line)
            if r['label'] not in ('Supported','Refuted'): continue
            ev=[(i,e) for i,e in enumerate(r['evidence']) if str(e.get('answer') or '').strip()]
            if len(ev)>=2: eligible.append((r,ev))
        if len(eligible)<a.per_split: raise ValueError(f'{split}: only {len(eligible)} eligible claims')
        obs=[]; truth=[]; counts[split]=Counter()
        for r,ev in rng.sample(eligible,a.per_split):
            assert r['id'] not in allids; allids.add(r['id'])
            roots=rng.sample(ev,2)
            # Same two original reports in all matched variants; extra reports are exact copies.
            # Distinct original records are not assumed naturally independent.
            for variant,parents in [('chain',[None,None,0,2]),('shared',[None,None,0,0]),('mixed',[None,None,0,1])]:
                eid=f'{split}:{r["id"]}:{variant}'; texts=[]; origin=[]
                for j,par in enumerate(parents):
                    if par is None:
                        i,e=roots[j]; texts.append('Question: '+str(e.get('question') or '')+'\nAnswer: '+str(e.get('answer') or '')); origin.append(i)
                    else: texts.append(texts[par]); origin.append(origin[par])
                ids=[f'S{k:03d}' for k in rng.sample(range(100,999),4)]
                reports=[dict(source_id=ids[j],text=texts[j]) for j in range(4)]; rng.shuffle(reports)
                labels=[dict(source_id=ids[j],parents=[] if par is None else [ids[par]],original_evidence_index=origin[j]) for j,par in enumerate(parents)]
                assert len(set(ids))==4 and all(texts[j]==texts[par] for j,par in enumerate(parents) if par is not None)
                obs.append(dict(id=eid,claim=r['claim'],reports=reports))
                truth.append(dict(id=eid,claim_id=r['id'],truth=int(r['label']=='Supported'),structure=variant,labels=labels,source_order=ids,original_roots_natural_independence='UNKNOWN'))
                counts[split][variant]+=1
        assert len(obs)==len(truth)==3*a.per_split
        prepared[split]=(obs,truth)
    out.mkdir(parents=True)
    for split,(obs,truth) in prepared.items():
        for suffix,rows in [('observations',obs),('ground_truth',truth)]:
            p=out/f'{split}_{suffix}.jsonl'; write(p,rows); files[p.name]=sha(p)
    result=dict(status='PASS construction',seed=SEED,counts=counts,unique_claims=len(allids),files=files,input_hashes=manifest['output_hashes'],script_sha256=sha(Path(__file__)),controlled_exact_copy=True,natural_ancestry_validated=False,root_independence_verified=False,semantic_leakage_resolved=False,policy_evaluation=False)
    (out/'manifest.json').write_text(json.dumps(result,indent=2),encoding='utf-8'); print(json.dumps(result,indent=2))
if __name__=='__main__': main()
