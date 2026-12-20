import argparse, hashlib, json, importlib.util, gzip
from pathlib import Path
from collections import Counter
import numpy as np

# Split-specific templates deliberately avoid exact template reuse.
TEMPLATES = {
 'development': {1:['The report supports the claim: {claim}.','The finding was consistent with {claim}.'],0:['The report contradicts the claim: {claim}.','The finding was inconsistent with {claim}.'],2:['The report did not establish whether {claim}.']},
 'calibration': {1:['Investigators found evidence in favor of the statement that {claim}.','The assessment corroborated the statement that {claim}.'],0:['Investigators found evidence against the statement that {claim}.','The assessment disputed the statement that {claim}.'],2:['The assessment left open the question of whether {claim}.']},
 'test': {1:['According to the findings, there is support for the proposition that {claim}.','The available findings favor the conclusion that {claim}.'],0:['According to the findings, there is evidence against the proposition that {claim}.','The available findings challenge the conclusion that {claim}.'],2:['The findings were insufficient to resolve whether {claim}.']}}
CLAIMS=['the sample passed the quality check','the device met the specified tolerance','the measurement exceeded the reference threshold','the material satisfied the acceptance criterion']
def digest(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
 ap=argparse.ArgumentParser(); ap.add_argument('--output',default='results/D-A06-3A'); ap.add_argument('--per-split',type=int,default=200); args=ap.parse_args()
 assert args.per_split>=24
 src=Path(__file__).with_name('D_A05_1_network_generator.py'); spec=importlib.util.spec_from_file_location('gen',src); gen=importlib.util.module_from_spec(spec); spec.loader.exec_module(gen); gen.validate()
 out=Path(args.output); out.mkdir(parents=True,exist_ok=True); rng=np.random.default_rng(20261225); counts=Counter(); seen=set(); files=[]
 for split in TEMPLATES:
  cells=[(n,t) for n in gen.SIZES for t in gen.TYPES]; order=np.tile(np.arange(len(cells)),int(np.ceil(args.per_split/len(cells))))[:args.per_split]; rng.shuffle(order)
  op=out/f'{split}_observations.jsonl.gz'; tp=out/f'{split}_ground_truth.jsonl.gz'; files.extend([op,tp])
  with gzip.open(op,'wt',encoding='utf8') as fo,gzip.open(tp,'wt',encoding='utf8') as ft:
   for idx,c in enumerate(order):
    n,typ=cells[c]; pa=gen.graph(n,typ,rng); r=rng.uniform(.55,.95,n).tolist(); inn=[float(rng.uniform(.05,.8)) if a else 1. for a in pa]; w=[rng.dirichlet(np.ones(len(a))).tolist() if a else [] for a in pa]; y=int(rng.integers(2)); x=[]
    for i in range(n): x.append(int(rng.random()<gen.probability(y,x,pa,r,inn,w,i)))
    fingerprint=hashlib.sha256(json.dumps([pa,r,inn,w]).encode()).hexdigest(); assert fingerprint not in seen; seen.add(fingerprint)
    eid=hashlib.sha256(f'20261225:{split}:{idx}'.encode()).hexdigest()[:20]; ids=[f'S{i+1:03d}' for i in range(n)]; claim=CLAIMS[int(rng.integers(len(CLAIMS)))]; reports=[]; labels=[]
    for i in range(n):
     stance=2 if rng.random()<.15 else x[i]; template=int(rng.integers(len(TEMPLATES[split][stance]))); text=TEMPLATES[split][stance][template].format(claim=claim)
     disclosed=[ids[j] for j in pa[i] if rng.random()<.5]; rng.shuffle(disclosed)
     if disclosed: text+=' This report draws on '+', '.join(disclosed)+'.'
     reports.append(dict(source_id=ids[i],text=text,source_reliability=r[i])); labels.append(dict(source_id=ids[i],latent_report=x[i],expressed_stance=['CONTRADICT','SUPPORT','UNCLEAR'][stance],parents=[ids[j] for j in pa[i]],explicit_parents=disclosed)); counts[f'{split}_reports']+=1; counts[f'{split}_unclear']+=int(stance==2); counts[f'{split}_edges']+=len(pa[i]); counts[f'{split}_explicit_edges']+=len(disclosed)
    rng.shuffle(reports); assert {a['source_id'] for a in reports}=={a['source_id'] for a in labels}; assert all(set(a['explicit_parents'])<=set(a['parents']) for a in labels)
    fo.write(json.dumps(dict(id=eid,claim=claim,reports=reports))+'\n'); ft.write(json.dumps(dict(id=eid,truth=y,structure=typ,labels=labels,innovation=inn,weights=w,source_order=ids,fingerprint=fingerprint))+'\n'); counts[split]+=1
  print(split,counts[split], 'networks',counts[f'{split}_reports'],'reports',flush=True)
 assert len(seen)==3*args.per_split
 manifest=dict(status='PASS',seed=20261225,counts=dict(counts),unique_networks=len(seen),synthetic=True,template_disjoint=True,topology_family_disjoint=False,semantic_paraphrases_human_validated=False,real_world=False,source_generator_sha256=digest(src),script_sha256=digest(Path(__file__)),files={p.name:digest(p) for p in files}); (out/'manifest.json').write_text(json.dumps(manifest,indent=2)); print(json.dumps(manifest,indent=2)); print('D-A06.3A: PASS')
if __name__=='__main__': main()
