import csv, json, hashlib, random, re
from pathlib import Path
from itertools import combinations
from collections import Counter
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.neighbors import NearestNeighbors
ROOT=Path(__file__).resolve().parents[1]
SRC=ROOT/'results/D-A07-2A'; OUT=ROOT/'results/D-A07-2B'
SEED=20261230
PARTS=('development','calibration','heldout')
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def text(x): return x if isinstance(x,str) else ''
def tokens(x): return set(re.findall(r'\w+',text(x).casefold()))
def jacc(a,b): return len(a&b)/len(a|b) if a|b else 0.0
def write(name,rows,fields):
 with (OUT/name).open('w',encoding='utf-8-sig',newline='') as f:
  w=csv.DictWriter(f,fieldnames=fields); w.writeheader(); w.writerows(rows)
def main():
 OUT.mkdir(parents=True,exist_ok=True)
 m=json.loads((SRC/'manifest.json').read_text(encoding='utf-8'))
 parts={}
 for p in PARTS:
  path=SRC/f'{p}.jsonl'
  if sha(path)!=m['output_hashes'][p]: raise ValueError(f'Hash mismatch: {p}')
  parts[p]=[json.loads(x) for x in path.read_text(encoding='utf-8').splitlines() if x.strip()]
  assert len(parts[p])==m['partitions'][p]['claims']
 rng=random.Random(SEED); summary={}; allrows=[]
 for p,claims in parts.items():
  rows=[]
  for r in claims:
   for (i,a),(j,b) in combinations(enumerate(r['evidence']),2):
    u,v=text(a.get('source_url')),text(b.get('source_url'))
    d,e=text(a.get('domain')),text(b.get('domain'))
    same=bool(u and u==v); domain=bool(d and d==e)
    sim=jacc(tokens(a.get('answer')),tokens(b.get('answer')))
    stratum='same_url' if same else 'missing_url' if not u or not v else 'same_domain' if domain else 'cross_domain_high_overlap' if sim>=.3 else 'cross_domain_other'
    rows.append(dict(pair_id=f"{r['id']}:{i}:{j}",partition=p,claim_id=r['id'],claim=r['claim'],question_a=text(a.get('question')),answer_a=text(a.get('answer')),url_a=u,archive_a=text(a.get('cached_source_url')),question_b=text(b.get('question')),answer_b=text(b.get('answer')),url_b=v,archive_b=text(b.get('cached_source_url')),same_url=int(same),same_domain=int(domain),lexical_jaccard=sim,stratum=stratum,document_relation='SAME_URL_REFERENCE' if same else 'UNKNOWN',ancestry_label='UNKNOWN'))
  allrows.extend(rows); counts=Counter(r['stratum'] for r in rows)
  sample=[]
  for s in sorted(counts):
   group=[r for r in rows if r['stratum']==s]; n=min(20,len(group))
   for r in rng.sample(group,n):
    # Blind reviewers to heuristic scores, strata and veracity labels.
    z={k:v for k,v in r.items() if k in BLIND}; z.update(relation='',direction='',supporting_url='',supporting_quote='',reviewer_notes=''); sample.append(z)
  rng.shuffle(sample)
  for reviewer in ('A','B'):
   path=OUT/f'{p}_reviewer_{reviewer}.csv'
   if not path.exists(): write(path,sample,BLIND+REVIEW)
  summary[p]={'pairs':len(rows),'strata':dict(counts),'annotation_sample':len(sample),'verified_ancestry_edges':0}
 write('evidence_pairs.csv',allrows,FIELDS)
 # Fit text representation on development only; report candidate leakage, never auto-delete.
 vec=TfidfVectorizer(analyzer='char_wb',ngram_range=(3,5),min_df=1,sublinear_tf=True)
 X=vec.fit_transform([r['claim'] for r in parts['development']]); near=[]
 for p,q in [('development','calibration'),('development','heldout'),('calibration','heldout')]:
  A=vec.transform([r['claim'] for r in parts[p]]); B=vec.transform([r['claim'] for r in parts[q]])
  nn=NearestNeighbors(metric='cosine',algorithm='brute').fit(A)
  ds,ids=nn.radius_neighbors(B,radius=.15,return_distance=True)
  for j,(dist,ix) in enumerate(zip(ds,ids)):
   for d,i in zip(dist,ix): near.append(dict(partition_a=p,id_a=parts[p][i]['id'],claim_a=parts[p][i]['claim'],partition_b=q,id_b=parts[q][j]['id'],claim_b=parts[q][j]['claim'],similarity=float(1-d)))
 write('near_duplicate_candidates.csv',near,['partition_a','id_a','claim_a','partition_b','id_b','claim_b','similarity'])
 result={'status':'PASS candidate preparation','seed':SEED,'input_hashes_verified':True,'partitions':summary,'near_duplicate_candidates':len(near),'near_duplicate_threshold':.85,'ancestry_validated':False,'semantic_model_used':False,'annotation_sampling':'up to 20 pairs per stratum per partition; not prevalence representative','script_sha256':sha(Path(__file__))}
 (OUT/'summary.json').write_text(json.dumps(result,indent=2),encoding='utf-8'); print(json.dumps(result,indent=2)); print('D-A07.2B: PASS candidate preparation')
BLIND=['pair_id','partition','claim_id','claim','question_a','answer_a','url_a','archive_a','question_b','answer_b','url_b','archive_b']
REVIEW=['relation','direction','supporting_url','supporting_quote','reviewer_notes']
FIELDS=BLIND+['same_url','same_domain','lexical_jaccard','stratum','document_relation','ancestry_label']
if __name__=='__main__': main()
