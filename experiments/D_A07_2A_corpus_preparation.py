import json, hashlib, random, subprocess
from pathlib import Path
from collections import Counter, defaultdict
from urllib.parse import urlsplit
ROOT=Path(__file__).resolve().parents[1]
SRC=ROOT/'data/external/AVeriTeC'; OUT=ROOT/'results/D-A07-2A'; OUT.mkdir(parents=True,exist_ok=True)
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def dump(name,obj): (OUT/name).write_text(json.dumps(obj,ensure_ascii=False,indent=2),encoding='utf-8')
def norm(s): return ' '.join(s.casefold().split())
def load(split):
 p=SRC/'data'/f'{split}.json'; data=json.loads(p.read_text(encoding='utf-8-sig'))
 if not isinstance(data,list): raise ValueError(f'{split}: expected list')
 rows=[]
 for i,r in enumerate(data):
  if not isinstance(r,dict) or not isinstance(r.get('claim'),str) or not r['claim'].strip() or not isinstance(r.get('label'),str): raise ValueError(f'{split}:{i}: missing claim or label')
  ev=[]
  for q in r.get('questions') or []:
   for a in q.get('answers') or []:
    url=a.get('source_url') or ''; domain=urlsplit(url).hostname if isinstance(url,str) else None
    ev.append({'question':q.get('question'),'answer':a.get('answer'),'answer_type':a.get('answer_type'),'source_url':url,'cached_source_url':a.get('cached_source_url'),'domain':domain,'ancestry_status':'UNKNOWN'})
  rows.append({'id':f'{split}-{i:05d}','claim':r['claim'],'label':r['label'],'claim_date':r.get('claim_date'),'evidence':ev})
 return rows
train=load('train'); dev=load('dev'); rng=random.Random(20261229)
# Group exact normalized duplicate claims; exclude train groups overlapping held-out claims.
held={norm(r['claim']) for r in dev}; groups=defaultdict(list)
for r in train: groups[norm(r['claim'])].append(r)
excluded=[r for k,v in groups.items() if k in held for r in v]
keys=sorted(set(groups)-held); rng.shuffle(keys); n=round(.2*len(keys)); cal=[r for k in keys[:n] for r in groups[k]]; fit=[r for k in keys[n:] for r in groups[k]]
assert not ({norm(r['claim']) for r in fit}&{norm(r['claim']) for r in cal})
def stats(rows):
 e=[a for r in rows for a in r['evidence']]; urls=[a['source_url'] for a in e if a['source_url']]; return {'claims':len(rows),'labels':dict(Counter(r['label'] for r in rows)),'evidence_answers':len(e),'claims_without_evidence':sum(not r['evidence'] for r in rows),'answers_with_url':len(urls),'unique_exact_urls':len(set(urls)),'unique_domains':len({a['domain'] for a in e if a['domain']}),'claims_with_repeated_exact_url':sum(len(u)!=len(set(u)) for r in rows for u in [[a['source_url'] for a in r['evidence'] if a['source_url']]]),'verified_ancestry_edges':0}
parts={'development':fit,'calibration':cal,'heldout':dev}
for name,rows in parts.items():
 with (OUT/f'{name}.jsonl').open('w',encoding='utf-8') as f:
  for r in rows: f.write(json.dumps(r,ensure_ascii=False)+'\n')
manifest={'status':'PASS corpus preparation','commit':subprocess.check_output(['git','-C',str(SRC),'rev-parse','HEAD'],text=True).strip(),'seed':20261229,'source_hashes':{s:sha(SRC/'data'/f'{s}.json') for s in ('train','dev')},'source_counts':{'train':len(train),'dev':len(dev)},'excluded_train_overlap':len(excluded),'partitions':{k:stats(v) for k,v in parts.items()},'output_hashes':{k:sha(OUT/f'{k}.jsonl') for k in parts},'script_sha256':sha(Path(__file__)),'official_test_available':False,'ancestry_validated':False,'near_duplicate_audit':False,'gold_evidence_not_blind_retrieval':True}
dump('manifest.json',manifest); print(json.dumps(manifest,indent=2)); print('D-A07.2A: PASS corpus preparation')
