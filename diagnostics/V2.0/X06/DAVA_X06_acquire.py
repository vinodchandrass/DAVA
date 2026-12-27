import json, csv, time, urllib.request, urllib.parse, pathlib, xml.etree.ElementTree as ET, hashlib
OUT=pathlib.Path('DAVA_X06_pilot'); OUT.mkdir(exist_ok=True)
BASE='https://www.ebi.ac.uk/europepmc/webservices/rest/'
def get(path):
 for i in range(3):
  try:
   with urllib.request.urlopen(urllib.request.Request(BASE+path,headers={'User-Agent':'DAVA research pilot/1.0'}),timeout=45) as r: return r.read()
  except Exception:
   if i==2: raise
   time.sleep(2**i)
def xml(pid):
 p=OUT/(pid+'.xml')
 if not p.exists(): p.write_bytes(get(pid+'/fullTextXML')); time.sleep(.4)
 return ET.fromstring(p.read_bytes())
def txt(e): return ' '.join(''.join(e.itertext()).split())
rows=[]; errors=[]; seen=set()
for topic in ['diabetes','climate change','machine learning','water quality']:
 q=urllib.parse.urlencode({'query':f'OPEN_ACCESS:Y AND HAS_FT:Y AND TITLE_ABS:"{topic}" AND FIRST_PDATE:[2022-01-01 TO 2025-12-31]','format':'json','pageSize':40,'sort':'FIRST_PDATE_D desc'})
 try: hits=json.loads(get('search?'+q))['resultList']['result']
 except Exception as e: errors.append([topic,str(e)]); continue
 n=0
 for hit in hits:
  pid=hit.get('pmcid');
  if not pid or pid in seen: continue
  try:
   root=xml(pid); refs={r.get('id'):r for r in root.findall('.//ref')}
   for p in root.findall('.//body//p'):
    passage=txt(p)
    if not 80<=len(passage)<=1800: continue
    for x in p.findall('.//xref'):
     if x.get('ref-type')!='bibr': continue
     ids=x.get('rid','').split()
     if len(ids)!=1 or ids[0] not in refs: continue
     ref=refs[ids[0]]; pmid=next((txt(z) for z in ref.findall('.//pub-id') if z.get('pub-id-type')=='pmid'),None)
     if not pmid: continue
     lookup=json.loads(get('search?'+urllib.parse.urlencode({'query':'EXT_ID:'+pmid+' AND SRC:MED AND OPEN_ACCESS:Y','format':'json'})))['resultList']['result']; time.sleep(.4)
     if not lookup or not lookup[0].get('pmcid'): continue
     src=lookup[0]['pmcid']; sr=xml(src)
     if src==pid or not sr.findall('.//body//p'): continue
     rows.append(dict(id=f'NAB-{len(rows)+1:03}',domain=topic,report_pmcid=pid,source_pmcid=src,source_pmid=pmid,report_date=hit.get('firstPublicationDate',''),source_date=lookup[0].get('firstPublicationDate',''),citation_context=passage,reference=txt(ref),claim='',truth_label='',source_passage='',ancestry_label='UNREVIEWED',reviewer1='',reviewer2=''))
     seen.add(pid); n+=1; break
    if pid in seen: break
   if n>=10: break
  except Exception as e: errors.append([pid,str(e)])
fields=['id','domain','report_pmcid','source_pmcid','source_pmid','report_date','source_date','citation_context','reference','claim','truth_label','source_passage','ancestry_label','reviewer1','reviewer2']
with (OUT/'candidates.csv').open('w',newline='',encoding='utf-8-sig') as f:
 w=csv.DictWriter(f,fieldnames=fields); w.writeheader(); w.writerows(rows)
summary={'status':'CANDIDATES_ONLY','candidates':len(rows),'verified_edges':0,'errors':errors,'sha256':{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in OUT.glob('*.xml')}}
(OUT/'summary.json').write_text(json.dumps(summary,indent=2)); print(json.dumps({k:v for k,v in summary.items() if k!='sha256'},indent=2))
