import csv,io,zipfile,re,sys,collections,json
from lxml import etree as E
from pathlib import Path
base=Path(__file__).parent
z=zipfile.ZipFile(base/'DAVA_X06_pilot.zip'); files={n.replace('\\','/').split('/')[-1]:n for n in z.namelist()}
rows=list(csv.DictReader(io.StringIO(z.read(files['candidates.csv']).decode('utf-8-sig'))))
def txt(e):return ' '.join(''.join(e.itertext()).split())
def tokens(s):return set(re.findall(r'[a-z]{4,}|\d+(?:\.\d+)?',s.lower()))-set('that this with from have were been their which these those study studies also such more than into using between results'.split())
out=[]
for r in rows:
 a=E.fromstring(z.read(files[r['report_pmcid']+'.xml'])); b=E.fromstring(z.read(files[r['source_pmcid']+'.xml']))
 refs=[x for x in a.xpath('//ref') if any(txt(y)==r['source_pmid'] or txt(y)==r['source_pmcid'] for y in x.xpath('.//pub-id'))]; ids={x.get('id') for x in refs}; ids.discard(None)
 ps=[p for p in a.xpath('//body//p') if any(ids.intersection((x.get('rid') or '').split()) for x in p.xpath('.//xref[@ref-type="bibr"]'))]
 passages=[txt(p) for p in b.xpath('//abstract//p|//body//p') if len(txt(p))>40]
 context=r['citation_context']; q=tokens(context)
 ranked=sorted(passages,key=lambda p:len(q&tokens(p))/max(1,len(q|tokens(p))),reverse=True)
 r.update(source_title=txt(b.xpath('//article-meta/title-group/article-title')[0]),matched_reference_ids=';'.join(sorted(ids)),linked_paragraph_count=len(ps),linked_report_passages='\n\n'.join(txt(p) for p in ps[:5]),source_candidate_1=ranked[0] if ranked else '',source_candidate_2=ranked[1] if len(ranked)>1 else '',screening_status='REVIEW_REQUIRED' if ps and ranked else 'LINK_OR_PASSAGE_UNRESOLVED',screening_method='XML citation link + lexical retrieval; not semantic validation')
 out.append(r)
p=base/'DAVA_X06_review_queue.csv'
with p.open('w',encoding='utf-8-sig',newline='') as f:w=csv.DictWriter(f,fieldnames=list(out[0]));w.writeheader();w.writerows(out)
s={'candidates':len(out),'status_counts':dict(collections.Counter(r['screening_status'] for r in out)),'verified_ancestry_edges':0,'truth_labels_assigned':0,'independent_reviews':0}; (base/'DAVA_X06_screen_summary.json').write_text(json.dumps(s,indent=2));print(s)
