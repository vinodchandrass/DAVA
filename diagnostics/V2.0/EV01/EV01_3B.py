from pathlib import Path
import zipfile, json, re, collections, hashlib
import ijson
ROOT=Path(r'D:\DAVA\EV')
RAW=ROOT/'Data'/'Raw'
OUT=ROOT/'EV01_3B_outputs'; OUT.mkdir(exist_ok=True)
archive=RAW/'EurekAlert_dataset_2025.zip'
member='EurekAlert_dataset_2025.json'
fields=collections.Counter(); nonempty=collections.Counter(); doi_fields=collections.Counter(); url_fields=collections.Counter(); samples=[]; n=0
DOI=re.compile(r'10\.\d{4,9}/[^\s<>"\]]+',re.I)
def walk(v,p=''):
    if isinstance(v,dict):
        for k,x in v.items(): yield from walk(x,f'{p}.{k}' if p else k)
    elif isinstance(v,list):
        for x in v: yield from walk(x,p+'[]')
    else: yield p,v
with zipfile.ZipFile(archive) as z:
    with z.open(member) as f:
        first=f.read(4096).lstrip(b'\xef\xbb\xbf \r\n\t')[:1]
    if first==b'[':
        mode='array'; prefix='item'
    elif first==b'{':
        # Object stream (JSON Lines or consecutive objects). Inspect a bounded preview.
        with z.open(member) as f:
            preview=f.read(65536).decode('utf-8-sig',errors='replace')
        (OUT/'root_preview.txt').write_text(preview[:12000],encoding='utf-8')
        try:
            first_record=json.loads(preview.splitlines()[0])
        except (ValueError,IndexError):
            raise SystemExit('Object-root format requires inspection. Upload root_preview.txt; no counts claimed.')
        if not isinstance(first_record,dict): raise SystemExit('Unexpected record type')
        mode='objects'; prefix=''
    else: raise SystemExit('Unrecognised JSON format')
    with z.open(member) as f:
        for rec in ijson.items(f,prefix,multiple_values=(mode=='objects')):
            if not isinstance(rec,dict): raise ValueError('Non-object record')
            n+=1; seen=set(); ne=set(); ds=set(); us=set()
            for p,v in walk(rec):
                seen.add(p)
                if v is not None and v!='': ne.add(p)
                if isinstance(v,str):
                    if DOI.search(v): ds.add(p)
                    if 'http://' in v or 'https://' in v: us.add(p)
            fields.update(seen); nonempty.update(ne); doi_fields.update(ds); url_fields.update(us)
            if n<=5: samples.append(rec)
            if n%100000==0: print('Records:',n,flush=True)
report={'status':'PASS_EV01_3B' if n else 'FAIL_EV01_3B','mode':mode,'records':n,'field_presence':dict(fields),'nonempty_fields':dict(nonempty),'doi_pattern_fields':dict(doi_fields),'url_pattern_fields':dict(url_fields),'note':'Counts are per record per field; DOI matches are candidates, not verified links or ancestry.'}
(OUT/'schema_audit.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
(OUT/'sample_records.json').write_text(json.dumps(samples,indent=2,default=str,ensure_ascii=False),encoding='utf-8')
with zipfile.ZipFile(RAW/'doi-10.34894-ezo4je.zip') as z:
    (OUT/'README.txt').write_bytes(z.read('dataverse_files/README.txt'))
print(json.dumps(report,indent=2))
