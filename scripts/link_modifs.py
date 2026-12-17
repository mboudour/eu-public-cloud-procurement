import gzip, json, pandas as pd
D='data'
d=pd.read_parquet(f'{D}/contracts.parquet',columns=['source','notice_id'])
def key(src,nid):
    s=str(nid)
    return f"{int(s[4:])}-{s[:4]}" if src=='ted_csv' else s
keys=set(key(a,b) for a,b in d.itertuples(index=False))
ef={}
for l in gzip.open(f'{D}/ted/ted_modif_2016_2025.jsonl.gz','rt'):
    x=json.loads(l); p=x.get('modification-previous-notice-identifier')
    ef[x['publication-number']]=(p[0] if isinstance(p,list) and p else p, bool(x.get('procedure-identifier') or x.get('notice-identifier')))
m=pd.DataFrame([json.loads(l) for l in gzip.open(f'{D}/ted/ted_modif_refs.jsonl.gz','rt')])
m['format']=m.pub.map(lambda p:'eforms' if ef.get(p,(None,False))[1] else 'legacy')
m['ref_raw']=m.RN.where(m.RN.notna(), m.pub.map(lambda p: ef.get(p,(None,None))[0]))
m['ref']=m.ref_raw.astype(str).str.strip().str.lstrip('0').where(m.ref_raw.notna())
m['year']=m.pub.str.split('-').str[1].astype(int)
m['has_ref']=m.ref.notna()
m['linked']=m.ref.isin(keys)
m['ref_year']=pd.to_numeric(m.ref.str.split('-').str[-1],errors='coerce')
m.drop(columns=['eng']).to_parquet(f'{D}/modif_links.parquet',index=False)
flow=m.groupby(['year','format']).agg(notices=('pub','size'),with_reference=('has_ref','sum'),linked=('linked','sum')).reset_index()
flow.to_csv('out/modif_linkage_flow.csv',index=False)
print(flow.to_string(index=False))
print('TOTAL',len(m),int(m.has_ref.sum()),int(m.linked.sum()), round(m.linked.mean(),3))
print('unlinked with ref, ref year <2016:',int(((~m.linked)&m.has_ref&(m.ref_year<2016)).sum()))
