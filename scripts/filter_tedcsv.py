import sys, zipfile, pandas as pd
zf, out = sys.argv[1:3]
parts=[]; tot={}
with zipfile.ZipFile(zf) as z:
    member=[n for n in z.namelist() if n.lower().endswith('.csv')][0]
    with z.open(member) as fh:
        for ch in pd.read_csv(fh, dtype=str, chunksize=200000, low_memory=False, on_bad_lines='skip'):
            for y,c in ch['YEAR'].value_counts().items(): tot[y]=tot.get(y,0)+c
            cpv = ch['CPV'].fillna('') + ' ' + ch.get('ADDITIONAL_CPVS', pd.Series('', index=ch.index)).fillna('')
            m = ch['CPV'].fillna('').str[:2].isin(['72','48']) | cpv.str.contains(r'(?:^|[ ,;])(?:72|48)\d{6}', regex=True)
            parts.append(ch[m])
df = pd.concat(parts); df.to_parquet(out, index=False)
print(out, 'IT rows', len(df), 'by year', df['YEAR'].value_counts().sort_index().to_dict(), 'all CAN rows by year', dict(sorted(tot.items())))
