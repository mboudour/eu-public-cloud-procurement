#!/usr/bin/env python3
"""Step 1. Build the notice-level analysis dataset from (a) the TED contract award CSV files 2016-2023 (legacy
standard forms) and (b) eForms result notices from the TED Search API (Nov 2022 - Dec 2025).

Unit of analysis: the contract award notice. Both sources are aggregated to the notice in the same way:
  * procedure, buyer, main CPV and framework flag are notice attributes;
  * n_offers_max = largest number of offers reported for any lot/award of the notice (single offer <=> n_offers_max == 1);
  * value = total value reported in the notice itself (legacy VALUE_EURO; eForms total-value), never summed or split;
  * winners = distinct winner names of the notice (with national id and country);
  * text = notice title and all lot/award titles (used for classification); description = procedure and lot
    descriptions (eForms only; used for validation, never for classification).
Notices without any named winner are excluded (sample flow in out/sample_flow.csv).
Outputs: data/notices.parquet, data/notice_winners.parquet, out/sample_flow.csv
"""
import gzip, json, re, unicodedata
import numpy as np, pandas as pd

D = "data"
ISO3 = {'AUT':'AT','BEL':'BE','BGR':'BG','HRV':'HR','CYP':'CY','CZE':'CZ','DNK':'DK','EST':'EE','FIN':'FI',
        'FRA':'FR','DEU':'DE','GRC':'EL','HUN':'HU','IRL':'IE','ITA':'IT','LVA':'LV','LTU':'LT','LUX':'LU',
        'MLT':'MT','NLD':'NL','POL':'PL','PRT':'PT','ROU':'RO','SVK':'SK','SVN':'SI','ESP':'ES','SWE':'SE',
        'NOR':'NO','CHE':'CH','ISL':'IS','LIE':'LI','GBR':'UK','USA':'US','MKD':'MK','SRB':'RS','ALB':'AL',
        'MNE':'ME','MDA':'MD','UKR':'UA','TUR':'TR','ISR':'IL','IND':'IN','CAN':'CA','JPN':'JP','CHN':'CN',
        'BIH':'BA','GEO':'GE','ARM':'AM','KOR':'KR','AUS':'AU','SGP':'SG','ZAF':'ZA','BRA':'BR','MEX':'MX'}
# ECB annual average euro reference rates (rounded), national currency per EUR
FX = {2022: dict(EUR=1, CZK=24.57, PLN=4.686, RON=4.931, SEK=10.63, BGN=1.9558, NOK=10.10, CHF=1.005,
                 HUF=391.3, DKK=7.440, USD=1.053, GBP=0.853, ISK=142.3, MKD=61.6, MDL=19.9),
      2023: dict(EUR=1, CZK=24.00, PLN=4.542, RON=4.947, SEK=11.47, BGN=1.9558, NOK=11.42, CHF=0.972,
                 HUF=381.9, DKK=7.451, USD=1.081, GBP=0.870, ISK=150.0, MKD=61.6, MDL=19.4),
      2024: dict(EUR=1, CZK=25.12, PLN=4.306, RON=4.975, SEK=11.43, BGN=1.9558, NOK=11.63, CHF=0.953,
                 HUF=395.3, DKK=7.459, USD=1.082, GBP=0.847, ISK=149.5, MKD=61.5, MDL=19.2),
      2025: dict(EUR=1, CZK=24.95, PLN=4.24, RON=5.04, SEK=11.05, BGN=1.9558, NOK=11.75, CHF=0.937,
                 HUF=400.0, DKK=7.462, USD=1.13, GBP=0.855, ISK=146.0, MKD=61.5, MDL=19.6)}
cc = lambda c: {'GR': 'EL', 'GB': 'UK'}.get(c, c) if isinstance(c, str) else None
flow = []

# ---------------------------------------------------------------- legacy CSV, 2016-2023
cols = ['ID_NOTICE_CAN','TED_NOTICE_URL','YEAR','DT_DISPATCH','CAE_NAME','CAE_NATIONALID','ISO_COUNTRY_CODE','CAE_TYPE',
        'B_FRA_AGREEMENT','CPV','ADDITIONAL_CPVS','TOP_TYPE','NUMBER_OFFERS','WIN_NAME','WIN_NATIONALID',
        'WIN_COUNTRY_CODE','VALUE_EURO','TITLE','CANCELLED','LOTS_NUMBER']
leg = pd.concat([pd.read_parquet(f"{D}/tedcsv/{f}", columns=cols) for f in
                 ['it_can_2016.parquet', 'it_can_2017.parquet', 'it_can_2018-2023.parquet']], ignore_index=True)
leg['key'] = leg.TED_NOTICE_URL.str.extract(r'NOTICE:(\d+-\d{4})')[0].str.lstrip('0')
flow.append(('legacy', 'award rows in IT subset', len(leg), leg.key.nunique()))
leg = leg[leg.CANCELLED.fillna('0').astype(str) != '1']
flow.append(('legacy', 'after removing cancelled', len(leg), leg.key.nunique()))
leg['date'] = pd.to_datetime(leg.DT_DISPATCH, format='mixed', dayfirst=True, errors='coerce')
leg['n_off'] = pd.to_numeric(leg.NUMBER_OFFERS, errors='coerce')
leg['val'] = pd.to_numeric(leg.VALUE_EURO, errors='coerce')
first = lambda s: next((x for x in s if isinstance(x, str) and x.strip()), None)
g = leg.groupby('key', sort=False)
L = pd.DataFrame({
    'format': 'legacy', 'year': g.YEAR.first().astype(int), 'date': g.date.min(),
    'buyer_name': g.CAE_NAME.agg(first), 'buyer_nid': g.CAE_NATIONALID.agg(first),
    'buyer_country': g.ISO_COUNTRY_CODE.first().map(cc), 'buyer_type': g.CAE_TYPE.first().astype(str),
    'framework': g.B_FRA_AGREEMENT.agg(lambda s: float((s == 'Y').any()) if s.notna().any() else np.nan),
    'cpv': g.CPV.first().astype(str).str[:8],
    'cpv_all': g.apply(lambda x: ' '.join(sorted(set(' '.join(x.CPV.astype(str).tolist() + x.ADDITIONAL_CPVS.fillna('').astype(str).tolist()).replace(',', ' ').split())))),
    'procedure': g.TOP_TYPE.agg(first), 'n_offers_max': g.n_off.max(), 'value_eur': g.val.max(),
    'lot_titles': g.TITLE.agg(lambda s: ' | '.join(dict.fromkeys(x for x in s if isinstance(x, str)))),
    'n_award_rows': g.size(), 'description': None}).reset_index().rename(columns={'index': 'key'})
LW = leg[leg.WIN_NAME.notna() & (leg.WIN_NAME.astype(str).str.strip() != '')][['key','WIN_NAME','WIN_NATIONALID','WIN_COUNTRY_CODE']].copy()
LW.columns = ['key','winner_name','winner_nid','winner_country']
# the CSV joins several winners of one award (consortia, multi-supplier frameworks) with '---': split them
sp = lambda s: [x.strip() for x in str(s).split('---')] if isinstance(s, str) else [None]
ex = []
for k, nm, ni, wc in LW.itertuples(index=False):
    a, b, c = sp(nm), sp(ni), sp(wc)
    for i, x in enumerate(a):
        if x: ex.append((k, x, b[i] if i < len(b) else None, c[i] if i < len(c) else (c[0] if len(c) == 1 else None)))
LW = pd.DataFrame(ex, columns=['key','winner_name','winner_nid','winner_country'])
LW['winner_country'] = LW.winner_country.astype(str).str[:2].map(cc).where(LW.winner_country.notna())

# legacy notice titles from the TED API (all language versions), 2016-2023
T = {}
for line in gzip.open(f"{D}/ted/ted_legacy_titles.jsonl.gz", 'rt'):
    r = json.loads(line); t = r.get('notice-title') or {}
    vals = list(dict.fromkeys(v if isinstance(v, str) else ' '.join(v) for v in t.values())) if isinstance(t, dict) else [str(t)]
    eng = t.get('eng') if isinstance(t, dict) else None
    T[r['publication-number'].lstrip('0')] = (' | '.join(vals), eng if isinstance(eng, str) else (' '.join(eng) if eng else None))
L['notice_title'] = L.key.map(lambda k: T.get(k, (None, None))[0])
L['notice_title_eng'] = L.key.map(lambda k: T.get(k, (None, None))[1])

# ---------------------------------------------------------------- eForms (TED API)
def flat(v):
    if v is None: return []
    if isinstance(v, dict):
        out = []
        for a in v.values(): out += a if isinstance(a, list) else [a]
        return out
    return v if isinstance(v, list) else [v]
def first_text(v):
    x = flat(v); return str(x[0]) if x else None
LT = {}
for line in gzip.open(f"{D}/ted/ted_eforms_lottext.jsonl.gz", 'rt'):
    r = json.loads(line)
    LT[r['publication-number'].lstrip('0')] = (' | '.join(dict.fromkeys(map(str, flat(r.get('BT-21-Lot'))))),
                                               ' | '.join(dict.fromkeys(map(str, flat(r.get('BT-24-Lot'))))),
                                               len(flat(r.get('BT-137-Lot'))))
rows, wrows, seen, n_legacy_api, n_legacy_api_nowin = [], [], set(), 0, 0
for fn in ('2022_2023', '2024', '2025'):
    for line in gzip.open(f"{D}/ted/ted_award_{fn}.jsonl.gz", 'rt'):
        r = json.loads(line)
        k = r['publication-number'].lstrip('0')
        if k in seen: continue
        seen.add(k)
        is_ef = bool(r.get('procedure-identifier') or r.get('notice-identifier'))
        y = int(k.split('-')[1])
        if not is_ef:
            if y >= 2024:
                n_legacy_api += 1
                if not flat(r.get('winner-name')): n_legacy_api_nowin += 1
            continue                       # legacy-format notices: 2016-2023 come from the CSV files; 2024 ones are excluded
        codes, vals = flat(r.get('received-submissions-type-code')), flat(r.get('received-submissions-type-val'))
        nt = [float(v) for c, v in zip(codes, vals) if c == 'tenders' and str(v).replace('.', '').isdigit()]
        cur = (flat(r.get('total-value-cur')) or [r.get('result-value-cur-notice')])[0]
        val = r.get('total-value') or r.get('result-value-notice')
        val = first_text(val) if isinstance(val, (list, dict)) else val
        try: val = float(val) / FX[y].get(cur, np.nan) if val is not None else np.nan
        except Exception: val = np.nan
        fa = flat(r.get('framework-agreement-lot'))
        lt, ld, nl = LT.get(k, ('', '', np.nan))
        rows.append(dict(key=k, format='eforms', year=y, date=pd.to_datetime(str(r.get('publication-date'))[:10], errors='coerce'),
            buyer_name=first_text(r.get('buyer-name')), buyer_nid=first_text(r.get('buyer-identifier')),
            buyer_country=cc(ISO3.get(first_text(r.get('buyer-country')), first_text(r.get('buyer-country')))),
            buyer_type=first_text(r.get('buyer-legal-type')),
            framework=float(any(x not in ('none', None) for x in fa)) if fa else np.nan,
            cpv=str((flat(r.get('main-classification-proc')) or flat(r.get('classification-cpv')) or [None])[0])[:8],
            cpv_all=' '.join(sorted(set(map(str, flat(r.get('classification-cpv')) + flat(r.get('main-classification-proc')))))),
            procedure=r.get('procedure-type'), n_offers_max=max(nt) if nt else np.nan, value_eur=val,
            lot_titles=lt, notice_title=first_text(r.get('title-proc')), notice_title_eng=None,
            description=' | '.join(x for x in [first_text(r.get('description-proc')) or '', ld] if x),
            n_award_rows=nl))
        names = [str(w).strip() for w in flat(r.get('winner-name')) if w]
        ids = flat(r.get('winner-identifier')); ctys = [ISO3.get(c, c) for c in flat(r.get('winner-country'))]
        for i, w in enumerate(dict.fromkeys(names)):
            wrows.append(dict(key=k, winner_name=w, winner_nid=ids[i] if i < len(ids) else None,
                              winner_country=cc(ctys[i] if i < len(ctys) else (ctys[0] if len(ctys) == 1 else None))))
E = pd.DataFrame(rows); EW = pd.DataFrame(wrows)
flow.append(('eforms', 'result notices retrieved', None, len(E)))
flow.append(('legacy_api', 'legacy-format notices published in 2024 (excluded)', None, n_legacy_api))

N = pd.concat([L, E], ignore_index=True)
W = pd.concat([LW, EW], ignore_index=True)
W['wn'] = W.winner_name.str.strip()
W = W.drop_duplicates(['key', 'wn']).drop(columns='wn')
haswin = set(W.key)
for f in ['legacy', 'eforms']:
    s = N[N.format == f]
    flow.append((f, 'notices with at least one named winner', None, int(s.key.isin(haswin).sum())))
    flow.append((f, 'notices without a named winner (excluded)', None, int((~s.key.isin(haswin)).sum())))
N = N[N.key.isin(haswin)].copy()
N['n_winners'] = N.key.map(W.groupby('key').size())
N['text'] = (N.notice_title.fillna('') + ' | ' + N.lot_titles.fillna('')).str.strip(' |')
N['has_text'] = (N.text.str.len() > 3).astype(int)

# ---------------------------------------------------------------- buyer entities (Unicode-preserving, ID-linked)
def norm_name(s):
    if not isinstance(s, str): return ''
    s = unicodedata.normalize('NFKC', s).casefold()
    return re.sub(r'[\W_]+', '', s)[:60]
def norm_id(s):
    if not isinstance(s, str): return ''
    s = re.sub(r'[\W_]+', '', unicodedata.normalize('NFKC', s).upper())
    return s if len(s) >= 6 and not re.fullmatch(r'0+|X+|NA|NONE|N/A', s) else ''
N['bname'] = N.buyer_country.fillna('XX') + '|N|' + N.buyer_name.map(norm_name)
N['bid'] = N.buyer_nid.map(norm_id)
N.loc[N.bid != '', 'bid'] = N.buyer_country.fillna('XX') + '|I|' + N.bid
# identifiers shared by many differently named buyers are placeholders: ignore them
idn = N[N.bid != ''].groupby('bid').bname.nunique()
bad_ids = set(idn[idn > 25].index)
N.loc[N.bid.isin(bad_ids), 'bid'] = ''
# union-find over name keys and identifier keys
parent = {}
def find(x):
    parent.setdefault(x, x)
    while parent[x] != x:
        parent[x] = parent[parent[x]]; x = parent[x]
    return x
def union(a, b): parent[find(a)] = find(b)
for nm, bi, k in zip(N.bname, N.bid, N.key):
    a = nm if not nm.endswith('|N|') else 'U|' + k           # empty names never merge with each other
    find(a)
    if bi: union(a, bi)
N['buyer'] = [find(nm if not nm.endswith('|N|') else 'U|' + k) for nm, k in zip(N.bname, N.key)]
N['buyer'] = pd.factorize(N.buyer)[0]
bq = dict(notices=len(N), buyers=int(N.buyer.nunique()), empty_names=int(N.bname.str.endswith('|N|').sum()),
          placeholder_ids=len(bad_ids), names_per_buyer_max=int(N.groupby('buyer').bname.nunique().max()))
json.dump(bq, open('out/buyer_entities.json', 'w'), indent=1)

N.drop(columns=['bname', 'bid']).to_parquet(f"{D}/notices.parquet", index=False)
W = W[W.key.isin(N.key)]
W.to_parquet(f"{D}/notice_winners.parquet", index=False)
F = pd.DataFrame(flow, columns=['source', 'step', 'rows', 'notices'])
F.loc[len(F)] = ('all', 'analysis notices', None, len(N))
F.to_csv('out/sample_flow.csv', index=False)
print(F.to_string(index=False)); print(bq)
print(N.groupby(['format', 'year']).agg(n=('key', 'size'), text=('has_text', 'mean'), offers=('n_offers_max', lambda s: s.notna().mean()),
      value=('value_eur', lambda s: ((s > 1000) & (s < 5e9)).mean()), proc=('procedure', lambda s: s.notna().mean())).round(3).to_string())
