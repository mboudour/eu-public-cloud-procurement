#!/usr/bin/env python3
"""Harmonise TED CSV (2016-2023, award rows) and TED API eForms (2024-2025, notice x winner rows)
into one IT-contract table: data/contracts.parquet"""
import gzip, json, re
import numpy as np, pandas as pd

D = "data"
ISO3 = {'AUT':'AT','BEL':'BE','BGR':'BG','HRV':'HR','CYP':'CY','CZE':'CZ','DNK':'DK','EST':'EE','FIN':'FI',
        'FRA':'FR','DEU':'DE','GRC':'EL','HUN':'HU','IRL':'IE','ITA':'IT','LVA':'LV','LTU':'LT','LUX':'LU',
        'MLT':'MT','NLD':'NL','POL':'PL','PRT':'PT','ROU':'RO','SVK':'SK','SVN':'SI','ESP':'ES','SWE':'SE',
        'NOR':'NO','CHE':'CH','ISL':'IS','LIE':'LI','GBR':'UK','USA':'US','MKD':'MK','SRB':'RS','ALB':'AL',
        'MNE':'ME','MDA':'MD','UKR':'UA','TUR':'TR','ISR':'IL','IND':'IN','CAN':'CA','JPN':'JP','CHN':'CN'}
# Approximate ECB annual average reference rates (units per EUR), 2024 and 2025
FX = {2022: dict(EUR=1, CZK=24.57, PLN=4.686, RON=4.931, SEK=10.63, BGN=1.9558, NOK=10.10, CHF=1.005,
                 HUF=391.3, DKK=7.440, USD=1.053, GBP=0.853, ISK=142.3, MKD=61.6, MDL=19.9),
      2023: dict(EUR=1, CZK=24.00, PLN=4.542, RON=4.947, SEK=11.47, BGN=1.9558, NOK=11.42, CHF=0.972,
                 HUF=381.9, DKK=7.451, USD=1.081, GBP=0.870, ISK=150.0, MKD=61.6, MDL=19.4),
      2024: dict(EUR=1, CZK=25.12, PLN=4.306, RON=4.975, SEK=11.43, BGN=1.9558, NOK=11.63, CHF=0.953,
                 HUF=395.3, DKK=7.459, USD=1.082, GBP=0.847, ISK=149.5, MKD=61.5, MDL=19.2),
      2025: dict(EUR=1, CZK=24.95, PLN=4.24, RON=5.04, SEK=11.05, BGN=1.9558, NOK=11.75, CHF=0.937,
                 HUF=400.0, DKK=7.462, USD=1.13, GBP=0.855, ISK=146.0, MKD=61.5, MDL=19.6)}
NONCOMP_LEG = {'NOC', 'NIP', 'AWP', 'NOP'}
NONCOMP_EF = {'neg-wo-call'}

# ---------- 2016-2023: TED CSV ----------
cols = ['ID_NOTICE_CAN','YEAR','DT_DISPATCH','CAE_NAME','CAE_NATIONALID','ISO_COUNTRY_CODE','CAE_TYPE',
        'B_AWARDED_BY_CENTRAL_BODY','B_FRA_AGREEMENT','CPV','TOP_TYPE','NUMBER_OFFERS','WIN_NAME',
        'WIN_NATIONALID','WIN_COUNTRY_CODE','AWARD_VALUE_EURO','VALUE_EURO','TITLE','CANCELLED','ID_AWARD']
leg = pd.concat([pd.read_parquet(f"{D}/tedcsv/{f}", columns=cols) for f in
                 ['it_can_2016.parquet', 'it_can_2017.parquet', 'it_can_2018-2023.parquet']])
leg = leg[leg.CANCELLED.fillna('0') != '1']
L = pd.DataFrame({
    'source': 'ted_csv', 'format': 'legacy', 'date': pd.to_datetime(leg.DT_DISPATCH, format='%d/%m/%y', errors='coerce'),
    'notice_id': leg.ID_NOTICE_CAN, 'award_id': leg.ID_AWARD,
    'year': leg.YEAR.astype(int),
    'buyer_name': leg.CAE_NAME, 'buyer_nid': leg.CAE_NATIONALID,
    'buyer_country': leg.ISO_COUNTRY_CODE.replace({'GR': 'EL', 'GB': 'UK'}),
    'buyer_type': leg.CAE_TYPE, 'central_body': leg.B_AWARDED_BY_CENTRAL_BODY.map({'Y': 1, 'N': 0}),
    'framework': leg.B_FRA_AGREEMENT.map({'Y': 1, 'N': 0}),
    'cpv': leg.CPV.str[:8], 'procedure': leg.TOP_TYPE,
    'noncompetitive': leg.TOP_TYPE.isin(NONCOMP_LEG).astype(int).where(leg.TOP_TYPE.notna()),
    'n_offers': pd.to_numeric(leg.NUMBER_OFFERS, errors='coerce'),
    'winner_name': leg.WIN_NAME, 'winner_nid': leg.WIN_NATIONALID,
    'winner_country': leg.WIN_COUNTRY_CODE.replace({'GR': 'EL', 'GB': 'UK'}),
    'value_eur': pd.to_numeric(leg.AWARD_VALUE_EURO, errors='coerce').fillna(
                 pd.to_numeric(leg.VALUE_EURO, errors='coerce')),
    'title': leg.TITLE, 'description': None})

# ---------- 2024-2025: TED API eForms ----------
def flat(v):
    if v is None: return []
    if isinstance(v, dict):
        out = []
        for a in v.values(): out += a if isinstance(a, list) else [a]
        return out
    return v if isinstance(v, list) else [v]
def first_text(v):
    x = flat(v); return str(x[0]) if x else None

rows = []
seen = set()
CSV_IDS = set(leg.ID_NOTICE_CAN.astype(str))
for fn in ('2022_2023', '2024', '2025'):
    for line in gzip.open(f"{D}/ted/ted_award_{fn}.jsonl.gz", 'rt'):
        r = json.loads(line)
        is_ef = bool(r.get('procedure-identifier') or r.get('notice-identifier'))
        _n, _y = r['publication-number'].split('-')
        if not is_ef and int(_y) < 2024:
            continue                      # legacy-format notices up to 2023 are covered by the CSV files
        if r['publication-number'] in seen: continue
        seen.add(r['publication-number'])
        y = int(r['publication-number'].split('-')[1])
        codes, vals = flat(r.get('received-submissions-type-code')), flat(r.get('received-submissions-type-val'))
        nt = [float(v) for c, v in zip(codes, vals) if c == 'tenders' and str(v).replace('.', '').isdigit()]
        ne = [float(v) for c, v in zip(codes, vals) if c == 't-esubm' and str(v).replace('.', '').isdigit()]
        n_off = max(nt) if nt else (max(ne) if ne else np.nan)
        cur = (flat(r.get('total-value-cur')) or [r.get('result-value-cur-notice')])[0]
        val = r.get('total-value') or r.get('result-value-notice')
        try: val = float(val) / FX[y].get(cur, np.nan) if val is not None else np.nan
        except Exception: val = np.nan
        pt = r.get('procedure-type')
        winners = list(dict.fromkeys([str(w).strip() for w in flat(r.get('winner-name')) if w]))
        wc = [ISO3.get(c, c) for c in flat(r.get('winner-country'))]
        fa = flat(r.get('framework-agreement-lot'))
        base = dict(source='ted_api', format='eforms' if is_ef else 'legacy_api', date=pd.to_datetime(str(r.get('publication-date'))[:10], errors='coerce'), notice_id=r['publication-number'], award_id=None, year=y,
                    buyer_name=first_text(r.get('buyer-name')), buyer_nid=first_text(r.get('buyer-identifier')),
                    buyer_country=ISO3.get(first_text(r.get('buyer-country')), first_text(r.get('buyer-country'))),
                    buyer_type=first_text(r.get('buyer-legal-type')), central_body=np.nan,
                    framework=float(any(x not in ('none', None) for x in fa)) if fa else np.nan,
                    cpv=(flat(r.get('main-classification-proc')) or flat(r.get('classification-cpv')) or [None])[0],
                    procedure=pt, noncompetitive=(float(pt in NONCOMP_EF) if pt else np.nan),
                    n_offers=n_off, value_eur=val / max(len(winners), 1),
                    title=first_text(r.get('title-proc')), description=first_text(r.get('description-proc')))
        if not winners:
            rows.append({**base, 'winner_name': None, 'winner_nid': None, 'winner_country': None})
        for i, w in enumerate(winners):
            rows.append({**base, 'winner_name': w,
                         'winner_nid': (flat(r.get('winner-identifier')) + [None] * 50)[i],
                         'winner_country': wc[i] if i < len(wc) else (wc[0] if wc else None)})
E = pd.DataFrame(rows)
df = pd.concat([L, E], ignore_index=True)

# ---------- hyperscaler flags ----------
VENDOR = {'microsoft': r'\bmicrosoft\b', 'aws': r'amazon web services|\baws emea\b|amazon data services',
          'google': r'\bgoogle\b', 'oracle': r'\boracle\b'}
RESELLER_CORE = r'software\s?one|\bcrayon\b|\bbechtle\b|\bcomparex\b|\binsight (?:direct|enterprises|technology)'
RESELLER_WIDE = r'\batea\b|\bcomputacenter\b|\bdustin\b|\bcancom\b|\bshi international\b|\bspecialist computer centres\b|\bscc\b'
PRODUCT = {'microsoft': r'microsoft|\bazure\b|office\s?365|microsoft\s?365|\bm365\b|\bwindows\b|enterprise agreement',
           'aws': r'amazon web services|\baws\b',
           'google': r'google cloud|google workspace|g suite',
           'oracle': r'\boracle\b'}
wn = df.winner_name.fillna('').str.lower()
tx = (df.title.fillna('') + ' ' + df.description.fillna('')).str.lower()
for k, p in VENDOR.items():
    df[f'win_{k}'] = wn.str.contains(p, regex=True).astype(int)
df['win_reseller_core'] = wn.str.contains(RESELLER_CORE, regex=True).astype(int)
df['win_reseller_wide'] = wn.str.contains(RESELLER_WIDE, regex=True).astype(int)
for k, p in PRODUCT.items():
    df[f'txt_{k}'] = tx.str.contains(p, regex=True).astype(int)
df['hyper_direct'] = df[[f'win_{k}' for k in VENDOR]].max(axis=1)
df['hyper_text'] = df[[f'txt_{k}' for k in PRODUCT]].max(axis=1)
df.to_parquet(f"{D}/contracts.parquet", index=False)
print(len(df), df.groupby('year').size().to_dict())
