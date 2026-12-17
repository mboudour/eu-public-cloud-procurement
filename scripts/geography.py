#!/usr/bin/env python3
"""Step 3: symmetric geography. Legal-entity country vs parent country (same dictionary for all suppliers)."""
import re, json, numpy as np, pandas as pd
d = pd.read_parquet('data/contracts_classified.parquet',
                    columns=['buyer_country','buyer_name','winner_country','winner_name','channel','year','date'])
def cc(x):
    if x is None or (isinstance(x, float) and np.isnan(x)): return None
    m = re.match(r'([A-Z]{2,3})', str(x).strip().upper())
    c = m.group(1) if m else None
    return {'GR':'EL','GB':'UK','GRC':'EL','GBR':'UK'}.get(c, c)
d['b'] = d.buyer_country.map(cc); d['legal'] = d.winner_country.map(cc)
d = d.dropna(subset=['b','legal','winner_name']).copy()
d['grp'] = np.select([d.channel.isin(['Vendor direct','Reseller, product-confirmed','Product in title']),
                      d.channel.eq('Reseller, supplier-only')], ['Vendor-linked','Supplier-only reseller'], 'Other IT')
# Parent-company dictionary applied to ALL suppliers (multinational IT groups appearing among frequent TED winners).
# Professional-service networks of independent national firms (Deloitte, EY, KPMG, PwC, Grant Thornton) keep their legal country.
PARENT = [
 (r'\bmicrosoft\b','US'), (r'\boracle\b','US'), (r'amazon web services|amazon data services|\baws emea\b','US'), (r'\bgoogle\b','US'),
 (r'\bibm\b|international business machines','US'), (r'\bdxc\b','US'), (r'hewlett[ -]?packard|\bhpe\b','US'), (r'\bdell\b','US'),
 (r'\bcisco\b','US'), (r'\binsight (?:direct|enterprises|technology)','US'), (r'\bsas institute\b','US'), (r'\bebsco\b','US'),
 (r'\besri\b','US'), (r'\bsalesforce\b','US'), (r'\bservicenow\b','US'), (r'\bvmware\b','US'), (r'\bkyndryl\b','US'),
 (r'\baccenture\b','IE'), (r'software\s?one|\bcomparex\b','CH'), (r'\bswisscom\b','CH'),
 (r'\bcrayon\b','NO'), (r'\batea\b','NO'), (r'\bvisma\b','NO'),
 (r'\bbechtle\b','DE'), (r'\bt-?systems\b|deutsche telekom|telekom deutschland|\bt-?mobile\b','DE'), (r'\bsap\b','DE'),
 (r'\bcancom\b','DE'), (r'\bsiemens\b','DE'), (r'compugroup','DE'),
 (r'sopra steria','FR'), (r'\batos\b','FR'), (r'\binetum\b|\bgfi\b','FR'), (r'\bcapgemini\b','FR'), (r'\borange\b','FR'),
 (r'\balten\b','FR'), (r'\bspie\b','FR'), (r'berger[ -]?levrault','FR'), (r'\baxians\b','FR'),
 (r'\bindra\b','ES'), (r'telef[oó]nica','ES'), (r'\bseidor\b','ES'),
 (r'\bfujitsu\b','JP'), (r'ntt data|\beveris\b|dimension data','JP'), (r'konica minolta','JP'),
 (r'\bcgi\b','CA'), (r'\basseco\b','PL'), (r'computacenter','UK'), (r'\bscc\b|specialist computer centres','UK'),
 (r'\bvodafone\b','UK'), (r'\bclaranet\b','UK'), (r'\bhays\b','UK'), (r'\belsevier\b','UK'),
 (r'\btelia\b','SE'), (r'\btieto','FI'), (r'\bnetcompany\b','DK'), (r'wolters kluwer','NL'), (r'\bbearingpoint\b','NL'),
 (r'\beconocom\b','BE'), (r'telecom italia|\btim\b','IT'), (r'\bdedalus\b','IT'), (r'\bkmd\b','JP'),
]
wn = d.winner_name.str.lower()
d['parent_sym'] = d.legal; d['mapped'] = 0
for p, c in PARENT:
    m = wn.str.contains(p, regex=True) & (d.mapped == 0)
    d.loc[m, 'parent_sym'] = c; d.loc[m, 'mapped'] = 1
# Crayon became part of SoftwareOne (Swiss domicile) on 2 July 2025
cr = wn.str.contains(r'\bcrayon\b') & (pd.to_datetime(d.date, errors='coerce') >= '2025-07-02')
d.loc[cr, 'parent_sym'] = 'CH'
# asymmetric version used in the first draft (vendors and four resellers only)
d['parent_asym'] = d.legal
for p, c in PARENT[:4] + [(r'\binsight (?:direct|enterprises|technology)','US'), (r'software\s?one|\bcomparex\b','CH'),
                          (r'\bcrayon\b','NO'), (r'\bbechtle\b','DE')]:
    d.loc[wn.str.contains(p, regex=True), 'parent_asym'] = c

EU = set('AT BE BG HR CY CZ DK EE FI FR DE EL HU IE IT LV LT LU MT NL PL PT RO SK SI ES SE'.split())
EUROPE = EU | set('NO IS LI CH UK AL BA ME MK RS MD UA TR XK GB'.split())
def r_assort(b, s):
    W = pd.crosstab(b, s); cs = sorted(set(W.index) | set(W.columns))
    E = W.reindex(index=cs, columns=cs, fill_value=0).values.astype(float); E /= E.sum(); a, bb = E.sum(1), E.sum(0)
    return (np.trace(E) - a @ bb) / (1 - a @ bb)
def summary(x, col):
    return dict(n=len(x), r=round(r_assort(x.b, x[col]), 4), foreign=round((x.b != x[col]).mean(), 4),
                non_EU=round((~x[col].isin(EU)).mean(), 4), non_European=round((~x[col].isin(EUROPE)).mean(), 4),
                US=round((x[col] == 'US').mean(), 4))
res = {}
for pop_name, pop in [('all_buyers', d), ('EU_buyers', d[d.b.isin(EU)])]:
    for col in ['legal', 'parent_sym', 'parent_asym']:
        for g in ['Vendor-linked', 'Supplier-only reseller', 'Other IT']:
            res[(pop_name, col, g)] = summary(pop[pop.grp == g], col)
        for ch in ['Vendor direct', 'Reseller, product-confirmed', 'Product in title']:
            res[(pop_name, col, ch)] = summary(pop[pop.channel == ch], col)
R = pd.DataFrame(res).T; R.index.names = ['population', 'country_definition', 'group']
R.to_csv('out/geography_summary.csv'); print(R.to_string())
print('share of awards whose supplier is mapped to a parent:', d.groupby('grp').mapped.mean().round(3).to_dict())

# buyer-cluster bootstrap CI for r(vendor-linked) - r(other IT), EU buyers, both definitions
rng = np.random.default_rng(7); boot = {}
E_ = d[d.b.isin(EU) & d.grp.isin(['Vendor-linked', 'Other IT'])].copy().reset_index(drop=True)
E_['bk'] = E_.b + '|' + E_.buyer_name.str.lower().str.replace(r'[^a-z0-9]', '', regex=True).str[:40]
groups = E_.groupby('bk').indices; keys = np.array(list(groups)); 
for col in ['legal', 'parent_sym']:
    obs = r_assort(E_[E_.grp=='Vendor-linked'].b, E_[E_.grp=='Vendor-linked'][col]) - r_assort(E_[E_.grp=='Other IT'].b, E_[E_.grp=='Other IT'][col])
    vals = []
    for i in range(200):
        idx = np.concatenate([groups[k] for k in rng.choice(keys, len(keys), replace=True)])
        s = E_.iloc[idx].reset_index(drop=True)
        vals.append(r_assort(s[s.grp=='Vendor-linked'].b, s[s.grp=='Vendor-linked'][col]) - r_assort(s[s.grp=='Other IT'].b, s[s.grp=='Other IT'][col]))
    boot[col] = dict(diff=round(obs, 4), ci95=[round(np.percentile(vals, 2.5), 4), round(np.percentile(vals, 97.5), 4)])
print('bootstrap (EU buyers):', boot)
json.dump(boot, open('out/geography_bootstrap.json', 'w'), indent=1)
d.to_parquet('data/geography.parquet', index=False)
