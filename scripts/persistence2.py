#!/usr/bin/env python3
"""Step 6: persistence of first-observed buyer-supplier ties (t <= 2022), recurrence in t+1..t+3.
Same entity resolution for all suppliers (multinational groups collapsed for every supplier); degrees measured before t."""
import warnings; warnings.filterwarnings('ignore')
import re, numpy as np, pandas as pd, statsmodels.formula.api as smf
d = pd.read_parquet('data/contracts_classified.parquet',
        columns=['buyer_country','buyer_name','winner_name','channel','year','value_eur','product_vendor'])
d = d.dropna(subset=['buyer_name','winner_name'])
GROUPS = [(r'\bmicrosoft\b','MICROSOFT'),(r'\boracle\b','ORACLE'),(r'amazon web services|\baws emea\b','AWS'),(r'\bgoogle\b','GOOGLE'),
 (r'software\s?one|\bcomparex\b','SOFTWAREONE'),(r'\bcrayon\b','CRAYON'),(r'\bbechtle\b','BECHTLE'),(r'\binsight (?:direct|enterprises|technology)','INSIGHT'),
 (r'\bibm\b','IBM'),(r'\bdxc\b','DXC'),(r'hewlett[ -]?packard','HP'),(r'\bdell\b','DELL'),(r'\baccenture\b','ACCENTURE'),(r'\batea\b','ATEA'),
 (r'\bvisma\b','VISMA'),(r'\bt-?systems\b|deutsche telekom|telekom deutschland|\bt-?mobile\b','DTAG'),(r'\bsap\b','SAP'),(r'\bcancom\b','CANCOM'),
 (r'\bsiemens\b','SIEMENS'),(r'sopra steria','SOPRASTERIA'),(r'\batos\b','ATOS'),(r'\binetum\b|\bgfi\b','INETUM'),(r'\bcapgemini\b','CAPGEMINI'),
 (r'\borange\b','ORANGE'),(r'\bindra\b','INDRA'),(r'telef[oó]nica','TELEFONICA'),(r'\bfujitsu\b','FUJITSU'),(r'ntt data|\beveris\b','NTTDATA'),
 (r'\bcgi\b','CGI'),(r'\basseco\b','ASSECO'),(r'computacenter','COMPUTACENTER'),(r'\bscc\b|specialist computer centres','SCC'),
 (r'\btelia\b','TELIA'),(r'\btieto','TIETO'),(r'\bseidor\b','SEIDOR'),(r'\bvodafone\b','VODAFONE')]
SUFF = r'\b(gmbh|ag|sa|sas|sau|srl|spa|bv|nv|ltd|limited|plc|ab|as|a/s|oy|oyj|kft|zrt|sro|doo|sl|slu|kg|se|inc|llc|uab|sia|as|ood|eood|ead)\b'
wn = d.winner_name.str.lower()
sup = wn.str.replace(SUFF, ' ', regex=True).str.replace(r'[^a-z0-9]', '', regex=True).str[:30]
for p, g in GROUPS:
    sup = sup.where(~wn.str.contains(p, regex=True), g)
d['sup'] = sup
d['buy'] = d.buyer_country.astype(str).str[:2] + '|' + d.buyer_name.str.lower().str.replace(r'[^a-z0-9]', '', regex=True).str[:40]
d['c'] = d.buyer_country.astype(str).str[:2]
RANK = {'Other IT':0,'Reseller, supplier-only':1,'Product in title':2,'Reseller, product-confirmed':3,'Vendor direct':4}; INV = {v:k for k,v in RANK.items()}
d['r'] = d.channel.map(RANK)
T = d.groupby(['buy','sup','year']).agg(r=('r','max'), c=('c','first'), n=('r','size'),
                                        v=('value_eur', lambda s: s.where((s>1000)&(s<5e9)).sum())).reset_index()
first = T.groupby(['buy','sup']).year.transform('min'); T = T[T.year == first].copy()     # first-observed ties only
yrs = d.groupby(['buy','sup']).year.apply(set)
T['repeat3'] = [int(any((y+k) in yrs[(b,s)] for k in (1,2,3))) for b,s,y in T[['buy','sup','year']].itertuples(index=False)]
by = d.groupby('buy').year.apply(set)
T['active3'] = [int(any((y+k) in by[b] for k in (1,2,3))) for b,y in T[['buy','year']].itertuples(index=False)]
# degrees measured strictly before t (focal tie is new in t, so it is excluded by construction)
E = d[['buy','sup','year']].drop_duplicates()
def prior_degree(node, other):
    firsty = E.groupby([node, other]).year.min().reset_index()
    out = {}
    for y in range(2016, 2023):
        out[y] = firsty[firsty.year < y].groupby(node).size()
    return out
sd, bd = prior_degree('sup','buy'), prior_degree('buy','sup')
T['ldeg_sup_pre'] = np.log1p([sd[y].get(s, 0) if y in sd else 0 for s,y in zip(T.sup, T.year)])
T['ldeg_buy_pre'] = np.log1p([bd[y].get(b, 0) if y in bd else 0 for b,y in zip(T.buy, T.year)])
T['ldeg_sup_full'] = np.log(T.sup.map(E.groupby('sup').buy.nunique())); T['ldeg_buy_full'] = np.log(T.buy.map(E.groupby('buy').sup.nunique()))
T['chan'] = pd.Categorical(T.r.map(INV), categories=['Other IT','Reseller, supplier-only','Product in title','Reseller, product-confirmed','Vendor direct'])
T['logv'] = np.log1p(T.v.fillna(0)); T['logn'] = np.log(T.n)
S = T[(T.year <= 2022) & (T.year >= 2017) & (T.active3 == 1)].copy()     # 2016 excluded: no prior year for degrees
desc = S.groupby('chan', observed=True).repeat3.agg(['size','mean']).round(4); desc.to_csv('out/table3_persistence_desc.csv'); print(desc)
rows = []
for label, extra in [('no degree',''), ('pre-baseline degree',' + ldeg_sup_pre + ldeg_buy_pre'), ('full-period degree (for comparison)',' + ldeg_sup_full + ldeg_buy_full')]:
    f = smf.logit("repeat3 ~ C(chan) + logv + logn + C(c) + C(year)" + extra, data=S).fit(method='newton', maxiter=200, disp=0,
                  cov_type='cluster', cov_kwds={'groups': pd.factorize(S.buy)[0]})
    for c in ['Reseller, supplier-only','Product in title','Reseller, product-confirmed','Vendor direct']:
        k = f"C(chan)[T.{c}]"; lo, hi = np.exp(f.conf_int().loc[k])
        rows.append(dict(model=label, channel=c, OR=np.exp(f.params[k]), lo=lo, hi=hi, p=f.pvalues[k], n=int(f.nobs), conv=f.mle_retvals['converged']))
R = pd.DataFrame(rows); R.to_csv('out/table3_persistence_models.csv', index=False); print(R.round(4).to_string(index=False))
# vendor-level (ecosystem) recurrence: buyer with a vendor-linked award in t has another award linked to the same vendor in t+1..t+3 (any supplier)
vl = d[d.product_vendor.fillna('') != ''][['buy','product_vendor','year']].drop_duplicates()
vy = vl.groupby(['buy','product_vendor']).year.apply(set)
vf = vl.groupby(['buy','product_vendor']).year.min().reset_index()
vf = vf[(vf.year <= 2022) & (vf.year >= 2017)]
vf['active3'] = [int(any((y+k) in by[b] for k in (1,2,3))) for b,y in vf[['buy','year']].itertuples(index=False)]
vf = vf[vf.active3 == 1]
vf['vendor_repeat3'] = [int(any((y+k) in vy[(b,p)] for k in (1,2,3))) for b,p,y in vf[['buy','product_vendor','year']].itertuples(index=False)]
vr = vf.groupby('product_vendor').vendor_repeat3.agg(['size','mean']).round(3); vr.to_csv('out/vendor_level_recurrence.csv'); print(vr)
