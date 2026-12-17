#!/usr/bin/env python3
"""Step 5: linked published modification notices. Notice-level logit/Poisson; mature cohorts; homogeneous notices; Cox model."""
import warnings; warnings.filterwarnings('ignore')
import numpy as np, pandas as pd, statsmodels.formula.api as smf
from statsmodels.duration.hazard_regression import PHReg
d = pd.read_parquet('data/contracts_classified.parquet',
        columns=['source','notice_id','channel','procedure','value_eur','buyer_country','buyer_name','year','framework','date','cpv'])
m = pd.read_parquet('data/modif_links.parquet')
d['key'] = [f"{int(str(n)[4:])}-{str(n)[:4]}" if s == 'ted_csv' else str(n) for s, n in zip(d.source, d.notice_id)]
RANK = {'Other IT': 0, 'Reseller, supplier-only': 1, 'Product in title': 2, 'Reseller, product-confirmed': 3, 'Vendor direct': 4}
INV = {v: k for k, v in RANK.items()}
d['r'] = d.channel.map(RANK)
NONCOMP = {'NOC','NIP','AWP','NOP','neg-wo-call'}
d['nc'] = d.procedure.isin(NONCOMP).astype(int)
v = d.value_eur.where((d.value_eur > 1000) & (d.value_eur < 5e9))
d['v'] = v
n = d.groupby('key').agg(year=('year','first'), date=('date','min'), c=('buyer_country','first'), buyer=('buyer_name','first'),
                         rmax=('r','max'), rmin=('r','min'), v=('v','sum'), nc=('nc','max'), fw=('framework','max'),
                         cpvg=('cpv', lambda s: str(s.iloc[0])[:3])).reset_index()
n['channel'] = pd.Categorical(n.rmax.map(INV), categories=['Other IT','Reseller, supplier-only','Product in title','Reseller, product-confirmed','Vendor direct'])
n['homog'] = (n.rmax == n.rmin).astype(int)
n['c'] = n.c.astype(str).str[:2]
n['cpvg'] = n.cpvg.where(n.cpvg.map(n.cpvg.value_counts()) >= 200, 'oth')
n['logv'] = np.log(n.v.where(n.v > 0))
n['fw'] = n.fw.fillna(0)
lk = m[m.linked].copy(); lk['mdate'] = pd.to_datetime(lk.date.astype(str).str[:10], errors='coerce')
cnt = lk.groupby('ref').size(); first = lk.groupby('ref').mdate.min()
n['n_mod'] = n.key.map(cnt).fillna(0).astype(int); n['mod'] = (n.n_mod > 0).astype(int)
n['first_mod'] = n.key.map(first)
n['bk'] = pd.factorize(n.c + '|' + n.buyer.fillna('NA').str.lower())[0]
n.to_parquet('data/notices_mod.parquet', index=False)

desc = n.groupby('channel', observed=True).agg(notices=('key','size'), share_modified=('mod','mean'), mods_per_notice=('n_mod','mean'),
                                               homogeneous=('homog','mean'))
desc.to_csv('out/table2_descriptives.csv'); print(desc.round(4))
rows = []
def fit(sample, label, family='logit'):
    s = sample.dropna(subset=['logv']).copy()
    for fe in ['c','cpvg']:
        ok = s.groupby(fe)['mod'].agg(lambda z: min(z.sum(), (1-z).sum()) >= 5)
        s[fe] = s[fe].where(s[fe].map(ok), 'pooled')
    f = "{} ~ C(channel) + logv + nc + fw + C(c) + C(year) + C(cpvg)"
    if family == 'logit':
        r = smf.logit(f.format('mod'), data=s).fit(method='newton', maxiter=200, disp=0, cov_type='cluster', cov_kwds={'groups': s.bk})
    else:
        r = smf.poisson(f.format('n_mod'), data=s).fit(method='newton', maxiter=200, disp=0, cov_type='cluster', cov_kwds={'groups': s.bk})
    for c in ['Reseller, supplier-only','Product in title','Reseller, product-confirmed','Vendor direct']:
        k = f"C(channel)[T.{c}]"
        if k in r.params:
            lo, hi = np.exp(r.conf_int().loc[k])
            rows.append(dict(model=label, family=family, channel=c, ratio=np.exp(r.params[k]), lo=lo, hi=hi, p=r.pvalues[k], n=int(r.nobs),
                             converged=r.mle_retvals['converged']))
fit(n, 'all cohorts 2016-2025'); fit(n, 'all cohorts 2016-2025', 'poisson')
mature = n[(n.year >= 2017) & (n.year <= 2021)]
fit(mature, 'mature cohorts 2017-2021 (>=4y follow-up)'); fit(mature, 'mature cohorts 2017-2021 (>=4y follow-up)', 'poisson')
fit(n[n.homog == 1], 'homogeneous notices only')
fit(n[n.c.isin(set('AT BE BG HR CY CZ DK EE FI FR DE EL HU IE IT LV LT LU MT NL PL PT RO SK SI ES SE'.split()))], 'EU buyers')
R = pd.DataFrame(rows); R.to_csv('out/table2_models.csv', index=False)
pd.set_option('display.width', 220); print(R.round(4).to_string(index=False))

# Cox model: time from award publication to first linked modification, censored 31 Dec 2025; strata = buyer country
s = n.dropna(subset=['logv','date']).copy()
s['t0'] = pd.to_datetime(s.date); end = pd.Timestamp('2025-12-31')
s['event'] = (s.first_mod.notna() & (s.first_mod >= s.t0)).astype(int)
s['T'] = ((s.first_mod.where(s.event == 1, end) - s.t0).dt.days.clip(lower=1)) / 365.25
X = pd.get_dummies(s.channel, drop_first=True).astype(float)
X['logv'] = s.logv; X['nc'] = s.nc; X['fw'] = s.fw
X = pd.concat([X, pd.get_dummies(s.year.astype(str), prefix='y', drop_first=True).astype(float)], axis=1)
ph = PHReg(s['T'].values, X.values, status=s.event.values, strata=s.c.values).fit()
hr = pd.DataFrame({'HR': np.exp(ph.params), 'lo': np.exp(ph.conf_int()[:, 0]), 'hi': np.exp(ph.conf_int()[:, 1]), 'p': ph.pvalues}, index=X.columns)
hr.iloc[:4].to_csv('out/table2_cox.csv'); print(hr.iloc[:4].round(4))
# linkage completeness by buyer country
m['c'] = m.cty.astype(str).str.extract(r'([A-Z]{3})')[0]
lc = m.groupby('c').agg(notices=('pub','size'), with_ref=('has_ref','mean'), linked=('linked','mean')).round(3)
lc.to_csv('out/modif_linkage_by_country.csv')
