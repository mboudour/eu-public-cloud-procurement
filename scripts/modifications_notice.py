#!/usr/bin/env python3
"""Step 4. Linked published modification notices (Table 2). Notice-level logit and Poisson with country, award-year and
CPV-group fixed effects, log notice value (+ missing indicator), non-competitive and framework indicators; buyer-clustered SE.
Cox models (time to first linked modification, strata = buyer country) with buyer-clustered (robust) covariance."""
import warnings; warnings.filterwarnings('ignore')
import numpy as np, pandas as pd, statsmodels.formula.api as smf
from statsmodels.duration.hazard_regression import PHReg
N = pd.read_parquet('data/notices_analysis.parquet')
M = pd.read_parquet('data/modif_links.parquet')
keys = set(N.key)
M['linked_v5'] = M.ref.isin(keys)
lk = M[M.linked_v5].copy(); lk['mdate'] = pd.to_datetime(lk.date.astype(str).str[:10], errors='coerce')
N['n_mod'] = N.key.map(lk.groupby('ref').size()).fillna(0).astype(int); N['mod'] = (N.n_mod > 0).astype(int)
N['first_mod'] = N.key.map(lk.groupby('ref').mdate.min())
N['nc'] = N.noncomp.fillna(0); N['fw'] = N.framework.fillna(0)
ORDER = ['Other IT', 'Reseller, supplier-only', 'Product in title', 'Reseller, product-confirmed', 'Vendor direct']
N['channel5'] = pd.Categorical(N.channel, categories=ORDER)
EU = set('AT BE BG HR CY CZ DK EE FI FR DE EL HU IE IT LV LT LU MT NL PL PT RO SK SI ES SE'.split())
flow = M.groupby(['year', 'format']).agg(notices=('pub', 'size'), with_reference=('has_ref', 'sum'), linked=('linked_v5', 'sum')).reset_index()
flow.to_csv('out/modif_linkage_flow.csv', index=False)
print('modification notices', len(M), 'with ref', int(M.has_ref.sum()), 'linked', int(M.linked_v5.sum()))
desc = N.groupby('channel5', observed=True).agg(notices=('key', 'size'), share_modified=('mod', 'mean'), mods_per_notice=('n_mod', 'mean'))
desc.to_csv('out/table2_descriptives.csv'); print(desc.round(4))
rows = []
def fit(s, label, family='logit'):
    s = s.copy()
    for fe in ['c', 'cpvg']:
        ok = s.groupby(fe)['mod'].agg(lambda z: min(z.sum(), (1 - z).sum()) >= 5)
        s[fe] = s[fe].where(s[fe].map(ok), 'pooled')
    f = "{} ~ C(channel5) + logv + v_miss + nc + fw + C(c) + C(year) + C(cpvg)"
    mod = smf.logit if family == 'logit' else smf.poisson
    r = mod(f.format('mod' if family == 'logit' else 'n_mod'), data=s).fit(method='newton', maxiter=300, disp=0,
                                                                          cov_type='cluster', cov_kwds={'groups': s.buyer.values})
    for c in ORDER[1:]:
        k = f"C(channel5)[T.{c}]"
        if k in r.params:
            lo, hi = np.exp(r.conf_int().loc[k])
            rows.append(dict(model=label, family=family, channel=c, ratio=np.exp(r.params[k]), lo=lo, hi=hi, p=r.pvalues[k],
                             n=int(r.nobs), n_channel=int((s.channel5 == c).sum()), converged=r.mle_retvals['converged']))
mature = N[(N.year >= 2017) & (N.year <= 2021)]
fit(N, 'all cohorts'); fit(N, 'all cohorts', 'poisson')
fit(mature, 'cohorts 2017-2021'); fit(mature, 'cohorts 2017-2021', 'poisson')
fit(N[N.n_winners == 1], 'single-winner notices'); fit(N[N.c.isin(EU)], 'EU buyers')
R = pd.DataFrame(rows); R.to_csv('out/table2_models.csv', index=False)
pd.set_option('display.width', 220); print(R.round(4).to_string(index=False))

def cox(s, label):
    s = s.dropna(subset=['date']).copy(); s['t0'] = pd.to_datetime(s.date); end = pd.Timestamp('2025-12-31')
    s['event'] = (s.first_mod.notna() & (s.first_mod >= s.t0)).astype(int)
    s['T'] = ((s.first_mod.where(s.event == 1, end) - s.t0).dt.days.clip(lower=1)) / 365.25
    X = pd.get_dummies(s.channel5, drop_first=True).astype(float)
    X['logv'] = s.logv; X['v_miss'] = s.v_miss; X['nc'] = s.nc; X['fw'] = s.fw
    X = pd.concat([X, pd.get_dummies(s.year.astype(str), prefix='y', drop_first=True).astype(float)], axis=1)
    ph = PHReg(s['T'].values, X.values, status=s.event.values, strata=s.c.values).fit()
    # buyer-clustered sandwich covariance from score residuals: V (sum_g U_g U_g') V
    U = np.nan_to_num(ph.score_residuals); V = ph.cov_params()
    Ug = pd.DataFrame(U).groupby(s.buyer.values).sum().values
    se = np.sqrt(np.diag(V @ (Ug.T @ Ug) @ V))
    from scipy.stats import norm
    z = ph.params / se; p = 2 * norm.sf(np.abs(z))
    return pd.DataFrame({'model': label, 'HR': np.exp(ph.params), 'lo': np.exp(ph.params - 1.96 * se), 'hi': np.exp(ph.params + 1.96 * se), 'p': p,
                         'n': len(s), 'events': int(s.event.sum())}, index=X.columns).iloc[:4]
H = pd.concat([cox(N, 'Cox, all cohorts'), cox(mature, 'Cox, cohorts 2017-2021')])
H.to_csv('out/table2_cox.csv'); print(H.round(4))
N[['key', 'mod', 'n_mod', 'first_mod']].to_parquet('data/notice_mods.parquet', index=False)
# linkage completeness by buyer country of the modification notice
M['c'] = M.cty.astype(str).str.extract(r'([A-Z]{3})')[0]
M.groupby('c').agg(notices=('pub', 'size'), with_ref=('has_ref', 'mean'), linked=('linked_v5', 'mean')).round(3).to_csv('out/modif_linkage_by_country.csv')
