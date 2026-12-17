import warnings; warnings.filterwarnings('ignore')
import numpy as np, pandas as pd, statsmodels.formula.api as smf, sys
exec(open('scripts/competition.py').read().split("# descriptives and missingness")[0])
EU = set('AT BE BG HR CY CZ DK EE FI FR DE EL HU IE IT LV LT LU MT NL PL PT RO SK SI ES SE'.split())
def fit(s, y, label):
    s = s.dropna(subset=[y, 'logv']).copy()
    for fe in ['c','cpvg','btype','year']:
        var = s.groupby(fe)[y].agg(lambda z: min(z.sum(), (1 - z).sum()) >= 5)
        s[fe] = s[fe].astype(str).where(s[fe].map(var).fillna(False).astype(bool), 'pooled')
    s['chan'] = pd.Categorical(s.chan.astype(str), categories=[c for c in ORDER if c in set(s.chan.astype(str))])
    m = smf.logit(f"{y} ~ C(chan) + C(c) + C(year) + C(cpvg) + C(btype) + logv", data=s).fit(method='newton', maxiter=200, disp=0,
                  cov_type='cluster', cov_kwds={'groups': pd.factorize(s.buyer)[0]})
    out = {c: (round(np.exp(m.params[f"C(chan)[T.{c}]"]), 2), tuple(np.round(np.exp(m.conf_int().loc[f"C(chan)[T.{c}]"].values),2)), float("%.2g" % m.pvalues[f"C(chan)[T.{c}]"])) for c in ORDER[1:] if f'C(chan)[T.{c}]' in m.params}
    print(label, y, int(m.nobs), m.mle_retvals['converged'], out, flush=True)
which = sys.argv[1]
if which == 'eu':
    for y in ['noncomp','single_comp']: fit(d[d.c.isin(EU)], y, 'EU buyers')
elif which == 'legacy':
    for y in ['noncomp','single_comp']: fit(d[d.format == 'legacy'], y, 'legacy 2016-2023')
elif which == 'wide':
    w = pd.read_parquet('data/contracts_classified.parquet', columns=['win_reseller_wide'])
    d['chan'] = d.chan.astype(str); d.loc[(w.win_reseller_wide.values == 1) & (d.chan == 'Other IT'), 'chan'] = 'Reseller, supplier-only'
    print('moved', int(((w.win_reseller_wide.values == 1)).sum()))
    for y in ['noncomp','single_comp']: fit(d, y, 'wide reseller list')
elif which == 'cloud':
    c = pd.read_parquet('data/contracts_classified.parquet', columns=['cloud_title_only'])
    s = d[c.cloud_title_only.values == 1].copy()
    s['chan'] = np.where(s.chan.astype(str).isin(['Vendor direct','Reseller, product-confirmed','Product in title']), 'Vendor-linked',
                         np.where(s.chan.astype(str) == 'Other IT', 'Other IT', 'drop'))
    s = s[s.chan != 'drop']; ORDER[:] = ['Other IT', 'Vendor-linked']
    print(s.groupby('chan')[['noncomp','single_comp']].mean().round(3), s.chan.value_counts().to_dict())
    for y in ['noncomp','single_comp']: fit(s, y, 'cloud subset')
elif which == 'cloud_channels':
    c = pd.read_parquet('data/contracts_classified.parquet', columns=['cloud_title_only'])
    s = d[c.cloud_title_only.values == 1].copy()
    print(s.groupby(s.chan.astype(str))[['noncomp','single_comp']].agg(['mean','count']).round(3))
    for y in ['noncomp','single_comp']:
        try: fit(s, y, 'cloud by channel')
        except Exception as e: print('fail', y, e)
