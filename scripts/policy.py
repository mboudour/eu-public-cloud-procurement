#!/usr/bin/env python3
"""Step 7: exploratory policy-event comparisons. Country-year panel of IT notices, EU-27 buyers.
Fixed eligible panel = the event country + 21 comparison countries. Placebos re-assign the event year to each comparison
country within the panel of the 21 comparison countries (the event country removed), so that every estimate uses the same
estimator on panels of identical composition. Two-sided placebo-in-space p = (1 + #{|b_placebo| >= |b_treated|}) / (1 + 21)."""
import warnings; warnings.filterwarnings('ignore')
import numpy as np, pandas as pd, statsmodels.formula.api as smf, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
EU = sorted('AT BE BG HR CY CZ DK EE FI FR DE EL HU IE IT LV LT LU MT NL PL PT RO SK SI ES SE'.split())
Nn = pd.read_parquet('data/notices_analysis.parquet', columns=['key', 'c', 'year', 'channel'])
Nn = Nn[Nn.c.isin(EU)].rename(columns={'c': 'b'})
Nn['vl'] = Nn.channel.isin(['Vendor direct', 'Reseller, product-confirmed', 'Product in title']).astype(int)
Nn['vd'] = (Nn.channel == 'Vendor direct').astype(int)
g = pd.read_parquet('data/geography.parquet', columns=['key', 'b', 'year', 'parent_sym', 'w'])
g = g[g.b.isin(EU)].copy(); g['nex'] = g.w * (~g.parent_sym.isin(EU))
ne = g.groupby(['b', 'year']).agg(nex=('nex', 'sum'), wn=('w', 'sum'))
P = Nn.groupby(['b', 'year']).agg(n=('vl', 'size'), vl=('vl', 'mean'), vd=('vd', 'mean')).join(ne)
P['nonEU'] = P.nex / P.wn; P = P.drop(columns=['nex', 'wn']).reset_index()
thin = P.groupby('b').n.min(); excluded_thin = sorted(set(thin[thin < 30].index) - {'NL', 'EL', 'FR', 'IT'})   # comparison countries only
P = P[~P.b.isin(excluded_thin)]
EVENTS = {'NL': 2019, 'EL': 2021, 'FR': 2022, 'IT': 2023}
controls = sorted(set(P.b) - set(EVENTS))
info = dict(eu27=len(EU), event_countries=list(EVENTS), excluded_thin_panels=excluded_thin, controls=controls, n_controls=len(controls))
print(info)
def est(panel, tc, y0, out, weighted=True):
    s = panel[panel.b.isin(controls + [tc])].copy(); s['post'] = ((s.b == tc) & (s.year >= y0)).astype(int)
    f = smf.wls(f"{out} ~ post + C(b) + C(year)", data=s, weights=s.n if weighted else np.ones(len(s))).fit()
    return f.params['post']
def placebo(panel, tc, y0, out, weighted=True):
    b = est(panel, tc, y0, out, weighted); pl = []
    for pc in controls:
        Q = panel[panel.b.isin(controls)].copy()          # fixed panel: the 21 comparison countries
        Q['b'] = Q.b.where(Q.b != pc, '__T')
        s = Q.copy(); s['post'] = ((s.b == '__T') & (s.year >= y0)).astype(int)
        pl.append(smf.wls(f"{out} ~ post + C(b) + C(year)", data=s, weights=s.n if weighted else np.ones(len(s))).fit().params['post'])
    pl = np.array(pl); k = int(np.sum(np.abs(pl) >= abs(b)))
    return b, k, (1 + k) / (1 + len(pl))
rows = []
for tc, y0 in EVENTS.items():
    for out in ['vl','vd','nonEU']:
        for w in [True, False]:
            b, k, p = placebo(P, tc, y0, out, w)
            rows.append(dict(country=tc, post_year=y0, outcome=out, weighted=w, estimate_pp=round(100*b,2), k_controls_as_large=k,
                             n_controls=len(controls), p_placebo=round(p,4)))
        # fake event two years earlier, pre-period only (pre-trend check)
        pre = P[P.year < y0]
        if pre.year.nunique() >= 4:
            b, k, p = placebo(pre, tc, y0 - 2, out, True)
            rows.append(dict(country=tc, post_year=f'{y0-2} (fake, pre-period only)', outcome=out, weighted=True, estimate_pp=round(100*b,2),
                             k_controls_as_large=k, n_controls=len(controls), p_placebo=round(p,4)))
R = pd.DataFrame(rows); R.to_csv('out/table4_policy.csv', index=False)
pd.set_option('display.width', 200); print(R.to_string(index=False))
# pre/post paths: treated country vs mean of controls (award-weighted)
fig, axes = plt.subplots(3, 4, figsize=(13, 8), sharex=True)
lab = {'vl': 'Vendor-linked share', 'vd': 'Vendor-direct share', 'nonEU': 'Non-EU parent share'}
cm = P[P.b.isin(controls)].groupby('year').apply(lambda s: pd.Series({o: np.average(s[o], weights=s.n) for o in lab}))
for j, (tc, y0) in enumerate(EVENTS.items()):
    t = P[P.b == tc].set_index('year')
    for i, o in enumerate(lab):
        ax = axes[i, j]; ax.plot(cm.index, 100*cm[o], color='0.5', label='controls (mean)'); ax.plot(t.index, 100*t[o], color='#a5432a', label=tc)
        ax.axvline(y0 - 0.5, ls='--', color='k', lw=0.8)
        if i == 0: ax.set_title(f'{tc} (first post year {y0})', fontsize=10)
        if j == 0: ax.set_ylabel(lab[o] + ' (%)', fontsize=9)
        ax.tick_params(labelsize=8)
axes[0, 0].legend(fontsize=8); fig.tight_layout(); fig.savefig('out/figS_policy_paths.pdf'); fig.savefig('out/figS_policy_paths.png', dpi=200)
import json; json.dump(info, open('out/policy_design.json','w'), indent=1)
