#!/usr/bin/env python3
"""Step 4: competition models. Logit with country, year, CPV-group and buyer-type FE (buyer-clustered SE),
odds ratios with 95% CI and average marginal effects; LPM with buyer fixed effects; single bidding within competitive procedures."""
import warnings; warnings.filterwarnings('ignore')
import numpy as np, pandas as pd, statsmodels.formula.api as smf, statsmodels.api as sm
d = pd.read_parquet('data/contracts_classified.parquet',
        columns=['channel','procedure','n_offers','value_eur','buyer_country','year','cpv','buyer_type','buyer_name','framework','format'])
NONCOMP = {'NOC','NIP','AWP','NOP','neg-wo-call'}
COMP = {'OPE','RES','NIC','COD','INP','open','restricted','neg-w-call','comp-dial','innovation','comp-tend'}
d['noncomp'] = np.where(d.procedure.isin(NONCOMP), 1, np.where(d.procedure.isin(COMP), 0, np.nan))
d['competitive_proc'] = d.procedure.isin(COMP)
d['single'] = (d.n_offers == 1).astype(float).where(d.n_offers.notna() & (d.n_offers > 0))
d['single_comp'] = d.single.where(d.competitive_proc)
v = d.value_eur.where((d.value_eur > 1000) & (d.value_eur < 5e9))        # plausibility filter
d['logv'] = np.log(v)
d['c'] = d.buyer_country.astype(str).str[:2]
d['cpvg'] = d.cpv.astype(str).str[:3]
d['cpvg'] = d.cpvg.where(d.cpvg.map(d.cpvg.value_counts()) >= 200, 'oth')
BT = {'1':'central','N':'central','cga':'central','body-pl-cga':'central','pub-undert-cga':'central','org-sub-cga':'central',
      '3':'regional_local','R':'regional_local','la':'regional_local','ra':'regional_local','body-pl-la':'regional_local',
      'body-pl-ra':'regional_local','pub-undert-la':'regional_local','pub-undert-ra':'regional_local','org-sub-la':'regional_local',
      '6':'public_law_body','body-pl':'public_law_body','4':'utility','pub-undert':'utility','spec-rights-entity':'utility',
      '5':'eu_international','5A':'eu_international','eu-ins-bod-ag':'eu_international','int-org':'eu_international'}
d['btype'] = d.buyer_type.map(BT).fillna('other')
d['buyer'] = d.c + '|' + d.buyer_name.fillna('NA').str.lower().str.replace(r'[^a-z0-9]','',regex=True).str[:40]
ORDER = ['Other IT','Product in title','Reseller, product-confirmed','Reseller, supplier-only','Vendor direct']
d['chan'] = pd.Categorical(d.channel, categories=ORDER)

# descriptives and missingness
desc = d.groupby('channel').agg(awards=('channel','size'), noncomp=('noncomp','mean'), single=('single','mean'),
        single_in_competitive=('single_comp','mean'), miss_procedure=('noncomp', lambda s: s.isna().mean()),
        miss_offers=('single', lambda s: s.isna().mean()), miss_value=('logv', lambda s: s.isna().mean()),
        competitive_share=('competitive_proc','mean')).reindex(ORDER)
desc.to_csv('out/table1_descriptives.csv'); print(desc.round(3).to_string())
pd.crosstab([d.year, d.format], d.single.isna()).to_csv('out/missing_offers_year_format.csv')

rows = []
def logit(y, with_value=True, sample=None, label=''):
    s = d if sample is None else sample
    s = s.dropna(subset=[y] + (['logv'] if with_value else [])).copy()
    for fe in ['c', 'cpvg', 'btype', 'year']:          # pool FE levels with no outcome variation (quasi-separation)
        var = s.groupby(fe)[y].agg(lambda z: z.nunique() > 1 and min(z.sum(), (1 - z).sum()) >= 5)
        bad = set(var[~var].index); s[fe] = s[fe].astype(str).where(~s[fe].astype(str).isin({str(b) for b in bad}), 'pooled')
    f = f"{y} ~ C(chan) + C(c) + C(year) + C(cpvg) + C(btype)" + (" + logv" if with_value else "")
    m = smf.logit(f, data=s).fit(method='newton', maxiter=200, disp=0, cov_type='cluster',
                                 cov_kwds={'groups': pd.factorize(s.buyer)[0]})
    base = s.copy(); base['chan'] = pd.Categorical(['Other IT'] * len(s), categories=ORDER)
    p0 = m.predict(base).mean()
    ame = {}
    for c in ORDER[1:]:
        t = s.copy(); t['chan'] = pd.Categorical([c] * len(s), categories=ORDER)
        ame[c] = m.predict(t).mean() - p0
    for c in ORDER[1:]:
        k = f"C(chan)[T.{c}]"
        if k not in m.params: continue
        lo, hi = np.exp(m.conf_int().loc[k])
        rows.append(dict(model=label, outcome=y, channel=c, OR=np.exp(m.params[k]), OR_lo=lo, OR_hi=hi, p=m.pvalues[k],
                         AME_pp=100*ame[c], base_prob=p0, n=int(m.nobs), converged=m.mle_retvals['converged']))
def lpm_buyer_fe(y, label):
    s = d.dropna(subset=[y]).copy()
    X = pd.get_dummies(s.chan, drop_first=True).astype(float)
    Z = pd.get_dummies(s.year.astype(str), drop_first=True).astype(float)
    M = pd.concat([X, Z], axis=1); M['y'] = s[y].values
    g = s.buyer.values
    Md = M - M.groupby(g).transform('mean')                       # within-buyer transformation
    keep = M.groupby(g)['y'].transform('size') > 1
    Md = Md[keep.values]; gg = pd.factorize(g[keep.values])[0]
    r = sm.OLS(Md['y'], Md.drop(columns='y')).fit(cov_type='cluster', cov_kwds={'groups': gg})
    for c in ORDER[1:]:
        if c in r.params:
            lo, hi = r.conf_int().loc[c]
            rows.append(dict(model=label, outcome=y, channel=c, LPM_pp=100*r.params[c], LPM_lo_pp=100*lo, LPM_hi_pp=100*hi,
                             p=r.pvalues[c], n=int(keep.sum())))
logit('noncomp', True, label='logit_FE_value'); print('done 1', flush=True)
logit('noncomp', False, label='logit_FE_novalue'); print('done 2', flush=True)
logit('single', True, label='logit_FE_value'); print('done 3', flush=True)
logit('single_comp', True, label='logit_FE_value_competitive_only'); print('done 4', flush=True)
lpm_buyer_fe('noncomp', 'LPM_buyerFE'); lpm_buyer_fe('single_comp', 'LPM_buyerFE_competitive_only'); print('done 5', flush=True)
R = pd.DataFrame(rows); R.to_csv('out/table1_models.csv', index=False)
pd.set_option('display.width', 250); print(R.round(4).to_string(index=False))
