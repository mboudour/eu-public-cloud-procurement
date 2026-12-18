#!/usr/bin/env python3
"""Step 3. Competition at notice level (Table 1, Table 5 and robustness).
Outcomes: non-competitive procedure; single offer (largest reported number of offers = 1) in any procedure;
single offer within competitive procedures. Logit with fixed effects for buyer country, year, CPV group and buyer type,
log notice value with a missing-value indicator; standard errors clustered by buyer entity; odds ratios and average
marginal effects. Linear probability models with buyer fixed effects."""
import warnings, json, sys; warnings.filterwarnings('ignore')
import numpy as np, pandas as pd, statsmodels.formula.api as smf, statsmodels.api as sm
N = pd.read_parquet('data/notices_classified.parquet')
KEEP_TEXT = len(sys.argv) > 1 and sys.argv[1] == 'visibility'
if not KEEP_TEXT and len(sys.argv) > 1 and sys.argv[1] != 'main':
    N = N.drop(columns=['text', 'description', 'lot_titles', 'notice_title', 'notice_title_eng', 'cpv_all'])
NONCOMP = {'NOC', 'AWP', 'NOP', 'neg-wo-call'}          # NIP = negotiated procedure with prior publication (competitive)
COMP = {'OPE', 'RES', 'NIC', 'NIP', 'COD', 'INP', 'open', 'restricted', 'neg-w-call', 'comp-dial', 'innovation', 'comp-tend'}
EU = set('AT BE BG HR CY CZ DK EE FI FR DE EL HU IE IT LV LT LU MT NL PL PT RO SK SI ES SE'.split())
N['noncomp'] = np.where(N.procedure.isin(NONCOMP), 1, np.where(N.procedure.isin(COMP), 0, np.nan))
N['competitive_proc'] = N.procedure.isin(COMP)
N['single'] = (N.n_offers_max == 1).astype(float).where(N.n_offers_max.notna() & (N.n_offers_max > 0))
N['single_comp'] = N.single.where(N.competitive_proc)
v = N.value_eur.where((N.value_eur > 1000) & (N.value_eur < 5e9))
N['v_miss'] = v.isna().astype(int); N['logv'] = np.log(v).fillna(np.log(v).mean())
N['c'] = N.buyer_country.astype(str).str[:2]
N['cpvg'] = N.cpv.astype(str).str[:3]; N['cpvg'] = N.cpvg.where(N.cpvg.map(N.cpvg.value_counts()) >= 200, 'oth')
BT = {'1':'central','N':'central','cga':'central','body-pl-cga':'central','pub-undert-cga':'central','org-sub-cga':'central',
      '3':'regional_local','R':'regional_local','la':'regional_local','ra':'regional_local','body-pl-la':'regional_local',
      'body-pl-ra':'regional_local','pub-undert-la':'regional_local','pub-undert-ra':'regional_local','org-sub-la':'regional_local',
      '6':'public_law_body','body-pl':'public_law_body','4':'utility','pub-undert':'utility','spec-rights-entity':'utility',
      '5':'eu_international','5A':'eu_international','eu-ins-bod-ag':'eu_international','int-org':'eu_international'}
N['btype'] = N.buyer_type.astype(str).map(BT).fillna('other')
ORDER = ['Other IT', 'Product in title', 'Reseller, product-confirmed', 'Reseller, supplier-only', 'Vendor direct']
N['chan'] = pd.Categorical(N.channel, categories=ORDER)
N.drop(columns=[c for c in ['text', 'description', 'lot_titles', 'notice_title', 'notice_title_eng', 'cpv_all'] if c in N]).to_parquet('data/notices_analysis.parquet', index=False)

desc = N.groupby('channel').agg(notices=('key', 'size'), noncomp=('noncomp', 'mean'), single=('single', 'mean'),
        single_in_competitive=('single_comp', 'mean'), competitive_share=('competitive_proc', 'mean'),
        miss_procedure=('noncomp', lambda s: s.isna().mean()), miss_offers=('single', lambda s: s.isna().mean()),
        miss_value=('v_miss', 'mean'), multi_winner=('n_winners', lambda s: (s > 1).mean())).reindex(ORDER)

def logit(d, y, label, with_value=True, order=ORDER):
    s = d.dropna(subset=[y]).copy()
    s['chan'] = pd.Categorical(s.chan.astype(str), categories=order)
    for fe in ['c', 'cpvg', 'btype', 'year']:
        var = s.groupby(fe)[y].agg(lambda z: z.nunique() > 1 and min(z.sum(), (1 - z).sum()) >= 5)
        bad = {str(b) for b in var[~var].index}
        s[fe] = s[fe].astype(str).where(~s[fe].astype(str).isin(bad), 'pooled')
    f = f"{y} ~ C(chan) + C(c) + C(year) + C(cpvg) + C(btype)" + (" + logv + v_miss" if with_value else "")
    mdl = smf.logit(f, data=s)
    m = mdl.fit(method='newton', maxiter=300, disp=0, cov_type='cluster', cov_kwds={'groups': s.buyer.values})
    if not m.mle_retvals['converged']:
        m = mdl.fit(start_params=m.params, method='bfgs', maxiter=5000, gtol=1e-6, disp=0, cov_type='cluster', cov_kwds={'groups': s.buyer.values})
    base = s.copy(); base['chan'] = pd.Categorical([order[0]] * len(s), categories=order); p0 = m.predict(base).mean()
    rows = []
    for c in order[1:]:
        k = f"C(chan)[T.{c}]"
        if k not in m.params: continue
        t = s.copy(); t['chan'] = pd.Categorical([c] * len(s), categories=order)
        lo, hi = np.exp(m.conf_int().loc[k])
        rows.append(dict(model=label, outcome=y, channel=c, OR=np.exp(m.params[k]), OR_lo=lo, OR_hi=hi, p=m.pvalues[k],
                         AME_pp=100 * (m.predict(t).mean() - p0), base_prob=p0, n=int(m.nobs), n_channel=int((s.chan == c).sum()),
                         converged=m.mle_retvals['converged']))
    return rows

def lpm_buyer_fe(d, y, label):
    s = d.dropna(subset=[y]).copy()
    X = pd.get_dummies(s.chan, drop_first=True).astype(float)
    Z = pd.get_dummies(s.year.astype(str), drop_first=True).astype(float)
    M = pd.concat([X, Z], axis=1); M['y'] = s[y].values; g = s.buyer.values
    keep = (M.groupby(g)['y'].transform('size') > 1).values
    Md = (M - M.groupby(g).transform('mean'))[keep]
    r = sm.OLS(Md['y'], Md.drop(columns='y')).fit(cov_type='cluster', cov_kwds={'groups': pd.factorize(g[keep])[0]})
    rows = []
    for c in ORDER[1:]:
        if c in r.params:
            lo, hi = r.conf_int().loc[c]
            rows.append(dict(model=label, outcome=y, channel=c, LPM_pp=100 * r.params[c], LPM_lo_pp=100 * lo, LPM_hi_pp=100 * hi,
                             p=r.pvalues[c], n=int(keep.sum())))
    return rows

which = sys.argv[1] if len(sys.argv) > 1 else 'main'
if which == 'main':
    desc.to_csv('out/table1_descriptives.csv'); print(desc.round(3).to_string())
    R = []
    for y in ['noncomp', 'single', 'single_comp']:
        R += logit(N, y, 'logit_FE'); print('done', y, flush=True)
    R += logit(N, 'noncomp', 'logit_FE_novalue', with_value=False)
    R += logit(N, 'single_comp', 'logit_FE_novalue', with_value=False)
    R += lpm_buyer_fe(N, 'noncomp', 'LPM_buyerFE'); R += lpm_buyer_fe(N, 'single_comp', 'LPM_buyerFE')
    R = pd.DataFrame(R); R.to_csv('out/table1_models.csv', index=False)
    pd.set_option('display.width', 250); print(R.round(4).to_string(index=False))
elif which == 'robust':
    R = []
    def wide():
        W = N.copy(); W['chan'] = W.chan.astype(str)
        W.loc[(W.chan == 'Other IT') & (W.win_reseller_wide == 1), 'chan'] = 'Reseller, supplier-only'
        return W
    samples = {'EU buyers': lambda: N[N.c.isin(EU)], 'legacy notices 2016-2023': lambda: N[N.format == 'legacy'],
               'eForms notices': lambda: N[N.format == 'eforms'], 'single-winner notices': lambda: N[N.n_winners == 1],
               'notices with title text': lambda: N[N.has_text == 1], 'excluding 2016': lambda: N[N.year >= 2017],
               'wide reseller list': wide}
    for lab, fn in samples.items():
        s_ = fn()
        for y in ['noncomp', 'single_comp']:
            R += logit(s_, y, lab)
        del s_; import gc; gc.collect()
        print('done', lab, flush=True)
    R = pd.DataFrame(R); R.to_csv('out/robustness_competition.csv', index=False)
    print(R[['model', 'outcome', 'channel', 'OR', 'OR_lo', 'OR_hi', 'p', 'n']].round(3).to_string(index=False))
elif which in ('cloud', 'cloud_generic'):
    Cl = N[N[which] == 1].copy()
    cd = Cl.groupby('channel').agg(notices=('key', 'size'), noncomp=('noncomp', 'mean'), single_in_competitive=('single_comp', 'mean'),
                                  n_noncomp=('noncomp', 'count'), n_single_comp=('single_comp', 'count')).reindex(ORDER)
    R = []
    for y in ['noncomp', 'single_comp']:
        R += logit(Cl, y, 'cloud by channel')
    P = Cl.copy(); P['chan'] = np.where(P.channel.isin(['Vendor direct', 'Reseller, product-confirmed', 'Product in title']), 'Vendor-linked',
                                       np.where(P.channel == 'Other IT', 'Other IT', 'drop'))
    P = P[P.chan != 'drop']
    for y in ['noncomp', 'single_comp']:
        R += logit(P, y, 'cloud pooled', order=['Other IT', 'Vendor-linked'])
    R = pd.DataFrame(R); suf = '' if which == 'cloud' else '_generic'
    cd.to_csv(f'out/table5_cloud_descriptives{suf}.csv'); R.to_csv(f'out/table5_cloud_models{suf}.csv', index=False)
    print(cd.round(3).to_string()); print(R[['model', 'outcome', 'channel', 'OR', 'OR_lo', 'OR_hi', 'p', 'n', 'n_channel']].round(3).to_string(index=False))
elif which == 'visibility':
    # Do candidate omissions (other-IT eForms notices whose description names a vendor product) differ in procedure?
    e = N[(N.format == 'eforms') & (N.description.fillna('').str.len() > 20)].copy()
    o = e[e.channel == 'Other IT'].copy(); o['cand'] = (o.desc_vendor != '').astype(int)
    tab = dict(n_other=len(o), candidates=int(o.cand.sum()),
               cand_share_noncomp=float(o[o.noncomp == 1].cand.mean()), cand_share_comp=float(o[o.noncomp == 0].cand.mean()),
               noncomp_rate_candidates=float(o[o.cand == 1].noncomp.mean()), noncomp_rate_noncandidates=float(o[o.cand == 0].noncomp.mean()),
               single_comp_rate_candidates=float(o[o.cand == 1].single_comp.mean()), single_comp_rate_noncandidates=float(o[o.cand == 0].single_comp.mean()))
    # re-estimate with candidates moved into a separate category
    order2 = ORDER + ['Product in description only']
    e2 = e.copy(); e2['chan'] = e2.channel.where(~((e2.channel == 'Other IT') & (e2.desc_vendor != '')), 'Product in description only')
    R = []
    for y in ['noncomp', 'single_comp']:
        R += logit(e, y, 'eForms, original classification')
        R += logit(e2, y, 'eForms, candidates separated', order=order2)
    R = pd.DataFrame(R); R.to_csv('out/visibility_check.csv', index=False)
    json.dump(tab, open('out/visibility_check.json', 'w'), indent=1); print(tab)
    print(R[['model', 'outcome', 'channel', 'OR', 'OR_lo', 'OR_hi', 'p', 'n']].round(3).to_string(index=False))
