#!/usr/bin/env python3
"""Step 5. Recurrence of buyer-supplier ties (Section 5.3).
Ties are built from notice-winner pairs; suppliers are resolved to entities in the same way for all suppliers
(dictionary groups collapsed; otherwise Unicode-preserving normalised names without legal forms).
A tie is first observed in year t (2017-2022) if the buyer has no earlier notice won by the same supplier entity since 2016.
Tie channel = channel of the tie's earliest notice (same-day notices: highest-ranked channel).
Outcome: the buyer awards another notice to the same supplier entity in t+1..t+3. Sample: buyers with at least one
notice in t+1..t+3 (the estimand is recurrence conditional on continued IT procurement).
Controls: log value of the earliest notice (missing indicator), log number of the tie's notices in year t, country and year FE;
second specification adds log(1+degree) of supplier and buyer computed over years < t. Buyer-clustered SE."""
import warnings, sys, json; warnings.filterwarnings('ignore')
sys.path.insert(0, 'scripts')
import numpy as np, pandas as pd, statsmodels.formula.api as smf
from common import supplier_entity
N = pd.read_parquet('data/notices_analysis.parquet', columns=['key', 'year', 'date', 'buyer', 'c', 'channel', 'value_eur', 'product_vendor', 'n_winners'])
W = pd.read_parquet('data/notice_winners_classified.parquet', columns=['key', 'winner_name'])
W['sup'] = W.winner_name.map(supplier_entity); W = W[W.sup.str.len() > 2]
D = W.merge(N, on='key')
RANK = {'Other IT': 0, 'Reseller, supplier-only': 1, 'Product in title': 2, 'Reseller, product-confirmed': 3, 'Vendor direct': 4}
D['r'] = D.channel.map(RANK); D['date'] = pd.to_datetime(D.date)
D = D.sort_values(['buyer', 'sup', 'date', 'r'], ascending=[True, True, True, False])
T = D.groupby(['buyer', 'sup']).agg(t=('year', 'min'), first_date=('date', 'first'), chan=('channel', 'first'),
                                    v=('value_eur', 'first'), c=('c', 'first'), nw=('n_winners', 'first')).reset_index()
yrs = D.groupby(['buyer', 'sup']).year.apply(lambda s: sorted(set(s))).rename('yrs')
T = T.merge(yrs, left_on=['buyer', 'sup'], right_index=True)
T['n_t'] = [None] * len(T)
cnt = D.groupby(['buyer', 'sup', 'year']).key.nunique()
T['n_t'] = [cnt.get((b, s, t), 1) for b, s, t in zip(T.buyer, T.sup, T.t)]
T['repeat3'] = [int(any(t < y <= t + 3 for y in ys)) for t, ys in zip(T.t, T.yrs)]
active = D.groupby('buyer').year.apply(set)
T['active'] = [int(any(t < y <= t + 3 for y in active[b])) for b, t in zip(T.buyer, T.t)]
# prior degree (years before t)
def prior_degree(node, other):
    P = D[[node, other, 'year']].drop_duplicates()
    out = {}
    for t in range(2017, 2023):
        out[t] = P[P.year < t].groupby(node)[other].nunique()
    return out
sd, bd = prior_degree('sup', 'buyer'), prior_degree('buyer', 'sup')
Pc = D[['sup', 'c', 'buyer', 'year']].drop_duplicates()
sdc = {t: Pc[Pc.year < t].groupby(['sup', 'c']).buyer.nunique() for t in range(2017, 2023)}   # supplier degree within the buyer's country
S = T[(T.t >= 2017) & (T.t <= 2022) & (T.active == 1)].copy()
S['ldeg_sup'] = np.log1p([sd[t].get(s, 0) for s, t in zip(S.sup, S.t)])
S['ldeg_buy'] = np.log1p([bd[t].get(b, 0) for b, t in zip(S.buyer, S.t)])
S['deg_sup_c'] = [sdc[t].get((s_, c_), 0) for s_, c_, t in zip(S.sup, S.c, S.t)]
S['deg_buy'] = [bd[t].get(b, 0) for b, t in zip(S.buyer, S.t)]
cut = lambda x: pd.cut(x, [-1, 0, 1, 4, 9, 24, 99, 10**7], labels=['0', '1', '2-4', '5-9', '10-24', '25-99', '100+']).astype(str)
S['bin_sup_c'] = cut(S.deg_sup_c); S['bin_buy'] = cut(S.deg_buy)
v = S.v.where((S.v > 1000) & (S.v < 5e9)); S['v_miss'] = v.isna().astype(int); S['logv'] = np.log(v).fillna(np.log(v).mean())
S['logn'] = np.log(S.n_t.astype(float))
ORDER = ['Other IT', 'Product in title', 'Reseller, product-confirmed', 'Reseller, supplier-only', 'Vendor direct']
S['chan'] = pd.Categorical(S.chan, categories=ORDER)
desc = S.groupby('chan', observed=True).agg(ties=('repeat3', 'size'), recur=('repeat3', 'mean')).reindex(ORDER)
desc.to_csv('out/table3_persistence_desc.csv'); print(desc.round(3))
rows = []
def fit(s, extra, label):
    m = smf.logit("repeat3 ~ C(chan) + logv + v_miss + logn + C(c) + C(t)" + extra, data=s).fit(
        method='newton', maxiter=300, disp=0, cov_type='cluster', cov_kwds={'groups': s.buyer.values})
    for c in ORDER[1:]:
        k = f"C(chan)[T.{c}]"
        if k in m.params:
            lo, hi = np.exp(m.conf_int().loc[k])
            rows.append(dict(model=label, channel=c, OR=np.exp(m.params[k]), lo=lo, hi=hi, p=m.pvalues[k], n=int(m.nobs)))
s = S.copy(); s['c'] = s.c.where(s.c.map(s.c.value_counts()) >= 50, 'oth')
fit(s, '', 'no degree'); fit(s, ' + ldeg_sup + ldeg_buy', 'prior degree')
fit(s, ' + C(bin_sup_c) + C(bin_buy)', 'within-country supplier degree, binned')
cs = s[s.deg_sup_c >= 10]
fit(cs, ' + C(bin_sup_c) + C(bin_buy)', 'common support: supplier within-country prior degree >= 10')
fit(s[s.nw == 1], '', 'no degree, single-winner first notices'); fit(s[s.nw == 1], ' + C(bin_sup_c) + C(bin_buy)', 'binned degree, single-winner first notices')
sup_tab = S.groupby('chan', observed=True).deg_sup_c.describe(percentiles=[.1, .5, .9]).round(1); sup_tab.to_csv('out/persistence_degree_support.csv'); print(sup_tab)
s2 = s[s.t >= 2019]
fit(s2, '', 'no degree, first observed 2019-2022'); fit(s2, ' + ldeg_sup + ldeg_buy', 'prior degree, first observed 2019-2022')
R = pd.DataFrame(rows); R.to_csv('out/table3_persistence_models.csv', index=False); print(R.round(3).to_string(index=False))

# vendor-level recurrence and benchmark: recurrence of the same underlying vendor / same supplier group for the buyer
rec = []
VL = N[N.channel.isin(['Vendor direct', 'Reseller, product-confirmed', 'Product in title'])]
for vnd in ['Microsoft', 'Oracle', 'AWS', 'Google']:
    x = VL[VL.product_vendor == vnd].groupby('buyer').year.apply(lambda s: sorted(set(s)))
    act = N.groupby('buyer').year.apply(set)
    ok = [(b, ys[0]) for b, ys in x.items() if 2017 <= ys[0] <= 2022 and any(ys[0] < y <= ys[0] + 3 for y in act[b])]
    k = sum(any(t < y <= t + 3 for y in x[b]) for b, t in ok)
    rec.append(dict(kind='vendor (any supplier)', name=vnd, buyers=len(ok), recur=k / len(ok) if ok else np.nan))
G = D[D.sup.str.startswith('G:')]
top = G[~G.sup.str.contains('microsoft|oracle|amazon|google|software|crayon|bechtle|insight|atea|computacenter|cancom|scc|specialist', regex=True)].groupby('sup').buyer.nunique().nlargest(8).index
act = N.groupby('buyer').year.apply(set)
for g in top:
    x = G[G.sup == g].groupby('buyer').year.apply(lambda s: sorted(set(s)))
    ok = [(b, ys[0]) for b, ys in x.items() if 2017 <= ys[0] <= 2022 and any(ys[0] < y <= ys[0] + 3 for y in act[b])]
    k = sum(any(t < y <= t + 3 for y in x[b]) for b, t in ok)
    rec.append(dict(kind='supplier group (benchmark)', name=g.replace('G:', '').replace('\\b', ''), buyers=len(ok), recur=k / len(ok) if ok else np.nan))
R2 = pd.DataFrame(rec); R2.to_csv('out/vendor_level_recurrence.csv', index=False); print(R2.round(3).to_string(index=False))
