#!/usr/bin/env python3
"""Step 6. Cross-border structure (Table 3). Unit: notice-winner pair, weighted 1/(number of winners with a country) so
that each notice counts once. Registered (legal-entity) country vs parent country assigned by the same dictionary to all
suppliers. Buyer-cluster bootstrap (2,000 resamples of buyer entities). Supplier-level ownership-coverage scenarios."""
import sys, json; sys.path.insert(0, 'scripts')
import numpy as np, pandas as pd, re
from common import EU, EUROPE, PARENT, supplier_entity
N = pd.read_parquet('data/notices_analysis.parquet', columns=['key', 'year', 'date', 'buyer', 'buyer_name', 'buyer_country', 'channel', 'value_eur'])
W = pd.read_parquet('data/notice_winners_classified.parquet', columns=['key', 'winner_name', 'winner_country'])
d = W.merge(N, on='key')
d['b'] = d.buyer_country; d['legal'] = d.winner_country
d = d.dropna(subset=['b', 'legal']).copy()
d = d[d.legal.str.fullmatch(r'[A-Z]{2}')]
d['w'] = 1 / d.groupby('key').key.transform('size')
d['grp'] = np.select([d.channel.isin(['Vendor direct', 'Reseller, product-confirmed', 'Product in title']),
                      d.channel.eq('Reseller, supplier-only')], ['Vendor-linked', 'Supplier-only reseller'], 'Other IT')
wn = d.winner_name.str.lower(); d['parent_sym'] = d.legal; d['mapped'] = 0
for p, c in PARENT:
    m = wn.str.contains(p, regex=True) & (d.mapped == 0)
    d.loc[m, 'parent_sym'] = c; d.loc[m, 'mapped'] = 1
d.loc[wn.str.contains(r'\bcrayon\b') & (pd.to_datetime(d.date) >= '2025-07-02'), 'parent_sym'] = 'CH'
d['sup'] = d.winner_name.map(supplier_entity)
d.to_parquet('data/geography.parquet', index=False)

def r_w(b, s, w):
    W_ = pd.crosstab(b, s, values=w, aggfunc='sum').fillna(0); cs = sorted(set(W_.index) | set(W_.columns))
    E = W_.reindex(index=cs, columns=cs, fill_value=0).values.astype(float); E /= E.sum(); a, bb = E.sum(1), E.sum(0)
    return (np.trace(E) - a @ bb) / (1 - a @ bb)
def summ(x, col):
    w = x.w; f = lambda m: float((w * m).sum() / w.sum())
    vv = x.w * x.value_eur.where((x.value_eur > 1000) & (x.value_eur < 5e9)).fillna(0)
    fv = lambda m: float((vv * m).sum() / vv.sum()) if vv.sum() > 0 else np.nan
    return dict(notices=round(float(w.sum()), 1), r=round(r_w(x.b, x[col], w), 4), foreign=round(f(x.b != x[col]), 4),
                non_EU=round(f(~x[col].isin(EU)), 4), non_European=round(f(~x[col].isin(EUROPE)), 4), US=round(f(x[col] == 'US'), 4),
                non_EU_by_value=round(fv(~x[col].isin(EU)), 4), mapped=round(f(x.mapped == 1), 4))
E_ = d[d.b.isin(EU)]
res = {}
for col in ['legal', 'parent_sym']:
    for g in ['Vendor-linked', 'Supplier-only reseller', 'Other IT']:
        res[(col, g)] = summ(E_[E_.grp == g], col)
    for ch in ['Vendor direct', 'Reseller, product-confirmed', 'Product in title']:
        res[(col, ch)] = summ(E_[E_.channel == ch], col)
R = pd.DataFrame(res).T; R.index.names = ['country_definition', 'group']; R.to_csv('out/geography_summary.csv'); print(R.to_string())
yr = []
for y, s in E_.groupby('year'):
    v, o = s[s.grp == 'Vendor-linked'], s[s.grp == 'Other IT']
    yr.append(dict(year=y, r_vl=r_w(v.b, v.parent_sym, v.w), r_oit=r_w(o.b, o.parent_sym, o.w),
                   nonEU_vl=float((v.w * ~v.parent_sym.isin(EU)).sum() / v.w.sum())))
pd.DataFrame(yr).round(3).to_csv('out/geography_by_year.csv', index=False); print(pd.DataFrame(yr).round(3).to_string(index=False))
xb = E_[E_.b != E_.parent_sym]
t = xb.groupby(['grp', 'parent_sym']).w.sum().groupby(level=0, group_keys=False).apply(lambda s: (s / s.sum()).sort_values(ascending=False).head(10)).round(3)
t.to_csv('out/table_parent_countries.csv'); print(t)

# ---- bootstrap over buyer entities, 2,000 resamples
B = E_[E_.grp.isin(['Vendor-linked', 'Other IT'])].reset_index(drop=True)
cs = sorted(set(B.b) | set(B.legal) | set(B.parent_sym)); ci = {c: i for i, c in enumerate(cs)}; K = len(cs)
keys, kidx = np.unique(B.buyer.values, return_inverse=True); nk = len(keys)
def rE(E):
    E = E / E.sum(); a, b = E.sum(1), E.sum(0); return (np.trace(E) - a @ b) / (1 - a @ b)
boot = {}; rng = np.random.default_rng(7)
for col in ['legal', 'parent_sym']:
    cell = np.array([ci[x] for x in B.b]) * K + np.array([ci[x] for x in B[col]])
    Mg = {g: ((B.grp == g).values) for g in ['Vendor-linked', 'Other IT']}
    def r_g(g, wk):
        m = Mg[g]; return rE(np.bincount(cell[m], weights=(B.w.values * wk[kidx])[m], minlength=K * K).reshape(K, K))
    one = np.ones(nk); obs = r_g('Vendor-linked', one) - r_g('Other IT', one); vals = []
    for i in range(2000):
        wk = np.bincount(rng.integers(0, nk, nk), minlength=nk).astype(float)
        vals.append(r_g('Vendor-linked', wk) - r_g('Other IT', wk))
    boot[col] = dict(diff=round(obs, 4), ci95=[round(np.percentile(vals, 2.5), 4), round(np.percentile(vals, 97.5), 4)], reps=2000, buyers=int(nk))
print(boot)

# ---- ownership-coverage scenarios at supplier level (other IT, EU buyers)
O = E_[E_.grp == 'Other IT'].copy(); V = E_[E_.grp == 'Vendor-linked']
r_v = r_w(V.b, V.parent_sym, V.w); r_o0 = r_w(O.b, O.parent_sym, O.w)
cand_mask = (O.mapped == 0) & (O.parent_sym == O.b)
sup_w = O[cand_mask].groupby('sup').w.sum()
rng = np.random.default_rng(11)
orders = {'random suppliers': rng.permutation(sup_w.index.values),
          'largest suppliers first': sup_w.sort_values(ascending=False).index.values}
def reassign(sel, dest):
    s = O.parent_sym.copy(); m = cand_mask & O.sup.isin(sel)
    if dest == 'US': s[m] = 'US'
    else: s[m] = np.where(O.b[m] == 'DE', 'FR', 'DE')            # a foreign EU parent (Germany, or France for German buyers)
    return r_w(O.b, s, O.w)
scen = []
for oname, order in orders.items():
    cum = sup_w.reindex(order).cumsum() / O.w.sum()
    for dest in ['US', 'EU']:
        def r_at(q):
            return reassign(order[:int(q * len(order))], dest)
        out = {}
        for label, target in [('halve', (r_v + r_o0) / 2), ('close', r_v)]:
            lo, hi = 0.0, 1.0
            if r_at(1.0) > target: out[label] = None; continue
            for _ in range(18):
                mid = (lo + hi) / 2
                if r_at(mid) > target: lo = mid
                else: hi = mid
            k = int(hi * len(order))
            out[label] = dict(share_of_candidate_suppliers=round(hi, 4), suppliers=k,
                              share_of_other_IT_notices=round(float(cum.iloc[k - 1]) if k > 0 else 0.0, 4))
        scen.append(dict(order=oname, destination=dest, **{f'{k}': v for k, v in out.items()}))
        print(oname, dest, out, flush=True)
sens = dict(r_vendor_linked=round(r_v, 4), r_other_IT=round(r_o0, 4), candidate_suppliers=int(len(sup_w)),
            candidate_share_of_other_IT_notices=round(float(O[cand_mask].w.sum() / O.w.sum()), 4), scenarios=scen)
json.dump(dict(bootstrap=boot, ownership_sensitivity=sens), open('out/geography_sensitivity.json', 'w'), indent=1, default=str)
print(json.dumps(sens, indent=1, default=str))

# ---- complete (unfiltered) flows of Greek buyers (Table 6)
el = d[(d.b == 'EL') & d.grp.isin(['Vendor-linked', 'Other IT'])]
el.groupby(['parent_sym', 'grp']).w.sum().unstack(fill_value=0).round(2).sort_values('Other IT', ascending=False).to_csv('out/table6_greece_flows.csv')
