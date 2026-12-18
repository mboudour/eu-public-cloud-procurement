#!/usr/bin/env python3
"""Step 6b. Product-in-title notices against other IT (the comparison whose supplier ownership is not fixed by the channel
definition), with a buyer-cluster bootstrap and supplier-level ownership scenarios; channel decomposition of the vendor-linked
non-EU share; yearly non-EU shares by channel."""
import sys, json; sys.path.insert(0, 'scripts')
import numpy as np, pandas as pd
from common import EU
d = pd.read_parquet('data/geography.parquet')
E_ = d[d.b.isin(EU)].copy()
def r_w(b, s, w):
    W_ = pd.crosstab(b, s, values=w, aggfunc='sum').fillna(0); cs = sorted(set(W_.index) | set(W_.columns))
    E = W_.reindex(index=cs, columns=cs, fill_value=0).values.astype(float); E /= E.sum(); a, bb = E.sum(1), E.sum(0)
    return (np.trace(E) - a @ bb) / (1 - a @ bb)
out = {}
# decomposition of the vendor-linked non-EU share by channel (percentage points)
V = E_[E_.grp == 'Vendor-linked']
tot = V.w.sum()
out['nonEU_points_by_channel'] = {c: round(100 * float((g.w * ~g.parent_sym.isin(EU)).sum() / tot), 1) for c, g in V.groupby('channel')}
out['nonEU_share_vendor_linked'] = round(100 * float((V.w * ~V.parent_sym.isin(EU)).sum() / tot), 1)
# product in title vs other IT
P = E_[E_.channel == 'Product in title']; O = E_[E_.grp == 'Other IT']
B = pd.concat([P.assign(g='P'), O.assign(g='O')]).reset_index(drop=True)
cs = sorted(set(B.b) | set(B.parent_sym) | set(B.legal)); ci = {c: i for i, c in enumerate(cs)}; K = len(cs)
keys, kidx = np.unique(B.buyer.values, return_inverse=True); nk = len(keys)
def rE(E):
    E = E / E.sum(); a, b = E.sum(1), E.sum(0); return (np.trace(E) - a @ b) / (1 - a @ b)
rng = np.random.default_rng(7)
for col in ['legal', 'parent_sym']:
    cell = np.array([ci[x] for x in B.b]) * K + np.array([ci[x] for x in B[col]])
    def rg(g, wk):
        m = (B.g == g).values; return rE(np.bincount(cell[m], weights=(B.w.values * wk[kidx])[m], minlength=K * K).reshape(K, K))
    one = np.ones(nk); obs = rg('P', one) - rg('O', one); vals = []
    for i in range(2000):
        wk = np.bincount(rng.integers(0, nk, nk), minlength=nk).astype(float); vals.append(rg('P', wk) - rg('O', wk))
    out[f'PIT_vs_other_{col}'] = dict(r_PIT=round(rg('P', one), 4), r_other=round(rg('O', one), 4), diff=round(obs, 4),
                                      ci95=[round(np.percentile(vals, 2.5), 4), round(np.percentile(vals, 97.5), 4)])
f = lambda x: float((x.w * ~x.parent_sym.isin(EU)).sum() / x.w.sum())
out['PIT_nonEU'] = round(100 * f(P), 1); out['other_nonEU'] = round(100 * f(O), 1)
# ownership scenarios for the product-in-title gap (supplier-level)
r_p = r_w(P.b, P.parent_sym, P.w); r_o0 = r_w(O.b, O.parent_sym, O.w)
cand = (O.mapped == 0) & (O.parent_sym == O.b); sw = O[cand].groupby('sup').w.sum()
orders = {'random suppliers': np.random.default_rng(11).permutation(sw.index.values), 'largest suppliers first': sw.sort_values(ascending=False).index.values}
scen = []
for oname, order in orders.items():
    cum = sw.reindex(order).cumsum() / O.w.sum()
    for dest in ['US', 'EU']:
        def r_at(q):
            s = O.parent_sym.copy(); m = cand & O.sup.isin(order[:int(q * len(order))])
            s[m] = 'US' if dest == 'US' else np.where(O.b[m] == 'DE', 'FR', 'DE'); return r_w(O.b, s, O.w)
        res = {}
        for lab, target in [('halve', (r_p + r_o0) / 2), ('close', r_p)]:
            lo, hi = 0.0, 1.0
            for _ in range(16):
                mid = (lo + hi) / 2
                if r_at(mid) > target: lo = mid
                else: hi = mid
            k = int(hi * len(order))
            res[lab] = dict(suppliers=k, share_of_other_IT_notices=round(float(cum.iloc[k - 1]) if k > 0 else 0.0, 4))
        scen.append(dict(order=oname, destination=dest, **res)); print(oname, dest, res, flush=True)
out['PIT_ownership_scenarios'] = scen
# yearly non-EU share by channel and channel composition (vendor-linked), EU buyers
rows = []
for y, g in V.groupby('year'):
    row = dict(year=y, nonEU_vendor_linked=round(100 * f(g), 1), vendor_direct_share=round(100 * float(g[g.channel == 'Vendor direct'].w.sum() / g.w.sum()), 1))
    for ch in ['Vendor direct', 'Reseller, product-confirmed', 'Product in title']:
        x = g[g.channel == ch]; row[f'nonEU_{ch}'] = round(100 * f(x), 1) if len(x) else None
    rows.append(row)
Y = pd.DataFrame(rows); Y.to_csv('out/geography_trend_by_channel.csv', index=False); print(Y.to_string(index=False))
json.dump(out, open('out/geography_product_in_title.json', 'w'), indent=1, default=str); print(json.dumps(out, indent=1, default=str))
