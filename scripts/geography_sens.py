"""Fast buyer-cluster bootstrap (2,000 reps) and ownership-coverage sensitivity, EU buyers."""
import numpy as np, pandas as pd, json
EU = set('AT BE BG HR CY CZ DK EE FI FR DE EL HU IE IT LV LT LU MT NL PL PT RO SK SI ES SE'.split())
d = pd.read_parquet('data/geography.parquet')
E_ = d[d.b.isin(EU) & d.grp.isin(['Vendor-linked', 'Other IT'])].copy().reset_index(drop=True)
E_['bk'] = E_.b + '|' + E_.buyer_name.str.lower().str.replace(r'[^a-z0-9]', '', regex=True).str[:40]
cs = sorted(set(E_.b) | set(E_.legal) | set(E_.parent_sym)); ci = {c: i for i, c in enumerate(cs)}; K = len(cs)
keys, kidx = np.unique(E_.bk, return_inverse=True); nk = len(keys)
def r_from(E):
    E = E / E.sum(); a, b = E.sum(1), E.sum(0); return (np.trace(E) - a @ b) / (1 - a @ b)
out = {}
rng = np.random.default_rng(7)
for col in ['legal', 'parent_sym']:
    cell = np.array([ci[x] for x in E_.b]) * K + np.array([ci[x] for x in E_[col]])
    M = {}
    for g in ['Vendor-linked', 'Other IT']:
        m = (E_.grp == g).values
        # sparse per-buyer cell counts -> use (key, cell) pairs
        M[g] = (kidx[m], cell[m])
    def r_w(g, w):
        k, c = M[g]; E = np.bincount(c, weights=w[k], minlength=K * K).reshape(K, K); return r_from(E)
    one = np.ones(nk); obs = r_w('Vendor-linked', one) - r_w('Other IT', one)
    vals = []
    for i in range(2000):
        w = np.bincount(rng.integers(0, nk, nk), minlength=nk).astype(float)
        vals.append(r_w('Vendor-linked', w) - r_w('Other IT', w))
    out[col] = dict(r_vl=round(r_w('Vendor-linked', one), 4), r_oit=round(r_w('Other IT', one), 4), diff=round(obs, 4),
                    ci95=[round(np.percentile(vals, 2.5), 4), round(np.percentile(vals, 97.5), 4)], reps=2000)
print(out)
# sensitivity: suppose a fraction f of unmapped, domestic other-IT awards actually belong to foreign groups.
# Reassign them to the most common foreign parent destination of mapped other-IT awards (worst case for concentration: US)
O = E_[E_.grp == 'Other IT'].copy(); V = E_[E_.grp == 'Vendor-linked']
r_v = out['parent_sym']['r_vl']
cand = O.index[(~O.mapped.astype(bool)) & (O.parent_sym == O.b)].values
perm = np.random.default_rng(1).permutation(cand)
def r_o(f, dest='US'):
    s = O.parent_sym.copy(); s.loc[perm[:int(f * len(perm))]] = dest
    W = pd.crosstab(O.b, s); c2 = sorted(set(W.index) | set(W.columns))
    return r_from(W.reindex(index=c2, columns=c2, fill_value=0).values.astype(float))
grid = {}
for f in [0, .05, .1, .15, .2, .25, .3, .35, .4, .45, .5]:
    grid[f] = round(r_o(f), 4)
print('unmapped domestic other-IT awards:', len(cand), 'of', len(O)); print(grid)
# find f where r_other = r_vendor and where gap halves
def solve(target):
    lo, hi = 0, 1
    for _ in range(25):
        mid = (lo + hi) / 2
        if r_o(mid) > target: lo = mid
        else: hi = mid
    return round(mid, 3)
sens = dict(n_candidates=int(len(cand)), n_other=int(len(O)), grid=grid,
            f_equal=solve(r_v), f_half=solve((r_v + out['parent_sym']['r_oit']) / 2))
# same with destination spread over foreign parents in proportion to observed mapped foreign other-IT awards
print(sens)
json.dump(dict(bootstrap=out, ownership_sensitivity=sens), open('out/geography_sensitivity.json', 'w'), indent=1, default=str)
