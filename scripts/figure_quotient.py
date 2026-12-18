#!/usr/bin/env python3
"""Figure 1 (two panels): country quotient networks, EU buyers, supplier parent country (same mapping for all suppliers)."""
import re, numpy as np, pandas as pd, networkx as nx
d = pd.read_parquet('data/geography.parquet')
EU = set('AT BE BG HR CY CZ DK EE FI FR DE EL HU IE IT LV LT LU MT NL PL PT RO SK SI ES SE'.split())
d = d[d.b.isin(EU)]
def norm(s): return re.sub(r'[^a-z0-9]', '', str(s).lower())[:40]
def r_assort(W):
    cs = sorted(set(W.index.get_level_values(0)) | set(W.index.get_level_values(1)))
    E = W.unstack(fill_value=0).reindex(index=cs, columns=cs, fill_value=0).values.astype(float); E /= E.sum()
    a, b = E.sum(1), E.sum(0); return (np.trace(E) - a @ b) / (1 - a @ b)
def draw(sub, fname, share_thr, POS=None, NODES=None):
    W = sub.groupby(['b', 'parent_sym']).w.sum()
    r = r_assort(W)
    orgs = pd.concat([pd.DataFrame({'c': sub.b, 'o': sub.buyer_name.map(norm) + '|b'}),
                      pd.DataFrame({'c': sub.parent_sym, 'o': sub.winner_name.map(norm) + '|w'})]).drop_duplicates()
    card = orgs.groupby('c').size()
    xb = float(sub.w[sub.b != sub.parent_sym].sum()); thr = max(5, int(round(share_thr * xb)))
    G = nx.DiGraph()
    if NODES: G.add_nodes_from(NODES)
    for (u, v), w in W.items():
        if w >= thr and u != v: G.add_edge(u, v, weight=float(w))
    for n in list(G.nodes()):
        G.nodes[n]['self'] = int(W.get((n, n), 0))
    if POS is None: return G
    A = nx.nx_agraph.to_agraph(G)
    A.graph_attr.update(splines='false', outputorder='edgesfirst', dpi='300',)
    mx = card.reindex(list(G.nodes())).max()
    for n in G.nodes():
        s = 0.3 + 0.95 * np.sqrt(card.get(n, 1) / mx)
        A.get_node(n).attr.update(shape='circle', fixedsize='true', width=f'{s:.2f}', label=n, labelloc='c', fontsize='11',
                                  fontname='Helvetica', style='filled', fillcolor='#dbe6f3' if n in EU else '#f6d5c8',
                                  color='#3b5b85' if n in EU else '#a5432a', pos=f'{POS[n][0] + 1.2:.3f},{POS[n][1] + 1.2:.3f}!')
    for k, (x, y) in enumerate([(0.6, 0.6), (11.2, 11.2)]):
        A.add_node(f'_c{k}', shape='point', width='0.01', style='invis', pos=f'{x:.2f},{y:.2f}!')
    wmax = max(w for *_, w in G.edges(data='weight'))
    for u, v, w in G.edges(data='weight'):
        A.get_edge(u, v).attr.update(penwidth=f'{0.4 + 5 * (w / wmax) ** 0.5:.2f}', arrowsize='0.5',
                                     color='#a5432aaa' if v not in EU else '#3b5b8588')
    for ext in ('pdf', 'svg', 'png'): A.draw(f'out/{fname}.{ext}', prog='neato', args='-n')
    return dict(n=round(float(sub.w.sum())), r=round(r, 3), thr=thr, nodes=G.number_of_nodes(), edges=G.number_of_edges(), wmax=wmax)
TH = 0.005
Ga = draw(d[d.grp == 'Vendor-linked'], None, TH); Gb = draw(d[d.grp == 'Other IT'], None, TH)
U = nx.Graph(); U.add_nodes_from(sorted(set(d.b)))            # every EU buyer country is shown in both panels
U.add_edges_from(Ga.edges()); U.add_edges_from(Gb.edges())
P = nx.nx_agraph.graphviz_layout(U, prog='neato', args='-Goverlap=false -Gsep=+30')
A_ = np.array(list(P.values())); mn = A_.min(0); sc = 8.0 / (A_.max(0) - mn).max()
P = {k: ((v[0]-mn[0])*sc+0.7, (v[1]-mn[1])*sc+0.7) for k, v in P.items()}
N = list(U.nodes())
print('vendor-linked', draw(d[d.grp == 'Vendor-linked'], 'fig1a_vendor_linked', TH, P, N))
print('other IT', draw(d[d.grp == 'Other IT'], 'fig1b_other_it', TH, P, N))
# companion table: main supplier-parent countries (share of cross-border awards)
t = (d[d.b != d.parent_sym].groupby(['grp', 'parent_sym']).w.sum().groupby(level=0, group_keys=False)
     .apply(lambda s: (s / s.sum()).sort_values(ascending=False).head(8)).round(3))
t.to_csv('out/table_parent_countries.csv'); print(t)
