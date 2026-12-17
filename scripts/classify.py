#!/usr/bin/env python3
"""Step 2: vendor-linked classification (product-confirmed vs supplier-only), cloud subset, programmatic validation."""
import re, json, numpy as np, pandas as pd
from statsmodels.stats.proportion import proportion_confint as ci
d = pd.read_parquet('data/contracts.parquet')
lo = lambda s: s.fillna('').str.lower()
wn, tt, ds = lo(d.winner_name), lo(d.title), lo(d.description)

VENDOR_WIN = {  # winner is the vendor itself (any subsidiary)
 'Microsoft': r'\bmicrosoft\b', 'Oracle': r'\boracle\b',
 'AWS': r'amazon web services|amazon data services|\baws emea\b', 'Google': r'\bgoogle\b'}
RESELLER_CORE = {'SoftwareONE': r'software\s?one|\bcomparex\b', 'Crayon': r'\bcrayon\b', 'Bechtle': r'\bbechtle\b',
                 'Insight': r'\binsight (?:direct|enterprises|technology)'}
RESELLER_WIDE = r'\batea\b|\bcomputacenter\b|\bdustin\b|\bcancom\b|\bshi international\b|\bspecialist computer centres\b'
PRODUCT = {  # product/vendor named in text (strict: no generic words such as 'windows' or 'teams')
 'Microsoft': r'\bmicrosoft\b|\bazure\b|office\s?365|\bm365\b|sharepoint|dynamics\s?365|exchange online|enterprise agreement',
 'Oracle': r'\boracle\b',
 'AWS': r'amazon web services|\baws\b',
 'Google': r'google cloud|google workspace|g suite|\bgcp\b'}
CLOUD_KW = (r'\bcloud\b|\bclouds?-|\bsaas\b|\biaas\b|\bpaas\b|\bazure\b|amazon web services|\baws\b|google cloud|'
            r'google workspace|office\s?365|microsoft\s?365|\bm365\b|\bnube\b|\bnuvem\b|\bnuage\b|\bnuvola\b|chmur|'
            r'\bfelhő|\bpilve|\bdebes|\bmākoņ|\bνέφο|\bνεφο|\bоблак|\bcloud-')
CLOUD_CPV = {'72317000', '72416000', '72415000', '72318000'}   # data storage, ASP, web hosting, data transmission

def which(text, pats):
    out = pd.Series('', index=text.index)
    for k, p in pats.items():
        m = text.str.contains(p, regex=True)
        out = out.where(~m | (out != ''), k)
    return out
d['win_vendor'] = which(wn, VENDOR_WIN)                   # first match in priority Microsoft, Oracle, AWS, Google
d['n_vendor_matches'] = sum(wn.str.contains(p, regex=True).astype(int) for p in VENDOR_WIN.values())
d['win_reseller'] = which(wn, RESELLER_CORE)
d['win_reseller_wide'] = wn.str.contains(RESELLER_WIDE, regex=True).astype(int)
d['title_vendor'] = which(tt, PRODUCT)
d['desc_vendor'] = which(ds, PRODUCT)
d['cloud'] = ((tt + ' ' + ds).str.contains(CLOUD_KW, regex=True) | d.cpv.isin(CLOUD_CPV)).astype(int)
d['cloud_title_only'] = (tt.str.contains(CLOUD_KW, regex=True) | d.cpv.isin(CLOUD_CPV)).astype(int)

# channels (mutually exclusive, in this order)
ch = pd.Series('Other IT', index=d.index)
ch[d.title_vendor != ''] = 'Product in title'
ch[(d.win_reseller != '') & (d.title_vendor == '')] = 'Reseller, supplier-only'
ch[(d.win_reseller != '') & (d.title_vendor != '')] = 'Reseller, product-confirmed'
ch[d.win_vendor != ''] = 'Vendor direct'
d['channel'] = ch
d['product_vendor'] = d.win_vendor.where(d.win_vendor != '', d.title_vendor)   # underlying technology vendor if known
d.to_parquet('data/contracts_classified.parquet', index=False)

# ---------- reports ----------
out = {}
out['channel_counts'] = d.channel.value_counts().to_dict()
vd = d[d.channel == 'Vendor direct']
out['vendor_direct_by_vendor'] = vd.win_vendor.value_counts().to_dict()
out['winner_names_matching_two_vendors'] = int((d.n_vendor_matches > 1).sum())
out['channel_by_vendor'] = pd.crosstab(d.channel, d.product_vendor.replace('', '(unknown)')).to_dict()
out['cloud_by_channel'] = d.groupby('channel').cloud.agg(['sum', 'mean']).round(3).to_dict()

# programmatic validation on eForms awards, which carry a procedure description independent of the title
e = d[(d.format == 'eforms') & (d.description.fillna('').str.len() > 20)]
val = {}
for c in ['Vendor direct', 'Reseller, product-confirmed', 'Reseller, supplier-only', 'Product in title', 'Other IT']:
    s = e[e.channel == c]
    if c == 'Vendor direct':
        k = int((s.desc_vendor != '').sum())                       # description also names a vendor product
    elif c == 'Other IT':
        k = int((s.desc_vendor != '').sum())                       # false-negative candidates
    else:
        k = int((s.desc_vendor != '').sum())
    lo_, hi_ = ci(k, len(s), method='wilson') if len(s) else (np.nan, np.nan)
    val[c] = dict(n=len(s), description_names_vendor=k, share=round(k / len(s), 4) if len(s) else None,
                  ci95=[round(lo_, 4), round(hi_, 4)])
out['validation_eforms_description'] = val
# same-vendor agreement where both title and description name a vendor
both = e[(e.title_vendor != '') & (e.desc_vendor != '')]
out['title_desc_same_vendor'] = dict(n=len(both), agree=int((both.title_vendor == both.desc_vendor).sum()))
json.dump(out, open('out/classification_report.json', 'w'), indent=1, default=str)
for k, v in out.items():
    if k != 'channel_by_vendor': print(k, v)
print(pd.crosstab(d.channel, d.product_vendor.replace('', '(unknown)')))
# dictionaries for publication
json.dump(dict(VENDOR_WIN=VENDOR_WIN, RESELLER_CORE=RESELLER_CORE, RESELLER_WIDE=RESELLER_WIDE, PRODUCT=PRODUCT,
               CLOUD_KW=CLOUD_KW, CLOUD_CPV=sorted(CLOUD_CPV)), open('out/classification_dictionaries.json', 'w'), indent=1)
