#!/usr/bin/env python3
"""Step 2. Notice-level channels, cloud subset and validation against eForms descriptions.

Channels (mutually exclusive, highest rank wins):
  Vendor direct               a winner's name matches exactly one of the four vendors
  Reseller, product-confirmed a winner is one of the four core licensing resellers and the notice text names a vendor product
  Product in title            the notice text (notice title + lot/award titles) names a vendor product
  Reseller, supplier-only     a winner is a core reseller, no vendor product named
  Other IT                    all remaining notices
Winner strings that match more than one vendor (consortia, lists) are not treated as vendor direct; they are flagged.
Descriptions (eForms procedure and lot descriptions) are never used for classification, only for validation.
"""
import json, numpy as np, pandas as pd
from statsmodels.stats.proportion import proportion_confint as ci
N = pd.read_parquet('data/notices.parquet'); W = pd.read_parquet('data/notice_winners.parquet')
VENDOR_WIN = {'Microsoft': r'\bmicrosoft\b', 'Oracle': r'\boracle\b',
              'AWS': r'amazon web services|amazon data services|\baws emea\b', 'Google': r'\bgoogle\b'}
RESELLER_CORE = {'SoftwareONE': r'software\s?one|\bcomparex\b', 'Crayon': r'\bcrayon\b', 'Bechtle': r'\bbechtle\b',
                 'Insight': r'\binsight (?:direct|enterprises|technology)'}
RESELLER_WIDE = r'\batea\b|\bcomputacenter\b|\bdustin\b|\bcancom\b|\bshi international\b|\bspecialist computer centres\b'
PRODUCT = {'Microsoft': r'\bmicrosoft\b|\bazure\b|office\s?365|\bm365\b|sharepoint|dynamics\s?365|exchange online|enterprise agreement',
           'Oracle': r'\boracle\b', 'AWS': r'amazon web services|\baws\b', 'Google': r'google cloud|google workspace|g suite|\bgcp\b'}
CLOUD_KW = (r'\bcloud\b|\bclouds?-|\bsaas\b|\biaas\b|\bpaas\b|\bazure\b|amazon web services|\baws\b|google cloud|'
            r'google workspace|office\s?365|microsoft\s?365|\bm365\b|\bnube\b|\bnuvem\b|\bnuage\b|\bnuvola\b|chmur|'
            r'\bfelhő|\bpilve|\bdebes|\bmākoņ|\bνέφο|\bνεφο|\bоблак|\bcloud-')
CLOUD_CPV = {'72317000', '72416000', '72415000', '72318000'}
# generic cloud terms only (no vendor service names), used for a sensitivity analysis of the cloud subset
CLOUD_GENERIC = (r'\bcloud\b|\bclouds?-|\bsaas\b|\biaas\b|\bpaas\b|\bnube\b|\bnuvem\b|\bnuage\b|\bnuvola\b|chmur|'
                 r'\bfelhő|\bpilve|\bdebes|\bmākoņ|\bνέφο|\bνεφο|\bоблак|\bcloud-')

wn = W.winner_name.fillna('').str.lower()
m = pd.DataFrame({k: wn.str.contains(p, regex=True) for k, p in VENDOR_WIN.items()})
W['n_vendor_matches'] = m.sum(axis=1)
W['vendor'] = np.where(W.n_vendor_matches == 1, m.idxmax(axis=1), '')
W['multi_vendor_string'] = (W.n_vendor_matches > 1).astype(int)
rc = pd.DataFrame({k: wn.str.contains(p, regex=True) for k, p in RESELLER_CORE.items()})
W['reseller'] = np.where(rc.any(axis=1), rc.idxmax(axis=1), '')
W['reseller_wide'] = wn.str.contains(RESELLER_WIDE, regex=True).astype(int)
agg = W.groupby('key').agg(win_vendor=('vendor', lambda s: next((x for x in s if x), '')),
                           win_reseller=('reseller', lambda s: next((x for x in s if x), '')),
                           win_reseller_wide=('reseller_wide', 'max'), multi_vendor_string=('multi_vendor_string', 'max'))
N = N.merge(agg, left_on='key', right_index=True, how='left')
def which(text):
    out = pd.Series('', index=text.index)
    for k, p in PRODUCT.items():
        hit = text.str.contains(p, regex=True); out = out.where(~hit | (out != ''), k)
    return out
tt = N.text.fillna('').str.lower(); ds = N.description.fillna('').str.lower()
N['text_vendor'] = which(tt); N['desc_vendor'] = which(ds)
cpvs = N.cpv_all.fillna('') + ' ' + N.cpv.fillna('')
N['cloud'] = (tt.str.contains(CLOUD_KW, regex=True) | cpvs.str.split().map(lambda x: bool(set(x) & CLOUD_CPV))).astype(int)
N['cloud_generic'] = (tt.str.contains(CLOUD_GENERIC, regex=True) | cpvs.str.split().map(lambda x: bool(set(x) & CLOUD_CPV))).astype(int)
ch = pd.Series('Other IT', index=N.index)
ch[N.text_vendor != ''] = 'Product in title'
ch[(N.win_reseller != '') & (N.text_vendor == '')] = 'Reseller, supplier-only'
ch[(N.win_reseller != '') & (N.text_vendor != '')] = 'Reseller, product-confirmed'
ch[N.win_vendor != ''] = 'Vendor direct'
N['channel'] = ch
N['product_vendor'] = N.win_vendor.where(N.win_vendor != '', N.text_vendor)
N.to_parquet('data/notices_classified.parquet', index=False)
W.to_parquet('data/notice_winners_classified.parquet', index=False)

out = dict(channel_counts=N.channel.value_counts().to_dict(),
           vendor_direct_by_vendor=N[N.channel == 'Vendor direct'].win_vendor.value_counts().to_dict(),
           product_vendor_by_channel=pd.crosstab(N.channel, N.product_vendor.replace('', '(none)')).to_dict(),
           notices_with_multi_vendor_winner_string=int(N.multi_vendor_string.fillna(0).sum()),
           multi_vendor_winner_strings=W[W.multi_vendor_string == 1].winner_name.tolist(),
           cloud_by_channel=N[N.cloud == 1].channel.value_counts().to_dict(),
           text_coverage_by_format_year={f'{a}-{b}': v for (a, b), v in N.groupby(['format', 'year']).has_text.mean().round(3).items()},
           multi_winner_share_by_channel=N.groupby('channel').n_winners.apply(lambda s: (s > 1).mean()).round(3).to_dict())
e = N[(N.format == 'eforms') & (N.description.fillna('').str.len() > 20)]
val = {}
for c in ['Vendor direct', 'Reseller, product-confirmed', 'Reseller, supplier-only', 'Product in title', 'Other IT']:
    s = e[e.channel == c]; k = int((s.desc_vendor != '').sum())
    lo_, hi_ = ci(k, len(s), method='wilson') if len(s) else (np.nan, np.nan)
    val[c] = dict(n=len(s), description_names_vendor=k, share=round(k / len(s), 4) if len(s) else None, ci95=[round(lo_, 4), round(hi_, 4)])
out['validation_eforms_description'] = val
both = e[(e.text_vendor != '') & (e.desc_vendor != '')]
out['text_desc_same_vendor'] = dict(n=len(both), agree=int((both.text_vendor == both.desc_vendor).sum()))
json.dump(out, open('out/classification_report.json', 'w'), indent=1, default=str, ensure_ascii=False)
json.dump(dict(VENDOR_WIN=VENDOR_WIN, RESELLER_CORE=RESELLER_CORE, RESELLER_WIDE=RESELLER_WIDE, PRODUCT=PRODUCT,
               CLOUD_KW=CLOUD_KW, CLOUD_GENERIC=CLOUD_GENERIC, CLOUD_CPV=sorted(CLOUD_CPV)), open('out/classification_dictionaries.json', 'w'), indent=1, ensure_ascii=False)
for k, v in out.items():
    if k not in ('product_vendor_by_channel', 'text_coverage_by_format_year'): print(k, v)
