#!/usr/bin/env python3
"""Download reference-notice (RN) field and English full text for all IT contract modification notices."""
import requests, json, gzip, time, sys
OUT = sys.argv[1]
q = "classification-cpv IN (72000000 48000000) AND notice-type=can-modif AND publication-date>=20160101 AND publication-date<=20251231"
body = {"query": q, "fields": ["publication-number", "RN", "FT", "buyer-country", "publication-date"],
        "limit": 100, "scope": "ALL", "paginationMode": "ITERATION"}
n = 0; tok = None
with gzip.open(OUT, 'wt') as fh:
    while True:
        if tok: body['iterationNextToken'] = tok
        for i in range(8):
            r = requests.post("https://api.ted.europa.eu/v3/notices/search", json=body, timeout=180)
            if r.status_code == 200: break
            time.sleep(5 * (i + 1))
        d = r.json(); ns = d.get('notices', [])
        for x in ns:
            ft = x.get('FT'); eng = None
            for item in (ft if isinstance(ft, list) else [ft]):
                if isinstance(item, dict): eng = item.get('eng') or eng
            if eng is None and ft:
                a = ft[0] if isinstance(ft, list) else ft
                eng = next(iter(a.values())) if isinstance(a, dict) else str(a)
            fh.write(json.dumps({'pub': x['publication-number'], 'RN': x.get('RN'), 'eng': eng,
                                 'cty': x.get('buyer-country'), 'date': x.get('publication-date')}, ensure_ascii=False) + '\n')
        n += len(ns); tok = d.get('iterationNextToken')
        if not tok or not ns: break
print(OUT, n)
