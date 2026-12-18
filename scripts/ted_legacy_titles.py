#!/usr/bin/env python3
"""Retrieve notice titles (all language versions) of legacy-format IT result notices, 2016-2023, from the TED Search API v3.
Usage: python3 ted_legacy_titles.py OUTFILE"""
import json, sys, time, gzip, calendar, requests
URL = "https://api.ted.europa.eu/v3/notices/search"
OUT = sys.argv[1]
with gzip.open(OUT, "wt", encoding="utf-8") as fh:
    for y in range(2016, 2024):
        for m in range(1, 13):
            s = f"{y}{m:02d}01"; e = f"{y}{m:02d}{calendar.monthrange(y, m)[1]:02d}"
            q = f"classification-cpv IN (72000000 48000000) AND form-type=result AND publication-date>={s} AND publication-date<={e}"
            body = {"query": q, "fields": ["publication-number", "notice-title", "notice-type"], "limit": 250,
                    "scope": "ALL", "paginationMode": "ITERATION"}
            token, n = None, 0
            while True:
                if token: body["iterationNextToken"] = token
                for i in range(8):
                    r = requests.post(URL, json=body, timeout=120)
                    if r.status_code == 200: break
                    time.sleep(5 * (i + 1))
                else:
                    sys.exit(f"failed {y}-{m}: {r.status_code} {r.text[:200]}")
                d = r.json(); ns = d.get("notices", [])
                for x in ns:
                    x.pop("links", None); fh.write(json.dumps(x, ensure_ascii=False) + "\n")
                n += len(ns); token = d.get("iterationNextToken")
                if not token or not ns: break
                time.sleep(0.2)
            print(y, m, n, flush=True)
