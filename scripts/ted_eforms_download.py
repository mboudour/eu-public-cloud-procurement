#!/usr/bin/env python3
"""Download eForms-era IT (CPV 72/48) award and modification notices from the TED Search API v3.
Usage: python3 ted_eforms_download.py KIND START END OUTFILE   (KIND = award|modif, dates YYYYMMDD)"""
import json, sys, time, gzip, requests

URL = "https://api.ted.europa.eu/v3/notices/search"
CPV = "classification-cpv IN (72000000 48000000)"
KIND, START, END, OUT = sys.argv[1:5]
TYPE = "form-type=result" if KIND == "award" else "notice-type=can-modif"
FIELDS = ["publication-number", "publication-date", "notice-type", "notice-identifier",
          "procedure-identifier", "buyer-name", "buyer-country", "buyer-identifier",
          "buyer-legal-type", "classification-cpv", "main-classification-proc",
          "procedure-type", "framework-agreement-lot", "received-submissions-type-code",
          "received-submissions-type-val", "winner-name", "winner-country",
          "winner-identifier", "winner-size", "organisation-name-tenderer",
          "organisation-country-tenderer", "organisation-identifier-tenderer",
          "tender-value", "tender-value-cur", "result-value-notice", "result-value-cur-notice",
          "total-value", "total-value-cur", "estimated-value-proc", "estimated-value-cur-proc",
          "contract-identifier", "contract-conclusion-date", "title-proc", "description-proc",
          "modification-previous-notice-identifier", "modification-justification",
          "modification-reason-description", "modification-description"]
q = f"{CPV} AND {TYPE} AND publication-date>={START} AND publication-date<={END}"
body = {"query": q, "fields": FIELDS, "limit": 250, "scope": "ALL", "paginationMode": "ITERATION"}
n, token = 0, None
with gzip.open(OUT, "wt", encoding="utf-8") as fh:
    while True:
        if token:
            body["iterationNextToken"] = token
        for i in range(8):
            r = requests.post(URL, json=body, timeout=120)
            if r.status_code == 200:
                break
            time.sleep(5 * (i + 1))
        else:
            sys.exit(f"failed: {r.status_code} {r.text[:300]}")
        d = r.json()
        notices = d.get("notices", [])
        for x in notices:
            x.pop("links", None)
            fh.write(json.dumps(x, ensure_ascii=False) + "\n")
        n += len(notices)
        token = d.get("iterationNextToken")
        if not token or len(notices) == 0:
            break
        time.sleep(0.3)
print(f"{OUT}: {n} notices (API total {d.get('totalNoticeCount')})")
