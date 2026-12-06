"""Download hourly PM2.5/PM10 from the OpenAQ archive for the study monitors.

Monitors: the regulatory stations (CPCB, DPCC, IMD, IITM, UPPCB, HSPCB) found
by ``openaq_scan.py`` inside the Delhi box, plus Gangineni Cheruvu, Chittoor
(APPCB), the nearest regulatory monitor to Vellore (32 km). Low-cost sensors
are excluded.

    python scripts/revision/fetch_monitors.py 2025-12-01 2026-11-30
"""
from __future__ import annotations

import csv
import gzip
import io
import json
import sys
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from datetime import date, timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "data_revision" / "monitors"
URL = "https://openaq-data-archive.s3.amazonaws.com/records/csv.gz/locationid={0}/year={1}/month={2:02d}/location-{0}-{1}{2:02d}{3:02d}.csv.gz"
REGULATORY = ("CPCB", "DPCC", "IMD", "IITM", "UPPCB", "HSPCB", "APPCB")
EXTRA = [{"id": 3409372, "name": "Gangineni Cheruvu, Chittoor - APPCB-3379794", "lat": 13.20488,
          "lon": 79.097889, "city": "vellore_region"}]


def fetch(loc: int, d: date):
    for _ in range(4):
        try:
            raw = urllib.request.urlopen(URL.format(loc, d.year, d.month, d.day), timeout=40).read()
            break
        except urllib.error.HTTPError:
            return []
        except Exception:  # noqa: BLE001
            continue
    else:
        return None  # network failure, distinct from "no file"
    rows = list(csv.reader(io.StringIO(gzip.decompress(raw).decode("utf-8", "replace"))))[1:]
    return [(r[3], r[6], r[8]) for r in rows if r[6] in ("pm25", "pm10")]


def main(start: str, end: str):
    scan = json.loads((ROOT / "data_revision" / "openaq_locations_20260915.json").read_text())
    stations = [h for h in scan["hits"] if any(f"- {t}-" in h["name"] for t in REGULATORY)] + EXTRA
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "stations.json").write_text(json.dumps(stations, indent=1))
    d0, d1 = date.fromisoformat(start), date.fromisoformat(end)
    days = [d0 + timedelta(n) for n in range((d1 - d0).days + 1)]
    for st in stations:
        path = OUT / f"{st['id']}.csv"
        if path.exists():
            continue
        with ThreadPoolExecutor(64) as ex:
            res = list(ex.map(lambda d: fetch(st["id"], d), days))
        missing = sum(r is None for r in res)
        rows = [x for r in res if r for x in r]
        with open(path, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["datetime", "parameter", "value"])
            w.writerows(rows)
        print(f"{st['id']} {st['name'][:40]:40s} rows={len(rows)} net_fail={missing}", flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:3])
