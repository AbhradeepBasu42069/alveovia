"""Find OpenAQ archive stations reporting on a probe date inside the study boxes.

The OpenAQ archive (s3://openaq-data-archive, public, no API key) has no
coordinate index. Location ids are allocated in country batches, so the scan
(1) samples every k-th id to locate the ids that report in Indian time
(+05:30), then (2) probes every id within +-k of those samples. Each hit's
first record gives name, latitude and longitude.

    python scripts/revision/openaq_scan.py ids.txt out.json 2026-09-15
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

BOXES = {"delhi": (28.40, 76.85, 28.90, 77.45), "vellore": (12.75, 78.90, 13.10, 79.35)}
URL = "https://openaq-data-archive.s3.amazonaws.com/records/csv.gz/locationid={0}/year={1}/month={2}/location-{0}-{1}{2}{3}.csv.gz"


def probe(loc: int, day: str):
    y, m, d = day.split("-")
    for _ in range(3):
        try:
            raw = urllib.request.urlopen(URL.format(loc, y, m, d), timeout=30).read()
            break
        except urllib.error.HTTPError:
            return None
        except Exception:  # noqa: BLE001
            continue
    else:
        return None
    try:
        rows = list(csv.reader(io.StringIO(gzip.decompress(raw).decode("utf-8", "replace"))))[1:]
        r = rows[0]
        return {"id": loc, "name": r[2], "lat": float(r[4]), "lon": float(r[5]), "tz": r[3][-6:],
                "parameters": sorted({x[6] for x in rows})}
    except Exception:  # noqa: BLE001
        return None


def scan(ids, day, workers=128):
    with ThreadPoolExecutor(workers) as ex:
        return [x for x in ex.map(lambda i: probe(i, day), ids) if x]


def main(ids_path, out_path, day, step=25):
    ids = sorted(int(x) for x in open(ids_path) if x.strip())
    sample = scan(ids[::step], day)
    indian_pos = sorted({ids.index(s["id"]) for s in sample if s["tz"] == "+05:30"})
    print(f"sample: {len(sample)} active, {len(indian_pos)} Indian", flush=True)
    dense = sorted({ids[j] for p in indian_pos for j in range(max(0, p - step), min(len(ids), p + step + 1))})
    found = scan(dense, day)
    india = [f for f in found if f["tz"] == "+05:30"]
    hits = []
    for f in india:
        for city, (a, b, c, e) in BOXES.items():
            if a <= f["lat"] <= c and b <= f["lon"] <= e:
                hits.append({**f, "city": city})
    print(f"dense: {len(dense)} probed, {len(india)} Indian, {len(hits)} in study boxes", flush=True)
    json.dump({"day": day, "hits": hits, "india": india}, open(out_path, "w"), indent=1)


if __name__ == "__main__":
    main(*sys.argv[1:4])
