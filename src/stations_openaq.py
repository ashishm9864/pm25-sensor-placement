"""
Real ground monitors in Delhi from the OpenAQ archive on AWS Open Data (public bucket
openaq-data-archive, no account or key; licence: the data providers' terms as relayed by OpenAQ,
CPCB/DPCC data for Indian stations).

The archive is organised by OpenAQ location id only:
    records/csv.gz/locationid=<id>/year=<yyyy>/month=<mm>/location-<id>-<yyyymmdd>.csv.gz
with columns location_id, sensors_id, location, datetime, lat, lon, parameter, units, value.
There is no keyless index of locations, so Delhi's stations are found by probing ids: for each id
the January 2024 listing is read and, if it has a file, the file's first rows give the station's
name and coordinates. Ids inside the Delhi box with PM2.5 are kept. (A probe of all 56,831 ids on
11 Dec 2026 found the CPCB/DPCC/IMD network present from February 2025 only; January 2024 held
one Delhi location.) Then every daily file of 2025-2026 of those stations is downloaded, PM2.5
kept, and everything is cached with a manifest (url, retrieval time, sha256, bytes) in
data/raw/openaq/.
"""
from __future__ import annotations

import gzip
import hashlib
import io
import json
import re
import time
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

BUCKET = "https://openaq-data-archive.s3.amazonaws.com/"
RAW = Path(__file__).resolve().parents[1] / "data" / "raw" / "openaq"
DELHI_BOX = (28.38, 28.90, 76.83, 77.37)          # lat min, lat max, lon min, lon max (NCT of Delhi)


def _fetch(url, tries=4):
    for k in range(tries):
        try:
            with urllib.request.urlopen(url, timeout=60) as r:
                return r.read()
        except urllib.error.HTTPError as e:
            if e.code == 404:
                return None
            time.sleep(2 * (k + 1))
        except Exception:
            time.sleep(2 * (k + 1))
    raise RuntimeError(f"failed: {url}")


def first_key(loc: int, year=2024, month=1):
    q = f"?list-type=2&prefix=records/csv.gz/locationid={loc}/year={year}/month={month:02d}/&max-keys=1"
    x = _fetch(BUCKET + q).decode()
    k = re.findall(r"<Key>([^<]*)</Key>", x)
    return k[0] if k else None


def probe(loc: int):
    """(id, name, lat, lon, parameters) from the first January-2024 file, or None."""
    try:
        key = first_key(loc)
        if key is None:
            return None
        df = pd.read_csv(io.BytesIO(gzip.decompress(_fetch(BUCKET + key))))
        return dict(id=loc, name=str(df.location.iloc[0]), lat=float(df.lat.iloc[0]), lon=float(df.lon.iloc[0]),
                    parameters=sorted(df.parameter.unique().tolist()))
    except Exception as e:                                       # a bad id is skipped, never invented
        return dict(id=loc, error=str(e)[:200])


def scan(ids, workers=16):
    with ThreadPoolExecutor(workers) as ex:
        out = list(ex.map(probe, ids))
    return [o for o in out if o is not None]


def in_delhi(r):
    a, b, c, d = DELHI_BOX
    return "lat" in r and a <= r["lat"] <= b and c <= r["lon"] <= d


def download_station(loc: int, years=(2025, 2026)):
    """All daily files of one station: hourly PM2.5 (local time) as a Series; cached with a manifest."""
    cache = RAW / f"pm25_loc{loc}.csv.gz"
    man = RAW / f"pm25_loc{loc}.manifest.json"
    if cache.exists() and man.exists():
        return pd.read_csv(cache, parse_dates=["datetime"]).set_index("datetime").pm25
    rows, files = [], []
    for y in years:
        for m in range(1, 13):
            q = f"?list-type=2&prefix=records/csv.gz/locationid={loc}/year={y}/month={m:02d}/&max-keys=40"
            keys = re.findall(r"<Key>([^<]*)</Key>", _fetch(BUCKET + q).decode())
            for k in keys:
                body = _fetch(BUCKET + k)
                if body is None:
                    continue
                files.append(dict(url=BUCKET + k, sha256=hashlib.sha256(body).hexdigest(), bytes=len(body)))
                df = pd.read_csv(io.BytesIO(gzip.decompress(body)))
                df = df[df.parameter == "pm25"]
                if len(df):
                    rows.append(df[["datetime", "value"]])
    RAW.mkdir(parents=True, exist_ok=True)
    s = (pd.concat(rows) if rows else pd.DataFrame(columns=["datetime", "value"]))
    s["datetime"] = pd.to_datetime(s.datetime.str[:19])           # local time (+05:30) as written
    s = s.groupby("datetime").value.mean().rename("pm25")
    s.to_frame().to_csv(cache)
    man.write_text(json.dumps({"location_id": loc, "retrieved_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                               "source": BUCKET, "licence": "OpenAQ archive (AWS Open Data); data from CPCB/DPCC",
                               "files": files}, indent=1))
    return s
