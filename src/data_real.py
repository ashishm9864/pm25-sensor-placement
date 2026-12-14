"""
Real-world inputs: ERA5 winds and humidity, CAMS PM2.5 fields, and a low-cost sensor error model.

Sources (both free for non-commercial use, no API key):
  * Open-Meteo Historical Weather API (ERA5 reanalysis), https://archive-api.open-meteo.com/v1/archive
    Attribution: "Generated using Copernicus Climate Change Service information"; Open-Meteo
    (Zippenfenig 2023, Zenodo).
  * Open-Meteo Air Quality API (CAMS global, about 0.4 deg, available from August 2022),
    https://air-quality-api.open-meteo.com/v1/air-quality ; attribution to CAMS and Open-Meteo.

Every download is cached under data/raw/ with a provenance record (URL, UTC retrieval time,
SHA-256 of the bytes, licence note). Nothing here ever invents data: if a download fails the
function raises, and the caller reports the data as pending.

Command line:
    python src/data_real.py fetch        # download ERA5 (Delhi, Mumbai) and the CAMS grid
    python src/data_real.py summary      # print what is cached, with provenance
"""
from __future__ import annotations

import hashlib
import json
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"

ERA5_URL = "https://archive-api.open-meteo.com/v1/archive"
CAMS_URL = "https://air-quality-api.open-meteo.com/v1/air-quality"
CITIES = {"delhi": (28.6139, 77.2090), "mumbai": (19.0760, 72.8777)}
ERA5_YEARS = (2022, 2024)                       # inclusive
SEASONS = {"winter": (12, 1), "monsoon": (7, 8), "postmonsoon": (10, 11)}
# CAMS grid over the Indo-Gangetic Plain around Delhi: 16 x 16 points at 0.4 deg (CAMS global resolution)
CAMS_LATS = np.round(24.0 + 0.4 * np.arange(16), 2)
CAMS_LONS = np.round(74.0 + 0.4 * np.arange(16), 2)


# ------------------------------------------------------------------------------------------------
# download with cache and provenance
# ------------------------------------------------------------------------------------------------
def _get(url: str, params: dict, cache: Path, licence: str, retries: int = 3,
         rate_limit_waits: int = 16, rate_limit_sleep: float = 300.0) -> dict:
    """GET JSON with an on-disk cache and a provenance record. Transient failures are retried a few
    times; HTTP 429 (rate limit) waits rate_limit_sleep seconds up to rate_limit_waits times. If it
    still fails, raise: the caller reports the data as pending and never substitutes values."""
    if cache.exists():
        return json.loads(cache.read_text())
    full = url + "?" + urllib.parse.urlencode(params, safe=",")
    last, attempt, waits = None, 0, 0
    while attempt < retries:
        try:
            with urllib.request.urlopen(full, timeout=300) as r:
                body = r.read()
            data = json.loads(body)
            if isinstance(data, dict) and data.get("error"):
                raise RuntimeError(f"API error: {data.get('reason')}")
            cache.parent.mkdir(parents=True, exist_ok=True)
            cache.write_bytes(body)
            prov = {"url": full, "retrieved_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                    "sha256": hashlib.sha256(body).hexdigest(), "bytes": len(body), "licence": licence}
            cache.with_suffix(".provenance.json").write_text(json.dumps(prov, indent=2))
            return data
        except urllib.error.HTTPError as e:
            last = e
            if e.code == 429 and waits < rate_limit_waits:
                waits += 1
                time.sleep(rate_limit_sleep)
                continue
            attempt += 1
            time.sleep(5 * attempt)
        except Exception as e:          # network or API failure: retry, then raise (never fabricate)
            last = e
            attempt += 1
            time.sleep(5 * attempt)
    raise RuntimeError(f"download failed for {url}: {last}")


ERA5_LICENCE = ("ERA5 via Open-Meteo, CC BY 4.0. Generated using Copernicus Climate Change Service information; "
                "Open-Meteo (Zippenfenig 2023, doi:10.5281/zenodo.7970649).")
CAMS_LICENCE = ("CAMS global atmospheric composition forecasts via Open-Meteo Air Quality API; "
                "attribution to the Copernicus Atmosphere Monitoring Service (CAMS) and Open-Meteo.")


def fetch_era5(city: str) -> pd.DataFrame:
    lat, lon = CITIES[city]
    params = {"latitude": lat, "longitude": lon, "start_date": f"{ERA5_YEARS[0]}-01-01",
              "end_date": f"{ERA5_YEARS[1]}-12-31", "models": "era5", "timezone": "Asia/Kolkata",
              "hourly": "wind_speed_10m,wind_direction_10m,relative_humidity_2m", "wind_speed_unit": "kmh"}
    try:
        d = _get(ERA5_URL, params, RAW / f"era5_{city}.json", ERA5_LICENCE)
    except RuntimeError as e:
        if "API error" not in str(e):
            raise
        # model name not accepted: fall back to the archive's default reanalysis (recorded in the
        # provenance URL and the cache file name)
        params.pop("models")
        d = _get(ERA5_URL, params, RAW / f"era5default_{city}.json", ERA5_LICENCE)
    h = d["hourly"]
    df = pd.DataFrame({"time": pd.to_datetime(h["time"]), "speed_kmh": h["wind_speed_10m"],
                       "dir_from_deg": h["wind_direction_10m"], "rh_pct": h["relative_humidity_2m"]})
    return df.dropna().reset_index(drop=True)


# Only the months the CAMS study uses: Oct-Jan (post-monsoon + winter) and Jul-Aug (monsoon).
CAMS_WINDOWS = [("2022-08-01", "2022-08-31"), ("2022-10-01", "2023-01-31"), ("2023-07-01", "2023-08-31"),
                ("2023-10-01", "2024-01-31"), ("2024-07-01", "2024-08-31"), ("2024-10-01", "2025-01-31"),
                ("2025-07-01", "2025-08-31"), ("2025-10-01", "2025-11-30"),
                # version-1 extension: winter 2025-26 and the 2026 monsoon and post-monsoon
                ("2025-12-01", "2026-01-31"), ("2026-07-01", "2026-08-31"), ("2026-10-01", "2026-11-30")]


def fetch_cams_grid(chunk: int = 32, pause: float = 2.0) -> tuple[np.ndarray, pd.DatetimeIndex]:
    """Daily-mean PM2.5 (ug/m3) on the 16 x 16 CAMS grid: array (days, 16, 16) and the day index.
    One cached request per (block of `chunk` grid points, season window), so an interrupted or
    rate-limited download resumes where it stopped."""
    LA, LO = np.meshgrid(CAMS_LATS, CAMS_LONS, indexing="ij")
    lat, lon = LA.ravel(), LO.ravel()
    cols = []
    for k in range(0, lat.size, chunk):
        per_window = []
        for w, (a, b) in enumerate(CAMS_WINDOWS):
            cache = RAW / "cams" / f"cams_pts{k:03d}-{k + chunk - 1:03d}_{a}_{b}.json"
            fresh = not cache.exists()
            params = {"latitude": ",".join(map(str, lat[k:k + chunk])),
                      "longitude": ",".join(map(str, lon[k:k + chunk])),
                      "hourly": "pm2_5", "domains": "cams_global", "timezone": "Asia/Kolkata",
                      "start_date": a, "end_date": b}
            d = _get(CAMS_URL, params, cache, CAMS_LICENCE)
            if fresh:
                time.sleep(pause)
            d = d if isinstance(d, list) else [d]
            per_window.append([pd.Series(loc["hourly"]["pm2_5"], index=pd.to_datetime(loc["hourly"]["time"]),
                                         dtype=float).resample("D").mean() for loc in d])
        for q in range(len(per_window[0])):
            cols.append(pd.concat([pw[q] for pw in per_window]).sort_index())
    days = cols[0].index
    arr = np.stack([c.reindex(days).to_numpy() for c in cols], 1).reshape(len(days), 16, 16)
    return arr, days


# ------------------------------------------------------------------------------------------------
# seasonal wind roses
# ------------------------------------------------------------------------------------------------
SPEED_EDGES = np.array([0.0, 3.0, 6.0, 10.0, 15.0, np.inf])      # km/h
N_DIR = 36


def season_mask(times: pd.Series, season: str) -> np.ndarray:
    return times.dt.month.isin(SEASONS[season]).to_numpy()


@dataclass
class WindRose:
    """Empirical joint distribution of (direction, speed) in 36 x 5 bins.

    Each bin is represented by its centre direction and the mean observed speed of its members, so
    sampling returns one of at most 180 distinct winds (one Green's-function kernel each).
    ``rotation_deg`` rotates every direction (used for the controlled rotation experiment).
    """
    prob: np.ndarray                    # (n_dir, 5) probabilities
    speed: np.ndarray                   # (n_dir, 5) mean speed in each bin (km/h)
    rotation_deg: float = 0.0
    name: str = ""
    meta: dict = field(default_factory=dict)
    dir_deg: np.ndarray = None          # direction (from) of each row; default 10 degrees per row

    def __post_init__(self):
        if self.dir_deg is None:
            self.dir_deg = 10.0 * np.arange(self.prob.shape[0])

    @classmethod
    def from_obs(cls, dir_from_deg, speed_kmh, name=""):
        d = np.mod(np.asarray(dir_from_deg, float), 360.0)
        s = np.asarray(speed_kmh, float)
        di = np.floor((d + 5.0) / 10.0).astype(int) % N_DIR          # bin k is centred on 10k degrees
        si = np.clip(np.searchsorted(SPEED_EDGES, s, side="right") - 1, 0, len(SPEED_EDGES) - 2)
        cnt = np.zeros((N_DIR, 5))
        ssum = np.zeros((N_DIR, 5))
        np.add.at(cnt, (di, si), 1)
        np.add.at(ssum, (di, si), s)
        speed = np.where(cnt > 0, ssum / np.maximum(cnt, 1), 0.0)
        return cls(prob=cnt / cnt.sum(), speed=speed, name=name,
                   meta={"n_hours": int(s.size), "mean_speed_kmh": float(s.mean()),
                         "calm_share": float(np.mean(s < 3.0))})

    def rotated(self, deg: float) -> "WindRose":
        return WindRose(self.prob, self.speed, self.rotation_deg + deg, f"{self.name} +{deg:g} deg",
                        dict(self.meta), self.dir_deg)

    def coarsened(self, n_dir: int = 8) -> "WindRose":
        """Misspecified rose for the stress test: n_dir equal sectors centred on 0, 360/n_dir, ...;
        each keeps its total frequency and one frequency-weighted mean speed (speed classes merged)."""
        width = 360.0 / n_dir
        sector = np.round(self.dir_deg / width).astype(int) % n_dir
        prob = np.zeros((n_dir, self.prob.shape[1]))
        speed = np.zeros_like(prob)
        for k in range(n_dir):
            pk = self.prob[sector == k].sum()
            if pk > 0:
                prob[k, 0] = pk
                speed[k, 0] = (self.prob[sector == k] * self.speed[sector == k]).sum() / pk
        return WindRose(prob, speed, self.rotation_deg, f"{self.name} coarse{n_dir}", dict(self.meta),
                        width * np.arange(n_dir))

    def sample(self, n: int, rng: np.random.Generator):
        """n winds as velocity components (vx east, vy north) in km/h, i.e. where the air goes."""
        ncol = self.prob.shape[1]
        flat = rng.choice(self.prob.size, size=n, p=self.prob.ravel())
        di, si = np.divmod(flat, ncol)
        frm = np.deg2rad(self.dir_deg[di] + self.rotation_deg)        # direction the wind comes from
        spd = self.speed[di, si]
        return -spd * np.sin(frm), -spd * np.cos(frm)

    def mean_direction_from(self) -> float:
        """Circular mean of the direction the wind comes from, weighted by frequency (degrees)."""
        th = np.deg2rad(self.dir_deg + self.rotation_deg)
        w = self.prob.sum(1)
        return float(np.rad2deg(np.arctan2((w * np.sin(th)).sum(), (w * np.cos(th)).sum())) % 360)


def seasonal_roses(df: pd.DataFrame, city: str) -> dict:
    return {s: WindRose.from_obs(df.dir_from_deg[m], df.speed_kmh[m], name=f"{city} {s}")
            for s in SEASONS for m in [season_mask(df.time, s)]}


def seasonal_rh(df: pd.DataFrame) -> dict:
    """Hourly relative humidity (fraction) per season, for the sensor error model."""
    return {s: np.clip(df.rh_pct[season_mask(df.time, s)].to_numpy() / 100.0, 0.05, 0.99) for s in SEASONS}


# ------------------------------------------------------------------------------------------------
# low-cost sensor error model
# ------------------------------------------------------------------------------------------------
def hygroscopic_factor(rh, kappa_h):
    """kappa-Koehler growth of PM mass seen by an optical sensor (Crilley et al. 2018, AMT 11, 709):
    f = 1 + (kappa_h / 1.65) / (1 / a_w - 1), with water activity a_w = RH (capped at 0.95)."""
    aw = np.clip(rh, 1e-6, 0.95)
    return 1.0 + (kappa_h / 1.65) / (1.0 / aw - 1.0)


@dataclass
class SensorModel:
    """
    Raw reading of sensor i:  r_i = g_i * f(RH; kappa_i) * c_i * (1 + a * e1) + b * e2,
    with unit-to-unit gain g_i ~ N(1, gain_sd) and hygroscopicity kappa_i ~ N(kappa_nom, kappa_sd)
    fixed per sensor, heteroscedastic noise (a: proportional, b: floor) and one RH value per map
    (city-wide). The network operator then applies the nominal humidity correction
    y_i = r_i / f(RH; kappa_nom), so what remains is unit-to-unit spread that grows with humidity.
    """
    gain_sd: float = 0.10
    kappa_nom: float = 0.40
    kappa_sd: float = 0.10
    prop_sd: float = 0.10
    floor_sd: float = 0.0               # set in absolute units by the caller (e.g. 2 % of field s.d.)

    def draw_units(self, p: int, rng):
        g = 1.0 + self.gain_sd * rng.standard_normal(p)
        kap = np.clip(self.kappa_nom + self.kappa_sd * rng.standard_normal(p), 0.05, None)
        return g, kap

    def measure(self, c_at_sensors: np.ndarray, rh: np.ndarray, units, rng):
        """c_at_sensors: (p, m) true values; rh: (m,) humidity per map. Returns corrected readings (p, m)."""
        g, kap = units
        f_true = hygroscopic_factor(rh[None, :], kap[:, None])
        raw = g[:, None] * f_true * c_at_sensors * (1.0 + self.prop_sd * rng.standard_normal(c_at_sensors.shape))
        raw = raw + self.floor_sd * rng.standard_normal(c_at_sensors.shape)
        return raw / hygroscopic_factor(rh[None, :], self.kappa_nom)


# ------------------------------------------------------------------------------------------------
# command line
# ------------------------------------------------------------------------------------------------
def _summary():
    for f in sorted(RAW.glob("*.provenance.json")):
        p = json.loads(f.read_text())
        print(f"{f.name.replace('.provenance.json', '')}: {p['bytes']:,} bytes, retrieved {p['retrieved_utc']}, sha256 {p['sha256'][:12]}")
    if not any(RAW.glob("*.provenance.json")):
        print("nothing cached yet")


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "summary"
    if cmd == "fetch":
        for c in CITIES:
            df = fetch_era5(c)
            print(c, len(df), "hours;", {s: r.meta for s, r in seasonal_roses(df, c).items()})
        arr, days = fetch_cams_grid()
        print("CAMS grid", arr.shape, days[0].date(), "to", days[-1].date(), f"{np.isnan(arr).mean():.1%} missing")
    _summary()
