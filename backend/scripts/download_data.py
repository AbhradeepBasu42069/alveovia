"""
Fetch every dataset ALVEOVIA trains on. No API keys, no accounts, no logins.

    1. UCI Beijing Multi-Site Air-Quality  (12 stations x 4 years, hourly)
       PM2.5, PM10, SO2, NO2, CO, O3 co-located with temperature, pressure,
       dew point, rainfall, wind direction and wind speed. This is the corpus
       for the kriging GNN, the forecaster and the source-apportionment model:
       twelve simultaneous multi-pollutant records is exactly the structure a
       receptor model and a spatial interpolator both need.

    2. UCI Air Quality (De Vito)  (one Italian city, hourly, 9358 records)
       Co-located reference-grade analysers and metal-oxide sensors. Used as an
       independent validation city for the fingerprinting model.

    3. Open-Meteo / CAMS reanalysis for a panel of world cities
       Multi-year hourly reanalysis including boundary-layer height, which the
       UCI datasets lack and which the dispersion model depends on.

Run:  python -m scripts.download_data --all
"""

from __future__ import annotations

import argparse
import asyncio
import io
import sys
import zipfile
from datetime import date, timedelta
from pathlib import Path

import httpx
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from pneuma.config import settings  # noqa: E402

RAW = settings.data_dir / "raw"
PROCESSED = settings.data_dir / "processed"

BEIJING_URL = (
    "https://archive.ics.uci.edu/static/public/501/"
    "beijing+multi+site+air+quality+data.zip"
)
DEVITO_URL = "https://archive.ics.uci.edu/static/public/360/air+quality.zip"

#: Coordinates of the twelve Beijing monitoring stations. Published with the
#: dataset description and cross-checked against the Beijing MEMC station list.
#: The GNN needs them; the CSVs do not carry them.
BEIJING_STATIONS: dict[str, tuple[float, float, str]] = {
    "Aotizhongxin": (39.982, 116.397, "urban"),
    "Changping": (40.217, 116.230, "suburban"),
    "Dingling": (40.292, 116.220, "background"),
    "Dongsi": (39.929, 116.417, "urban"),
    "Guanyuan": (39.929, 116.339, "urban"),
    "Gucheng": (39.914, 116.184, "urban_industrial"),
    "Huairou": (40.328, 116.628, "background"),
    "Nongzhanguan": (39.937, 116.461, "urban"),
    "Shunyi": (40.127, 116.655, "suburban"),
    "Tiantan": (39.886, 116.407, "urban"),
    "Wanliu": (39.987, 116.287, "urban_traffic"),
    "Wanshouxigong": (39.878, 116.352, "urban"),
}

#: Cities for the CAMS reanalysis panel. Chosen to span very different aerosol
#: regimes so the models are not tuned to one chemistry: a South Asian
#: combustion-and-dust regime, a European traffic regime, an East Asian
#: industrial regime, and a North American photochemical regime.
CITY_PANEL: dict[str, tuple[float, float]] = {
    "delhi": (28.6139, 77.2090),
    "mumbai": (19.0760, 72.8777),
    "bengaluru": (12.9716, 77.5946),
    "kolkata": (22.5726, 88.3639),
    "london": (51.5074, -0.1278),
    "beijing": (39.9042, 116.4074),
    "los_angeles": (34.0522, -118.2437),
    "sao_paulo": (-23.5505, -46.6333),
    "lagos": (6.5244, 3.3792),
    "jakarta": (-6.2088, 106.8456),
}


def _ensure_dirs() -> None:
    RAW.mkdir(parents=True, exist_ok=True)
    PROCESSED.mkdir(parents=True, exist_ok=True)


def download_beijing(force: bool = False) -> Path:
    """Download and consolidate the twelve-station Beijing corpus."""
    _ensure_dirs()
    out = PROCESSED / "beijing_multisite.parquet"
    if out.exists() and not force:
        print(f"[beijing] already present: {out}")
        return out

    archive = RAW / "beijing_multisite.zip"
    if not archive.exists() or force:
        print("[beijing] downloading from UCI ...")
        with httpx.Client(timeout=300.0, follow_redirects=True) as client:
            response = client.get(BEIJING_URL)
            response.raise_for_status()
            archive.write_bytes(response.content)
    print(f"[beijing] archive {archive.stat().st_size / 1e6:.1f} MB")

    frames: list[pd.DataFrame] = []
    with zipfile.ZipFile(archive) as z:
        inner_names = [n for n in z.namelist() if n.lower().endswith(".zip")]
        csv_sources: list[tuple[str, bytes]] = []
        if inner_names:
            with zipfile.ZipFile(io.BytesIO(z.read(inner_names[0]))) as inner:
                for name in inner.namelist():
                    if name.lower().endswith(".csv"):
                        csv_sources.append((name, inner.read(name)))
        for name in z.namelist():
            if name.lower().endswith(".csv"):
                csv_sources.append((name, z.read(name)))

        for name, blob in csv_sources:
            df = pd.read_csv(io.BytesIO(blob))
            if "station" not in df.columns:
                continue
            frames.append(df)

    if not frames:
        raise RuntimeError("no station CSVs found inside the Beijing archive")

    data = pd.concat(frames, ignore_index=True)
    data["timestamp"] = pd.to_datetime(
        data[["year", "month", "day", "hour"]].rename(
            columns={"year": "year", "month": "month", "day": "day", "hour": "hour"}
        ),
        errors="coerce",
    )
    data = data.dropna(subset=["timestamp"])

    coords = pd.DataFrame(
        [
            {"station": k, "latitude": v[0], "longitude": v[1], "site_type": v[2]}
            for k, v in BEIJING_STATIONS.items()
        ]
    )
    data = data.merge(coords, on="station", how="left")

    rename = {
        "PM2.5": "pm2_5", "PM10": "pm10", "SO2": "so2", "NO2": "no2",
        "CO": "co", "O3": "o3", "TEMP": "temperature", "PRES": "pressure",
        "DEWP": "dew_point", "RAIN": "precipitation", "WSPM": "wind_speed",
        "wd": "wind_direction_cardinal",
    }
    data = data.rename(columns=rename)

    cardinal = {
        "N": 0, "NNE": 22.5, "NE": 45, "ENE": 67.5, "E": 90, "ESE": 112.5,
        "SE": 135, "SSE": 157.5, "S": 180, "SSW": 202.5, "SW": 225,
        "WSW": 247.5, "W": 270, "WNW": 292.5, "NW": 315, "NNW": 337.5,
    }
    data["wind_direction"] = data["wind_direction_cardinal"].map(cardinal)

    keep = [
        "timestamp", "station", "latitude", "longitude", "site_type",
        "pm2_5", "pm10", "so2", "no2", "co", "o3",
        "temperature", "pressure", "dew_point", "precipitation",
        "wind_speed", "wind_direction",
    ]
    data = data[[c for c in keep if c in data.columns]].sort_values(
        ["station", "timestamp"]
    )
    data.to_parquet(out, index=False)
    print(
        f"[beijing] {len(data):,} rows, {data['station'].nunique()} stations, "
        f"{data['timestamp'].min()} to {data['timestamp'].max()} -> {out}"
    )
    return out


def download_devito(force: bool = False) -> Path | None:
    """Download the UCI Air Quality (De Vito) validation set."""
    _ensure_dirs()
    out = PROCESSED / "devito_airquality.parquet"
    if out.exists() and not force:
        print(f"[devito] already present: {out}")
        return out

    archive = RAW / "devito_airquality.zip"
    try:
        if not archive.exists() or force:
            print("[devito] downloading from UCI ...")
            with httpx.Client(timeout=180.0, follow_redirects=True) as client:
                response = client.get(DEVITO_URL)
                response.raise_for_status()
                archive.write_bytes(response.content)

        with zipfile.ZipFile(archive) as z:
            name = next(n for n in z.namelist() if n.lower().endswith(".csv"))
            df = pd.read_csv(
                io.BytesIO(z.read(name)), sep=";", decimal=",", na_values=[-200]
            )
        df = df.dropna(axis=1, how="all").dropna(how="all")
        df["timestamp"] = pd.to_datetime(
            df["Date"] + " " + df["Time"].str.replace(".", ":", regex=False),
            format="%d/%m/%Y %H:%M:%S", errors="coerce",
        )
        df = df.dropna(subset=["timestamp"])
        df.to_parquet(out, index=False)
        print(f"[devito] {len(df):,} rows -> {out}")
        return out
    except Exception as exc:  # pragma: no cover - network dependent
        print(f"[devito] skipped ({exc})")
        return None


async def download_city_panel(years: int = 3, force: bool = False) -> Path:
    """
    Multi-year CAMS reanalysis + ERA5 meteorology for the city panel.

    Includes boundary-layer height, which is the single most informative
    meteorological predictor of urban pollution episodes and is missing from
    every classic benchmark dataset.
    """
    from pneuma.data.openmeteo import fetch_archive

    _ensure_dirs()
    out = PROCESSED / "city_panel.parquet"
    if out.exists() and not force:
        print(f"[panel] already present: {out}")
        return out

    end = date.today() - timedelta(days=6)
    start = end - timedelta(days=365 * years)
    frames: list[pd.DataFrame] = []

    for city, (lat, lon) in CITY_PANEL.items():
        print(f"[panel] {city} {start} -> {end}")
        try:
            air, weather = await fetch_archive(lat, lon, start, end)
        except Exception as exc:  # pragma: no cover - network dependent
            print(f"[panel] {city} failed: {exc}")
            continue

        df = pd.DataFrame({"timestamp": air.times})
        alias = {
            "pm2_5": "pm2_5", "pm10": "pm10", "nitrogen_dioxide": "no2",
            "ozone": "o3", "carbon_monoxide": "co", "sulphur_dioxide": "so2",
            "dust": "dust", "aerosol_optical_depth": "aod", "uv_index": "uv_index",
        }
        for src, dst in alias.items():
            if src in air.values:
                df[dst] = air.values[src]

        wdf = pd.DataFrame({"timestamp": weather.times})
        for key, arr in weather.values.items():
            wdf[key] = arr
        df = df.merge(wdf, on="timestamp", how="inner")
        df["city"] = city
        df["latitude"] = lat
        df["longitude"] = lon
        frames.append(df)
        await asyncio.sleep(1.5)  # be a good citizen of a free API

    if not frames:
        raise RuntimeError("city panel download produced no data")

    panel = pd.concat(frames, ignore_index=True).sort_values(["city", "timestamp"])
    panel.to_parquet(out, index=False)
    print(f"[panel] {len(panel):,} rows across {panel['city'].nunique()} cities -> {out}")
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Download ALVEOVIA training data")
    parser.add_argument("--all", action="store_true")
    parser.add_argument("--beijing", action="store_true")
    parser.add_argument("--devito", action="store_true")
    parser.add_argument("--panel", action="store_true")
    parser.add_argument("--years", type=int, default=3)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    if args.all or args.beijing:
        download_beijing(args.force)
    if args.all or args.devito:
        download_devito(args.force)
    if args.all or args.panel:
        asyncio.run(download_city_panel(args.years, args.force))

    if not any([args.all, args.beijing, args.devito, args.panel]):
        parser.print_help()


if __name__ == "__main__":
    main()
