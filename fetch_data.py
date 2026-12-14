"""Fetch hourly PM2.5 for Bengaluru from the Open-Meteo Air Quality API.

Free, no API key needed. Docs: https://open-meteo.com/en/docs/air-quality-api
Coordinates: Bengaluru, latitude 12.97, longitude 77.59.

Output: data/bengaluru_pm25_hourly.csv (raw hourly values as returned)
        data/bengaluru_pm25_daily.csv  (one row per day: mean + max PM2.5)
"""

import sys
from datetime import datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd
import requests

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"

API_URL = "https://air-quality-api.open-meteo.com/v1/air-quality"
LATITUDE = 12.97
LONGITUDE = 77.59
START_DATE = "2024-01-01"
# End at yesterday (Asia/Kolkata): the API serves data up to ~today,
# and today is still a partial day. Computed at run time so the
# forecast never freezes on an old hardcoded date.
END_DATE = (datetime.now(ZoneInfo("Asia/Kolkata")).date()
            - timedelta(days=1)).isoformat()
MIN_HOURS_PER_DAY = 20  # days with fewer readings are partial, not full days


def main() -> None:
    params = {
        "latitude": LATITUDE,
        "longitude": LONGITUDE,
        "hourly": "pm2_5",
        "start_date": START_DATE,
        "end_date": END_DATE,
        "timezone": "Asia/Kolkata",
    }
    print(f"Fetching hourly PM2.5 for Bengaluru ({LATITUDE}, {LONGITUDE}) ...")
    resp = requests.get(API_URL, params=params, timeout=120)
    resp.raise_for_status()
    payload = resp.json()

    hourly = payload["hourly"]
    df = pd.DataFrame({"time": hourly["time"], "pm2_5": hourly["pm2_5"]})
    df["time"] = pd.to_datetime(df["time"])
    df = df.sort_values("time").reset_index(drop=True)

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    hourly_path = DATA_DIR / "bengaluru_pm25_hourly.csv"
    df.to_csv(hourly_path, index=False)

    # Aggregate to one row per day: mean and max PM2.5 (µg/m³).
    df["date"] = df["time"].dt.date
    daily = (
        df.groupby("date")["pm2_5"]
        .agg(["mean", "max", "count"])
        .rename(columns={"mean": "pm25_mean", "max": "pm25_max", "count": "hours"})
        .reset_index()
    )
    # A day with only a few hourly readings is not a full day's air;
    # training on it as one would teach the model a biased mean.
    partial = int((daily["hours"] < MIN_HOURS_PER_DAY).sum())
    daily = daily[daily["hours"] >= MIN_HOURS_PER_DAY].reset_index(drop=True)
    if partial:
        print(f"Dropped {partial} partial day(s) with < {MIN_HOURS_PER_DAY} hourly readings")

    daily_path = DATA_DIR / "bengaluru_pm25_daily.csv"
    daily.to_csv(daily_path, index=False)

    print(f"Hourly rows : {len(df):,}")
    print(f"Date range  : {df['time'].min()} to {df['time'].max()}")
    print(f"Daily rows  : {len(daily)} days ({daily['date'].min()} to {daily['date'].max()})")
    print(f"Missing hourly values: {int(df['pm2_5'].isna().sum())}")
    print(f"Daily mean PM2.5 overall: {daily['pm25_mean'].mean():.1f} µg/m³")
    print(f"Saved: {hourly_path}")
    print(f"Saved: {daily_path}")


if __name__ == "__main__":
    sys.exit(main())
