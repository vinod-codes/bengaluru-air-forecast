"""Predict tomorrow's air quality in Bengaluru and give a plain answer.

Usage:
    python predict_tomorrow.py

What it does:
  1. Re-fetches the latest PM2.5 from Open-Meteo (fetch_data.py).
  2. Re-trains the random forest on all available days (fast, ~1 minute).
  3. Predicts the daily mean PM2.5 for the day after the last observed
     day, maps it to an AQI band, and prints a plain-English verdict:
     plan outdoor field work, or keep it indoors?

The predicted date is printed explicitly -- it is always "the day after
the last complete day of data", which is normally tomorrow.
"""

import subprocess
import sys
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd
from sklearn.ensemble import RandomForestRegressor

BASE_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE_DIR))

from train import build_features, pm25_to_band  # noqa: E402

FEATURES = ["lag_1", "lag_2", "lag_3", "lag_7",
            "roll3_mean", "roll7_mean", "day_of_week", "month"]

ADVICE = {
    "Good": "Go ahead -- plan outdoor field work. Air is clean.",
    "Moderate": "Outdoor work is OK, but take it easier if you are "
                "sensitive to dust or smoke.",
    "Unhealthy for Sensitive Groups": "Sensitive people should keep "
                "outdoor work short. Others can go out, but watch how you feel.",
    "Unhealthy": "Avoid long outdoor field work tomorrow. "
                 "Move it indoors if you can.",
    "Very Unhealthy": "Stay indoors tomorrow. Do not plan outdoor field work.",
}


def main() -> None:
    # Step 1: fresh data, so the lags are genuinely the latest days.
    subprocess.run([sys.executable, str(BASE_DIR / "fetch_data.py")],
                   check=True)

    daily = pd.read_csv(BASE_DIR / "data" / "bengaluru_pm25_daily.csv")
    daily["date"] = pd.to_datetime(daily["date"])
    last_day = daily["date"].max()
    tomorrow = last_day + pd.Timedelta(days=1)

    # Stale-data warning: if the newest complete day is not yesterday,
    # say so loudly — the "tomorrow" below is only the day after the
    # last observed day, which may already be in the past.
    today_ist = pd.Timestamp(datetime.now(ZoneInfo("Asia/Kolkata")).date())
    age_days = (today_ist - last_day).days
    if age_days > 1:
        print(f"\nWARNING: data is stale — last complete day is "
              f"{last_day.date()} ({age_days} days ago). The forecast "
              f"below is for {tomorrow.date()}, the day after the last "
              "observed day, not necessarily tomorrow. Check the "
              "Open-Meteo fetch above for errors.")

    # Step 2: build the feature row for tomorrow from the observed days.
    # Every value below is a real past day; only tomorrow itself is unknown.
    # (build_features() is reused for the training rows: it drops the last
    # row because its target -- tomorrow -- is not observed yet.)
    train_df = build_features(daily)
    row = {}
    s = daily.set_index("date")["pm25_mean"]
    row["lag_1"] = s.loc[last_day]
    row["lag_2"] = s.loc[last_day - pd.Timedelta(days=1)]
    row["lag_3"] = s.loc[last_day - pd.Timedelta(days=2)]
    row["lag_7"] = s.loc[last_day - pd.Timedelta(days=6)]
    row["roll3_mean"] = s.loc[last_day - pd.Timedelta(days=2):last_day].mean()
    row["roll7_mean"] = s.loc[last_day - pd.Timedelta(days=6):last_day].mean()
    row["day_of_week"] = tomorrow.day_of_week
    row["month"] = tomorrow.month

    # Train on every complete day available, then predict.
    model = RandomForestRegressor(n_estimators=300, random_state=42, n_jobs=-1)
    model.fit(train_df[FEATURES], train_df["target"])
    pred = float(model.predict(pd.DataFrame([row], columns=FEATURES))[0])
    band = pm25_to_band(pred)

    print()
    print(f"Last observed day : {last_day.date()} "
          f"(daily mean PM2.5 {row['lag_1']:.1f} µg/m³)")
    print(f"Prediction for    : {tomorrow.date()} ({tomorrow.day_name()})")
    print(f"Predicted PM2.5   : {pred:.1f} µg/m³  ->  {band}")
    print(f"Verdict           : {ADVICE[band]}")
    print()
    print("Note: this is a forecast from past PM2.5 only. A sudden local "
          "event (fireworks, a traffic jam, a fire) can still surprise it.")


if __name__ == "__main__":
    main()
