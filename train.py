"""Train and evaluate the aqi-nodi forecaster.

Question it answers: should I plan outdoor field work tomorrow, or will
the air in Bengaluru be bad?

Model: RandomForestRegressor on daily mean PM2.5.
  Features (all known by the end of today, nothing from the future):
    - lag_1, lag_2, lag_3, lag_7 : daily mean PM2.5 1, 2, 3 and 7 days ago
    - roll3_mean, roll7_mean    : rolling 3-day and 7-day mean PM2.5
    - day_of_week, month         : calendar signals (traffic / season)
  Target: tomorrow's daily mean PM2.5 (µg/m³).

AQI band: the regression output is mapped onto the standard US EPA PM2.5
24-hour bands (Good 0-12.0, Moderate 12.1-35.4, Unhealthy for Sensitive
Groups 35.5-55.4, Unhealthy 55.5-150.4, Very Unhealthy above that).
Why band the regression instead of training a separate classifier?
One model means the number and the band can never disagree with each
other, and the band thresholds are a fixed public standard, not something
the model has to re-learn from limited data. The trade-off is that a
prediction just either side of a threshold flips the band, so band
accuracy near a boundary is fragile -- the MAE/RMSE are the honest
measure of the model, the band is the human-readable summary.

Split: TIME-BASED, never shuffled. Train on all days except the last 60,
test on the most recent 60 days. Shuffling a time series leaks the future
into training (tomorrow's air looks a lot like today's), so a shuffled
split would flatter the metrics and lie about how the model does on days
it has genuinely never seen.

Also reported: a persistence baseline (predict tomorrow = today). If the
forest cannot beat "same as today", it has learned nothing.
"""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data" / "bengaluru_pm25_daily.csv"
RESULTS_DIR = BASE_DIR / "results"
TEST_DAYS = 60  # most recent 60 days are the held-out test set

# US EPA 24-hour PM2.5 breakpoints (µg/m³) -> band name.
BANDS = [
    (12.0, "Good"),
    (35.4, "Moderate"),
    (55.4, "Unhealthy for Sensitive Groups"),
    (150.4, "Unhealthy"),
    (float("inf"), "Very Unhealthy"),
]


def pm25_to_band(value: float) -> str:
    """Map a PM2.5 concentration to its AQI band name."""
    for limit, name in BANDS:
        if value <= limit:
            return name
    return "Very Unhealthy"


def build_features(daily: pd.DataFrame) -> pd.DataFrame:
    """Add lag / rolling / calendar features and tomorrow's target."""
    df = daily.copy()
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values("date").reset_index(drop=True)

    for lag in (1, 2, 3, 7):
        df[f"lag_{lag}"] = df["pm25_mean"].shift(lag)
    # Rolling means use only past days (shift(1) first) -- no peeking.
    df["roll3_mean"] = df["pm25_mean"].shift(1).rolling(3).mean()
    df["roll7_mean"] = df["pm25_mean"].shift(1).rolling(7).mean()
    df["day_of_week"] = df["date"].dt.day_of_week  # Monday=0
    df["month"] = df["date"].dt.month
    df["target"] = df["pm25_mean"].shift(-1)  # tomorrow's daily mean
    return df.dropna().reset_index(drop=True)


def main() -> None:
    daily = pd.read_csv(DATA_PATH)
    print(f"Loaded {len(daily)} daily rows "
          f"({daily['date'].min()} to {daily['date'].max()})")

    df = build_features(daily)
    if len(df) <= TEST_DAYS + 30:
        raise SystemExit(
            f"Not enough usable days ({len(df)}) for a {TEST_DAYS}-day "
            "held-out test plus a meaningful training set. "
            "Run fetch_data.py to refresh the data first.")
    features = ["lag_1", "lag_2", "lag_3", "lag_7",
                "roll3_mean", "roll7_mean", "day_of_week", "month"]
    X, y = df[features], df["target"]

    # ---- Time-based split: last 60 days are the test set. No shuffling. ----
    X_train, X_test = X.iloc[:-TEST_DAYS], X.iloc[-TEST_DAYS:]
    y_train, y_test = y.iloc[:-TEST_DAYS], y.iloc[-TEST_DAYS:]
    test_dates = df["date"].iloc[-TEST_DAYS:]
    print(f"Train: {len(X_train)} days "
          f"({df['date'].iloc[0].date()} to {df['date'].iloc[-TEST_DAYS - 1].date()})")
    print(f"Test : {len(X_test)} days "
          f"({test_dates.iloc[0].date()} to {test_dates.iloc[-1].date()})")

    model = RandomForestRegressor(
        n_estimators=300, random_state=42, n_jobs=-1)
    model.fit(X_train, y_train)
    pred = model.predict(X_test)

    mae = mean_absolute_error(y_test, pred)
    rmse = float(np.sqrt(mean_squared_error(y_test, pred)))

    # Persistence baseline: tomorrow's PM2.5 = today's PM2.5.
    base_pred = X_test["lag_1"].to_numpy()
    base_mae = mean_absolute_error(y_test, base_pred)
    base_rmse = float(np.sqrt(mean_squared_error(y_test, base_pred)))

    # Band accuracy: band the prediction and the truth with the same rules.
    true_bands = [pm25_to_band(v) for v in y_test]
    pred_bands = [pm25_to_band(v) for v in pred]
    band_acc = float(np.mean([t == p for t, p in zip(true_bands, pred_bands)]))
    # Baseline band accuracy (persistence), for the same comparison.
    base_bands = [pm25_to_band(v) for v in base_pred]
    base_band_acc = float(np.mean([t == p for t, p in zip(true_bands, base_bands)]))

    print("\n=== RESULTS (test = most recent 60 days, never seen in training) ===")
    print(f"Random forest  MAE  : {mae:.2f} µg/m³")
    print(f"Random forest  RMSE : {rmse:.2f} µg/m³")
    print(f"Random forest  band accuracy: {band_acc:.1%}")
    print(f"Persistence    MAE  : {base_mae:.2f} µg/m³")
    print(f"Persistence    RMSE : {base_rmse:.2f} µg/m³")
    print(f"Persistence    band accuracy: {base_band_acc:.1%}")
    print(f"Mean daily PM2.5 in test period: {y_test.mean():.1f} µg/m³")

    print("\nFeature importance:")
    for name, imp in sorted(zip(features, model.feature_importances_),
                            key=lambda t: -t[1]):
        print(f"  {name:<12} {imp:.3f}")

    # Save the trained model + a test-set plot for the README.
    # model.joblib is an inspection artifact only (feature importances,
    # quick what-if checks); predict_tomorrow.py deliberately retrains
    # in-process on the freshest data instead of loading a stale binary,
    # and the file is gitignored, never committed.
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    import joblib  # noqa: E402  (import here so the script still runs without it)
    joblib.dump(model, RESULTS_DIR / "model.joblib")
    print(f"\nSaved model: {RESULTS_DIR / 'model.joblib'}")

    plt.figure(figsize=(10, 4))
    plt.plot(test_dates, y_test, label="Actual tomorrow PM2.5", marker="o", ms=3)
    plt.plot(test_dates, pred, label="Predicted", marker="x", ms=3)
    plt.ylabel("Daily mean PM2.5 (µg/m³)")
    plt.title("aqi-nodi: actual vs predicted PM2.5 (last 60 days, held-out test set)")
    plt.legend()
    plt.tight_layout()
    plot_path = RESULTS_DIR / "test_actual_vs_predicted.png"
    plt.savefig(plot_path, dpi=120)
    print(f"Saved plot: {plot_path}")


if __name__ == "__main__":
    main()
