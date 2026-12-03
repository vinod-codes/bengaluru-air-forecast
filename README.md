# aqi-nodi — tomorrow's air in Bengaluru

**"nodi" is Kannada for "look / see".** This project answers one practical question: *should I plan outdoor field work tomorrow, or will the air be bad?*

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Python 3.12](https://img.shields.io/badge/Python-3.12-blue.svg)](https://www.python.org/)
[![scikit-learn 1.9.1](https://img.shields.io/badge/scikit--learn-1.9.1-orange.svg)](https://scikit-learn.org/)

```text
$ python predict_tomorrow.py
Last observed day : 2026-12-02 (daily mean PM2.5 8.8 µg/m³)
Prediction for    : 2026-12-03 (Thursday)
Predicted PM2.5   : 22.7 µg/m³  ->  Moderate
Verdict           : Outdoor work is OK, but take it easier if you are sensitive to dust or smoke.
```

## What it is

It fetches real PM2.5 data for Bengaluru, learns how tomorrow's air relates to the last few days, and predicts tomorrow's daily mean PM2.5 and its AQI band — then says in plain words whether outdoor work is a good idea.

Most air-quality tutorials predict a generic city's AQI from a ready-made dataset. This one is built around a real decision in a real city: the data is fetched for Bengaluru's coordinates (12.97° N, 77.59° E), and the output is a verdict — plan outdoor work, take it easy, or stay indoors — not just a number.

## Quick start

```bash
python predict_tomorrow.py   # fetch → retrain → predict; the one command for daily use
```

Or run the steps separately: `python fetch_data.py`, then `python train.py`. Python 3.12 with scikit-learn 1.9.1, pandas, numpy, matplotlib. The data comes from the free Open-Meteo Air Quality API — no key needed, but you need internet for the fetch.

## How it works

1. `fetch_data.py` pulls hourly PM2.5 from Open-Meteo and aggregates it to one row per day (mean + max).
2. `train.py` builds features from past days only and trains a **RandomForestRegressor** to predict tomorrow's daily mean PM2.5.
3. The predicted number is mapped onto the standard US EPA PM2.5 bands: Good (0–12.0), Moderate (12.1–35.4), Unhealthy for Sensitive Groups (35.5–55.4), Unhealthy (55.5–150.4), Very Unhealthy (above 150.4 µg/m³). Banding the regression output keeps the number and the band from ever contradicting each other.
4. `predict_tomorrow.py` re-fetches the latest data, retrains, and prints tomorrow's forecast with a plain-English verdict.

| Feature | Meaning |
|---|---|
| `lag_1`, `lag_2`, `lag_3`, `lag_7` | Daily mean PM2.5 1, 2, 3 and 7 days ago |
| `roll3_mean`, `roll7_mean` | Rolling 3-day and 7-day mean PM2.5 (past days only) |
| `day_of_week`, `month` | Calendar signals — traffic patterns and season |

### Why the split is time-based (this matters)

The test set is the **most recent 60 days** (3 Oct – 1 Dec 2026) and the model trains on everything before that. The data is **never shuffled**. Air quality is a time series: tomorrow looks a lot like today. If you shuffle the days and split randomly, days from the future end up in the training set, and the model gets to "peek" at the answers. The metrics look great and mean nothing. A time-based split tests the model the way it will actually be used — on days it has genuinely never seen.

## Features

| Feature | What it does |
|---|---|
| Free API fetch, no key | Pulls hourly PM2.5 for Bengaluru from Open-Meteo and aggregates to daily |
| Lag + rolling features | Only past days are used — no peeking at the future |
| Random forest forecaster | 300 trees; predicts tomorrow's daily mean PM2.5 |
| EPA band mapping | Turns the number into Good / Moderate / Unhealthy… with a plain-English verdict |
| Honest baseline comparison | Every run is scored against "tomorrow = today", so you can see if the model earns its keep |
| Test-set plot | `results/test_actual_vs_predicted.png` shows predicted vs actual for the 60 test days |

![Actual vs predicted PM2.5 on the 60-day test set](results/test_actual_vs_predicted.png)

## Results (measured, 3 Dec 2026)

Test set = the most recent 60 days (3 Oct – 1 Dec 2026), which the model never saw during training. Mean daily PM2.5 in the test period: 25.2 µg/m³.

| Model | MAE | RMSE | Band accuracy |
|---|---|---|---|
| **Random forest** | **9.57 µg/m³** | **11.85 µg/m³** | **56.7%** |
| Persistence baseline (tomorrow = today) | 9.21 µg/m³ | 12.86 µg/m³ | 63.3% |

The baseline is the honest comparison: "predict tomorrow's air will be exactly like today's". The forest **beats the baseline on RMSE** (11.85 vs 12.86 — it handles big-change days better) but **loses on MAE and on band accuracy**. In plain words: on a typical day, just assuming tomorrow is like today is about as good as this model. That is a real finding, not a failure to hide — PM2.5 is strongly autocorrelated, and past PM2.5 alone carries only so much signal. The next step that would actually help is adding weather (wind, rain, temperature), not a fancier model.

Most important feature by far: **yesterday's PM2.5 (`lag_1`, importance 0.53)**, then the 3-day rolling mean (0.14). Day of week barely matters (0.03).
