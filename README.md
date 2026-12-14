# aqi-nodi — tomorrow's air in Bengaluru

**"nodi" is Kannada for "look / see".** This project answers one practical question: *should I plan outdoor field work tomorrow, or will the air be bad?*

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Python 3.12](https://img.shields.io/badge/Python-3.12-blue.svg)](https://www.python.org/)
[![scikit-learn 1.9.1](https://img.shields.io/badge/scikit--learn-1.9.1-orange.svg)](https://scikit-learn.org/)

```text
$ python predict_tomorrow.py
Last observed day : 2026-12-13 (daily mean PM2.5 33.5 µg/m³)
Prediction for    : 2026-12-14 (Monday)
Predicted PM2.5   : 30.5 µg/m³  ->  Moderate
Verdict           : Outdoor work is OK, but take it easier if you are sensitive to dust or smoke.
```

## What it is

It fetches real PM2.5 data for Bengaluru, learns how tomorrow's air relates to the last few days, and predicts tomorrow's daily mean PM2.5 and its AQI band — then says in plain words whether outdoor work is a good idea.

Most air-quality tutorials predict a generic city's AQI from a ready-made dataset. This one is built around a real decision in a real city: the data is fetched for Bengaluru's coordinates (12.97° N, 77.59° E), and the output is a verdict — plan outdoor work, take it easy, or stay indoors — not just a number.

## Quick start

```bash
pip install -r requirements.txt
python predict_tomorrow.py   # fetch → retrain → predict; the one command for daily use
```

Or run the steps separately: `python fetch_data.py`, then `python train.py`. Python 3.12; dependencies are pinned in `requirements.txt` (including `requests` for the fetch). The data comes from the free Open-Meteo Air Quality API — no key needed, but you need internet for the fetch. The fetch window always ends at yesterday (computed at run time), days with fewer than 20 hourly readings are dropped as partial, and if the newest complete day is ever older than yesterday the forecast prints a stale-data warning instead of quietly predicting a past date. No model binary is committed: `predict_tomorrow.py` retrains in-process on the freshest data.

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

The test set is the **most recent 60 days** (14 Oct – 12 Dec 2026 in the latest run) and the model trains on everything before that. The data is **never shuffled**. Air quality is a time series: tomorrow looks a lot like today. If you shuffle the days and split randomly, days from the future end up in the training set, and the model gets to "peek" at the answers. The metrics look great and mean nothing. A time-based split tests the model the way it will actually be used — on days it has genuinely never seen.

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
| **Random forest** | **9.75 µg/m³** | **12.21 µg/m³** | **60.0%** |
| Persistence baseline (tomorrow = today) | 9.31 µg/m³ | 13.09 µg/m³ | 60.0% |

The baseline is the honest comparison: "predict tomorrow's air will be exactly like today's". The forest **beats the baseline on RMSE** (12.21 vs 13.09 — it handles big-change days better) but **loses on MAE and only ties on band accuracy** (measured 14 Dec 2026, test = 14 Oct – 12 Dec 2026). In plain words: on a typical day, just assuming tomorrow is like today is about as good as this model. That is a real finding, not a failure to hide — PM2.5 is strongly autocorrelated, and past PM2.5 alone carries only so much signal. The next step that would actually help is adding weather (wind, rain, temperature), not a fancier model.

Most important feature by far: **yesterday's PM2.5 (`lag_1`, importance 0.53)**, then the 3-day rolling mean (0.14). Day of week barely matters (0.03).

## Data

- **25,608 hourly PM2.5 readings, 1,067 days: 1 Jan 2024 – 2 Dec 2026**, zero missing values. Overall daily mean PM2.5: 21.0 µg/m³.
- Source: Open-Meteo Air Quality API (**CAMS model data** for the Bengaluru grid cell — modelled, not measured by a street sensor). Full details in [`data/SOURCE.md`](data/SOURCE.md).
- Over the whole period the daily band was Moderate on 546 days, Good on 351, Unhealthy for Sensitive Groups on 163, and Unhealthy on 7 days. No Very Unhealthy day. Highest daily mean: 66.3 µg/m³ on 26 Oct 2024.

## Tech stack

| Layer | Technology | Why |
|---|---|---|
| Data | Open-Meteo Air Quality API | Free, no key, real Bengaluru data |
| Model | RandomForestRegressor (300 trees) | Handles non-linear patterns; reports feature importance |
| Evaluation | Time-based split, persistence baseline | The only honest way to test a forecaster |

## Project structure

```text
aqi-nodi/
├── fetch_data.py        # download hourly PM2.5 from Open-Meteo, aggregate to daily
├── train.py             # features, time-based split, train + evaluate, save model + plot
├── predict_tomorrow.py  # fetch fresh data, retrain, print tomorrow's forecast + verdict
├── data/
│   ├── SOURCE.md
│   ├── bengaluru_pm25_hourly.csv   # 25,608 readings
│   └── bengaluru_pm25_daily.csv    # 1,067 days
├── results/
│   └── test_actual_vs_predicted.png
└── README.md
```

`results/model.joblib` is not committed — it is regenerated by `train.py`.

## Testing

There are no automated tests in this repo. Results are verified by re-running `train.py`, which prints the MAE, RMSE, band accuracy and the baseline comparison — the numbers in this README come from that run.

## Limits

- **Weather is not in the features.** Wind clears pollution, rain washes it out, still winter air traps it. Without weather data the model can only say "like the last few days", and it will miss weather-driven changes.
- **One-off events are invisible to it.** Diwali fireworks, a traffic jam, stubble burning upwind, a fire nearby — none of these are in past PM2.5 until after they happen.
- **The data is modelled, not measured on the street.** CAMS values for a grid cell over Bengaluru, not a sensor at a specific junction. A street-level reading near heavy traffic can be worse than this number.
- **Bands are fragile near thresholds.** A prediction of 35.0 vs a true 36.0 flips the band from Moderate to Unhealthy for Sensitive Groups even though the air is almost the same. Read the number, not just the word.
- **It only predicts one day ahead, for one city, for PM2.5 only.** It says nothing about ozone, NO₂, or next week.
- Runs locally only; not deployed anywhere.

## What I learned

- **PM2.5 and AQI bands.** PM2.5 means tiny dust particles, smaller than 2.5 micrometres, measured in micrograms per cubic metre (µg/m³). They get deep into the lungs, which is why they are the main number people watch. The AQI band just turns that number into words.
- **Lags and rolling means.** A "lag" is a past value used as a feature — yesterday's PM2.5 is `lag_1`. A rolling mean is the average of the last few days, which smooths out one odd day. Air quality changes slowly, so the last week tells you more than any single day.
- **Why time-based splits matter.** If you shuffle time-series data, the model trains on the future and tests on the past. The scores look good and are meaningless. Splitting by time is the only honest way to test a forecaster.
- **Random forests.** Many decision trees, each trained on a random slice of the data, voting together. One tree overfits and memorises noise; a forest averages that out. It also tells you which features mattered — here, yesterday's air mattered most, which matches common sense.

## Contributing

Personal learning project by Vinod Guruswamy. Issues and suggestions are welcome.

## License

MIT — see [LICENSE](LICENSE). Built 3 Dec 2026.
