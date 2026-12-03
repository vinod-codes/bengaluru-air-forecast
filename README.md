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
