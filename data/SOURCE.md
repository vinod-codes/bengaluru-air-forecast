# Data source

- **Source:** Open-Meteo Air Quality API (free, no API key)
  https://open-meteo.com/en/docs/air-quality-api
- **Location:** Bengaluru — latitude 12.97, longitude 77.59
- **Variable:** hourly PM2.5 (µg/m³). Open-Meteo's air-quality values come
  from the CAMS (Copernicus Atmosphere Monitoring Service) model, not from
  a physical sensor on a Bengaluru street — so this is modelled
  reanalysis/forecast data for the city grid cell, not a ground-station
  reading. That is an honest limit of the project (see README).
- **Fetched:** 2026-12-03 with `fetch_data.py`
  (`start_date=2024-01-01`, `end_date=2026-12-02`).
- **Coverage:** 25,608 hourly rows, 1,067 days, 2024-01-01 to 2026-12-02,
  zero missing hourly values. Overall daily mean PM2.5: 21.0 µg/m³.

## Files

- `bengaluru_pm25_hourly.csv` — raw hourly PM2.5 exactly as returned by
  the API (columns: `time`, `pm2_5`).
- `bengaluru_pm25_daily.csv` — one row per day, aggregated by
  `fetch_data.py` (columns: `date`, `pm25_mean`, `pm25_max`, `hours`).
  The model trains on this file.
