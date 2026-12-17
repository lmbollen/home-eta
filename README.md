# Home ETA

A Home Assistant integration that learns, from your own location history, how many minutes each person
is from getting home. Made for heating that should ramp up *before* someone arrives, and for "Lucas is
home in ~12 min" notifications.

## How it works

- **One model per person**, trained only on that person's own history (their phone's device tracker).
- **Features** (computed from the last few location reports): distance to home, which side of home
  (bearing), reported speed, how fast the distance to home is shrinking (from positions and from the
  phone's course), time of day, weekday and weekend.
- **Labels**: every point recorded while away is labelled with the minutes until that person next
  entered the home zone, capped at 180 ("not coming home soon").
- **Model**: scikit-learn `HistGradientBoostingRegressor` with quantile loss, giving an early, typical
  and late estimate. It retrains on start-up and every night at 03:30.
- **Fallback**: until the model beats a simple heuristic (distance × 1.3 ÷ speed) in
  leave-trips-out cross-validation, the sensor uses the heuristic. Someone visibly closing in on home
  is never estimated later than the heuristic's late estimate, whatever the time of day.

The integration keeps its own copy of the location history (a year, in `.storage/`), since the
recorder usually purges after 10 days. On first start it backfills from the recorder.

## Sensors

`sensor.<person>_eta`: minutes until home (0 when home, 180 when not heading home). Attributes:
`early_min`, `late_min`, `arrival`, `heading_home`, `method` (`model`/`heuristic`/`home`),
`distance_km`, `trips_learned`, `uses_model`, `model_mae_min`, `heuristic_mae_min`, `training_note`.

## Setup

Install through HACS as a custom repository, then add **Home ETA** and pick the home zone and the people.
Each person needs a GPS device tracker (the companion app) as their source.

The estimates are only as good as the location updates. The Android companion app typically reports
every few minutes; enabling *High accuracy mode* while inside a large zone around home (say 5–10 km)
gives much denser updates on the way home.

## Offline evaluation

```bash
HA_URL=http://homeassistant.local:8123 HA_TOKEN=... uv run python tools/evaluate.py device_tracker.phone
```

Prints trip and sample counts and the cross-validated error of the model and the heuristic (no locations).

## Development

```bash
nix develop
uv sync
uv run pytest
uv run ruff check .
```
