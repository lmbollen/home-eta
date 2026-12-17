# Home ETA

Home ETA is a Home Assistant integration. It calculates the time until each person arrives home.
It learns this time from the location history of each person.

## Features

- One ETA sensor for each person, in minutes.
- One model for each person. Each model learns only from the history of that person.
- The model uses these inputs: distance from home, direction from home, speed, approach rate, time of
  day and day of the week.
- Each sensor gives an early, a typical and a late estimate.
- Each sensor shows the arrival time and if the person goes home now.
- A simple estimate (distance divided by speed) is the fallback. The sensor uses the model only when
  the model is more accurate than the fallback.
- The model trains again at start and each night at 03:30.
- The integration keeps one year of location history. The recorder usually keeps only 10 days.
- All calculations occur in Home Assistant. No location data goes to an external service.

## How the model learns

The integration records each location report from the phone of a person.
When the person arrives in the home zone, the integration labels each report of that trip.
The label is the time from that report until the arrival.
The maximum label is 180 minutes. A label of 180 minutes means "not on the way home".

The model is a gradient-boosted tree model (scikit-learn `HistGradientBoostingRegressor`).
It uses quantile loss to give the early, typical and late estimates.

The integration tests the model on trips that it did not train on.
If the model is less accurate than the fallback, the sensor uses the fallback.

When a person moves to home, the estimate is never later than the late fallback estimate.
This prevents an incorrect "not on the way home" at a time of day that the model does not know.

## Sensors

`sensor.<person>_eta` shows the minutes until the person is home.
The value is 0 when the person is home.
The value is 180 when the person does not go home now.

| Attribute | Description |
|---|---|
| `early_min`, `late_min` | Early and late estimate, in minutes |
| `arrival` | Estimated arrival time |
| `heading_home` | `true` if the person goes home now |
| `method` | `model`, `heuristic` (the fallback) or `home` |
| `distance_km` | Distance from home, in kilometres |
| `trips_learned` | Number of trips in the training data |
| `uses_model` | `true` if the sensor uses the model |
| `model_mae_min`, `heuristic_mae_min` | Mean error of the model and of the fallback, in minutes |
| `training_note` | Why the sensor uses the model or the fallback |

## Installation

1. In HACS, add this repository as a custom repository of the type "Integration".
2. Install Home ETA.
3. Restart Home Assistant.
4. Go to **Settings > Devices & services > Add integration**.
5. Select **Home ETA**.
6. Select the home zone and the persons.

Each person must have a GPS device tracker as the source, for example the Home Assistant companion app.

## Better location data

The estimate is only as accurate as the location data.
The Android companion app usually sends a location each few minutes.
To get more location reports on the way home, do these steps on each phone:

1. In Home Assistant, make a large zone around home, for example with a radius of 5 km to 10 km.
2. In the companion app, open **Settings > Companion app > Manage sensors > Location sensors**.
3. Set **High accuracy mode** to "on" in that zone.

## Offline test with your history

The tool `tools/evaluate.py` trains the model on the recorded history of your Home Assistant.
It shows the number of trips, the number of samples and the error of the model and the fallback.
It does not show locations.

```bash
HA_URL=http://homeassistant.local:8123 HA_TOKEN=<token> uv run python tools/evaluate.py device_tracker.phone
```

## Development

```bash
nix develop
```

```bash
uv sync
```

```bash
uv run pytest
```

```bash
uv run ruff check .
```
