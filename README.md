# Home ETA

Home ETA is a Home Assistant integration. It calculates the time until each person arrives home.
It learns this time from the location history of each person.

## Features

- One ETA sensor for each person, in minutes.
- One "heading home" binary sensor for each person, with a confidence value.
- One status sensor for each person: "Home", "Away", a zone name, or "Heading home (12 min)".
- One model for each person. Each model learns only from the history of that person.
- The model uses these inputs: distance from home, direction from home, speed, movement relative to
  home, time of day, day of the week and Home Assistant zones.
- Each ETA sensor gives an early, a typical and a late estimate.
- A simple estimate (distance divided by speed) is the fallback. The integration uses the model only
  when the model is more accurate than the fallback.
- The model trains again at start and each night at 03:30.
- The integration keeps one year of location history. The recorder usually keeps only 10 days.
- All calculations occur in Home Assistant. No location data goes to an external service.
- No extra Python packages. The model uses only numpy, which Home Assistant contains.
- When you remove the integration, it deletes its stored location history.

## How the model learns

The integration records each location report from the phone of a person.
When the person arrives in the home zone, the integration labels each report of that trip.
The label is the time from that report until the arrival.
The maximum label is 180 minutes. A label of 180 minutes means "not on the way home".

The model has two parts. Both parts are gradient-boosted tree models (`core/gbdt.py`, numpy only).

- The ETA part uses quantile loss to give the early, typical and late estimates.
- The confidence part gives the probability that the person is home in 60 minutes or less.
  When this probability is 0.5 or more, the person is "heading home".

The integration tests each part on trips that it did not train on.
If a part is less accurate than the fallback, the integration uses the fallback for that part.
The ETA part must also be as accurate as the fallback on the reports before an arrival.

### Inputs

| Input | Description |
|---|---|
| Distance | Straight-line distance from home |
| Bearing | The side of home where the person is |
| Speed | Speed that the phone reports |
| Approach rate | Decrease of the distance to home, from the last positions |
| Movement relative to home | The velocity, turned so that "to home" is always the same direction. The model gets the component to home, the component across, and the sine and cosine of the angle. |
| Time | Time of day, day of the week and weekend |
| Zones | The Home Assistant zone of the person, the last zone that the person left and the time since then |

If the phone does not report a direction, the integration calculates it from the last two positions.

When a person moves to home, the estimate is never later than the late fallback estimate.
This prevents an incorrect "not on the way home" at a time of day that the model does not know.

## Sensors

The integration makes one device for each person. Each device has three entities.

Between two location reports, the ETA decreases by one minute each minute.
If there is no location report for 30 minutes and the person is not home, the ETA and the
"heading home" value become unknown.

### ETA sensor

`sensor.<person>_eta` shows the minutes until the person is home.
The value is 0 when the person is home.
The value is unknown when the person is not on the way home.

| Attribute | Description |
|---|---|
| `early_min`, `late_min` | Early and late estimate, in minutes |
| `arrival` | Estimated arrival time |
| `heading_home` | `true` if the person is home in 60 minutes or less |
| `confidence` | Probability that the person is home in 60 minutes or less. Empty when the integration uses the fallback |
| `method` | `model`, `heuristic` (the fallback) or `home` |
| `distance_km` | Distance from home, in kilometres |
| `trips_learned` | Number of trips in the training data |
| `uses_model` | `true` if the ETA comes from the model |
| `uses_classifier` | `true` if the confidence comes from the model |
| `model_mae_min`, `heuristic_mae_min` | Mean error of the ETA from the model and from the fallback, in minutes |
| `classifier_error_rate`, `heuristic_error_rate` | Part of wrong "heading home" values from the model and from the fallback (0 is best) |
| `training_note` | Which parts of the model the integration uses |

### Heading home sensor

`binary_sensor.<person>_heading_home` is on when the person is home in 60 minutes or less.
It is also on when the person is home.
Its attributes are `confidence`, `method`, `eta_min`, `horizon_min` and `threshold`.

### Status sensor

`sensor.<person>_status` extends the presence of the person entity with the ETA.

| Person entity | Heading home | Status |
|---|---|---|
| `home` | (any) | Home |
| `not_home` | no | Away |
| `not_home` or a zone | yes | Heading home (N min) |
| A zone, for example `Work` | no | The zone name, for example Work |

Its attributes are `presence` (the state of the person entity), `heading_home`, `eta_min` and
`confidence`.
Use this sensor on a dashboard. For automations, use the binary sensor or the ETA sensor.

## Installation

1. In HACS, add this repository as a custom repository of the type "Integration".
2. Install Home ETA.
3. Restart Home Assistant.
4. Go to **Settings > Devices & services > Add integration**.
5. Select **Home ETA**.
6. Select the home zone and the persons.

Each person must have a GPS device tracker as the source, for example the Home Assistant companion app.

## Better input data

Add zones in Home Assistant for places that you go to frequently, for example work or school.
The model learns from these zones. For example, it learns the usual time from "left work" to "home".
After you add a zone, the model uses it after the next training.

The estimate is only as accurate as the location data.
The Android companion app usually sends a location each few minutes.
To get more location reports on the way home, do these steps on each phone:

1. In Home Assistant, make a large zone around home, for example with a radius of 5 km to 10 km.
2. In the companion app, open **Settings > Companion app > Manage sensors > Location sensors**.
3. Set **High accuracy mode** to "on" in that zone.

## Offline test with your history

The tool `tools/evaluate.py` trains the model on the recorded history of your Home Assistant.
It compares the fallback and the model with different sets of inputs.
It shows the number of trips, the number of samples and the errors.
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
