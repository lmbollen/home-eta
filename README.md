# Home ETA

Home ETA is a Home Assistant integration. It calculates the time until each person arrives home.
It learns this time from the location history of each person.

## Features

- One ETA sensor for each person, in minutes.
- One "heading home" binary sensor for each person, with a confidence value.
- One status sensor for each person: "Home", "Away", a zone name, or "Heading home (12 min)".
- One travel time sensor for each person: the time to go home if the person starts now.
- One "ETA error" sensor for each person: the real error of the reported ETAs, measured at each arrival.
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

The integration records each location report from the GPS device trackers of a person.
It reads the reports directly from the device trackers, because the person entity does not change when a
report has the same position. Those reports also tell that the person is still there.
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
| Last two locations | The distance to home at the oldest location in the window, and the time since that location |
| Movement relative to home | The velocity, turned so that "to home" is always the same direction. The model gets the component to home, the component across, and the sine and cosine of the angle. |
| Time | Time of day, day of the week and weekend |
| Zones | The Home Assistant zone of the person, the last zone that the person left and the time since then |

If the phone does not report a direction, the integration calculates it from the last two positions.

When a person moves to home, the estimate is never later than the late fallback estimate.
This prevents an incorrect "not on the way home" at a time of day that the model does not know.

## Sensors

The integration makes one device for each person. Each device has four main entities and six diagnostic
entities. The diagnostic entities are on the device page (**Settings > Devices & services > Devices**),
in the "Diagnostic" section. They are not on dashboards by default.

The sensors change only when a new location report of that person arrives.
Between two location reports, the values stay the same.
If there is no location report for 30 minutes and the person is not home, the values become unknown.
A new model from the training at night is used from the next location report.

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

### Travel time sensor

`sensor.<person>_travel_time_home` shows the minutes that the trip home takes if the person starts now.
The ETA sensor also includes the time until the person starts. This sensor does not.
The value is 0 when the person is home.

The model learns from the location reports on the way home: the remaining time from each report until the
arrival. Its inputs are the distance from home, the side of home, the time of day and the day of the week.
Until the model is more accurate than a simple estimate, the sensor uses the simple estimate:
distance × 1.3 divided by the usual speed of the person on the way home.

### Diagnostic entities

| Entity | Shows | Updates |
|---|---|---|
| ETA error | Real mean error of the reported ETAs over the last 20 arrivals (see below) | At each arrival home |
| Model ETA error | Mean ETA error of the model in the training tests. Attribute: the error of the fallback | After each training |
| Model heading home error | Part of wrong "heading home" values of the model in the training tests, in %. Attribute: the fallback | After each training |
| Model travel time error | Mean travel time error of the model in the training tests. Attributes: the fallback, the usual speed home | After each training |
| Trips learned | Number of trips in the training data. Attributes: samples, stored location reports | After each training |
| Last trained | Time of the last training. Attribute: which parts of the model the integration uses | After each training |

The attribute `uses_model` tells if the sensor uses the model (`true`) or the fallback (`false`).
The training values are estimates from tests on old trips. The ETA error measures the values that the
sensors really showed.

For all values in one file, including each scored arrival, open the integration and select
**Download diagnostics**. The file does not contain locations.

### ETA error sensor (live accuracy)

`sensor.<person>_eta_error` shows how accurate the reported ETAs really were.
When a person arrives home, the integration compares the ETAs that it reported in the 60 minutes before
the arrival with the real arrival time.
The value is the mean error in minutes over the last 20 arrivals.
The value changes only at an arrival. Its history shows if the model becomes better.

| Attribute | Description |
|---|---|
| `trips_scored` | Number of arrivals in the value (maximum 20) |
| `last_trip_error_min` | Mean error of the last arrival |
| `heading_home_hit_rate` | Part of the reports in the last 60 minutes before an arrival that said "heading home" (1 is best) |
| `false_alarms` | Reports that said "heading home" more than 60 minutes before the arrival |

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

Each person must have a GPS device tracker, for example the Home Assistant companion app.
If a person has more than one GPS device tracker, the integration uses the reports of all of them.
Device trackers without a position (for example router-based ones) are ignored.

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
